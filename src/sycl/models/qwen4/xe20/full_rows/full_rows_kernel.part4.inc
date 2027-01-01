// SPDX-License-Identifier: Apache-2.0
#if F_DPAS
// ---- DPAS partial attention: all of this WG's tokens at once, exact softmax over the WG ----
// 16-token groups; QK^T = q[8 heads] (A, from SLM) x K^T (B: lane t reads its own token's 32 B K slice,
// no repack), QS sub-groups per group split d; scores -> SLM; per-head max / exp / sum (SG h); P^T as
// the PV B operand (columns 0..7 = bf16 hi of heads 0..7, 8..15 = the bf16 residual lo), V^T as the
// A operand (lane t reads 8 dims of its own token's V row, no repack): SG s owns dims 8 s .. 8 s + 7.
constexpr int NTOK = 64 * FMP;                       // 4 * BPW (GW = 32 / FMP)
constexpr int G16 = NTOK / 16;                       // full groups (8 | 16 | 32)
constexpr int QS = FMP == 2 ? 4 : (FMP == 4 ? 2 : 1);  // sub-groups per group in QK (G16 * QS = 32)
constexpr int KST = 16 / QS;                         // 16-dim k-steps per QK part
constexpr int NGT = NTOK + 16;                       // token capacity incl. the tail group
const int seq_i = P.i_seqlen[r];
const int bidx = P.a_tok2b[r];
const int seq_a = P.a_seqlen[bidx];
const int visible = P.dec_lpos[r] + 1;
const bool tailw = wi == GW - 1;
const int NG = G16 + (tailw ? 1 : 0);
int* TK = reinterpret_cast<int*>(S + S_MID);
uint16_t* QA = reinterpret_cast<uint16_t*>(S + F_QA);  // [d][h] bf16
float* SPc = S + F_SP;                                 // [qs][t][h] f32 score parts
uint32_t* PB = reinterpret_cast<uint32_t*>(S + F_PB);  // [g][n][8] P^T k-pairs
sycl::group_barrier(it.get_group());                   // SEL complete, candidate list free
for (int t = lid; t < NGT; t += WGS) {                 // the tail group's slots are -1 outside the row's last WG
  int token = -1;
  if (t < NTOK) {
    const int bi = wi * BPW + t / 4;
    if (bi < K) token = SI[I_SEL + bi] * 4 + (t % 4);
  } else if (tailw) {
    const int tt = (visible / 4) * 4 + (t - NTOK);
    if (t - NTOK < 3 && tt < visible) token = tt;
  }
  int slot = -1;
  if (token >= 0 && token < seq_i && token < seq_a && token < P.slot_width)
    slot = P.a_slot[(size_t)bidx * (size_t)P.slot_stride + token];
  TK[t] = slot;
}
{
  const sycl::vec<uint16_t, 4> q4 = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(QH + r * HS + lid * 4);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = lid * 4 + j;
    QA[(i % HD) * NH + i / HD] = q4[j];
  }
}
sycl::group_barrier(it.get_group());
// ---- QK^T ----
for (int task = sgid; task < NG * QS; task += NSG) {
  const int g = task / QS, qs = task % QS;
  const int slot = TK[g * 16 + lane];
  const uint16_t* krow = P.k_cache + (size_t)(slot >= 0 ? slot : 0) * HD + qs * KST * 16;
  dpas_f8 acc = 0.f;
#if F_VPF
  if (slot >= 0) {
    namespace syclex = sycl::ext::oneapi::experimental;
    const uint16_t* vrow = P.v_cache + (size_t)slot * HD + qs * (HD / QS);
#pragma unroll
    for (int c = 0; c < HD * 2 / QS / 64; ++c)
      syclex::prefetch((void*)(vrow + c * 32), 64, syclex::properties{syclex::prefetch_hint_L2});
  }
#endif
  constexpr int KB = KST < 8 ? KST : 8;
#pragma unroll
  for (int k0 = 0; k0 < KST; k0 += KB) {
    v8u32 kb[KB];
#pragma unroll
    for (int j = 0; j < KB; ++j) {
      kb[j] = v8u32(0u);
      if (slot >= 0) kb[j] = *reinterpret_cast<const v8u32*>(krow + (k0 + j) * 16);
    }
#pragma unroll
    for (int j = 0; j < KB; ++j) {
      const dpas_s8 a = *reinterpret_cast<const dpas_s8*>(QA + ((qs * KST + k0 + j) * 16 + lane) * NH);
      acc = mma_b<8>(a, bnat(kb[j]), acc);
    }
  }
  *reinterpret_cast<dpas_f8*>(SPc + ((size_t)qs * NGT + g * 16 + lane) * NH) = acc;
}
// first V batch of this SG's PV in flight across the softmax (SLM-only barriers below keep it in flight)
const int d0 = sgid * 8;
constexpr int VB = 8;
dpas_s8 va[VB];
#pragma unroll
for (int j = 0; j < VB; ++j) {
  const int slot = TK[j * 16 + lane];
  va[j] = dpas_s8(0);
  if (slot >= 0) va[j] = *reinterpret_cast<const dpas_s8*>(P.v_cache + (size_t)slot * HD + d0);
}
wg_bar(it);
#if F_SM4
// ---- softmax over the WG's tokens: SG (head sgid % 8, token quarter sgid / 8); partial max / sum in SLM ----
{
  constexpr int TQ = NGT / 4;
  const int h = sgid % NH, qq = sgid / NH;
  float m = -1e30f;
#pragma unroll
  for (int u = 0; u < (TQ + SGS - 1) / SGS; ++u) {
    const int tl = u * SGS + lane;
    if (tl < TQ) {
      const int t = qq * TQ + tl;
      float sc = SPc[(size_t)t * NH + h];
#pragma unroll
      for (int qs = 1; qs < QS; ++qs)
        sc += SPc[((size_t)qs * NGT + t) * NH + h];
      sc = TK[t] >= 0 ? sc * 0.0625f : -1e30f;
      SPc[(size_t)t * NH + h] = sc;
      m = sycl::fmax(m, sc);
    }
  }
  m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
  if (lane == 0) S[SM + 128 + qq * NH + h] = m;
  wg_bar(it);
  m = sycl::fmax(
      sycl::fmax(S[SM + 128 + h], S[SM + 128 + NH + h]),
      sycl::fmax(S[SM + 128 + 2 * NH + h], S[SM + 128 + 3 * NH + h]));
  float l = 0.f;
#pragma unroll
  for (int u = 0; u < (TQ / 2 + SGS - 1) / SGS; ++u) {
    const int pl = u * SGS + lane;
    if (pl < TQ / 2) {
      const int pi = qq * (TQ / 2) + pl;
      const int t0 = 2 * pi;
      const float p0 = TK[t0] >= 0 ? sycl::exp(SPc[(size_t)t0 * NH + h] - m) : 0.f;
      const float p1 = TK[t0 + 1] >= 0 ? sycl::exp(SPc[(size_t)(t0 + 1) * NH + h] - m) : 0.f;
      l += p0 + p1;
      const uint32_t h0 = f2bf(p0), h1 = f2bf(p1);
      const uint32_t l0 = f2bf(p0 - bf2f(h0)), l1 = f2bf(p1 - bf2f(h1));
      const int g = pi / 8, i = pi % 8;
      PB[(g * 16 + h) * 8 + i] = h0 | (h1 << 16);
      PB[(g * 16 + 8 + h) * 8 + i] = l0 | (l1 << 16);
    }
  }
  l = sycl::reduce_over_group(sg, l, sycl::plus<float>());
  if (lane == 0) S[SM + 160 + qq * NH + h] = l;
  if (qq == 0 && lane == 0) S[SM + 48 + h] = m;
}
wg_bar(it);
if (lid < NH)
  S[SM + 64 + lid] =
      (S[SM + 160 + lid] + S[SM + 160 + NH + lid]) + (S[SM + 160 + 2 * NH + lid] + S[SM + 160 + 3 * NH + lid]);
#else
// ---- softmax over the WG's tokens: SG h = head h ----
if (sgid < NH) {
  const int h = sgid;
  float m = -1e30f;
  for (int t = lane; t < NG * 16; t += SGS) {
    float sc = SPc[(size_t)t * NH + h];
#pragma unroll
    for (int qs = 1; qs < QS; ++qs)
      sc += SPc[((size_t)qs * NGT + t) * NH + h];
    sc = TK[t] >= 0 ? sc * 0.0625f : -1e30f;
    SPc[(size_t)t * NH + h] = sc;
    m = sycl::fmax(m, sc);
  }
  m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
  float l = 0.f;
  for (int pi = lane; pi < NG * 8; pi += SGS) {
    const int t0 = 2 * pi;
    const float p0 = TK[t0] >= 0 ? sycl::exp(SPc[(size_t)t0 * NH + h] - m) : 0.f;
    const float p1 = TK[t0 + 1] >= 0 ? sycl::exp(SPc[(size_t)(t0 + 1) * NH + h] - m) : 0.f;
    l += p0 + p1;
    const uint32_t h0 = f2bf(p0), h1 = f2bf(p1);
    const uint32_t l0 = f2bf(p0 - bf2f(h0)), l1 = f2bf(p1 - bf2f(h1));
    const int g = pi / 8, i = pi % 8;
    PB[(g * 16 + h) * 8 + i] = h0 | (h1 << 16);
    PB[(g * 16 + 8 + h) * 8 + i] = l0 | (l1 << 16);
  }
  l = sycl::reduce_over_group(sg, l, sycl::plus<float>());
  if (lane == 0) {
    S[SM + 48 + h] = m;
    S[SM + 64 + h] = l;
  }
}
wg_bar(it);
#endif
// ---- PV: SG sgid owns dims 8 sgid .. 8 sgid + 7 over all groups ----
{
  dpas_f8 acc = 0.f;
#pragma unroll
  for (int g0 = 0; g0 < G16; g0 += VB) {
    dpas_s8 vn[VB];
    if (g0 + VB < G16) {
#pragma unroll
      for (int j = 0; j < VB; ++j) {
        const int slot = TK[(g0 + VB + j) * 16 + lane];
        vn[j] = dpas_s8(0);
        if (slot >= 0) vn[j] = *reinterpret_cast<const dpas_s8*>(P.v_cache + (size_t)slot * HD + d0);
      }
    }
#pragma unroll
    for (int j = 0; j < VB; ++j) {
      const v8u32 pb = *reinterpret_cast<const v8u32*>(PB + ((g0 + j) * 16 + lane) * 8);
      acc = mma_b<8>(va[j], bnat(pb), acc);
    }
    if (g0 + VB < G16) {
#pragma unroll
      for (int j = 0; j < VB; ++j)
        va[j] = vn[j];
    }
  }
  if (tailw) {
    const int slot = TK[G16 * 16 + lane];
    dpas_s8 va = dpas_s8(0);
    if (slot >= 0) va = *reinterpret_cast<const dpas_s8*>(P.v_cache + (size_t)slot * HD + d0);
    const v8u32 pb = *reinterpret_cast<const v8u32*>(PB + (G16 * 16 + lane) * 8);
    acc = mma_b<8>(va, bnat(pb), acc);
  }
  sycl::vec<float, 8> o;
#pragma unroll
  for (int m = 0; m < 8; ++m)
    o[m] = acc[m] + sycl::permute_group_by_xor(sg, acc[m], 8);
  if (lane < NH) {
    float* pp = PART + (((size_t)r * MAXGW + wi) * NH + lane) * PART_STRIDE;
    *reinterpret_cast<sycl::vec<float, 4>*>(pp + 4 + d0) = o.lo();
    *reinterpret_cast<sycl::vec<float, 4>*>(pp + 8 + d0) = o.hi();
    if (sgid == 0) {
      pp[0] = S[SM + 48 + lane];
      pp[1] = S[SM + 64 + lane];
    }
  }
}
#else
if (lid < NH) {
  S[SM + 48 + lid] = -1e30f;
  S[SM + 64 + lid] = 0.f;
}
constexpr int NT = 67;
const int seq_i = P.i_seqlen[r];
const int bidx = P.a_tok2b[r];
const int seq_a = P.a_seqlen[bidx];
const int visible = P.dec_lpos[r] + 1;
const int NTOK = 4 * BPW;
int* TK = reinterpret_cast<int*>(S + S_MID);
sycl::group_barrier(it.get_group());  // SEL complete, candidate list free
for (int t = lid; t < NTOK + 3; t += WGS) {
  int token = -1;
  if (t < NTOK) {
    const int bi = wi * BPW + t / 4;
    if (bi < K) token = SI[I_SEL + bi] * 4 + (t % 4);
  } else if (wi == GW - 1) {
    const int tt = (visible / 4) * 4 + (t - NTOK);
    if (tt < visible) token = tt;
  }
  int slot = -1;
  if (token >= 0 && token < seq_i && token < seq_a && token < P.slot_width)
    slot = P.a_slot[(size_t)bidx * (size_t)P.slot_stride + token];
  TK[t] = slot;
}
sycl::group_barrier(it.get_group());
auto tslot = [&](int ch, int t) -> int { return t < 64 ? TK[ch * 64 + t] : (ch == NCH - 1 ? TK[NTOK + t - 64] : -1); };
// q of the 8 heads in registers (bf16 pairs; lane l: dims 16 l .. 16 l + 15 of every head)
uint32_t qr[NH][8];
{
  const uint32_t* qp = reinterpret_cast<const uint32_t*>(QH + r * HS);
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    const v8u32 t8 = *reinterpret_cast<const v8u32*>(qp + h * (HD / 2) + lane * 8);
#pragma unroll
    for (int m = 0; m < 8; ++m)
      qr[h][m] = t8[m];
  }
}
const int hh = lid / 64, d0 = (lid % 64) * 4;
float oacc[4] = {0.f, 0.f, 0.f, 0.f};
uint16_t* VS = reinterpret_cast<uint16_t*>(S + SA);
v8u16 vreg[4], kra[3], krb[3];
auto issue = [&](int ch) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = lid + WGS * i;
    const int slot = TK[ch * 64 + c / 32];
    if (slot >= 0) vreg[i] = *reinterpret_cast<const v8u16*>(P.v_cache + (size_t)slot * HD + (c % 32) * 8);
  }
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    const int t = sgid + NSG * q;
    if (t < NT) {
      const int slot = tslot(ch, t);
      if (slot >= 0) {
        const v8u16* kp = reinterpret_cast<const v8u16*>(P.k_cache + (size_t)slot * HD + lane * 16);
        kra[q] = kp[0];
        krb[q] = kp[1];
      }
    }
  }
};
issue(0);
for (int ch = 0; ch < NCH; ++ch) {
#pragma unroll
  for (int q = 0; q < 3; ++q) {
    const int t = sgid + NSG * q;
    if (t < NT) {
      const int slot = tslot(ch, t);
      float sc[NH];
      if (slot >= 0) {
        float kf[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          kf[j] = bf2f(kra[q][j]);
          kf[8 + j] = bf2f(krb[q][j]);
        }
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          float dd = 0.f;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            dd += sycl::bit_cast<float>(qr[h][m] << 16) * kf[2 * m];
            dd += sycl::bit_cast<float>(qr[h][m] & 0xffff0000u) * kf[2 * m + 1];
          }
          sc[h] = sycl::reduce_over_group(sg, dd, sycl::plus<float>());
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int h = 0; h < NH; ++h)
          S[SB + h * 80 + t] = slot >= 0 ? sc[h] * 0.0625f : -1e30f;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = lid + WGS * i;
    const v8u16 z = {0, 0, 0, 0, 0, 0, 0, 0};
    *reinterpret_cast<v8u16*>(VS + (c / 32) * HD + (c % 32) * 8) = TK[ch * 64 + c / 32] >= 0 ? vreg[i] : z;
  }
  sycl::group_barrier(it.get_group());
  if (ch + 1 < NCH) issue(ch + 1);
  if (sgid < NH) {
    const int h = sgid;
    float m = -1e30f;
    for (int t = lane; t < NT; t += SGS)
      m = sycl::fmax(m, S[SB + h * 80 + t]);
    m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
    const float mo = S[SM + 48 + h];
    const float mn = sycl::fmax(mo, m);
    const float alpha = sycl::exp(mo - mn);
    float l = 0.f;
    for (int t = lane; t < NT; t += SGS) {
      const float sv = S[SB + h * 80 + t];
      const float p = tslot(ch, t) >= 0 ? sycl::exp(sv - mn) : 0.f;
      S[SB + 1024 + h * 80 + t] = p;
      l += p;
    }
    l = sycl::reduce_over_group(sg, l, sycl::plus<float>());
    if (lane == 0) {
      S[SM + 16 + h] = alpha;
      S[SM + 48 + h] = mn;
      S[SM + 64 + h] = S[SM + 64 + h] * alpha + l;
    }
  }
  sycl::group_barrier(it.get_group());
  {
    const float alpha = S[SM + 16 + hh];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      oacc[j] *= alpha;
#pragma unroll 8
    for (int t = 0; t < 64; ++t) {
      const float p = S[SB + 1024 + hh * 80 + t];
      const sycl::vec<uint16_t, 4> vv = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(VS + t * HD + d0);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        oacc[j] += p * bf2f(vv[j]);
    }
    if (ch == NCH - 1) {
      for (int t = 64; t < NT; ++t) {
        const int slot = tslot(ch, t);
        if (slot < 0) continue;
        const float p = S[SB + 1024 + hh * 80 + t];
        const sycl::vec<uint16_t, 4> vv =
            *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(P.v_cache + (size_t)slot * HD + d0);
#pragma unroll
        for (int j = 0; j < 4; ++j)
          oacc[j] += p * bf2f(vv[j]);
      }
    }
  }
  sycl::group_barrier(it.get_group());
}
float* pp = PART + (((size_t)r * MAXGW + wi) * NH + hh) * PART_STRIDE;
#pragma unroll
for (int j = 0; j < 4; ++j)
  pp[4 + d0 + j] = oacc[j];
if (d0 == 0) {
  pp[0] = S[SM + 48 + hh];
  pp[1] = S[SM + 64 + hh];
}
#endif
    }  // F unit loop
}
}  // F row tiles
grid_sync(it, ctrl, 6);

// ================= G: merge partials per row, output gate =================
for (int wg = pwg; wg < NWG; wg += PG) {
  const int h = wg / 4;
#pragma unroll
  for (int rp = 0; rp < MP; rp += 8) {  // 16-row build: rows 8..15 in a second pass
  const int r = rp + lid / 64, dl = lid % 64;
  if (r < R) {
    const int d = (wg % 4) * 64 + dl;
    float M = -1e30f;
    for (int w = 0; w < GW; ++w)
      M = sycl::fmax(M, PART[(((size_t)r * MAXGW + w) * NH + h) * PART_STRIDE]);
    float O = 0.f, L = 0.f;
    for (int w = 0; w < GW; ++w) {
      const float* pp = PART + (((size_t)r * MAXGW + w) * NH + h) * PART_STRIDE;
      const float e = sycl::exp(pp[0] - M);
      L += e * pp[1];
      O += e * pp[4 + d];
    }
    const float attn = rbf(O / L);
    const int c = h * 512 + 256 + d;
    const float gv = rbf(((pcv(r, IDX_N + c) * 256.0f) * XSC[r]) * P.s_qkv[c]);
    const float gate = rbf(sigm(gv));
    ATT[r * HS + h * HD + d] = f2bf(attn * gate);
  }
  }
}
// o_proj (DPAS): unit rows wg*64 + 16 (sgid / 8) + lane, K split 8 (pairs ks + 8 i, i < 8)
const int oks = sgid % 8;
// two-unit H (R <= 4): SG s -> unit s >> 4, tile (s >> 2) & 3, K split 4 (pairs (s & 3) + 4 i, i < 16); its first
// 4 pairs preloaded across the G -> H hand-off; one mailbox round for both units
const bool H2 = FR_NEW && NWG == 2 * PG && MLKR_EXP != 32 && (MP <= 4 || MLKR_EXP != 34);
const int hhu = sgid >> 4, hks = sgid & 3;
const uint8_t* howr = P.w_o + (size_t)((pwg + PG * hhu) * 64 + ((sgid >> 2) & 3) * 16 + lane) * HS;
v8u32 howa[4];
{
  const uint32_t tg = grid_arrive(it, ctrl);
  if (H2) {
#pragma unroll
    for (int q = 0; q < 4; ++q)
      howa[q] = *reinterpret_cast<const v8u32*>(howr + (size_t)pidx(hks, 4, q) * 32);
  }
  grid_wait(it, ctrl, tg, 7);
}

// ================= H: o_proj, AR#1, attn HC combine =================
{
  uint16_t* AK = reinterpret_cast<uint16_t*>(S + S_BIG);
  quant2048_ak<MP, false>(it, ATT, R, S, AK, S_SM + SM_SC, nullptr);
  if (lid < MR * HC && lid / HC < R) {
    // inject gates of row lid/4, stream lid%4 (sum over the 32 unit partials, fixed order)
    const int r = lid / HC, s = lid % HC;
    float t = 0.f;
    for (int w = 0; w < NWG; ++w)
      t += INJ1[(r * NWG + w) * HC + s];
    S[S_SM + SM_IG + r * HC + s] = 2.0f * sigm(rbf(t) / (float)HC);
  }
  if (H2) {
    {
      // [32][MP][16]; MP 16: 32 KB, in S_BIG once every SG is done with AK
      float* PP = S + (MP > TR ? S_BIG : S_MID + 4096);
      typename DT<MP>::C acc = 0.f;
      gemv_pairs<MP, false>(howr, hks, 4, 16, AK, howa, acc, lane);
      if constexpr (MP > TR) wg_bar(it);
#pragma unroll
      for (int m = 0; m < MP; ++m)
        PP[(sgid * MP + m) * 16 + lane] = acc[m];
      wg_bar(it);
      for (int idx = lid; idx < 2 * R * 64; idx += WGS) {
        const int hu = idx / (R * 64), q = idx - hu * R * 64, r = q / 64, c = q % 64, t4 = c / 16, n = c % 16;
        float t = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
          t += PP[((16 * hu + 4 * t4 + k) * MP + r) * 16 + n];
        S[S_MID + hu * (MR * 64) + r * 64 + c] = t;
      }
    }
    wg_bar(it);
    constexpr int NV = (128 * MP + WGS - 1) / WGS;
    uint16_t mine[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
      mine[v] = 0;
      const int e = lid + WGS * v;
      if (e >= 128 * R) continue;
      const int hu = e / (64 * R), q = e - hu * 64 * R, r = q / 64, c = q % 64;
      mine[v] = f2bf(((S[S_MID + hu * (MR * 64) + r * 64 + c] * 256.0f) * S[S_SM + SM_SC + r]) * P.s_o[(pwg + PG * hu) * 64 + c]);
    }
    float tot[NV];
    allreduce_rows_u2v<NV>(it, P, ctrl, 0, tag, mine, tot, R, 101, pwg);
#pragma unroll
    for (int v = 0; v < NV; ++v)
      if (lid + WGS * v < 128 * R) S[S_MID + 128 * MR + lid + WGS * v] = tot[v];  // [unit][row][64]
    wg_bar(it);
    for (int idx = lid; idx < 2 * R * 256; idx += WGS) {
      const int hu = idx / (R * 256), q = idx - hu * R * 256;
      const int r = q / 256, s = (q % 256) / 64, cl = q % 64, c = (pwg + PG * hu) * 64 + cl;
      const float hres = bf2f(P.hidden[(size_t)r * HCN + s * HS + c]);
      RES2[r * HCN + s * HS + c] = f2bf(hres + S[S_MID + 128 * MR + hu * 64 * R + r * 64 + cl] * S[S_SM + SM_IG + r * HC + s]);
    }
  } else
  for (int wg = pwg; wg < NWG; wg += PG) {
    if (wg != pwg) wg_bar(it);
    const uint8_t* owr = P.w_o + (size_t)(wg * 64 + (sgid / 8) * 16 + lane) * HS;
    v8u32 owa[4];
#pragma unroll
    for (int q = 0; q < 4; ++q)
      owa[q] = *reinterpret_cast<const v8u32*>(owr + (size_t)pidx(oks, 8, q) * 32);
    {
      float* PP = S + S_MID + 4096;  // [32][MP][16]
      typename DT<MP>::C acc = 0.f;
      gemv_pairs<MP, false>(owr, oks, 8, 8, AK, owa, acc, lane);
#pragma unroll
      for (int m = 0; m < MP; ++m)
        PP[(sgid * MP + m) * 16 + lane] = acc[m];
      wg_bar(it);
      for (int idx = lid; idx < R * 64; idx += WGS) {
        const int r = idx / 64, c = idx % 64, t4 = c / 16, n = c % 16;
        float t = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k)
          t += PP[((t4 * 8 + k) * MP + r) * 16 + n];
        S[S_MID + r * 64 + c] = t;
      }
    }
    wg_bar(it);
    uint16_t mine = 0;
    if (lid < 64 * R) {
      const int r = lid / 64, c = lid % 64;
      mine = f2bf(((S[S_MID + r * 64 + c] * 256.0f) * S[S_SM + SM_SC + r]) * P.s_o[wg * 64 + c]);
    }
    const float tot = allreduce_rows(it, P, ctrl, 0, tag, mine, R, 101, wg);
    if (lid < 64 * R) S[S_MID + 1024 + lid] = tot;
    wg_bar(it);
    for (int idx = lid; idx < R * 256; idx += WGS) {
      const int r = idx / 256, s = (idx % 256) / 64, cl = idx % 64, c = wg * 64 + cl;
      const float hres = bf2f(P.hidden[(size_t)r * HCN + s * HS + c]);
      RES2[r * HCN + s * HS + c] = f2bf(hres + S[S_MID + 1024 + r * 64 + cl] * S[S_SM + SM_IG + r * HC + s]);
    }
  }
}
{
  v8u32 wv[8];
  {
    const uint32_t tg = grid_arrive(it, ctrl);
    if constexpr (HC2D)
      hc_down_load2_d(it, pwg, P.m_down, wv);
    else
      hc_down_load_d(it, pwg, P.m_down, wv);  // the first unit's DOWN rows in flight during the hand-off
    grid_wait(it, ctrl, tg, 8);
  }

  // ================= I: mlp HC norm + DOWN =================
  if constexpr (HC2D)
    hc_down2_d<MP>(it, SI, R, RES2, P.m_hcn, P.m_inj, P.m_down, S, G2, INJ2, wv);
  else
  for (int wg = pwg; wg < NWG; wg += PG) {
    if (wg != pwg) {
      wg_bar(it);
      hc_down_load_d(it, wg, P.m_down, wv);
    }
    hc_norm_down_d<MP>(it, wg, R, RES2, P.m_hcn, P.m_inj, S, G2, INJ2, wv);
  }
}
v8u32 juw[8];
{
  const uint32_t tg = grid_arrive(it, ctrl);
  if constexpr (HC2)
    hc_up_load2_d(it, pwg, P.m_up, juw);
  else
    hc_up_load_d(it, pwg, P.m_up, juw);  // the first unit's UP rows in flight during the hand-off
  grid_wait(it, ctrl, tg, 9);
}

// ================= J: mlp HC UP + mix, router / shared-gate partials =====
if constexpr (HC2) hc_up2_d<MP, NDS>(it, SI, R, RES2, P.m_hcn, G2, P.m_up, juw, S, MIX2);
for (int wg = pwg; wg < NWG; wg += PG) {
  const int xo = HC2 ? (wg == pwg ? 0 : 64 * MR) : 0;  // the unit's mixed copy (two-unit UP: both resident)
  if constexpr (!HC2) {
    if (wg != pwg) {
      wg_bar(it);
      hc_up_load_d(it, wg, P.m_up, juw);
    }
    fill_snw(it, wg, R, RES2, P.m_hcn, S);
    hc_up_d<MP, NDS>(it, wg, R, G2, juw, S, MIX2);
  }
  sycl::vec<uint16_t, 4> wv8[8], wsg = {0, 0, 0, 0};
#pragma unroll
  for (int r8 = 0; r8 < 8; ++r8)
    wv8[r8] =
        *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(P.w_gate + (size_t)(sgid * 8 + r8) * HS + wg * 64 + lane * 4);
  if (sgid == 0) wsg = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(P.w_sgate + wg * 64 + lane * 4);
#pragma unroll
  for (int r = 0; r < MR; ++r) {
    if (r < R) {
      float xm[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        xm[j] = S[S_MID + 4096 + xo + r * 64 + lane * 4 + j];
#pragma unroll
      for (int r8 = 0; r8 < 8; ++r8) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc += xm[j] * bf2f(wv8[r8][j]);
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) RP[((size_t)r * NWG + wg) * NE + sgid * 8 + r8] = acc;
      }
      if (sgid == 0) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc += xm[j] * bf2f(wsg[j]);
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) SGP[r * NWG + wg] = acc;
      }
    }
  }
}
{
  // the shared gate_up rows are L2-prefetched in the hand-off and loaded at their use
  namespace syclex = sycl::ext::oneapi::experimental;
  const uint32_t tg = grid_arrive(it, ctrl);
  for (int wg = pwg; wg < NWG; wg += PG) {
    const uint8_t* gr = P.w_sgu + (size_t)(wg * 16 + lane) * HS + sgid * 64;
    syclex::prefetch((void*)gr, 64, syclex::properties{syclex::prefetch_hint_L2});
  }
  grid_wait(it, ctrl, tg, 10);
}

// ================= K: router, top-8, expert union, routed w13 + shared gate_up =================
int* SEL = SI + I_MISC + 32;  // [MR][8] expert ids
// 16-row build: K and L run per 8-row tile (rows t0 .. t0 + Rt - 1) with the 8-row code (MPT = 8); tile 1 keeps its
// union (RS, UL, NU) in SI[1024 ..) / SI[I_MISC + 6] for its L
for (int kt = 0; kt < MR / TR; ++kt) {
  const int t0 = kt * TR;
  const int Rt = MR == TR ? R : sycl::min(TR, R - t0);
  int* RS = SI + (kt ? I_RS1 : 0);    // [64 union slots][TR] -> slot k of row t0 + r for that expert, or -1
  int* UL = SI + (kt ? I_UL1 : 512);  // union expert ids (ascending)
  int* SELt = SEL + 8 * t0;
  float* RPt = RP + (size_t)t0 * NWG * NE;
  float* SGPt = SGP + t0 * NWG;
  uint16_t* ACTt = ACT + (size_t)t0 * TOPK * EI;
  uint16_t* SGUt = SGU + t0 * 512;
  if (kt) wg_bar(it);
  const uint16_t* MIX2t = MIX2 + (size_t)t0 * HS;
  if (MR == TR || Rt > 0) {
{
  // shared gate_up weights of both units (rows (pwg + PG hu) * 16 + lane, K pairs 2 sgid, +1 = one whole line):
  // routing-independent, so in flight under the router
  constexpr bool SGU2 = FR_NEW && NWG == 2 * PG && MLKR_EXP != 31;
  v8u32 sguw[2][4];
  if constexpr (SGU2) {
#pragma unroll
    for (int hu = 0; hu < 2; ++hu) {
      const uint8_t* gwr = P.w_sgu + (size_t)((pwg + PG * hu) * 16 + lane) * HS;
      sguw[hu][0] = *reinterpret_cast<const v8u32*>(gwr + (size_t)pidx(sgid, 32, 0) * 32);
      sguw[hu][1] = *reinterpret_cast<const v8u32*>(gwr + (size_t)pidx(sgid, 32, 1) * 32);
    }
  }
  // router logits per row: two fixed-order halves of 16 WG partials, then their sum (as one-row)
  for (int idx = lid; idx < Rt * 512; idx += WGS) {
    const int r = idx / 512, rem = idx % 512, ee = rem % NE, hh = rem / NE;
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < NWG / 2; ++w)
      t += RPt[((size_t)r * NWG + hh * (NWG / 2) + w) * NE + ee];
    S[S_BIG + idx] = t;
  }
  if (lid < Rt) {
    float t = 0.f;
    for (int w = 0; w < NWG; ++w)
      t += SGPt[lid * NWG + w];
    S[S_SM + SM_SG + t0 + lid] = t;
  }
  wg_bar(it);
  // At MPT 8 this path measured ~10 us slower than the WG pass below (register allocation), so MPT <= 4 only.
  constexpr bool TOPK1 = FR_NEW && MLKR_EXP != 41 && MPT <= 4;
  if constexpr (TOPK1) {
    // SG r sums its own row's two logit halves (no WG pass); the picked value comes from the reduction itself.
    // A 64-bit (value, index) key reduction here made IGC spill 11.9 KB kernel-wide at MPT 8.
    if (sgid < Rt) {
      const int r = sgid;
      float v[16];
#pragma unroll
      for (int j = 0; j < 16; ++j)
        v[j] = rbf(S[S_BIG + r * 512 + lane * 16 + j] + S[S_BIG + r * 512 + NE + lane * 16 + j]);
      float mx = v[0];
#pragma unroll
      for (int j = 1; j < 16; ++j)
        mx = sycl::fmax(mx, v[j]);
      mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
      float sm = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j)
        sm += sycl::exp(v[j] - mx);
      sm = sycl::reduce_over_group(sg, sm, sycl::plus<float>());
      int mysel = 0;
      float myval = 0.f;
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        float bv = v[0];
        int bj = 0;
#pragma unroll
        for (int j = 1; j < 16; ++j) {
          const bool gt = v[j] > bv;
          bv = gt ? v[j] : bv;
          bj = gt ? j : bj;
        }
        const float m = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
        const int cand = bv == m ? lane * 16 + bj : (1 << 30);
        const int sel = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
        if (lane == k) {
          mysel = sel;
          myval = m;
        }
        if (lane == sel / 16) {
#pragma unroll
          for (int j = 0; j < 16; ++j)
            v[j] = j == sel % 16 ? -INFINITY : v[j];
        }
      }
      if (lane < TOPK) {
        SELt[r * 8 + lane] = mysel;
        S[S_SM + SM_TW + 8 * t0 + r * 8 + lane] = sycl::exp(myval - mx) / sm;
      }
    }
  } else {
  for (int idx = lid; idx < Rt * NE; idx += WGS) {
    const int r = idx / NE, e = idx % NE;
    S[S_BIG + 4096 + idx] = rbf(S[S_BIG + r * 512 + e] + S[S_BIG + r * 512 + NE + e]);
  }
  wg_bar(it);
  if (sgid < Rt) {
    const int r = sgid;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j)
      v[j] = S[S_BIG + 4096 + r * NE + lane * 16 + j];
    float mx = v[0];
#pragma unroll
    for (int j = 1; j < 16; ++j)
      mx = sycl::fmax(mx, v[j]);
    mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
    float sm = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j)
      sm += sycl::exp(v[j] - mx);
    sm = sycl::reduce_over_group(sg, sm, sycl::plus<float>());
    int mysel = 0;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      float bv = v[0];
      int bj = 0;
#pragma unroll
      for (int j = 1; j < 16; ++j) {
        const bool gt = v[j] > bv;
        bv = gt ? v[j] : bv;
        bj = gt ? j : bj;
      }
      const float m = sycl::reduce_over_group(sg, bv, sycl::maximum<float>());
      const int cand = bv == m ? lane * 16 + bj : (1 << 30);
      const int sel = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
      if (lane == k) mysel = sel;
      if (lane == sel / 16) {
#pragma unroll
        for (int j = 0; j < 16; ++j)
          v[j] = j == sel % 16 ? -INFINITY : v[j];
      }
    }
    if (lane < TOPK) {
      SELt[r * 8 + lane] = mysel;
      S[S_SM + SM_TW + 8 * t0 + r * 8 + lane] = sycl::exp(S[S_BIG + 4096 + r * NE + mysel] - mx) / sm;
    }
  }
  }
  wg_bar(it);
  // expert union (ascending ids), per (union slot, row) the row's slot index
  int flag = 0;
  if (lid < NE) {
    for (int r = 0; r < Rt; ++r)
      for (int k = 0; k < TOPK; ++k)
        flag |= (SELt[r * 8 + k] == lid) ? 1 : 0;
  }
  const int upos = wg_excl_scan(it, flag, SI + I_SCAN);
  if (flag) UL[upos] = lid;
  if (lid == NE - 1) SI[I_MISC + 5 + kt] = upos + flag;
  if (lid < Rt) {
    float t = 0.f;
    for (int k = 0; k < TOPK; ++k)
      t += S[S_SM + SM_TW + 8 * t0 + lid * 8 + k];
    S[S_SM + SM_WS + t0 + lid] = t;
  }
  wg_bar(it);
  const int NU = SI[I_MISC + 5 + kt];
  for (int idx = lid; idx < NU * TR; idx += WGS) {
    const int u = idx / TR, r = idx % TR;
    int ks = -1;
    if (r < Rt) {
      const int e = UL[u];
      for (int k = 0; k < TOPK; ++k)
        ks = (SELt[r * 8 + k] == e) ? k : ks;
    }
    RS[idx] = ks;
  }
  fprof(it, ctrl, 24);
  // routed w13 rounds of this WG (see below): the first two rounds in flight from here on
  const int NR = 4 * ((4 * NU - pwg + PG - 1) / PG);  // rounds of this WG (>= 4: NU >= 8 >= PG / 4)
  const int ks13 = sgid % 16;
  auto w13ld = [&](int rd, v8u32(&w)[4]) {
    const int r = sycl::min(rd, NR - 1);
    const int gr = pwg + PG * (r / 4);  // (union expert gr / 4, 64 columns from 64 (gr % 4)), K quarter r % 4
    const uint8_t* we = P.w13 + (size_t)UL[gr / 4] * (2 * EI) * HS;
    sycl::uint4 t4[4][2];
    sgl_kernel::stage::xe20::ld_kcols4(
        t4, we, 2 * EI, HS, (sgid / 16) * EI + 64 * (gr % 4), (16 * (r % 4) + ks13) * 32);
#pragma unroll
    for (int t = 0; t < 4; ++t)
      w[t] =
          v8u32(t4[t][0][0], t4[t][0][1], t4[t][0][2], t4[t][0][3], t4[t][1][0], t4[t][1][1], t4[t][1][2], t4[t][1][3]);
  };
  v8u32 w13A[4], w13B[4];
  w13ld(0, w13A);
  w13ld(1, w13B);
  // activations: MIX2t rows as bf16 (routed, W8A16) and their per-row fp8 quant as fp16 (shared), AK layout
  uint16_t* AKQ = reinterpret_cast<uint16_t*>(S + S_BIG);         // [2048][MPT] f16 (kperm)
  uint16_t* AKB = reinterpret_cast<uint16_t*>(S + S_BIG + 8192);  // [2048][MPT] bf16 (kperm)
  quant2048_ak<MPT, true>(it, MIX2t, Rt, S, AKQ, S_SM + SM_SC, AKB);    // ends with a barrier (RS / AKB visible)

  // shared expert gate_up (DPAS): the WG's 16 rows wg*16 + lane, K split 32 (pairs sgid, sgid + 32)
  if constexpr (SGU2) {  // both units, one reduction phase
#pragma unroll
    for (int hu = 0; hu < 2; ++hu) {
      float* PP = S + S_MID + 512 * MPT * hu;  // [32][MPT][16]
      const uint8_t* gwr = P.w_sgu + (size_t)((pwg + PG * hu) * 16 + lane) * HS;
      typename DT<MPT>::C acc = 0.f;
      gemv_pairs<MPT, false>(gwr, sgid, 32, 2, AKQ, sguw[hu], acc, lane);
#pragma unroll
      for (int m = 0; m < MPT; ++m)
        PP[(sgid * MPT + m) * 16 + lane] = acc[m];
    }
    wg_bar(it);
    if (lid < 32 * Rt) {
      const int hu = lid / (16 * Rt), q = lid - hu * 16 * Rt, r = q / 16, l = q % 16, wg = pwg + PG * hu;
      const float* PP = S + S_MID + 512 * MPT * hu;
      float t = 0.f;
#pragma unroll 8
      for (int k = 0; k < 32; ++k)
        t += PP[(k * MPT + r) * 16 + l];
      const float ssu = P.s_sgu[wg * 16 + l];
      SGUt[r * 512 + wg * 16 + l] = f2bf(((t * 256.0f) * S[S_SM + SM_SC + r]) * ssu);
    }
    wg_bar(it);
  } else
  for (int wg = pwg; wg < NWG; wg += PG) {
    float* PP = S + S_MID;  // [32][MPT][16]
    const uint8_t* gwr = P.w_sgu + (size_t)(wg * 16 + lane) * HS;
    v8u32 gwa[4];
    gwa[0] = *reinterpret_cast<const v8u32*>(gwr + (size_t)pidx(sgid, 32, 0) * 32);
    gwa[1] = *reinterpret_cast<const v8u32*>(gwr + (size_t)pidx(sgid, 32, 1) * 32);
    typename DT<MPT>::C acc = 0.f;
    gemv_pairs<MPT, false>(gwr, sgid, 32, 2, AKQ, gwa, acc, lane);
#pragma unroll
    for (int m = 0; m < MPT; ++m)
      PP[(sgid * MPT + m) * 16 + lane] = acc[m];
    wg_bar(it);
    if (lid < 16 * Rt) {
      const int r = lid / 16, l = lid % 16;
      float t = 0.f;
#pragma unroll 8
      for (int k = 0; k < 32; ++k)
        t += PP[(k * MPT + r) * 16 + l];
      const float ssu = P.s_sgu[wg * 16 + l];
      SGUt[r * 512 + wg * 16 + l] = f2bf(((t * 256.0f) * S[S_SM + SM_SC + r]) * ssu);
    }
    wg_bar(it);
  }
  fprof(it, ctrl, 25);
  // routed w13 (DPAS, W8A16 bf16) in whole 64-B column lines: group g = gate columns 64 (g % 4) .. +63 of union
  // expert g / 4 and the same up columns; WG w owns the groups w + 32 i (the WGs read whole rows of the experts
  // together); a round is one group x one K quarter: SG (gate | up, K split ks) takes K chunk 16 q + ks of the 4 column
  // tiles in one load; the SG's 4 partial sums are kept over the group's 4 rounds, then reduced over the 16 K splits
  // tile by tile
  {
    float* PP = S + S_MID + 4096;  // [32][MPT][16]
    typename DT<MPT>::C acc[4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
      acc[t] = 0.f;
    auto round = [&](int rd, v8u32(&w)[4]) {
      const int pp = 16 * (rd % 4) + ks13;
      const typename DT<MPT>::A a0 = lda<MPT>(AKB + ((2 * pp) * 16 + lane) * MPT);
      const typename DT<MPT>::A a1 = lda<MPT>(AKB + ((2 * pp + 1) * 16 + lane) * MPT);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        dpas_i8 b0, b1;
        bb_fp8(w[t], b0, b1);
        acc[t] = mma_b<MPT>(a0, b0, acc[t]);
        acc[t] = mma_b<MPT>(a1, b1, acc[t]);
      }
      if (rd + 2 < NR) w13ld(rd + 2, w);  // two rounds ahead, in flight during the epilogues
      // All 4 tiles reduced in one phase (2 barriers per group instead of 8). Tiles 0-1 go to S_BIG's
      // AKQ half and tiles 2-3 to S_MID's shared gate_up half: both are dead once shared gate_up is done.
      constexpr bool W13R4 = FR_NEW && MLKR_EXP != 40;
      if (W13R4 && rd % 4 == 3) {
        const int gr = pwg + PG * (rd / 4);
        const int u = gr / 4;
        const float sc13 = P.s13[UL[u]];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          float* PT = S + (t < 2 ? S_BIG : S_MID) + (t & 1) * (32 * MPT * 16);
#pragma unroll
          for (int m = 0; m < MPT; ++m)
            PT[(sgid * MPT + m) * 16 + lane] = acc[t][m];
        }
        wg_bar(it);
        if (lid < 64 * Rt) {
          const int t = lid / (16 * Rt), q = lid - t * 16 * Rt, r = q / 16, l = q % 16;
          const int kr = RS[u * TR + r];
          if (kr >= 0) {
            const float* PT = S + (t < 2 ? S_BIG : S_MID) + (t & 1) * (32 * MPT * 16);
            float g = 0.f, up = 0.f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
              g += PT[(k * MPT + r) * 16 + l];
              up += PT[((16 + k) * MPT + r) * 16 + l];
            }
            ACTt[(r * TOPK + kr) * EI + 64 * (gr % 4) + 16 * t + l] =
                f2bf(silu(rbf((g * 256.0f) * sc13)) * rbf((up * 256.0f) * sc13));
          }
        }
        wg_bar(it);
#pragma unroll
        for (int t = 0; t < 4; ++t)
          acc[t] = 0.f;
      } else if (rd % 4 == 3) {
        const int gr = pwg + PG * (rd / 4);
        const int u = gr / 4;
        const float sc13 = P.s13[UL[u]];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
          for (int m = 0; m < MPT; ++m)
            PP[(sgid * MPT + m) * 16 + lane] = acc[t][m];
          wg_bar(it);
          // epilogue: (row r, column l of tile t) -> ACTt[r][slot][64 (g % 4) + 16 t + l] = silu(g) * up
          if (lid < 16 * Rt) {
            const int r = lid / 16, l = lid % 16;
            const int kr = RS[u * TR + r];
            if (kr >= 0) {
              float g = 0.f, up = 0.f;
#pragma unroll
              for (int k = 0; k < 16; ++k) {
                g += PP[(k * MPT + r) * 16 + l];
                up += PP[((16 + k) * MPT + r) * 16 + l];
              }
              ACTt[(r * TOPK + kr) * EI + 64 * (gr % 4) + 16 * t + l] =
                  f2bf(silu(rbf((g * 256.0f) * sc13)) * rbf((up * 256.0f) * sc13));
            }
          }
          wg_bar(it);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t)
          acc[t] = 0.f;
      }
    };
    for (int rd = 0; rd < NR; rd += 2) {
      round(rd, w13A);
      round(rd + 1, w13B);
    }
  }
}
  }
}
{
  const uint32_t tg = grid_arrive(it, ctrl);
  grid_wait(it, ctrl, tg, 11);
}

// ================= L: down projections, combine, AR#2, ffn HC combine ====
for (int kt = 0; kt < MR / TR; ++kt) {
  const int t0 = kt * TR;
  const int Rt = MR == TR ? R : sycl::min(TR, R - t0);
  int* RS = SI + (kt ? I_RS1 : 0);    // [64 union slots][TR] -> slot k of row t0 + r for that expert, or -1
  int* UL = SI + (kt ? I_UL1 : 512);  // union expert ids (ascending)
  int* SELt = SEL + 8 * t0;
  float* RPt = RP + (size_t)t0 * NWG * NE;
  float* SGPt = SGP + t0 * NWG;
  uint16_t* ACTt = ACT + (size_t)t0 * TOPK * EI;
  uint16_t* SGUt = SGU + t0 * 512;
  if (kt) wg_bar(it);
  const uint16_t* MIX2t = MIX2 + (size_t)t0 * HS;
  float* INJ2t = INJ2 + (size_t)t0 * NWG * HC;
  const uint16_t* RES2t = RES2 + (size_t)t0 * HCN;
  uint16_t* Pout = P.out + (size_t)t0 * HCN;
  uint16_t* Pstate = P.state + (size_t)t0 * HCN;
  if (MR == TR || Rt > 0) {
{
  const int NU = SI[I_MISC + 5 + kt];
  // routed activations of every (row, slot) as bf16 (kperm), dword pairs: lane l of pair p reads k-blocks 2p, 2p+1
  uint16_t* AKL = reinterpret_cast<uint16_t*>(S + S_BIG);
  constexpr int ZR = TR * TOPK * EI;  // u16 offset of a zero row (rows not routed to the expert)
  // ACTt is written by every WG: 16-B loads, all issued before any SLM store (a load-store pair per element
  // costs one L3 round trip each, ~19 us at rows 8)
  constexpr bool ACTV = FR_NEW && MLKR_EXP != 43;
  if constexpr (ACTV) {
    constexpr int NAV = (TR * TOPK * EI / 8 + WGS - 1) / WGS;
    sycl::uint4 av[NAV];
#pragma unroll
    for (int v = 0; v < NAV; ++v) {
      const int e = lid + WGS * v;
      if (e * 8 < Rt * TOPK * EI) av[v] = *reinterpret_cast<const sycl::uint4*>(ACTt + (size_t)e * 8);
    }
#pragma unroll
    for (int v = 0; v < NAV; ++v) {
      const int e = lid + WGS * v;
      if (e * 8 < Rt * TOPK * EI) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int idx = e * 8 + j;
          const int rk = idx / EI, i = idx % EI, kp = kperm(i), kb = kp / 16, l = kp % 16;
          AKL[rk * EI + (kb >> 1) * 32 + l * 2 + (kb & 1)] = (uint16_t)(av[v][j >> 1] >> (16 * (j & 1)));
        }
      }
    }
  } else
  for (int idx = lid; idx < Rt * TOPK * EI; idx += WGS) {
    const int rk = idx / EI, i = idx % EI, kp = kperm(i), kb = kp / 16, l = kp % 16;
    AKL[rk * EI + (kb >> 1) * 32 + l * 2 + (kb & 1)] = ACTt[idx];
  }
  if (lid < EI) AKL[ZR + lid] = 0;
  // shared: silu_and_mul (bf16), then per-row fp8 quant
  for (int idx = lid; idx < Rt * EI; idx += WGS) {
    const int r = idx / EI, i = idx % EI;
    S[S_MID + r * EI + i] = rbf(silu(bf2f(SGUt[r * 512 + i])) * bf2f(SGUt[r * 512 + EI + i]));
  }
  wg_bar(it);
  quant_rows_inplace(it, EI, Rt, S, S_MID, S_SM + SM_SC);
  uint16_t* A_KS = reinterpret_cast<uint16_t*>(S + S_BIG + 8320);  // [256][MPT] f16 (kperm)
  if (lid < EI) {
    uint16_t v[MPT];
#pragma unroll
    for (int r = 0; r < MPT; ++r)
      v[r] = r < Rt ? hbits(S[S_MID + r * EI + lid]) : (uint16_t)0;
    st_ak<MPT>(A_KS, kperm(lid), v);
  }
  if (lid < TR * HC && lid / HC < Rt) {
    const int r = lid / HC, s = lid % HC;
    float t = 0.f;
    for (int w = 0; w < NWG; ++w)
      t += INJ2t[(r * NWG + w) * HC + s];
    S[S_SM + SM_IG + r * HC + s] = 2.0f * sigm(rbf(t) / (float)HC);
  }
  wg_bar(it);  // AKL, A_KS, gates visible
  if constexpr (FR_NEW && NWG == 2 * PG && MLKR_EXP != 30 && (MPT <= 4 || MLKR_EXP != 33)) {
    // both units at once. Routed results [unit][row][slot][64] at S_MID + 4096 unit (S_MID's shared-quant input
    // is consumed into A_KS above); the reduced row values at S_NW + 1024. Shared down: SG s -> unit s >> 4, tile (s >> 2) & 3, K pairs 2 (s & 3), +1.
    // Routed down: task j < 2 NU -> (unit j / NU, union expert j % NU), the 64 owned columns over the full
    // K = 256 in 8 whole-line messages (u8 k32v4: 32 K rows x 64 B, ~420 GB/s vs ~235 for 16-column loads),
    // two in flight; per (row, slot) results as before, no K-split reduction. One mailbox round for both units.
    const int shu = sgid >> 4, st = (sgid >> 2) & 3, sk = sgid & 3;
    const uint8_t* swr = P.w_sdn + (size_t)((pwg + PG * shu) * 64 + st * 16 + lane) * EI;
    const v8u32 swa0 = *reinterpret_cast<const v8u32*>(swr + (size_t)(2 * sk) * 32);
    const v8u32 swa1 = *reinterpret_cast<const v8u32*>(swr + (size_t)(2 * sk + 1) * 32);
    {
      const uint32_t* A32 = reinterpret_cast<const uint32_t*>(AKL);
      for (int j = sgid; j < 2 * NU; j += NSG) {
        const int hu = j >= NU ? 1 : 0, u = j - NU * hu;
        const int n0 = (pwg + PG * hu) * 64;
        const uint8_t* we = P.w2 + (size_t)UL[u] * HS * EI;
        int offm[MPT];
#pragma unroll
        for (int m = 0; m < MPT; ++m) {
          const int km = m < Rt ? RS[u * TR + m] : -1;
          offm[m] = (km >= 0 ? (m * TOPK + km) * EI : ZR) / 2 + lane;
        }
        typename DT<MPT>::C acc[4];
#pragma unroll
        for (int t = 0; t < 4; ++t)
          acc[t] = 0.f;
        auto step = [&](const sycl::uint4 (&w)[4][2], int pp) {
          typename DT<MPT>::A a0, a1;
#pragma unroll
          for (int m = 0; m < MPT; ++m) {
            const uint32_t d = A32[offm[m] + pp * 16];
            a0[m] = (short)(d & 0xffffu);
            a1[m] = (short)(d >> 16);
          }
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            const v8u32 wt(w[t][0][0], w[t][0][1], w[t][0][2], w[t][0][3], w[t][1][0], w[t][1][1], w[t][1][2], w[t][1][3]);
            dpas_i8 b0, b1;
            bb_fp8(wt, b0, b1);
            acc[t] = mma_b<MPT>(a0, b0, acc[t]);
            acc[t] = mma_b<MPT>(a1, b1, acc[t]);
          }
        };
        if constexpr (MPT <= 4) {  // two messages in flight
          sycl::uint4 wA[4][2], wB[4][2];
          sgl_kernel::stage::xe20::ld_kcols4(wA, we, HS, EI, n0, 0);
#pragma unroll
          for (int k8 = 0; k8 < 8; k8 += 2) {
            sgl_kernel::stage::xe20::ld_kcols4(wB, we, HS, EI, n0, 32 * (k8 + 1));
            step(wA, k8);
            if (k8 + 2 < 8) sgl_kernel::stage::xe20::ld_kcols4(wA, we, HS, EI, n0, 32 * (k8 + 2));
            step(wB, k8 + 1);
          }
        } else {  // one (registers)
#pragma unroll
          for (int k8 = 0; k8 < 8; ++k8) {
            sycl::uint4 w[4][2];
            sgl_kernel::stage::xe20::ld_kcols4(w, we, HS, EI, n0, 32 * k8);
            step(w, k8);
          }
        }
#pragma unroll
        for (int m = 0; m < MPT; ++m) {
          if (m < Rt) {
            const int km = RS[u * TR + m];
            if (km >= 0) {
#pragma unroll
              for (int t = 0; t < 4; ++t)
                S[S_MID + hu * 4096 + (m * TOPK + km) * 64 + t * 16 + lane] = acc[t][m];
            }
          }
        }
      }
    }
    {  // shared down (DPAS, W8A8 f16), both units: 4 K-split partials per (unit, tile), fixed order
      float* PP = S + S_BIG + 12288;  // [32][MPT][16]
      typename DT<MPT>::C acc = 0.f;
      {
        dpas_i8 b0, b1;
        bh_fp8(swa0, b0, b1);
        acc = mma_h<MPT>(lda<MPT>(A_KS + ((4 * sk) * 16 + lane) * MPT), b0, acc);
        acc = mma_h<MPT>(lda<MPT>(A_KS + ((4 * sk + 1) * 16 + lane) * MPT), b1, acc);
        bh_fp8(swa1, b0, b1);
        acc = mma_h<MPT>(lda<MPT>(A_KS + ((4 * sk + 2) * 16 + lane) * MPT), b0, acc);
        acc = mma_h<MPT>(lda<MPT>(A_KS + ((4 * sk + 3) * 16 + lane) * MPT), b1, acc);
      }
#pragma unroll
      for (int m = 0; m < MPT; ++m)
        PP[(sgid * MPT + m) * 16 + lane] = acc[m];
      wg_bar(it);
      for (int idx = lid; idx < 2 * Rt * 64; idx += WGS) {
        const int hu = idx / (Rt * 64), q = idx - hu * Rt * 64, r = q / 64, c = q % 64, t4 = c / 16, n = c % 16;
        float t = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k)
          t += PP[((16 * hu + 4 * t4 + k) * MPT + r) * 16 + n];
        S[S_NW + hu * 512 + r * 64 + c] = t;
      }
    }
    wg_bar(it);
    constexpr int NV = (128 * MPT + WGS - 1) / WGS;
    uint16_t mine[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
      mine[v] = 0;
      const int e = lid + WGS * v;
      if (e >= 128 * Rt) continue;
      const int hu = e / (64 * Rt), q = e - hu * 64 * Rt, r = q / 64, c = q % 64;
      const int wgu = pwg + PG * hu;
      const float wsum = S[S_SM + SM_WS + t0 + r];
      float routed = 0.f;
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        const float wk = S[S_SM + SM_TW + 8 * t0 + r * 8 + k] / wsum;
        const int se = SELt[r * 8 + k];
        const float d = rbf((S[S_MID + hu * 4096 + (r * TOPK + k) * 64 + c] * 256.0f) * P.s2[se]);
        routed += wk * d;
      }
      routed = rbf(routed);
      const float sh = rbf(((S[S_NW + hu * 512 + r * 64 + c] * 256.0f) * S[S_SM + SM_SC + r]) * P.s_sdn[wgu * 64 + c]);
      const float gt = sigm(S[S_SM + SM_SG + t0 + r]);
      mine[v] = f2bf(routed + gt * sh);
    }
    // the residuals do not depend on the allreduce: loaded before it, their latency hides behind the mailbox wait
    constexpr bool RESP = FR_NEW && MLKR_EXP == 44;  // measured no gain at rows 8 (the AR wait dominates), off
    constexpr int NRS = (2 * TR * 256 + WGS - 1) / WGS;
    uint16_t rres_v[NRS];
    if constexpr (RESP) {
#pragma unroll
      for (int v = 0; v < NRS; ++v) {
        const int idx = lid + WGS * v;
        if (idx < 2 * Rt * 256) {
          const int hu = idx / (Rt * 256), q = idx - hu * Rt * 256;
          const int r = q / 256, s = (q % 256) / 64, cl = q % 64, c = (pwg + PG * hu) * 64 + cl;
          rres_v[v] = RES2t[r * HCN + s * HS + c];
        }
      }
    }
    float tot[NV];
    allreduce_rows_u2v<NV>(it, P, ctrl, 1, tag, mine, tot, Rt, 102, pwg, t0);
#pragma unroll
    for (int v = 0; v < NV; ++v)
      if (lid + WGS * v < 128 * Rt) S[S_NW + 1024 + lid + WGS * v] = tot[v];  // [unit][row][64]
    wg_bar(it);
#pragma unroll
    for (int v = 0; v < NRS; ++v) {
      const int idx = lid + WGS * v;
      if (idx >= 2 * Rt * 256) break;
      const int hu = idx / (Rt * 256), q = idx - hu * Rt * 256;
      const int r = q / 256, s = (q % 256) / 64, cl = q % 64, c = (pwg + PG * hu) * 64 + cl;
      const float rres = bf2f(RESP ? rres_v[v] : RES2t[r * HCN + s * HS + c]);
      const uint16_t o = f2bf(rres + S[S_NW + 1024 + hu * 64 * Rt + r * 64 + cl] * S[S_SM + SM_IG + r * HC + s]);
      Pout[(size_t)r * HCN + s * HS + c] = o;
      Pstate[(size_t)r * HCN + s * HS + c] = o;
    }
  } else {
  const int sks = sgid % 8;
  for (int wg = pwg; wg < NWG; wg += PG) {
    if (wg != pwg) wg_bar(it);
    // shared down weights: rows wg*64 + 16 (sgid / 8) + lane, K split 8 (pair sgid % 8), loaded ahead of the w2 stream
    const uint8_t* swr = P.w_sdn + (size_t)(wg * 64 + (sgid / 8) * 16 + lane) * EI;
    v8u32 swa[1];
    swa[0] = *reinterpret_cast<const v8u32*>(swr + (size_t)sks * 32);
    // routed w2 (DPAS, W8A16 bf16): tasks (union expert u, own column tile t), j = 4 u + t, SG takes j = sgid + 32 i;
    // a task = 16 rows x K 256 (8 pairs), streamed as two halves of 4 pairs, the next half in flight
    {
      const int nT = (4 * NU - sgid + NSG - 1) / NSG;
      auto w2ld = [&](int i, int half, v8u32(&w)[4]) {
        const int j = sgid + NSG * sycl::min(i, nT - 1);
        const int u = j / 4, t = j % 4;
        const uint8_t* we = P.w2 + (size_t)UL[u] * HS * EI;
#pragma unroll
        for (int q = 0; q < 4; ++q)
          w[q] = ldB(we, HS, EI, wg * 64 + t * 16, half * 128 + q * 32);
      };
      const uint32_t* A32 = reinterpret_cast<const uint32_t*>(AKL);
      v8u32 wa[4], wb[4];
      if (nT > 0) w2ld(0, 0, wa);
      typename DT<MPT>::C acc = 0.f;
      for (int hh = 0; hh < 2 * nT; ++hh) {
        const int ti = hh >> 1, half = hh & 1;
        if (hh + 1 < 2 * nT) w2ld((hh + 1) >> 1, (hh + 1) & 1, wb);
        const int j = sgid + NSG * ti;
        const int u = j / 4, t = j % 4;
        int offm[MPT];
#pragma unroll
        for (int m = 0; m < MPT; ++m) {
          const int km = m < Rt ? RS[u * TR + m] : -1;
          offm[m] = (km >= 0 ? (m * TOPK + km) * EI : ZR) / 2 + lane;
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int pp = half * 4 + q;
          dpas_i8 b0, b1;
          bb_fp8(wa[q], b0, b1);
          typename DT<MPT>::A a0, a1;
#pragma unroll
          for (int m = 0; m < MPT; ++m) {
            const uint32_t d = A32[offm[m] + pp * 16];
            a0[m] = (short)(d & 0xffffu);
            a1[m] = (short)(d >> 16);
          }
          acc = mma_b<MPT>(a0, b0, acc);
          acc = mma_b<MPT>(a1, b1, acc);
        }
        if (half) {
#pragma unroll
          for (int m = 0; m < MPT; ++m) {
            if (m < Rt) {
              const int km = RS[u * TR + m];
              if (km >= 0) S[S_MID + 2048 + (m * TOPK + km) * 64 + t * 16 + lane] = acc[m];
            }
          }
          acc = 0.f;
        }
        if (hh + 1 < 2 * nT) {
#pragma unroll
          for (int q = 0; q < 4; ++q)
            wa[q] = wb[q];
        }
      }
    }
    // shared down (DPAS, W8A8 f16): 4 tiles x K split 8, fixed-order partial sum
    {
      float* PP = S + S_BIG + 12288;  // [32][MPT][16]
      typename DT<MPT>::C acc = 0.f;
      {
        dpas_i8 b0, b1;
        bh_fp8(swa[0], b0, b1);
        acc = mma_h<MPT>(lda<MPT>(A_KS + ((2 * sks) * 16 + lane) * MPT), b0, acc);
        acc = mma_h<MPT>(lda<MPT>(A_KS + ((2 * sks + 1) * 16 + lane) * MPT), b1, acc);
      }
#pragma unroll
      for (int m = 0; m < MPT; ++m)
        PP[(sgid * MPT + m) * 16 + lane] = acc[m];
      wg_bar(it);
      for (int idx = lid; idx < Rt * 64; idx += WGS) {
        const int r = idx / 64, c = idx % 64, t4 = c / 16, n = c % 16;
        float t = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k)
          t += PP[((t4 * 8 + k) * MPT + r) * 16 + n];
        S[S_NW + r * 64 + c] = t;
      }
    }
    wg_bar(it);
    uint16_t mine = 0;
    if (lid < 64 * Rt) {
      const int r = lid / 64, c = lid % 64;
      const float wsum = S[S_SM + SM_WS + t0 + r];
      float routed = 0.f;
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        const float wk = S[S_SM + SM_TW + 8 * t0 + r * 8 + k] / wsum;
        const int e = SELt[r * 8 + k];
        const float d = rbf((S[S_MID + 2048 + (r * TOPK + k) * 64 + c] * 256.0f) * P.s2[e]);
        routed += wk * d;
      }
      routed = rbf(routed);
      const float sh = rbf(((S[S_NW + r * 64 + c] * 256.0f) * S[S_SM + SM_SC + r]) * P.s_sdn[wg * 64 + c]);
      const float gt = sigm(S[S_SM + SM_SG + t0 + r]);
      mine = f2bf(routed + gt * sh);
    }
    const float tot = allreduce_rows(it, P, ctrl, 1, tag, mine, Rt, 102, wg, t0);
    if (lid < 64 * Rt) S[S_MID + 1024 + lid] = tot;
    wg_bar(it);
    for (int idx = lid; idx < Rt * 256; idx += WGS) {
      const int r = idx / 256, s = (idx % 256) / 64, cl = idx % 64, c = wg * 64 + cl;
      const float rres = bf2f(RES2t[r * HCN + s * HS + c]);
      const uint16_t o = f2bf(rres + S[S_MID + 1024 + r * 64 + cl] * S[S_SM + SM_IG + r * HC + s]);
      Pout[(size_t)r * HCN + s * HS + c] = o;
      Pstate[(size_t)r * HCN + s * HS + c] = o;
    }
  }
  }  // MPT > 4 / PG != 16: one unit at a time
}
  }
}
fprof(it, ctrl, 1);
}

}  // namespace FR_NS
