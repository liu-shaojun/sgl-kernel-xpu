// SPDX-License-Identifier: Apache-2.0
// ================= F: ordered MoE release (WG0: router sum, per-row top-8, union, route weights),
// all WGs: mixed2 quant/pack, shared gate; shared gate_up tasks (WG 1..8); routed gate_up tasks
const uint32_t rtag = (gen + 1u) & 0x1FFFFu;
uint32_t* route = ctl + CTL_ROUTE;
LP<int> uidS = reinterpret_cast<LP<int>>(slm + M_UID);
if (g == 0) {
  auto rsum = [&](const int r) {
    const int e4 = 4 * (lid & 63);
    if (r < R) {
      f32x4 v[NRP];
#pragma unroll
      for (int j = 0; j < NRP; ++j)
        v[j] = *reinterpret_cast<const f32x4*>(scr + OFF_RPART + (j * MAXR + r) * 256 + e4);
      f32x4 a = v[0];
#pragma unroll
      for (int j = 1; j < NRP; ++j)
        a += v[j];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        slm[S_P + r * 256 + e4 + i] = bf(a[i]);
    }
  };
  rsum(lid >> 6);
  if constexpr (MAXR > TR) rsum(TR + (lid >> 6));
  bar(c);
  LP<float> probS = slm + S_A;                                 // [MAXR][256] softmax probabilities
  LP<int> topS = reinterpret_cast<LP<int>>(slm + F_TOP);       // [MAXR][8] ids
  LP<float> twS = slm + F_TW;                                  // [MAXR][8] renormalized weights
  if (sgid < R) {
    const int r = sgid;
    uint32_t keys[16];
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float xx = slm[S_P + r * 256 + lane + 16 * i];
      v[i] = xx;
      const uint32_t bits = sycl::bit_cast<uint32_t>(xx == 0.f ? 0.f : xx);
      const uint32_t ord = bits ^ ((bits >> 31) ? 0xFFFFFFFFu : 0x80000000u);
      keys[i] = (ord & 0xFFFFFF00u) | static_cast<uint32_t>(255 - (lane + 16 * i));
    }
    int isel = 0;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      uint32_t m0 = sycl::max(sycl::max(keys[0], keys[1]), sycl::max(keys[2], keys[3]));
      uint32_t m1 = sycl::max(sycl::max(keys[4], keys[5]), sycl::max(keys[6], keys[7]));
      uint32_t m2 = sycl::max(sycl::max(keys[8], keys[9]), sycl::max(keys[10], keys[11]));
      uint32_t m3 = sycl::max(sycl::max(keys[12], keys[13]), sycl::max(keys[14], keys[15]));
      uint32_t key = sycl::max(sycl::max(m0, m1), sycl::max(m2, m3));
      key = sycl::reduce_over_group(c.sg, key, sycl::maximum<uint32_t>());
#pragma unroll
      for (int i = 0; i < 16; ++i)
        keys[i] = keys[i] == key ? 0u : keys[i];
      if (lane == k) isel = 255 - static_cast<int>(key & 255u);
    }
    float m = v[0];
#pragma unroll
    for (int i = 1; i < 16; ++i)
      m = sycl::fmax(m, v[i]);
    m = sg_max(c, m);
    float e[16];
    float se = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      e[i] = sycl::exp(v[i] - m);
      se += e[i];
    }
    se = sg_sum(c, se);
    const float inv = 1.f / se;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      probS[r * 256 + lane + 16 * i] = e[i] * inv;
    if (lane < TOPK) topS[r * 8 + lane] = isel;
    sycl::group_barrier(c.sg);
    if (lane < TOPK) {
      float wsum = 0.f;
#pragma unroll
      for (int k = 0; k < TOPK; ++k)
        wsum += probS[r * 256 + topS[r * 8 + k]];
      twS[r * 8 + lane] = probS[r * 256 + isel] / wsum;
    }
  }
  bar(c);
  // union of the R rows' selections, ascending expert id
  int flag = 0;
  if (lid < NE) {
    for (int q = 0; q < 8 * R; ++q)
      flag |= (topS[q] == lid) ? 1 : 0;
  }
  const int spos = sycl::exclusive_scan_over_group(c.sg, flag, sycl::plus<int>());
  const int stot = sycl::reduce_over_group(c.sg, flag, sycl::plus<int>());
  if (lane == 0 && sgid < 16) slm[M_RED2 + sgid] = sycl::bit_cast<float>(stot);
  // per-row ids / weights for the consumers (they match ids themselves)
  if (lid < 8 * R) {
    scr[OFF_RW + lid] = sycl::bit_cast<float>(topS[lid]);
    scr[OFF_RW + 8 * MAXR + lid] = twS[lid];
  }
  bar(c);
  int base = 0, U = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int t = sycl::bit_cast<int>(slm[M_RED2 + j]);
    base += j < sgid ? t : 0;
    U += t;
  }
  if (flag) uidS[base + spos] = lid;
  if (lid == 0) slm[M_MISC + 4] = sycl::bit_cast<float>(U);
  sycl::group_barrier(it.get_group());
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  if (lid < U)
    dev_u32(route[lid]).store((rtag << 15) | (static_cast<uint32_t>(MAXR > TR ? U - 1 : U) << 8) |
                              static_cast<uint32_t>(uidS[lid]));
}
// every WG: mixed2 rows, shared gate, quant pack for the shared expert
float xm[MAXR][4];
#pragma unroll
for (int r = 0; r < MAXR; ++r) {
  if (r < R) {
    const f32x4 v = *reinterpret_cast<const f32x4*>(scr + OFF_MIX2 + r * H + lid * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      xm[r][i] = v[i];
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      xm[r][i] = 0.f;
  }
}
#pragma unroll
for (int r = 0; r < MAXR; ++r) {
  float a = bflo(sgw0) * xm[r][0];
  a = sycl::fma(bfhi(sgw0), xm[r][1], a);
  a = sycl::fma(bflo(sgw1), xm[r][2], a);
  a = sycl::fma(bfhi(sgw1), xm[r][3], a);
  a = sg_sum(c, a);
  if (lane == 0) slm[M_RED2 + r * 32 + sgid] = a;
}
bar(c);
if (lid < MAXR) {
  float a = 0.f;
#pragma unroll
  for (int j = 0; j < NSG; ++j)
    a += slm[M_RED2 + lid * 32 + j];
  slm[M_SHG + lid] = sigm(a);
}
if (has_sh && MAXR > TR) {  // 16-row build: both row tiles against the shared gate_up tiles
  quant_pack_regs(c, R, xm, slm + M_SXF);
  LP<uint32_t> sA1 = sA + S_A_TILE;
  F8v acc = 0.f, acc1 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int ca = 8 * fks + i;
    dpas_fp8_2(acc, acc1, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), lda(sA1, 2 * ca, lane),
               lda(sA1, 2 * ca + 1, lane), bt[i]);
  }
  put_part(slm, sgid, lane, acc);
  put_part_at(slm, S_P2, sgid, lane, acc1);
  bar(c);
  if (sgid < 2) {
    const int ng = 32 * shp + 16 * sgid + lane;
    const float sgs = P.sgu_s[ng], sus = P.sgu_s[256 + ng];
#pragma unroll
    for (int r = 0; r < MAXR; ++r) {
      if (r < R) {
        const int base = r < TR ? S_P : S_P2, rr = r % TR;
        float gs = 0.f, us = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          gs += get_part_at(slm, base, sgid + 4 * k, rr, lane);
          us += get_part_at(slm, base, sgid + 2 + 4 * k, rr, lane);
        }
        const float sxf = slm[M_SXF + r];
        const float gv = bf(gs * 256.f * sxf * sgs), uv = bf(us * 256.f * sxf * sus);
        scr[OFF_ACTSH + r * 256 + ng] = bf(silu(gv) * uv);
      }
    }
  }
  bar(c);
} else
if (has_sh) {
  quant_pack_regs(c, R, xm, slm + M_SXF);
  F8v acc = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int ca = 8 * fks + i;
    dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), bt[i]);
  }
  put_part(slm, sgid, lane, acc);
  bar(c);
  if (sgid < 2) {
    const int ng = 32 * shp + 16 * sgid + lane;
    const float sgs = P.sgu_s[ng], sus = P.sgu_s[256 + ng];
#pragma unroll
    for (int r = 0; r < MAXR; ++r) {
      if (r < R) {
        float gs = 0.f, us = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          gs += get_part(slm, sgid + 4 * k, r, lane);
          us += get_part(slm, sgid + 2 + 4 * k, r, lane);
        }
        const float sxf = slm[M_SXF + r];
        const float gv = bf(gs * 256.f * sxf * sgs), uv = bf(us * 256.f * sxf * sus);
        scr[OFF_ACTSH + r * 256 + ng] = bf(silu(gv) * uv);
      }
    }
  }
  bar(c);
}
// route wait (code 120) for WG != 0: one SG, L1-uncached polls, bounded
prof_stamp(c, scr, 24);
if (g != 0 && sgid == 0) {
  uint32_t spins = 0;
  uint64_t t0 = 0;
  int Uw = 0;
  constexpr int NRW = MAXR > TR ? 8 : 4;  // route words per lane: the union has <= 8 * MAXR experts
  uint32_t w[NRW];
  while (true) {
#pragma unroll
    for (int q = 0; q < NRW; ++q)
      w[q] = uc_poll(route + lane + 16 * q);
    const uint32_t w0 = sycl::group_broadcast(c.sg, w[0], 0);
    bool ok = (w0 >> 15) == rtag;
    Uw = static_cast<int>((w0 >> 8) & 127u) + (MAXR > TR ? 1 : 0);
#pragma unroll
    for (int q = 0; q < NRW; ++q) {
      const int idx = lane + 16 * q;
      if (idx < Uw && (w[q] >> 15) != rtag) ok = false;
    }
    if (sycl::all_of_group(c.sg, ok)) break;
    if ((++spins & 255u) == 0 && sycl::any_of_group(c.sg, qwen4_mono::wait_gives_up(c.health, t0, 120u))) {
      Uw = 0;
      break;
    }
  }
#pragma unroll
  for (int q = 0; q < NRW; ++q) {
    const int idx = lane + 16 * q;
    if (idx < Uw) uidS[idx] = static_cast<int>(w[q] & 255u);
  }
  if (lane == 0) slm[M_MISC + 4] = sycl::bit_cast<float>(Uw);
}
prof_stamp(c, scr, 25);
scaled_pack_regs(c, R, xm, slm + M_PW);  // its barriers publish uidS / U (route wait done)
if constexpr (MAXR > TR) {
  if (lid < 16 * MAXR) slm[M_SRC + lid] = scr[OFF_RW + lid];
} else if (lid < 128)
  slm[M_SRC + lid] = scr[OFF_RW + lid];  // per-row top ids (bits) / weights, published before the route words
bar(c);
const int U = sycl::bit_cast<int>(slm[M_MISC + 4]);
// route-weight table wtab[u][r] (0 where row r did not pick union expert u)
auto wtab_entry = [&](const int u, const int r) {
  float w = 0.f;
  if (u < U && r < R) {
    const int id = uidS[u];
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
      w = sycl::bit_cast<int>(slm[M_SRC + r * 8 + k]) == id ? slm[M_SRC + 8 * MAXR + r * 8 + k] : w;
  }
  slm[M_WTAB + u * MAXR + r] = w;
};
if constexpr (MAXR > TR) {
#pragma unroll
  for (int j = 0; j < 4; ++j)  // 128 slots x 16 rows
    wtab_entry((lid + WGS * j) >> 4, (lid + WGS * j) & 15);
} else
  wtab_entry(lid >> 3, lid & 7);
bar(c);
// routed gate_up tasks: task i = (union slot i/4, line l = i%4): the gate columns [64l, +64) and the up
// columns [256 + 64l, +64) of the Layout-B expert = whole 64-B lines of every K row, read by whole-line 2D loads
// (u8 k32v4: 32 K rows x 64 B per message; 16-column loads only reach ~235 GB/s, whole lines ~420 GB/s).
// Task i on physical WG (9 + i) % PG. SG = (column group cg = sgid&1: gate / up) x (K slice ks = sgid>>1 of
// 128 rows); 4 messages, one per round, 4 column tiles accumulated. The 16 K-slice partials are reduced in
// two passes of 32 columns (= the down chunk p = 2l + pass, the epilogue / A layout of the 16-column design).
{
  prof_stamp(c, scr, 28);
  uint16_t* acta16 = reinterpret_cast<uint16_t*>(scr + OFF_ACTA);
  const int cg = sgid & 1, ks = sgid >> 1;
  auto pslot = [&](int slot) { return slot < 32 ? S_P + slot * 128 : S_P2 + (slot - 32) * 128; };
  const int i00 = (g + PG - 9) % PG;
  int ibeg = i00;
  if constexpr (MLKR_EXP != 13) {
    // pairs of tasks (i, i + PG) at once: SG half th = sgid >> 4 takes task i + th*PG, cg = sgid & 1, K slice
    // ks = (sgid >> 1) & 7 of 256 rows (8 whole-line messages, one per round). Both tasks' loads are in flight
    // together (no L2 prefetch needed) and they share the 2 reduction passes. A missing second task: idle half.
    const int th = sgid >> 4, ks8 = (sgid >> 1) & 7;
#pragma unroll 1
    for (int i0 = i00; i0 < 4 * U; i0 += 2 * PG) {
      const int i = i0 + PG * th;
      const bool valid = i < 4 * U;
      const int u = valid ? i >> 2 : 0, l = i & 3;
      const int id = uidS[u];
      const uint8_t* we = P.w13 + static_cast<size_t>(id) * 512 * H;
      const int n0 = 256 * cg + 64 * l;
      F8v acc[4], acc1[4];  // acc1: row tile 1 (16-row build only)
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        acc[t] = 0.f;
        acc1[t] = 0.f;
      }
      if (valid) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sycl::uint4 w[4][2];
          sgl_kernel::stage::xe20::ld_kcols4(w, we, 512, H, n0, 256 * ks8 + 32 * k);
          const int ca = 8 * ks8 + k;
          const UInt4v ae = lda(sA, 2 * ca, lane), ao = lda(sA, 2 * ca + 1, lane);
          if constexpr (MAXR > TR) {
            const UInt4v ae1 = lda(sA + S_A_TILE, 2 * ca, lane), ao1 = lda(sA + S_A_TILE, 2 * ca + 1, lane);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
              const UInt8v b{w[t][0][0], w[t][0][1], w[t][0][2], w[t][0][3], w[t][1][0], w[t][1][1], w[t][1][2], w[t][1][3]};
              dpas_fp8_2(acc[t], acc1[t], ae, ao, ae1, ao1, b);
            }
          } else {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
              const UInt8v b{w[t][0][0], w[t][0][1], w[t][0][2], w[t][0][3], w[t][1][0], w[t][1][1], w[t][1][2], w[t][1][3]};
              dpas_fp8(acc[t], ae, ao, b);
            }
          }
        }
      }
      // passes over the row tiles x the two column-tile pairs (one row tile in the 8-row build)
#pragma unroll
      for (int pt = 0; pt < 2 * (MAXR / TR); ++pt) {
        const int pass = pt & 1, rt = pt >> 1;
        bar(c);
#pragma unroll
        for (int tt = 0; tt < 2; ++tt) {
          const int base = pslot(2 * sgid + tt);
#pragma unroll
          for (int r = 0; r < TR; ++r)
            slm[base + r * 16 + lane] = (rt ? acc1 : acc)[2 * pass + tt][r];
        }
        bar(c);
        {  // epilogue: SG = (task half eh, column tile h of the pass, row r), lane = column
          const int eh = sgid >> 4, h = (sgid >> 3) & 1, r = sgid & 7, rg = TR * rt + r;
          const int ie = i0 + PG * eh;
          if (ie < 4 * U && rg < R) {
            const int ue = ie >> 2, le = ie & 3;
            const int p = 2 * le + pass;
            const int o = 16 * h + lane;
            const int e = o & 1, hh = (o >> 1) & 1, pp = o >> 2;
            float gs = 0.f, us = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              gs += slm[pslot(2 * (16 * eh + 2 * k) + h) + r * 16 + lane];
              us += slm[pslot(2 * (16 * eh + 2 * k + 1) + h) + r * 16 + lane];
            }
            const float ip = slm[M_PW + rg] * P.w13_s[uidS[ue]] * 256.f;
            const float gv = bf(gs * ip), uv = bf(us * ip);
            const float a = bf(silu(gv) * uv) * slm[M_WTAB + ue * MAXR + rg];
            acta16[(static_cast<size_t>(ue) * ACT_U + 1024 * rt + aidx(2 * p + e, r, pp)) * 2 + hh] =
                static_cast<uint16_t>(hbits(a));
          } else if (ie < 4 * U) {
            const int ue = ie >> 2, p = 2 * (ie & 3) + pass;
            const int o = 16 * h + lane;
            const int e = o & 1, hh = (o >> 1) & 1, pp = o >> 2;
            acta16[(static_cast<size_t>(ue) * ACT_U + 1024 * rt + aidx(2 * p + e, r, pp)) * 2 + hh] = 0;
          }
        }
      }
    }
  }
  if constexpr (MLKR_EXP == 13)
#pragma unroll 1
  for (int i = ibeg; i < 4 * U; i += PG) {
    const int u = i >> 2, l = i & 3;
    const int id = uidS[u];
    const uint8_t* we = P.w13 + static_cast<size_t>(id) * 512 * H;
    const int n0 = 256 * cg + 64 * l;
    F8v acc[4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
      acc[t] = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {  // one whole-line message (32 K rows x 64 B) per round
      sycl::uint4 w[4][2];
      sgl_kernel::stage::xe20::ld_kcols4(w, we, 512, H, n0, 128 * ks + 32 * k);
      if (k == 0 && i + PG < 4 * U) {  // L2 prefetch of the next task's gate and up lines (8 per thread)
        const int i2 = i + PG;
        const uint8_t* we2 = P.w13 + static_cast<size_t>(uidS[i2 >> 2]) * 512 * H + 64 * (i2 & 3);
        pf_rows(lid, we2, H, 64, 512);
        pf_rows(lid, we2 + 256, H, 64, 512);
      }
      const int ca = 4 * ks + k;  // K chunk of 32
      const UInt4v ae = lda(sA, 2 * ca, lane), ao = lda(sA, 2 * ca + 1, lane);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const UInt8v b{w[t][0][0], w[t][0][1], w[t][0][2], w[t][0][3], w[t][1][0], w[t][1][1], w[t][1][2], w[t][1][3]};
        dpas_fp8(acc[t], ae, ao, b);
      }
    }
    const float s13 = P.w13_s[id] * 256.f;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      bar(c);  // the previous epilogue's reads of the partial slots are done
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        const int base = pslot(2 * sgid + tt);
#pragma unroll
        for (int r = 0; r < MAXR; ++r)
          slm[base + r * 16 + lane] = acc[2 * pass + tt][r];
      }
      bar(c);
      if (sgid < 16) {  // epilogue: SG = (column tile h of the pass, row r), lane = column
        const int p = 2 * l + pass;
        const int h = sgid & 1, r = sgid >> 1;
        const int o = 16 * h + lane;  // K position inside the down chunk p
        const int e = o & 1, hh = (o >> 1) & 1, pp = o >> 2;
        float a = 0.f;
        if (r < R) {
          float gs = 0.f, us = 0.f;
#pragma unroll
          for (int k = 0; k < 16; ++k) {
            gs += slm[pslot(2 * (2 * k) + h) + r * 16 + lane];
            us += slm[pslot(2 * (2 * k + 1) + h) + r * 16 + lane];
          }
          const float ip = slm[M_PW + r] * s13;
          const float gv = bf(gs * ip), uv = bf(us * ip);
          a = bf(silu(gv) * uv) * slm[M_WTAB + u * 8 + r];
        }
        acta16[(static_cast<size_t>(u) * 1024 + aidx(2 * p + e, r, pp)) * 2 + hh] = static_cast<uint16_t>(hbits(a));
      }
    }
  }
}  // (the partial slots are next written in F3, after the grid_arrive barrier)
prof_stamp(c, scr, 29);
tg = grid_arrive(c);
// preload F3 shared down tiles of both units: SG < 8 -> unit hu = sgid >> 2, n-tile sgid & 3, K 256 = 8 chunks
float fsds = 0.f;
const bool shown = sgid < 8 && g + PG * (sgid >> 2) < NWG;
if (shown) {
  const int n = 64 * (g + PG * (sgid >> 2)) + 16 * (sgid & 3);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    bt[i] = ldT(P.sd_w, SI, H, 8 * i, n);
  fsds = P.sd_s[n + lane];
}
grid_wait(c, tg, 9, scr);

// ================= F3: shared down + routed down (owned 64 cols, all union experts) + AR #2 + ffn combine
{
  // shared act quant -> fp8-perm A pack (K = 256); does not depend on the unit: once
  auto shq = [&](const int r) {
    const int q4 = lid & 63;
    float xv[4] = {0.f, 0.f, 0.f, 0.f};
    if (r < R) {
      const f32x4 v = *reinterpret_cast<const f32x4*>(scr + OFF_ACTSH + r * 256 + 4 * q4);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        xv[i] = v[i];
    }
    float am =
        sycl::fmax(sycl::fmax(sycl::fabs(xv[0]), sycl::fabs(xv[1])), sycl::fmax(sycl::fabs(xv[2]), sycl::fabs(xv[3])));
    am = sg_max(c, am);
    if (lane == 0) slm[M_RED + sgid] = am;
    bar(c);
    const int rl = r % TR;  // the row within its tile (WI groups of 64 per row)
    const float m = sycl::fmax(
        sycl::fmax(slm[M_RED + 4 * rl], slm[M_RED + 4 * rl + 1]),
        sycl::fmax(slm[M_RED + 4 * rl + 2], slm[M_RED + 4 * rl + 3]));
    const float sxs = sycl::fmax(m, 1e-10f) / FP8MAX;
    if ((lid & 63) == 0) slm[M_SXS + r] = sxs;
    const float isc = 1.f / sxs;
    const int cc = q4 >> 3, p = q4 & 7;
    sA[aidx_t(2 * cc, r, p)] = r < R ? hpack(quant(xv[0], isc), quant(xv[2], isc)) : 0u;
    sA[aidx_t(2 * cc + 1, r, p)] = r < R ? hpack(quant(xv[1], isc), quant(xv[3], isc)) : 0u;
    bar(c);
  };
  shq(lid >> 6);
  if constexpr (MAXR > TR) shq(TR + (lid >> 6));
  prof_stamp(c, scr, 47);
  if (shown) {  // gated shared-expert term of both units, staged in M_SRC / M_SRC2 (the reducers add it)
    F8v accsh = 0.f, accsh1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if constexpr (MAXR > TR)
        dpas_fp8_2(accsh, accsh1, lda(sA, 2 * i, lane), lda(sA, 2 * i + 1, lane), lda(sA + S_A_TILE, 2 * i, lane),
                   lda(sA + S_A_TILE, 2 * i + 1, lane), bt[i]);
      else
        dpas_fp8(accsh, lda(sA, 2 * i, lane), lda(sA, 2 * i + 1, lane), bt[i]);
    }
    const int o = (sgid < 4 ? M_SRC : M_SRC2) + 16 * (sgid & 3) + lane;
#pragma unroll
    for (int r = 0; r < TR; ++r)
      slm[o + r * 64] = slm[M_SHG + r] * bf(accsh[r] * 256.f * slm[M_SXS + r] * fsds);
    if constexpr (MAXR > TR) {
#pragma unroll
      for (int r = 0; r < TR; ++r)
        slm[o + (TR + r) * 64] = slm[M_SHG + TR + r] * bf(accsh1[r] * 256.f * slm[M_SXS + TR + r] * fsds);
    }
  }
  const int nun = g + PG < NWG ? 2 : 1;
  // routed down, both units at once: SG half hu = sgid >> 4 -> unit g + PG*hu; within it, K quarter kq = sgid & 3
  // (64 rows = 2 whole-line u8 k32v4 messages of 32 rows x the unit's 64 columns), union slots e = (sgid >> 2) & 3,
  // +4, ...; 4 column tiles accumulated, expert scale folded per expert. No L2 prefetch (measured slower: the
  // prefetch blocks the issuing SG; both units' loads in flight together hide the latency instead).
  prof_stamp(c, scr, 44);
  {
    const int hu = sgid >> 4, kq = sgid & 3, eg = (sgid >> 2) & 3;
    const int u = g + PG * hu;
    F8v da[4], da1[4];  // da1: row tile 1 (16-row build only)
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      da[t] = 0.f;
      da1[t] = 0.f;
    }
    const uint32_t* acta = reinterpret_cast<const uint32_t*>(scr + OFF_ACTA);
#pragma unroll 1
    for (int e = hu < nun ? eg : U; e < U; e += 4) {
      const int id = uidS[e];
      const uint8_t* wb = P.w2 + static_cast<size_t>(id) * H * EI;
      const float s2 = P.w2_s[id] * 256.f;
      const uint32_t* ga = acta + static_cast<size_t>(e) * ACT_U;
      F8v a[4], a1[4];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        a[t] = 0.f;
        a1[t] = 0.f;
      }
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        sycl::uint4 w[4][2];
        sgl_kernel::stage::xe20::ld_kcols4(w, wb, H, EI, 64 * u, 64 * kq + 32 * k);
        const int ci = 2 * kq + k;  // K chunk (32) of the 256
        const UInt4v ae = ldag(ga, 2 * ci, lane), ao = ldag(ga, 2 * ci + 1, lane);
        if constexpr (MAXR > TR) {
          const UInt4v ae1 = ldag(ga + 1024, 2 * ci, lane), ao1 = ldag(ga + 1024, 2 * ci + 1, lane);
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            const UInt8v b{w[t][0][0], w[t][0][1], w[t][0][2], w[t][0][3], w[t][1][0], w[t][1][1], w[t][1][2], w[t][1][3]};
            dpas_fp8_2(a[t], a1[t], ae, ao, ae1, ao1, b);
          }
        } else {
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            const UInt8v b{w[t][0][0], w[t][0][1], w[t][0][2], w[t][0][3], w[t][1][0], w[t][1][1], w[t][1][2], w[t][1][3]};
            dpas_fp8(a[t], ae, ao, b);
          }
        }
      }
#pragma unroll
      for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int r = 0; r < TR; ++r) {
          da[t][r] = sycl::fma(a[t][r], s2, da[t][r]);
          if constexpr (MAXR > TR) da1[t][r] = sycl::fma(a1[t][r], s2, da1[t][r]);
        }
    }
    prof_stamp(c, scr, 45);
    // reduce: partials [row][slot][16] over S_P|S_P2 (8192 floats), slot = sgid*NT + tile-in-pass; rows >= R
    // all go to dummy row R (min, no predicates). R <= 2: all 4 tiles in one pass, else 2 passes of 2 tiles.
    // (unit, tile, row) triples are summed (16 partials each) by separate SGs and added to the staged
    // shared-expert term in M_SRC / M_SRC2.
    if constexpr (MAXR > TR) {
      // 16-row build: the 8-row reduce (2 passes of 2 tiles) once per row tile; tile rt's rows t0 + r
      constexpr int NT = 2, NS = NSG * NT;
#pragma unroll
      for (int rt = 0; rt < 2; ++rt) {
        const int t0 = TR * rt, Rt = rt ? R - TR : sycl::min(R, TR);
        auto paddr = [&](int sl, int r) {
          const int a = (sycl::min(r, Rt) * NS + sl) * 16;
          return a < 4096 ? S_P + a : S_P2 + (a - 4096);
        };
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          bar(c);  // the previous pass's (or tile's) reads are done
#pragma unroll
          for (int t = 0; t < 4; ++t)
            if (t / NT == pass) {
#pragma unroll
              for (int r = 0; r < TR; ++r)
                slm[paddr(sgid * NT + t % NT, r) + lane] = (rt ? da1 : da)[t][r];
            }
          bar(c);
          if (sgid < nun * NT * Rt) {
            const int rh = sgid / (NT * Rt), rem = sgid - rh * (NT * Rt);
            const int ti = rem / Rt, r = rem - ti * Rt, t = pass * NT + ti;
            float v = 0.f;
#pragma unroll 4
            for (int j = 0; j < 16; ++j)
              v += slm[paddr((16 * rh + j) * NT + ti, r) + lane];
            const int o = (rh ? M_SRC2 : M_SRC) + (t0 + r) * 64 + 16 * t + lane;
            slm[o] = bf(bf(v) + slm[o]);
          }
        }
      }
    } else {
    const int NT = R <= 2 ? 4 : 2, NS = NSG * NT;
      auto paddr = [&](int sl, int r) {
        const int a = (sycl::min(r, R) * NS + sl) * 16;
        return a < 4096 ? S_P + a : S_P2 + (a - 4096);
      };
  #pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        if (pass * NT >= 4) break;
        if (pass) bar(c);  // pass 0's reads are done
  #pragma unroll
        for (int t = 0; t < 4; ++t)
          if (t / NT == pass) {
  #pragma unroll
            for (int r = 0; r < MAXR; ++r)
              slm[paddr(sgid * NT + t % NT, r) + lane] = da[t][r];
          }
        bar(c);
        if (sgid < nun * NT * R) {
          const int rh = sgid / (NT * R), rem = sgid - rh * (NT * R);
          const int ti = rem / R, r = rem - ti * R, t = pass * NT + ti;
          float v = 0.f;
  #pragma unroll 4
          for (int j = 0; j < 16; ++j)
            v += slm[paddr((16 * rh + j) * NT + ti, r) + lane];
          const int o = (rh ? M_SRC2 : M_SRC) + r * 64 + 16 * t + lane;
          slm[o] = bf(bf(v) + slm[o]);
        }
      }
    }
  }
  prof_stamp(c, scr, 46);
  bar(c);
  allreduce_units(c, P, R, 1, nun, g, 102, [](int, int) { return static_cast<const uint8_t*>(nullptr); }, 0);
  if (lid < 4 * R) {
    const int r = lid >> 2, s = lid & 3;
    float lv[NWG];
#pragma unroll
    for (int j = 0; j < NWG; ++j)
      lv[j] = scr[OFF_INJ2 + (j * MAXR + r) * 4 + s];
    float lg = 0.f;
#pragma unroll
    for (int j = 0; j < NWG; ++j)
      lg += lv[j];
    slm[M_GATE + lid] = 2.f * sigm(bf(lg) * 0.25f);
  }
  bar(c);
  {
    const int hu = lid >> 8, s = (lid >> 6) & 3, cc = lid & 63;
    if (hu < nun) {
      const int col = 64 * (g + PG * hu) + cc, dst = hu ? M_DST2 : M_DST;
#pragma unroll
      for (int r = 0; r < MAXR; ++r) {
        if (r < R) {
          const float r1 = scr[OFF_RES1 + r * HH + s * H + col];  // this WG's own E1 write
          const uint16_t o = static_cast<uint16_t>(bfbits(r1 + slm[dst + r * 64 + cc] * slm[M_GATE + r * 4 + s]));
          P.out[r * HH + s * H + col] = o;
          P.res_after[r * HH + s * H + col] = o;
        }
      }
    }
  }
}
prof_stamp(c, scr, 1);
// WG 0 advances the generation and the per-row launch counters (every WG read them in its prologue)
if (g == 0) {
  if (lid == 0) dev_u32(ctl[CTL_GEN]).store(gen + 1u);
  if (lid < R) {
    const uint32_t lc = dev_u32(ctl[CTL_LAUNCH + lid]).load();
    dev_u32(ctl[CTL_LAUNCH + lid]).store(lc + 1u);
  }
}
}
}
;

// ---- per-instance host state (one instance per decoder layer per rank) ----
struct Instance {
  float* scr = nullptr;
  uint64_t* mb_own = nullptr;
  uint64_t* mb_peer = nullptr;
  int R = 0;
};
constexpr size_t MAILBOX_BYTES = sizeof(uint64_t) * 2 * MAXR * 1024;

inline void launch(sycl::queue& q, const Instance& inst, void* const* d) {
  Params P;
  P.dt_bias = static_cast<const uint16_t*>(d[I_DT_BIAS]);
  P.A_log = static_cast<const float*>(d[I_A_LOG]);
  P.conv_w = static_cast<const uint16_t*>(d[I_CONV_W]);
  P.qkvz_w = static_cast<const uint8_t*>(d[I_QKVZ_W]);
  P.qkvz_s = static_cast<const float*>(d[I_QKVZ_S]);
  P.ba_w = static_cast<const uint8_t*>(d[I_BA_W]);
  P.ba_s = static_cast<const float*>(d[I_BA_S]);
  P.norm_w = static_cast<const uint16_t*>(d[I_NORM_W]);
  P.out_w = static_cast<const uint8_t*>(d[I_OUT_W]);
  P.out_s = static_cast<const float*>(d[I_OUT_S]);
  P.w13 = static_cast<const uint8_t*>(d[I_W13]);
  P.w2 = static_cast<const uint8_t*>(d[I_W2]);
  P.w13_s = static_cast<const float*>(d[I_W13_S]);
  P.w2_s = static_cast<const float*>(d[I_W2_S]);
  P.gate_w = static_cast<const uint16_t*>(d[I_GATE_W]);
  P.sgu_w = static_cast<const uint8_t*>(d[I_SGU_W]);
  P.sgu_s = static_cast<const float*>(d[I_SGU_S]);
  P.sd_w = static_cast<const uint8_t*>(d[I_SD_W]);
  P.sd_s = static_cast<const float*>(d[I_SD_S]);
  P.sg_w = static_cast<const uint16_t*>(d[I_SG_W]);
  P.ahc_norm = static_cast<const uint16_t*>(d[I_AHC_NORM]);
  P.ahc_down = static_cast<const uint16_t*>(d[I_AHC_DOWN]);
  P.ahc_up = static_cast<const uint16_t*>(d[I_AHC_UP]);
  P.ahc_inj = static_cast<const uint16_t*>(d[I_AHC_INJ]);
  P.mhc_norm = static_cast<const uint16_t*>(d[I_MHC_NORM]);
  P.mhc_down = static_cast<const uint16_t*>(d[I_MHC_DOWN]);
  P.mhc_up = static_cast<const uint16_t*>(d[I_MHC_UP]);
  P.mhc_inj = static_cast<const uint16_t*>(d[I_MHC_INJ]);
  P.hidden = static_cast<const uint16_t*>(d[I_HIDDEN]);
  constexpr int NI = I_STATE_IDX + 1;  // 34 inputs
  P.out = static_cast<uint16_t*>(d[NI + 0]);
  P.res_after = static_cast<uint16_t*>(d[NI + 1]);
  P.conv_state = static_cast<uint16_t*>(d[NI + 2]);
  P.ssm_state = static_cast<float*>(d[NI + 3]);
  P.state_idx = static_cast<const int32_t*>(d[I_STATE_IDX]);
  P.scr = inst.scr;
  P.mb_own = inst.mb_own;
  P.mb_peer = inst.mb_peer;
  P.R = inst.R;
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(SLM_FLOATS), h);
    h.parallel_for(sycl::nd_range<1>(PG * WGS, WGS), Kernel{P, slm});
  });
}

}  // namespace MLKR_NS

// ============================================================================
// C entry points (see mlkr_linear_api.h; no process-wide state)
// ============================================================================
#ifndef MLKR_CNAME
#define MLKR_CNAME(name) mlkr_linear_##name
#endif
extern "C" {

MLKR_API int MLKR_CNAME(num_ptrs)(void) {
  return MLKR_NS::I_STATE_IDX + 1 + 4;
}
MLKR_API int MLKR_CNAME(max_rows)(void) {
  return MLKR_NS::MAXR;
}
MLKR_API int MLKR_CNAME(resident_wgs)(void) {
  return MLKR_NS::PG;
}
MLKR_API size_t MLKR_CNAME(scratch_bytes)(void) {
  return sizeof(float) * static_cast<size_t>(MLKR_NS::SCRATCH_FLOATS);
}
MLKR_API size_t MLKR_CNAME(mailbox_bytes)(void) {
  return MLKR_NS::MAILBOX_BYTES;
}
MLKR_API size_t MLKR_CNAME(health_offset_bytes)(void) {
  return sizeof(uint32_t) * static_cast<size_t>(MLKR_NS::CTL_HEALTH);
}

MLKR_API int
MLKR_CNAME(launch)(void* queue, void* scratch, void* mailbox_own, void* mailbox_peer, void* const* ptrs, int rows) {
  if (!queue || !scratch || !mailbox_own || !mailbox_peer || !ptrs) return -1;
  if (rows < 1 || rows > MLKR_NS::MAXR) return -2;
  MLKR_NS::Instance inst;
  inst.scr = static_cast<float*>(scratch);
  inst.mb_own = static_cast<uint64_t*>(mailbox_own);
  inst.mb_peer = static_cast<uint64_t*>(mailbox_peer);
  inst.R = rows;
  MLKR_NS::launch(*static_cast<sycl::queue*>(queue), inst, ptrs);
  return 0;
}

}  // extern "C"
