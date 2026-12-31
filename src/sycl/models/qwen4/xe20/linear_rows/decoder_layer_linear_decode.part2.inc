// SPDX-License-Identifier: Apache-2.0
// 3. inject partials: row lid/64, slab-relative K [4 (lid%64), +4)
{
  const int r = lid >> 6, kk0 = 4 * (lid & 63);
  float a[4] = {0.f, 0.f, 0.f, 0.f};
  if (r < R) {
    float nv[4];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int kk = kk0 + 2 * q;
      const uint32_t u = sA[aidx(kk >> 4, r, (kk & 15) >> 1)];
      nv[2 * q] = bflo(u);
      nv[2 * q + 1] = bfhi(u);
    }
#pragma unroll
    for (int s2 = 0; s2 < 4; ++s2) {
      const uint16_t* wi = Winj + static_cast<size_t>(s2) * HH + 256 * g + kk0;
      const uint32_t w01 = *reinterpret_cast<const uint32_t*>(wi);
      const uint32_t w23 = *reinterpret_cast<const uint32_t*>(wi + 2);
      float t = bflo(w01) * nv[0];
      t = sycl::fma(bfhi(w01), nv[1], t);
      t = sycl::fma(bflo(w23), nv[2], t);
      t = sycl::fma(bfhi(w23), nv[3], t);
      a[s2] = t;
    }
  }
#pragma unroll
  for (int s2 = 0; s2 < 4; ++s2) {
    const float t = sg_sum(c, a[s2]);
    if (lane == 0) slm[M_RED2 + sgid * 4 + s2] = t;
  }
}
// 4. DOWN partial via DPAS: SG j -> n-tile j%16, K half j/16 (8 steps)
{
  const int h = sgid >> 4;
  F8v acc = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    dpas_bf(acc, lda(sA, 8 * h + i, lane), bt[i]);
  put_part(slm, sgid, lane, acc);
}
bar(c);
if (lid < 4 * R) {
  const int r = lid >> 2, s2 = lid & 3;
  const float t = slm[M_RED2 + (4 * r) * 4 + s2] + slm[M_RED2 + (4 * r + 1) * 4 + s2] +
                  slm[M_RED2 + (4 * r + 2) * 4 + s2] + slm[M_RED2 + (4 * r + 3) * 4 + s2];
  inj_out[(g * MAXR + r) * 4 + s2] = t;
}
if (sgid < 16) {
#pragma unroll
  for (int r = 0; r < MAXR; ++r) {
    if (r < R) {
      const float v = get_part(slm, sgid, r, lane) + get_part(slm, sgid + 16, r, lane);
      dp_out[(g * MAXR + r) * 256 + 16 * sgid + lane] = v;
    }
  }
}
}
// DOWN tiles of this SG for the K slab of WG g
inline void hc_down_load(const Ctx& c, const uint16_t* Wd, UInt8v* bt) {
  const int t = c.sgid & 15, h = c.sgid >> 4;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    bt[i] = ldT(Wd, HH * 2, LR, (256 * c.g + 16 * (8 * h + i)) / 2, 16 * t);
}
// UP tiles: n-tile t = sgid%16 -> stream t/4, rows s*2048 + 64g + 16 (t%4); K half sgid/16
inline void hc_up_load(const Ctx& c, const uint16_t* Wu, UInt8v* bt) {
  const int t = c.sgid & 15, h = c.sgid >> 4;
  const int row0 = (t >> 2) * H + 64 * c.g + 16 * (t & 3);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    bt[i] = ldT(Wu, LR * 2, HH, (16 * (8 * h + i)) / 2, row0);
}

// ---- HC UP stage: reduce DOWN partials -> silu gates (bf16 A), UP (DPAS) -> sigmoid gates,
// gated mean of the 4 normed streams for the owned 64 columns -> mix_out[r][col] ----
template <bool ROUTER, class SRC>
inline void hc_up_stage(
    const Ctx& c,
    int R,
    SRC src,
    const float* dp_in,
    const uint16_t* nw,
    const UInt8v* bt,
    float* mix_out,
    const UInt8v* rt,
    float* rpart,
    const uint8_t* qpf = nullptr) {
  auto slm = c.slm;
  LP<uint32_t> sA = reinterpret_cast<LP<uint32_t>>(slm + S_A);
  const int g = c.g, lid = c.lid, lane = c.lane, sgid = c.sgid;
  {
    const int r = lid >> 6, n0 = 4 * (lid & 63);
    float gv[4] = {0.f, 0.f, 0.f, 0.f};
    if (r < R) {
      f32x4 v[NWG];
#pragma unroll
      for (int j = 0; j < NWG; ++j)
        v[j] = *reinterpret_cast<const f32x4*>(dp_in + (j * MAXR + r) * 256 + n0);
      f32x4 a = v[0];
#pragma unroll
      for (int j = 1; j < NWG; ++j)
        a += v[j];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        gv[i] = bf(silu(bf(a[i]) * 0.25f));
    }
    // optional (QKVZ_PF_AN): the row-free upper SGs (sgid >= max(16, 4R)) stream the next stage's in_proj slab into L2
    // while the reduce (L2-latency bound) keeps DRAM idle. None at R = 8.
    if (QKVZ_PF_AN > 0 && qpf != nullptr) {
      const int s0 = R * 4 > 16 ? R * 4 : 16;
      if (sgid >= s0) qkvz_pf(lid - 16 * s0, WGS - 16 * s0, qpf, g, QKVZ_PF_AG, QKVZ_PF_AN);
    }
    const int d = n0 >> 4, p = (n0 & 15) >> 1;
    sA[aidx(d, r, p)] = r < R ? bpack(gv[0], gv[1]) : 0u;
    sA[aidx(d, r, p + 1)] = r < R ? bpack(gv[2], gv[3]) : 0u;
  }
  bar(c);
  {
    const int h = sgid >> 4;
    F8v acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dpas_bf(acc, lda(sA, 8 * h + i, lane), bt[i]);
    put_part(slm, sgid, lane, acc);
  }
  bar(c);
  if (sgid < 16) {
    float u[MAXR];
#pragma unroll
    for (int r = 0; r < MAXR; ++r)
      u[r] = sigm(bf(get_part(slm, sgid, r, lane) + get_part(slm, sgid + 16, r, lane)));
#pragma unroll
    for (int r = 0; r < MAXR; ++r)
      slm[S_P + (sgid * 8 + r) * 16 + lane] = u[r];
  }
  bar(c);
  {
    const int r = lid >> 6, cc = lid & 63;
    const int col = 64 * g + cc;
    float mv = 0.f;
    if (r < R) {
      float m = 0.f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int t = 4 * s + (cc >> 4);
        const float up = slm[S_P + (t * 8 + r) * 16 + (cc & 15)];
        const float rs = slm[M_RS + r * 4 + s];
        const float nv = bf((src(r, s * H + col) * rs) * (1.f + bf2f(nw[s * H + col])));
        if (s == 0)
          m = up * nv;
        else
          m += up * nv;
      }
      mv = bf(m * 0.25f);
      mix_out[r * H + col] = mv;
    }
    if constexpr (ROUTER) {
      LP<uint16_t> sA16 = reinterpret_cast<LP<uint16_t>>(slm + S_A);
      sA16[aidx(cc >> 4, r, (cc & 15) >> 1) * 2 + (cc & 1)] = static_cast<uint16_t>(r < R ? bfbits(mv) : 0u);
    }
  }
  if constexpr (ROUTER) {
    bar(c);
    const int t = sgid & 15, h = sgid >> 4;
    F8v acc = 0.f;
    dpas_bf(acc, lda(sA, 2 * h, lane), rt[0]);
    dpas_bf(acc, lda(sA, 2 * h + 1, lane), rt[1]);
    put_part(slm, sgid, lane, acc);
    bar(c);
    if (sgid < 16) {
#pragma unroll
      for (int r = 0; r < MAXR; ++r)
        if (r < R)
          rpart[(g * MAXR + r) * 256 + 16 * t + lane] =
              get_part(slm, sgid, r, lane) + get_part(slm, sgid + 16, r, lane);
    }
  }
}

// ---- two-unit HC stages (NWG == 2 PG): WG g handles units g and g + PG at once. Unit-independent work (rms
// stats, DOWN-partial reduce) once; SG half hu = sgid >> 4 takes unit g + PG*hu over the FULL K (16 tiles in
// bt / bt2), so no K-split partial exchange for UP. DOWN / router partials of the two units are summed into
// slot g (consumers read PG slots); inject partials stay per unit (consumers read NWG slots).
#ifndef MLKR_EXP
#define MLKR_EXP 0  // experiment selector (build env MONO_EXP); 0 = production
#endif
constexpr int NDP = PG;  // DOWN partial slots written by hc_down_stage2 (read by hc_up_stage2)
constexpr int NRP = (NWG == 2 * PG && MLKR_EXP != 15) ? PG : NWG;  // router partial slots (F reads)
// the WG index re-read from SLM: an opaque value per call site, so the address arithmetic of the A and E
// instances of the two-unit stages is not CSE'd into kernel-long live ranges (that caused 2.5 KB of spills)
inline int sgid_g(const Ctx& c) { return sycl::bit_cast<int>(c.slm[M_GSLOT]); }
inline void hc_down_load2(const Ctx& c, const uint16_t* Wd, UInt8v* bt, UInt8v* bt2) {
  const int t = c.sgid & 15, u = c.g + PG * (c.sgid >> 4);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    bt[i] = ldT(Wd, HH * 2, LR, (256 * u + 16 * i) / 2, 16 * t);
  if (bt2 != nullptr) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      bt2[i] = ldT(Wd, HH * 2, LR, (256 * u + 16 * (8 + i)) / 2, 16 * t);
  }
}
inline void hc_up_load2(const Ctx& c, const uint16_t* Wu, UInt8v* bt, UInt8v* bt2) {
  const int t = c.sgid & 15, u = c.g + PG * (c.sgid >> 4);
  const int row0 = (t >> 2) * H + 64 * u + 16 * (t & 3);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    bt[i] = ldT(Wu, LR * 2, HH, (16 * i) / 2, row0);
  if (bt2 != nullptr) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      bt2[i] = ldT(Wu, LR * 2, HH, (16 * (8 + i)) / 2, row0);
  }
}
template <class SRC>
inline void hc_down_stage2(
    const Ctx& c,
    int R,
    SRC src,
    const uint16_t* nw,
    const uint16_t* Winj,
    const UInt8v* bt,
    const uint16_t* Wd,
    float* dp_out,
    float* inj_out,
    float* pscr,
    int pst) {
  // opaque SLM base: the stage's SLM address constants are not CSE'd / hoisted across the kernel
  auto slm = c.slm + sycl::bit_cast<int>(c.slm[M_ZERO]);
  LP<uint32_t> sA = reinterpret_cast<LP<uint32_t>>(slm + S_A);
  const int g = sgid_g(c), lid = c.lid, lane = c.lane, sgid = c.sgid;
  // row tiles of TR: each runs the whole stage, reusing the register-resident DOWN tiles bt; R <= TR is one
  // tile, the same work in the same order as before tiling. M_RS keeps every row (read by hc_up_stage2).
  auto tile = [&](const int t0, const int Rt) {
#pragma unroll
  for (int r = 0; r < TR; ++r) {
    if (r < Rt) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float v = src(t0 + r, lid * 16 + i);
        ss = sycl::fma(v, v, ss);
      }
      ss = sg_sum(c, ss);
      if (lane == 0) slm[M_RED + r * 32 + sgid] = ss;
    }
  }
  bar(c);
  if (lid < 32) {
    const int r = lid >> 2, s = lid & 3;
    float rs = 0.f;
    if (r < Rt) {
      float tot = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        tot += slm[M_RED + r * 32 + s * 8 + j];
      rs = sycl::rsqrt(tot * (1.f / H) + EPS);
    }
    slm[M_RS + 4 * t0 + lid] = rs;
  }
  bar(c);
  prof_stamp(c, pscr, pst);
  // normed slabs of both units -> bf16 A packs at sA + 1024 hu
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const int i = lid + h * WGS;
    const int hu = i >> 10, ii = i & 1023;
    const int d = ii >> 6, l = (ii >> 2) & 15, j = ii & 3;
    const int row = 2 * j + (l >> 3), p = l & 7;
    const int u = g + PG * hu;
    const int k = 256 * u + 16 * d + 2 * p;
    uint32_t v = 0;
    if (row < Rt) {
      const float rs = slm[M_RS + (t0 + row) * 4 + (u >> 3)];
      const uint32_t wv = *reinterpret_cast<const uint32_t*>(nw + k);
      v = bpack((src(t0 + row, k) * rs) * (1.f + bflo(wv)), (src(t0 + row, k + 1) * rs) * (1.f + bfhi(wv)));
    }
    sA[i] = v;
  }
  bar(c);
  prof_stamp(c, pscr, pst + 1);
  {  // inject partials per unit: row lid/64, slab-relative K [4 (lid%64), +4)
    const int r = lid >> 6, kk0 = 4 * (lid & 63);
#pragma unroll
    for (int hu = 0; hu < 2; ++hu) {
      float a[4] = {0.f, 0.f, 0.f, 0.f};
      if (r < Rt) {
        float nv[4];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int kk = kk0 + 2 * q;
          const uint32_t uu = sA[1024 * hu + aidx(kk >> 4, r, (kk & 15) >> 1)];
          nv[2 * q] = bflo(uu);
          nv[2 * q + 1] = bfhi(uu);
        }
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
          const uint16_t* wi = Winj + static_cast<size_t>(s2) * HH + 256 * (g + PG * hu) + kk0;
          const uint32_t w01 = *reinterpret_cast<const uint32_t*>(wi);
          const uint32_t w23 = *reinterpret_cast<const uint32_t*>(wi + 2);
          float t = bflo(w01) * nv[0];
          t = sycl::fma(bfhi(w01), nv[1], t);
          t = sycl::fma(bflo(w23), nv[2], t);
          t = sycl::fma(bfhi(w23), nv[3], t);
          a[s2] = t;
        }
      }
#pragma unroll
      for (int s2 = 0; s2 < 4; ++s2) {
        const float t = sg_sum(c, a[s2]);
        if (lane == 0) slm[M_RED2 + hu * 128 + sgid * 4 + s2] = t;
      }
    }
  }
  prof_stamp(c, pscr, pst + 2);
  {  // DOWN partial: SG (n-tile sgid & 15, unit hu = sgid >> 4) over the unit's full 256-K slab; the second
     // 8 tiles are loaded after the first 8 DPAS (holding 16 tiles here spilled the kernel)
    const int hu = sgid >> 4, t = sgid & 15, u = g + PG * hu;
    F8v acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dpas_bf(acc, lda(sA, 16 * hu + i, lane), bt[i]);
    UInt8v b2[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      b2[i] = ldT(Wd, HH * 2, LR, (256 * u + 16 * (8 + i)) / 2, 16 * t);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dpas_bf(acc, lda(sA, 16 * hu + 8 + i, lane), b2[i]);
    put_part(slm, sgid, lane, acc);
  }
  prof_stamp(c, pscr, pst + 3);
  bar(c);
  if (lid < 8 * Rt) {
    const int hu = lid / (4 * Rt), q = lid - hu * 4 * Rt, r = q >> 2, s2 = q & 3;
    const int b = M_RED2 + hu * 128;
    const float t = slm[b + (4 * r) * 4 + s2] + slm[b + (4 * r + 1) * 4 + s2] + slm[b + (4 * r + 2) * 4 + s2] +
                    slm[b + (4 * r + 3) * 4 + s2];
    inj_out[((g + PG * hu) * MAXR + t0 + r) * 4 + s2] = t;
  }
  if (sgid < 16) {
#pragma unroll
    for (int r = 0; r < TR; ++r) {
      if (r < Rt) {
        const float v = get_part(slm, sgid, r, lane) + get_part(slm, sgid + 16, r, lane);
        dp_out[(g * MAXR + t0 + r) * 256 + 16 * sgid + lane] = v;
      }
    }
  }
  };
  // tile 0 with constant t0 = 0 (the pre-tiling code for R <= TR); the second tile only exists for MAXR > TR
  tile(0, MAXR > TR ? sycl::min(R, TR) : R);
  if constexpr (MAXR > TR) {
    if (R > TR) {
      bar(c);
      tile(TR, R - TR);
    }
  }
}
template <bool ROUTER, class SRC>
inline void hc_up_stage2(
    const Ctx& c,
    int R,
    SRC src,
    const float* dp_in,
    const uint16_t* nw,
    const UInt8v* bt,
    const uint16_t* Wu,
    float* mix_out,
    const UInt8v* rt,
    float* rpart) {
  // opaque SLM base: the stage's SLM address constants are not CSE'd / hoisted across the kernel
  auto slm = c.slm + sycl::bit_cast<int>(c.slm[M_ZERO]);
  LP<uint32_t> sA = reinterpret_cast<LP<uint32_t>>(slm + S_A);
  const int g = sgid_g(c), lid = c.lid, lane = c.lane, sgid = c.sgid;
  // row tiles of TR (see hc_down_stage2); the UP tiles bt stay in registers for every tile
  auto tile = [&](const int t0, const int Rt) {
  {
    const int r = lid >> 6, n0 = 4 * (lid & 63);
    float gv[4] = {0.f, 0.f, 0.f, 0.f};
    if (r < Rt) {
      f32x4 v[NDP];
#pragma unroll
      for (int j = 0; j < NDP; ++j)
        v[j] = *reinterpret_cast<const f32x4*>(dp_in + (j * MAXR + t0 + r) * 256 + n0);
      f32x4 a = v[0];
#pragma unroll
      for (int j = 1; j < NDP; ++j)
        a += v[j];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        gv[i] = bf(silu(bf(a[i]) * 0.25f));
    }
    const int d = n0 >> 4, p = (n0 & 15) >> 1;
    sA[aidx(d, r, p)] = r < Rt ? bpack(gv[0], gv[1]) : 0u;
    sA[aidx(d, r, p + 1)] = r < Rt ? bpack(gv[2], gv[3]) : 0u;
  }
  UInt8v bt2[8];
  {  // second half of the UP tiles (short live range)
    const int t = sgid & 15, u = g + PG * (sgid >> 4);
    const int row0 = (t >> 2) * H + 64 * u + 16 * (t & 3);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      bt2[i] = ldT(Wu, LR * 2, HH, (16 * (8 + i)) / 2, row0);
  }
  bar(c);
  {  // UP: SG (n-tile sgid & 15, unit sgid >> 4), full K = 256 -> sigmoid gates
    F8v acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dpas_bf(acc, lda(sA, i, lane), bt[i]);
    sycl::group_barrier(c.sg);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dpas_bf(acc, lda(sA, 8 + i, lane), bt2[i]);
#pragma unroll
    for (int r = 0; r < TR; ++r)
      slm[S_P + (sgid * 8 + r) * 16 + lane] = sigm(bf(acc[r]));
  }
  bar(c);
#pragma unroll
  for (int hu = 0; hu < 2; ++hu) {
    const int r = lid >> 6, cc = lid & 63;
    const int col = 64 * (g + PG * hu) + cc;
    float mv = 0.f;
    if (r < Rt) {
      float m = 0.f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int t = 16 * hu + 4 * s + (cc >> 4);
        const float up = slm[S_P + (t * 8 + r) * 16 + (cc & 15)];
        const float rs = slm[M_RS + (t0 + r) * 4 + s];
        const float nv = bf((src(t0 + r, s * H + col) * rs) * (1.f + bf2f(nw[s * H + col])));
        if (s == 0)
          m = up * nv;
        else
          m += up * nv;
      }
      mv = bf(m * 0.25f);
      mix_out[(t0 + r) * H + col] = mv;
    }
    if constexpr (ROUTER) {
      LP<uint16_t> sA16 = reinterpret_cast<LP<uint16_t>>(slm + S_A);
      const int kc = 64 * hu + cc;  // router K = the 128 owned columns of both units
      sA16[aidx(kc >> 4, r, (kc & 15) >> 1) * 2 + (kc & 1)] = static_cast<uint16_t>(r < Rt ? bfbits(mv) : 0u);
    }
  }
  if constexpr (ROUTER) {
    bar(c);
    const int t = sgid & 15, hu = sgid >> 4;
    F8v acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      dpas_bf(acc, lda(sA, 4 * hu + i, lane), rt[i]);
    put_part(slm, sgid, lane, acc);
    bar(c);
    if (sgid < 16) {
#pragma unroll
      for (int r = 0; r < TR; ++r)
        if (r < Rt)
          rpart[(g * MAXR + t0 + r) * 256 + 16 * t + lane] =
              get_part(slm, sgid, r, lane) + get_part(slm, sgid + 16, r, lane);
    }
  }
  };
  // tile 0 with constant t0 = 0 (the pre-tiling code for R <= TR); the second tile only exists for MAXR > TR
  tile(0, MAXR > TR ? sycl::min(R, TR) : R);
  if constexpr (MAXR > TR) {
    if (R > TR) {
      bar(c);
      tile(TR, R - TR);
    }
  }
}

struct Kernel {
  Params P;
  sycl::local_accessor<float, 1> slm_acc;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
  }

  [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
    Ctx c{
        it,
        it.get_sub_group(),
        slm_acc.template get_multi_ptr<sycl::access::decorated::yes>().get(),
        static_cast<int>(it.get_group(0)),
        static_cast<int>(it.get_local_id(0)),
        0,
        0,
        reinterpret_cast<uint32_t*>(P.scr) + CTL_ARR,
        reinterpret_cast<uint32_t*>(P.scr) + CTL_HEALTH};
    c.sgid = static_cast<int>(c.sg.get_group_linear_id());
    c.lane = static_cast<int>(c.sg.get_local_linear_id());
    auto slm = c.slm;
    LP<uint32_t> sA = reinterpret_cast<LP<uint32_t>>(slm + S_A);
    float* scr = P.scr;
    uint32_t* ctl = reinterpret_cast<uint32_t*>(scr);
    const int g = c.g, lid = c.lid, lane = c.lane, sgid = c.sgid;
    const int R = P.R;

    // code layout pad (never executed: R <= 8)
    if (R == 12345) {
#pragma unroll
      for (int i = 0; i < 48; ++i)
        scr[OFF_CQK + ((i * 37 + lid) & 255)] = static_cast<float>(i * lid + g);
    }
    // ---- prologue: generation, health, per-row tags (one reader, SLM broadcast)
    if (lid == 0) {
      slm[M_GEN] = sycl::bit_cast<float>(dev_u32(ctl[CTL_GEN]).load());
      slm[M_GSLOT] = sycl::bit_cast<float>(g);  // re-read by the two-unit HC stages (defeats cross-stage CSE)
      slm[M_ZERO] = 0.f;                       // opaque zero, ditto
      slm[M_HEALTH] = sycl::bit_cast<float>(dev_u32(*c.health).load());
    }
    if (lid < MAXR) {
      const uint32_t lc = dev_u32(ctl[CTL_LAUNCH + lid]).load();
      slm[M_TAG + lid] = sycl::bit_cast<float>((lc % 65535u) + 1u);
    }
    // Virtual WGs: physical WG g runs the logical units u = g, g + PG, ... (one iteration when PG == 32).
    // The first unit's next-stage operands are preloaded between arrive and wait as before; the later units
    // load theirs at the top of their iteration (after a WG barrier that retires the previous unit's SLM reads).
    UInt8v bt[8];
    if constexpr (NWG == 2 * PG && MLKR_EXP != 14 && MLKR_EXP != 16)
      hc_down_load2(c, P.ahc_down, bt, nullptr);
    else
      hc_down_load(c, P.ahc_down, bt);
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4)
      pf_rows(lid, P.ahc_up + static_cast<size_t>(s4 * H + 64 * g) * LR, 1, 64 * LR * 2, 0);
    // GDN ownership of unit u: v-head vh = u/2, rows half = u%2; k-head kh = u/4. WI lid < 320 owns one conv
    // channel. The q/k taps are shared by the 4 units of a k head: stage C only READS conv_state for q/k; the
    // first unit of the head stages the new q/k taps in scratch and copies them to conv_state in stage D
    // (after the C -> D hand-off, i.e. after every read). v taps are private to the unit and updated in C.
    int vh = 0, half = 0, kh = 0, ch = 0;
    auto gdn_own = [&](int u) {
      vh = u >> 1;
      half = u & 1;
      kh = u >> 2;
      ch = lid < 128 ? kh * HD + lid
                     : (lid < 256 ? KDIM + kh * HD + (lid - 128) : 2 * KDIM + vh * HD + half * 64 + (lid - 256));
    };
    bar(c);
    const uint32_t gen = sycl::bit_cast<uint32_t>(slm[M_GEN]);
    if (sycl::bit_cast<uint32_t>(slm[M_HEALTH]) != 0u) return;
    prof_stamp(c, scr, 0);

    // ================= A1: attn HC norm + DOWN partial + inject partials
    if constexpr (NWG == 2 * PG && MLKR_EXP != 14 && MLKR_EXP != 16) {
      hc_down_stage2(
          c,
          R,
          [&](int r, int k) { return bf2f(P.hidden[r * HH + k]); },
          P.ahc_norm,
          P.ahc_inj,
          bt,
          P.ahc_down,
          scr + OFF_DP1,
          scr + OFF_INJ1,
          scr,
          51);
    } else
    for (int u = g; u < (MLKR_EXP == 1 ? 0 : NWG); u += PG) {
      Ctx cu = c;
      cu.g = u;
      if (u != g) {
        bar(c);
        hc_down_load(cu, P.ahc_down, bt);
      }
      hc_down_stage(
          cu,
          R,
          [&](int r, int k) { return bf2f(P.hidden[r * HH + k]); },
          P.ahc_norm,
          P.ahc_inj,
          bt,
          scr + OFF_DP1,
          scr + OFF_INJ1);
    }
    uint32_t tg = grid_arrive(c);
    if constexpr (NWG == 2 * PG && MLKR_EXP != 14 && MLKR_EXP != 17)
      hc_up_load2(c, P.ahc_up, bt, nullptr);
    else
      hc_up_load(c, P.ahc_up, bt);
    grid_wait(c, tg, 1, scr);

    // ================= A2: attn HC UP + mix -> mixed1
    if constexpr (NWG == 2 * PG && MLKR_EXP != 14 && MLKR_EXP != 17) {
      hc_up_stage2<false>(
          c,
          R,
          [&](int r, int k) { return bf2f(P.hidden[r * HH + k]); },
          scr + OFF_DP1,
          P.ahc_norm,
          bt,
          P.ahc_up,
          scr + OFF_MIX1,
          nullptr,
          nullptr);
    } else
    for (int u = g; u < (MLKR_EXP == 1 ? 0 : NWG); u += PG) {
      Ctx cu = c;
      cu.g = u;
      if (u != g) {
        bar(c);
        hc_up_load(cu, P.ahc_up, bt);
      }
      hc_up_stage<false>(
          cu,
          R,
          [&](int r, int k) { return bf2f(P.hidden[r * HH + k]); },
          scr + OFF_DP1,
          P.ahc_norm,
          bt,
          scr + OFF_MIX1,
          nullptr,
          nullptr,
          P.qkvz_w);
    }
    tg = grid_arrive(c);
    // stage B tiles (SG < 24: n-tile sgid/2, K half sgid%2, first 8 chunks), ba tile (SG 24..27)
    const int qt = sgid >> 1, qh = sgid & 1;
    float qsc = 0.f;
    auto load_b = [&](int u) {
      const int qn0 = 192 * u + 16 * qt;
      if (sgid < 24) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          bt[i] = ldT(P.qkvz_w, H, NQKVZ, (1024 * qh + 32 * i) / 4, qn0);
        qsc = P.qkvz_s[qn0 + lane];
      } else if (sgid < 28) {
        const int tt = (sgid - 24) & 1, cc = (sgid - 24) >> 1;
        bt[0] = ldT(P.ba_w, H, 32, (64 * u + 32 * cc) / 4, 16 * tt);
      }
    };
    grid_wait(c, tg, 2, scr);

    // ================= B: GDN in_proj (qkvz: unit u owns columns [192u, +192); ba: K slab [64u, +64) partials)
    {
      float x[MAXR][4];
#pragma unroll
      for (int r = 0; r < MAXR; ++r) {
        if (r < R) {
          const f32x4 v = *reinterpret_cast<const f32x4*>(scr + OFF_MIX1 + r * H + lid * 4);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            x[r][i] = v[i];
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i)
            x[r][i] = 0.f;
        }
      }
      UInt8v tq[8];
      auto load_tq = [&](int u) {
        if (sgid < 24) {
#pragma unroll
          for (int i = 0; i < 8; ++i)
            tq[i] = ldT(P.qkvz_w, H, NQKVZ, (1024 * qh + 256 + 32 * i) / 4, 192 * u + 16 * qt);
        }
      };
      quant_pack_regs(c, R, x, slm + M_SX);  // the A pack does not depend on the unit: once
      prof_stamp(c, scr, 26);
      if constexpr (MLKR_EXP == 4) {  // experiment: the bw2 microbenchmark's stream in place of stage B
        if (sgid < 24) {
          const int qn0 = 16 * (g * 24 + sgid);
          F8v acc = 0.f;
          UInt8v b1[8], b2[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) b1[i] = ldT(P.qkvz_w, H, NQKVZ, 8 * i, qn0);
#pragma unroll
          for (int i = 0; i < 8; ++i) b2[i] = ldT(P.qkvz_w, H, NQKVZ, 8 * (8 + i), qn0);
#pragma unroll
          for (int gp = 0; gp < 4; ++gp) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { const int ca = 16 * gp + i; dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), b1[i]); }
            if (gp < 3) {
#pragma unroll
              for (int i = 0; i < 8; ++i) b1[i] = ldT(P.qkvz_w, H, NQKVZ, 8 * (16 * gp + 16 + i), qn0);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) { const int ca = 16 * gp + 8 + i; dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), b2[i]); }
            if (gp < 3) {
#pragma unroll
              for (int i = 0; i < 8; ++i) b2[i] = ldT(P.qkvz_w, H, NQKVZ, 8 * (16 * gp + 24 + i), qn0);
            }
          }
          float sacc = 0.f;
          for (int r = 0; r < 8; ++r) sacc += acc[r];
          if (sacc == 1234.5f) scr[OFF_QKVZ] = sacc;
        }
        prof_stamp(c, scr, 27);
      } else if constexpr (2 * PG == NWG && MAXR > TR) {
        // 16-row build: as the PG == 16 stream below, each weight tile feeding both row tiles' A (S_A, S_A +
        // S_A_TILE) into two accumulators; the B conversion is shared (dpas_fp8_2).
        LP<uint32_t> sA1 = sA + S_A_TILE;
        if (sgid < 24) {
          const int qn0 = 192 * (g + PG * (sgid / 12)) + 16 * (sgid % 12);
          const float qs = P.qkvz_s[qn0 + lane];
#pragma unroll
          for (int i = 0; i < 8; ++i)
            bt[i] = ldT(P.qkvz_w, H, NQKVZ, 8 * i, qn0);
#pragma unroll
          for (int i = 0; i < 8; ++i)
            tq[i] = ldT(P.qkvz_w, H, NQKVZ, 8 * (8 + i), qn0);
          F8v acc = 0.f, acc1 = 0.f;
#pragma unroll
          for (int gp = 0; gp < 4; ++gp) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int ca = 16 * gp + i;
              dpas_fp8_2(acc, acc1, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), lda(sA1, 2 * ca, lane),
                         lda(sA1, 2 * ca + 1, lane), bt[i]);
            }
            if (gp < 3) {
#pragma unroll
              for (int i = 0; i < 8; ++i)
                bt[i] = ldT(P.qkvz_w, H, NQKVZ, 8 * (16 * gp + 16 + i), qn0);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int ca = 16 * gp + 8 + i;
              dpas_fp8_2(acc, acc1, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), lda(sA1, 2 * ca, lane),
                         lda(sA1, 2 * ca + 1, lane), tq[i]);
            }
            if (gp < 3) {
#pragma unroll
              for (int i = 0; i < 8; ++i)
                tq[i] = ldT(P.qkvz_w, H, NQKVZ, 8 * (16 * gp + 24 + i), qn0);
            }
          }
#pragma unroll
          for (int r = 0; r < TR; ++r) {
            if (r < R) scr[OFF_QKVZ + r * NQKVZ + qn0 + lane] = bf(acc[r] * 256.f * slm[M_SX + r] * qs);
            if (TR + r < R)
              scr[OFF_QKVZ + (TR + r) * NQKVZ + qn0 + lane] = bf(acc1[r] * 256.f * slm[M_SX + TR + r] * qs);
          }
        } else if (sgid < 26) {
          const int tt = sgid - 24;
#pragma unroll
          for (int uu = 0; uu < 2; ++uu) {
            const int u = g + PG * uu;
            const UInt8v b0 = ldT(P.ba_w, H, 32, (64 * u) / 4, 16 * tt);
            const UInt8v b1 = ldT(P.ba_w, H, 32, (64 * u + 32) / 4, 16 * tt);
            F8v a0 = 0.f, a1 = 0.f, c0 = 0.f, c1 = 0.f;
            dpas_fp8_2(a0, c0, lda(sA, 4 * u, lane), lda(sA, 4 * u + 1, lane), lda(sA1, 4 * u, lane),
                       lda(sA1, 4 * u + 1, lane), b0);
            dpas_fp8_2(a1, c1, lda(sA, 4 * u + 2, lane), lda(sA, 4 * u + 3, lane), lda(sA1, 4 * u + 2, lane),
                       lda(sA1, 4 * u + 3, lane), b1);
#pragma unroll
            for (int r = 0; r < TR; ++r) {
              if (r < R) scr[OFF_BAP + (u * MAXR + r) * 32 + 16 * tt + lane] = a0[r] + a1[r];
              if (TR + r < R) scr[OFF_BAP + (u * MAXR + TR + r) * 32 + 16 * tt + lane] = c0[r] + c1[r];
            }
          }
        }
        prof_stamp(c, scr, 27);
      } else if constexpr (2 * PG == NWG) {
        // PG == 16: the WG's two units (g, g + PG) = 24 n-tiles of 16 columns. SG s < 24 streams ONE tile over
        // the whole K (64 chunks of 32 B, no K split -> no partial exchange, no barrier), two 8-chunk register
        // sets ping-pong one group ahead of the DPAS. SG 24/25: ba tile 16*(s-24) for both units' K slabs.
        if (sgid < 24) {
          const int qn0 = 192 * (g + PG * (sgid / 12)) + 16 * (sgid % 12);
          const float qs = P.qkvz_s[qn0 + lane];
#pragma unroll 1
          for (int pass = 0; pass < (MLKR_EXP == 3 ? 2 : 1); ++pass) {
          if (pass == 1 && sgid == 0) prof_stamp(c, scr, 36);
#pragma unroll
          for (int i = 0; i < 8; ++i)
            bt[i] = ldT(P.qkvz_w, H, NQKVZ, 8 * i, qn0);
#pragma unroll
          for (int i = 0; i < 8; ++i)
            tq[i] = ldT(P.qkvz_w, H, NQKVZ, 8 * (8 + i), qn0);
          F8v acc = 0.f;
#pragma unroll
          for (int gp = 0; gp < 4; ++gp) {
            if (sgid == 0) prof_stamp(c, scr, 32 + gp);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int ca = 16 * gp + i;
              dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), bt[i]);
            }
            if (gp < 3) {
#pragma unroll
              for (int i = 0; i < 8; ++i)
                bt[i] = ldT(P.qkvz_w, H, NQKVZ, 8 * (16 * gp + 16 + i), qn0);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int ca = 16 * gp + 8 + i;
              dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), tq[i]);
            }
            if (gp < 3) {
#pragma unroll
              for (int i = 0; i < 8; ++i)
                tq[i] = ldT(P.qkvz_w, H, NQKVZ, 8 * (16 * gp + 24 + i), qn0);
            }
          }
#pragma unroll
          for (int r = 0; r < MAXR; ++r)
            if (r < R) scr[OFF_QKVZ + r * NQKVZ + qn0 + lane] = bf(acc[r] * 256.f * slm[M_SX + r] * qs);
          }
        } else if (sgid < 26) {
          const int tt = sgid - 24;
#pragma unroll
          for (int uu = 0; uu < 2; ++uu) {
            const int u = g + PG * uu;
            const UInt8v b0 = ldT(P.ba_w, H, 32, (64 * u) / 4, 16 * tt);
            const UInt8v b1 = ldT(P.ba_w, H, 32, (64 * u + 32) / 4, 16 * tt);
            F8v a0 = 0.f, a1 = 0.f;
            dpas_fp8(a0, lda(sA, 4 * u, lane), lda(sA, 4 * u + 1, lane), b0);
            dpas_fp8(a1, lda(sA, 4 * u + 2, lane), lda(sA, 4 * u + 3, lane), b1);
#pragma unroll
            for (int r = 0; r < MAXR; ++r)
              if (r < R) scr[OFF_BAP + (u * MAXR + r) * 32 + 16 * tt + lane] = a0[r] + a1[r];
          }
        }
        prof_stamp(c, scr, 27);
      } else {
      for (int u = g; u < NWG; u += PG) {
        const int qn0 = 192 * u + 16 * qt;
        // KNOWN ISSUE: tiles loaded before quant_pack_regs (the 32-WG kernel's preload across wait 2 / the
        // quant) come out wrong for the first unit in this loop form (B60, PG=16; verified against the
        // reference): every unit loads its group 0/1 tiles here, after the quant.
        if (u != g) bar(c);
        load_b(u);
        load_tq(u);
        if (sgid < 24) {
          // two register sets ping-pong: bt = groups 0, 2; tq = groups 1, 3. Each load is issued one group
          // ahead of the DPAS that consumes it.
          F8v acc = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int ca = 32 * qh + i;
            dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), bt[i]);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i)
            bt[i] = ldT(P.qkvz_w, H, NQKVZ, (1024 * qh + 512 + 32 * i) / 4, qn0);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int ca = 32 * qh + 8 + i;
            dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), tq[i]);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i)
            tq[i] = ldT(P.qkvz_w, H, NQKVZ, (1024 * qh + 768 + 32 * i) / 4, qn0);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int ca = 32 * qh + 16 + i;
            dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), bt[i]);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int ca = 32 * qh + 24 + i;
            dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), tq[i]);
          }
          put_part(slm, sgid, lane, acc);
        } else if (sgid < 28) {
          const int cc = (sgid - 24) >> 1;
          const int ca = 2 * u + cc;
          F8v acc = 0.f;
          dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), bt[0]);
          put_part(slm, sgid, lane, acc);
        }
        bar(c);
        if (sgid < 24 && qh == 0) {
#pragma unroll
          for (int r = 0; r < MAXR; ++r) {
            if (r < R) {
              const float v = get_part(slm, sgid, r, lane) + get_part(slm, sgid + 1, r, lane);
              scr[OFF_QKVZ + r * NQKVZ + qn0 + lane] = bf(v * 256.f * slm[M_SX + r] * qsc);
            }
          }
        } else if (sgid == 24 || sgid == 25) {
          const int tt = sgid - 24;
#pragma unroll
          for (int r = 0; r < MAXR; ++r)
            if (r < R)
              scr[OFF_BAP + (u * MAXR + r) * 32 + 16 * tt + lane] =
                  get_part(slm, sgid, r, lane) + get_part(slm, sgid + 2, r, lane);
        }
        if (u == g) prof_stamp(c, scr, 27);
      }
      }
    }
    if constexpr (MLKR_EXP == 2 || MLKR_EXP == 5) {  // experiment: end the kernel after stage B
      bar(c);
      prof_stamp(c, scr, 6);
      if constexpr (MLKR_EXP == 5) {  // + stream 64 MB of routed-expert weights: the next launch's B reads DRAM
        const uint32_t* fw = reinterpret_cast<const uint32_t*>(P.w13) + static_cast<size_t>(g) * (4u << 20) / 4;
        uint32_t a = 0;
        for (int i = lid; i < (4 << 20) / 4; i += WGS) a ^= fw[i];
        if (a == 0x12345u) scr[OFF_QKVZ] = 1.f;
      }
      prof_stamp(c, scr, 1);
      return;
    }
    tg = grid_arrive(c);
    pf_rows(lid, P.out_w + static_cast<size_t>(64 * g) * H, 1, 64 * H, 0);
    // ---- preload-after-signal for stage C (first unit; issued after the B arrive, before the B -> C wait):
    // SG s owns row cr = s/4 and the unit half's v rows 16*(s%4) + lane; each LANE holds its v row's full
    // 128-k fp32 state in registers (16 transposed 2D block loads: lane l <- state row l, 8 dwords each).
    float cx0[MAXR], cx1[MAXR], cx2[MAXR];
    float cbs = 0.f, cas = 0.f, cdt = 0.f, calog = 0.f;
    auto load_c = [&](int u) {
      gdn_own(u);
      // conv taps of every row (conv_state is not written before stage C of this call; the unit's v taps
      // are written only by the unit itself, after this read)
#pragma unroll
      for (int r = 0; r < MAXR; ++r) {
        cx0[r] = 0.f;
        cx1[r] = 0.f;
        cx2[r] = 0.f;
      }
      if (lid < 320) {
#pragma unroll
        for (int r = 0; r < MAXR; ++r) {
          if (r < R) {
            const uint16_t* cs = P.conv_state + (static_cast<size_t>(P.state_idx[r]) * CONVD + ch) * 3;
            cx0[r] = bf2f(cs[0]);
            cx1[r] = bf2f(cs[1]);
            cx2[r] = bf2f(cs[2]);
          }
        }
      }
      cbs = P.ba_s[vh];
      cas = P.ba_s[NVH + vh];
      cdt = bf2f(P.dt_bias[vh]);
      calog = P.A_log[vh];
    };
    // two-unit C (NWG == 2 PG): channel job j = lid (+ 512 in pass 1) -> unit hu = j >= 320, channel cl = j - 320 hu
    auto chan_of = [&](int u, int cl) {
      return cl < 128 ? (u >> 2) * HD + cl
                      : (cl < 256 ? KDIM + (u >> 2) * HD + (cl - 128) : 2 * KDIM + (u >> 1) * HD + (u & 1) * 64 + (cl - 256));
    };
    if constexpr (NWG == 2 * PG && MLKR_EXP != 20) {  // pass-0 job's conv taps (every WI)
      const int hu = lid >= 320 ? 1 : 0, cl = lid - 320 * hu;
      const int chj = chan_of(g + PG * hu, cl);
#pragma unroll
      for (int r = 0; r < MAXR; ++r) {
        cx0[r] = cx1[r] = cx2[r] = 0.f;
        if (r < R) {
          const uint16_t* cs = P.conv_state + (static_cast<size_t>(P.state_idx[r]) * CONVD + chj) * 3;
          cx0[r] = bf2f(cs[0]);
          cx1[r] = bf2f(cs[1]);
          cx2[r] = bf2f(cs[2]);
        }
      }
    } else
      load_c(g);
    grid_wait(c, tg, 3, scr);

    // ================= C: all R rows at once. Prologue (one WG phase, ONE barrier): conv1d update + silu for
    // every row (WI lid < 320 = one channel), per-row q/k sums of squares, per-row beta / decay (SG 20 + r).
    // Recurrence: barrier-free, every SG its own row and 16 v columns, lane = one v row's 128-k state.
    if constexpr (NWG == 2 * PG && MLKR_EXP != 20) {
      // both units at once. Prologue: pass 0 = jobs 0..511 (SG 0-19: unit 0 channels, SG 20-31: unit 1
      // channels 0..191), pass 1 = jobs 512..639 (SG 0-7: unit 1 channels 192..319); SG 8 + i (i < 2R) computes
      // beta / decay of (unit i / R, row i % R). Per unit: q/k/v at S_P | S_P2, sums of squares at M_RED |
      // M_RED2, beta / decay at M_MISC | M_GATE. Then one recurrence over the 2 x R x 64 tasks.
      float cy0[MAXR], cy1[MAXR], cy2[MAXR];
      if (lid < 128) {
        const int chj = chan_of(g + PG, 192 + lid);
#pragma unroll
        for (int r = 0; r < MAXR; ++r) {
          cy0[r] = cy1[r] = cy2[r] = 0.f;
          if (r < R) {
            const uint16_t* cs = P.conv_state + (static_cast<size_t>(P.state_idx[r]) * CONVD + chj) * 3;
            cy0[r] = bf2f(cs[0]);
            cy1[r] = bf2f(cs[1]);
            cy2[r] = bf2f(cs[2]);
          }
        }
      }
      auto conv_job = [&](int j, const float* x0, const float* x1, const float* x2) {
        const int hu = j >= 320 ? 1 : 0, cl = j - 320 * hu, u = g + PG * hu;
        const int chj = chan_of(u, cl);
        const uint32_t t01 = *reinterpret_cast<const uint32_t*>(P.conv_w + chj * 4);
        const uint32_t t23 = *reinterpret_cast<const uint32_t*>(P.conv_w + chj * 4 + 2);
        const float w0 = bflo(t01), w1 = bfhi(t01), w2 = bflo(t23), w3 = bfhi(t23);
        LP<float> qS = slm + (hu ? C_QKV1 : C_QKV0), kS = qS + MAXR * 128, vS = qS + 2 * MAXR * 128;
        const int mred = hu ? M_RED2 : M_RED;
#pragma unroll
        for (int r = 0; r < MAXR; ++r) {
          if (r < R) {
            const float x = scr[OFF_QKVZ + r * NQKVZ + chj];
            float acc = x0[r] * w0;
            acc = sycl::fma(x1[r], w1, acc);
            acc = sycl::fma(x2[r], w2, acc);
            acc = sycl::fma(x, w3, acc);
            const float y = bf(silu(acc));
            if (cl >= 256) {
              uint16_t* cs = P.conv_state + (static_cast<size_t>(P.state_idx[r]) * CONVD + chj) * 3;
              cs[0] = static_cast<uint16_t>(bfbits(x1[r]));
              cs[1] = static_cast<uint16_t>(bfbits(x2[r]));
              cs[2] = static_cast<uint16_t>(bfbits(x));
              vS[r * 64 + cl - 256] = y;
            } else {
              if ((u & 3) == 0) {
                uint16_t* sq = reinterpret_cast<uint16_t*>(scr + OFF_CQK) + ((((u >> 2)) * MAXR + r) * 256 + cl) * 4;
                sq[0] = static_cast<uint16_t>(bfbits(x1[r]));
                sq[1] = static_cast<uint16_t>(bfbits(x2[r]));
                sq[2] = static_cast<uint16_t>(bfbits(x));
              }
              if (cl < 128)
                qS[r * 128 + cl] = y;
              else
                kS[r * 128 + cl - 128] = y;
            }
            const float ssq = sg_sum(c, y * y);
            if (lane == 0) slm[mred + r * 32 + (cl >> 4)] = ssq;
          }
        }
      };
      conv_job(lid, cx0, cx1, cx2);
      if (lid < 128) {
        conv_job(512 + lid, cy0, cy1, cy2);
      } else if (sgid >= 8) {
        // SG 8 + i, i < 2R: beta / decay of (unit i / R, row i % R); the 16-row build loops (2R > 24 SGs)
        auto beta_decay = [&](const int i) {
        const int hu = i / R, r = i - hu * R, u = g + PG * hu, vhu = u >> 1;
        const float osc = 256.f * slm[M_SX + r];
        const float tb =
            scr[OFF_BAP + (lane * MAXR + r) * 32 + vhu] + scr[OFF_BAP + ((lane + 16) * MAXR + r) * 32 + vhu];
        const float ta = scr[OFF_BAP + (lane * MAXR + r) * 32 + NVH + vhu] +
                         scr[OFF_BAP + ((lane + 16) * MAXR + r) * 32 + NVH + vhu];
        const float sb = sg_sum(c, tb), sa = sg_sum(c, ta);
        if (lane == 0) {
          const float beta = sigm(bf(sb * osc * P.ba_s[vhu]));
          const float xa = bf(sa * osc * P.ba_s[NVH + vhu]) + bf2f(P.dt_bias[vhu]);
          const float sp = xa > 20.f ? xa : sycl::log1p(sycl::exp(xa));
          const int mm = hu ? M_GATE : M_MISC;
          slm[mm + r] = beta;
          slm[mm + MAXR + r] = sycl::exp(-sycl::exp(P.A_log[vhu]) * sp);
        }
        };
        if constexpr (MAXR > TR) {
          for (int i = sgid - 8; i < 2 * R; i += NSG - 8)
            beta_decay(i);
        } else if (sgid - 8 < 2 * R) {
          beta_decay(sgid - 8);
        }
      }
      bar(c);
      prof_stamp(c, scr, 40);
      {  // recurrence: task t = (unit t / 64R, row, v row) over 2 x R x 64; SG s takes s, s + 32, ... in batches of 8
        constexpr int CB = 8;
        const int npu = R * 64, ntask = 2 * npu;
        for (int t0 = sgid; t0 < ntask; t0 += NSG * CB) {
          float sv[CB][8];
          float* srow[CB];
#pragma unroll
          for (int b = 0; b < CB; ++b) {
            const int t = t0 + NSG * b;
            const int hu = t >= npu ? 1 : 0, tt = t - npu * hu;
            const int r = t < ntask ? tt >> 6 : 0, v = tt & 63, u = g + PG * hu;
            srow[b] = P.ssm_state + (static_cast<size_t>(P.state_idx[r]) * NVH + (u >> 1)) * HD * HD +
                      static_cast<size_t>((u & 1) * 64 + v) * HD + lane;
            if (t < ntask) {
#pragma unroll
              for (int j = 0; j < 8; ++j)
                sv[b][j] = srow[b][16 * j];
            }
          }
#pragma unroll
          for (int b = 0; b < CB; ++b) {
            const int t = t0 + NSG * b;
            if (t < ntask) {  // sub-group uniform
              const int hu = t >= npu ? 1 : 0, tt = t - npu * hu;
              const int r = tt >> 6, v = tt & 63, u = g + PG * hu;
              LP<float> qS = slm + (hu ? C_QKV1 : C_QKV0), kS = qS + MAXR * 128, vS = qS + 2 * MAXR * 128;
              const int mred = hu ? M_RED2 : M_RED, mm = hu ? M_GATE : M_MISC;
              float qss = 0.f, kss = 0.f;
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                qss += slm[mred + r * 32 + j];
                kss += slm[mred + r * 32 + 8 + j];
              }
              const float qr = sycl::rsqrt(qss + EPS) * 0.08838834764831845f;
              const float kr = sycl::rsqrt(kss + EPS);
              const float beta = slm[mm + r], decay = slm[mm + MAXR + r];
              const float vv = vS[r * 64 + v];
              float kq[8], qq[8];
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                kq[j] = kS[r * 128 + lane + 16 * j] * kr;
                qq[j] = qS[r * 128 + lane + 16 * j] * qr;
              }
              float p0 = sv[b][0] * kq[0], p1 = sv[b][1] * kq[1];
#pragma unroll
              for (int j = 2; j < 8; j += 2) {
                p0 = sycl::fma(sv[b][j], kq[j], p0);
                p1 = sycl::fma(sv[b][j + 1], kq[j + 1], p1);
              }
              const float ro = sg_sum(c, p0 + p1);
              const float delta = beta * (vv - decay * ro);
              float o0 = 0.f, o1 = 0.f;
#pragma unroll
              for (int j = 0; j < 8; j += 2) {
                const float n0 = sycl::fma(delta, kq[j], decay * sv[b][j]);
                const float n1 = sycl::fma(delta, kq[j + 1], decay * sv[b][j + 1]);
                o0 = sycl::fma(n0, qq[j], o0);
                o1 = sycl::fma(n1, qq[j + 1], o1);
                srow[b][16 * j] = n0;
                srow[b][16 * (j + 1)] = n1;
              }
              const float o = sg_sum(c, o0 + o1);
              if (lane == 0) scr[OFF_CORE + r * H + (u >> 1) * HD + (u & 1) * 64 + v] = bf(o);
            }
          }
        }
      }
      prof_stamp(c, scr, 41);
    } else
    for (int u = g; u < NWG; u += PG) {
      if (u != g) {
        bar(c);
        load_c(u);
      }
      float cw0 = 0.f, cw1 = 0.f, cw2 = 0.f, cw3 = 0.f;
      if (lid < 320) {
        const uint32_t t01 = *reinterpret_cast<const uint32_t*>(P.conv_w + ch * 4);
        const uint32_t t23 = *reinterpret_cast<const uint32_t*>(P.conv_w + ch * 4 + 2);
        cw0 = bflo(t01);
        cw1 = bfhi(t01);
        cw2 = bflo(t23);
        cw3 = bfhi(t23);
      }
      LP<float> qS = slm + S_P, kS = slm + S_P + MAXR * 128,
                vS = slm + S_P + 2 * MAXR * 128;  // [8][128] [8][128] [8][64]
      if (lid < 320) {
#pragma unroll
        for (int r = 0; r < MAXR; ++r) {
          if (r < R) {
            const float x = scr[OFF_QKVZ + r * NQKVZ + ch];
            float acc = cx0[r] * cw0;
            acc = sycl::fma(cx1[r], cw1, acc);
            acc = sycl::fma(cx2[r], cw2, acc);
            acc = sycl::fma(x, cw3, acc);
            const float y = bf(silu(acc));
            if (lid >= 256) {
              uint16_t* cs = P.conv_state + (static_cast<size_t>(P.state_idx[r]) * CONVD + ch) * 3;
              cs[0] = static_cast<uint16_t>(bfbits(cx1[r]));
              cs[1] = static_cast<uint16_t>(bfbits(cx2[r]));
              cs[2] = static_cast<uint16_t>(bfbits(x));
              vS[r * 64 + lid - 256] = y;
            } else {
              if ((u & 3) == 0) {
                uint16_t* sq = reinterpret_cast<uint16_t*>(scr + OFF_CQK) + ((kh * MAXR + r) * 256 + lid) * 4;
                sq[0] = static_cast<uint16_t>(bfbits(cx1[r]));
                sq[1] = static_cast<uint16_t>(bfbits(cx2[r]));
                sq[2] = static_cast<uint16_t>(bfbits(x));
              }
              if (lid < 128)
                qS[r * 128 + lid] = y;
              else
                kS[r * 128 + lid - 128] = y;
            }
            const float ssq = sg_sum(c, y * y);
            if (lane == 0) slm[M_RED + r * 32 + sgid] = ssq;
          }
        }
      } else if (sgid >= 20 && sgid - 20 < R) {
        const int r = sgid - 20;
        const float osc = 256.f * slm[M_SX + r];
        const float tb = scr[OFF_BAP + (lane * MAXR + r) * 32 + vh] + scr[OFF_BAP + ((lane + 16) * MAXR + r) * 32 + vh];
        const float ta =
            scr[OFF_BAP + (lane * MAXR + r) * 32 + NVH + vh] + scr[OFF_BAP + ((lane + 16) * MAXR + r) * 32 + NVH + vh];
        const float sb = sg_sum(c, tb), sa = sg_sum(c, ta);
        if (lane == 0) {
          const float beta = sigm(bf(sb * osc * cbs));
          const float xa = bf(sa * osc * cas) + cdt;
          const float sp = xa > 20.f ? xa : sycl::log1p(sycl::exp(xa));
          slm[M_MISC + r] = beta;
          slm[M_MISC + MAXR + r] = sycl::exp(-sycl::exp(calog) * sp);
        }
      }
      bar(c);
      prof_stamp(c, scr, u == g ? 40 : 42);
      // Recurrence of unit u, all 32 SGs: task t = (row t/64, v row t%64) of the R x 64; SG s takes tasks
      // s, s + 32, ... in batches of 8 (all loads of a batch issued first). Lane l holds k = l + 16 j of the
      // task's state row (8 accesses of one whole 64-B line each: no partial-line writes); S.k and S'.q are
      // sub-group sums. The updated row is written back at once. Few registers for any R.
      {
        constexpr int CB = 8;
        const int ntask = R * 64;
        for (int t0 = sgid; t0 < ntask; t0 += NSG * CB) {
          float sv[CB][8];
          float* srow[CB];
#pragma unroll
          for (int b = 0; b < CB; ++b) {
            const int t = t0 + NSG * b;
            const int r = t < ntask ? t >> 6 : 0, v = t & 63;
            srow[b] = P.ssm_state + (static_cast<size_t>(P.state_idx[r]) * NVH + vh) * HD * HD +
                      static_cast<size_t>(half * 64 + v) * HD + lane;
            if (t < ntask) {  // lane l holds k = l + 16 j: every access is one whole 64-B line
#pragma unroll
              for (int j = 0; j < 8; ++j)
                sv[b][j] = srow[b][16 * j];
            }
          }
#pragma unroll
          for (int b = 0; b < CB; ++b) {
            const int t = t0 + NSG * b;
            if (t < ntask) {  // sub-group uniform
              const int r = t >> 6, v = t & 63;
              float qss = 0.f, kss = 0.f;
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                qss += slm[M_RED + r * 32 + j];
                kss += slm[M_RED + r * 32 + 8 + j];
              }
              const float qr = sycl::rsqrt(qss + EPS) * 0.08838834764831845f;
              const float kr = sycl::rsqrt(kss + EPS);
              const float beta = slm[M_MISC + r], decay = slm[M_MISC + MAXR + r];
              const float vv = vS[r * 64 + v];
              float kq[8], qq[8];
#pragma unroll
              for (int j = 0; j < 8; ++j) {
                kq[j] = kS[r * 128 + lane + 16 * j] * kr;
                qq[j] = qS[r * 128 + lane + 16 * j] * qr;
              }
              float p0 = sv[b][0] * kq[0], p1 = sv[b][1] * kq[1];
#pragma unroll
              for (int j = 2; j < 8; j += 2) {
                p0 = sycl::fma(sv[b][j], kq[j], p0);
                p1 = sycl::fma(sv[b][j + 1], kq[j + 1], p1);
              }
              const float ro = sg_sum(c, p0 + p1);
              const float delta = beta * (vv - decay * ro);
              float o0 = 0.f, o1 = 0.f;
#pragma unroll
              for (int j = 0; j < 8; j += 2) {
                const float n0 = sycl::fma(delta, kq[j], decay * sv[b][j]);
                const float n1 = sycl::fma(delta, kq[j + 1], decay * sv[b][j + 1]);
                o0 = sycl::fma(n0, qq[j], o0);
                o1 = sycl::fma(n1, qq[j + 1], o1);
                srow[b][16 * j] = n0;
                srow[b][16 * (j + 1)] = n1;
              }
              const float o = sg_sum(c, o0 + o1);
              if (lane == 0) scr[OFF_CORE + r * H + vh * HD + half * 64 + v] = bf(o);
            }
          }
        }
      }
      prof_stamp(c, scr, u == g ? 41 : 43);
    }
    tg = grid_arrive(c);
    // store-after-signal (last unit): the updated state is read by nobody in this launch, so its write-back is
    // issued after the C -> D arrive (whose release fence would otherwise wait for 4-8 MB of stores) and drains
    // under the D wait / out_proj. First half of the state, then D's weight preload, then the second half
    // (keeps the live registers at ~128 + 64 and puts the D weights ahead of half the stores).
    // preload D: out_proj tiles, both units at once: SG half dhu = sgid >> 4 -> unit g + PG*dhu, n-tile sgid & 3,
    // K slice (sgid >> 2) & 3 of 512 bytes = 16 chunks; the first 8 here, the second 8 at the start of D
    const int otile = sgid & 3, oks = (sgid >> 2) & 3, dhu = sgid >> 4;
    const bool dval = g + PG * dhu < NWG;
    const int dn0 = 64 * (dval ? g + PG * dhu : g) + 16 * otile;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      bt[i] = ldT(P.out_w, H, H, (512 * oks + 32 * i) / 4, dn0);
    UInt8v dbt2[8];  // second half of the out_proj K slice, in flight under the D wait
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dbt2[i] = ldT(P.out_w, H, H, (512 * oks + 256 + 32 * i) / 4, dn0);
    const uint32_t dn01 = *reinterpret_cast<const uint32_t*>(P.norm_w + (lid * 4) % HD);
    const uint32_t dn23 = *reinterpret_cast<const uint32_t*>(P.norm_w + (lid * 4) % HD + 2);
    grid_wait(c, tg, 4, scr);

    // ================= D: gated rmsnorm (per row, per v head) + per-row quant + out_proj + AR #1, then E1
    for (int u = g; u < NWG; u += PG) {
      if ((u & 3) == 0 && lid < 256) {
        gdn_own(u);
        const uint16_t* sst = reinterpret_cast<const uint16_t*>(scr + OFF_CQK);
        for (int r = 0; r < R; ++r) {
          uint16_t* cs = P.conv_state + (static_cast<size_t>(P.state_idx[r]) * CONVD + ch) * 3;
          const uint16_t* sv = sst + ((kh * MAXR + r) * 256 + lid) * 4;
          cs[0] = sv[0];
          cs[1] = sv[1];
          cs[2] = sv[2];
        }
      }
    }
    {
      const int nun = g + PG < NWG ? 2 : 1;
      if constexpr (MAXR > TR) {
        // 16-row build: per row tile, gated rmsnorm + quant into the tile's A; then the register-resident
        // out_proj tiles feed both tiles (dpas_fp8_2), partials of tile 1 at S_P2
        const float nw[4] = {bflo(dn01), bfhi(dn01), bflo(dn23), bfhi(dn23)};
        auto dtile = [&](const int t0, const int Rt) {
          float x[TR][4];
          float cvr[TR][4];
#pragma unroll
          for (int r = 0; r < TR; ++r) {
            float ss = 0.f;
            if (r < Rt) {
              const f32x4 cv = *reinterpret_cast<const f32x4*>(scr + OFF_CORE + (t0 + r) * H + lid * 4);
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                cvr[r][i] = cv[i];
                ss = sycl::fma(cv[i], cv[i], ss);
              }
            } else {
#pragma unroll
              for (int i = 0; i < 4; ++i)
                cvr[r][i] = 0.f;
            }
            ss = sg_sum(c, ss);
            if (lane == 0) slm[M_RED + r * 32 + sgid] = ss;
          }
          bar(c);
#pragma unroll
          for (int r = 0; r < TR; ++r) {
            if (r < Rt) {
              const float tot = slm[M_RED + r * 32 + (sgid & ~1)] + slm[M_RED + r * 32 + (sgid | 1)];
              const float rs = sycl::rsqrt(tot * (1.f / HD) + EPS);
              const f32x4 zv =
                  *reinterpret_cast<const f32x4*>(scr + OFF_QKVZ + (t0 + r) * NQKVZ + CONVD + lid * 4);
#pragma unroll
              for (int i = 0; i < 4; ++i)
                x[r][i] = bf((cvr[r][i] * rs * nw[i]) * sigm(zv[i]));
            } else {
#pragma unroll
              for (int i = 0; i < 4; ++i)
                x[r][i] = 0.f;
            }
          }
          bar(c);
          quant_pack_tile(c, Rt, x, slm + M_SX2, t0);
        };
        dtile(0, sycl::min(R, TR));
        dtile(TR, R - TR);  // the 16-row build runs 9..16 rows
        LP<uint32_t> sA1 = sA + S_A_TILE;
        F8v acc = 0.f, acc1 = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ca = 16 * oks + i;
          dpas_fp8_2(acc, acc1, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), lda(sA1, 2 * ca, lane),
                     lda(sA1, 2 * ca + 1, lane), bt[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ca = 16 * oks + 8 + i;
          dpas_fp8_2(acc, acc1, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), lda(sA1, 2 * ca, lane),
                     lda(sA1, 2 * ca + 1, lane), dbt2[i]);
        }
        put_part(slm, sgid, lane, acc);
        put_part_at(slm, S_P2, sgid, lane, acc1);
        bar(c);
        if (sgid < 4 * nun) {  // (unit rh, n-tile t): sum of the 4 K-slice partials, both row tiles
          const int rh = sgid >> 2, t = sgid & 3;
          const float dsc = P.out_s[64 * (g + PG * rh) + 16 * t + lane];
          const int src = rh ? M_SRC2 : M_SRC;
#pragma unroll
          for (int r = 0; r < TR; ++r) {
            float v = get_part(slm, 16 * rh + t, r, lane);
            float v1 = get_part_at(slm, S_P2, 16 * rh + t, r, lane);
#pragma unroll
            for (int k = 1; k < 4; ++k) {
              v += get_part(slm, 16 * rh + 4 * k + t, r, lane);
              v1 += get_part_at(slm, S_P2, 16 * rh + 4 * k + t, r, lane);
            }
            slm[src + r * 64 + 16 * t + lane] = bf(v * 256.f * slm[M_SX2 + r] * dsc);
            slm[src + (TR + r) * 64 + 16 * t + lane] = bf(v1 * 256.f * slm[M_SX2 + TR + r] * dsc);
          }
        }
        bar(c);
        allreduce_units(
            c, P, R, 0, nun, g, 101,
            [&](int hu, int l) {
              return reinterpret_cast<const uint8_t*>(P.mhc_down + 256 * (g + PG * hu)) +
                     static_cast<size_t>(l >> 3) * (HH * 2) + (l & 7) * 64;
            },
            256 * 8);
      } else {
      float x[MAXR][4];
      float cvr[MAXR][4];
#pragma unroll
      for (int r = 0; r < MAXR; ++r) {
        float ss = 0.f;
        if (r < R) {
          const f32x4 cv = *reinterpret_cast<const f32x4*>(scr + OFF_CORE + r * H + lid * 4);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            cvr[r][i] = cv[i];
            ss = sycl::fma(cv[i], cv[i], ss);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i)
            cvr[r][i] = 0.f;
        }
        ss = sg_sum(c, ss);
        if (lane == 0) slm[M_RED + r * 32 + sgid] = ss;
      }
      bar(c);
      const float nw[4] = {bflo(dn01), bfhi(dn01), bflo(dn23), bfhi(dn23)};
#pragma unroll
      for (int r = 0; r < MAXR; ++r) {
        if (r < R) {
          const float tot = slm[M_RED + r * 32 + (sgid & ~1)] + slm[M_RED + r * 32 + (sgid | 1)];
          const float rs = sycl::rsqrt(tot * (1.f / HD) + EPS);
          const f32x4 zv = *reinterpret_cast<const f32x4*>(scr + OFF_QKVZ + r * NQKVZ + CONVD + lid * 4);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            x[r][i] = bf((cvr[r][i] * rs * nw[i]) * sigm(zv[i]));
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i)
            x[r][i] = 0.f;
        }
      }
      bar(c);
      quant_pack_regs(c, R, x, slm + M_SX2);  // the A pack does not depend on the unit: once
      static_assert(NWG <= 2 * PG, "at most 2 units per WG (one AR round)");
      {
        F8v acc = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ca = 16 * oks + i;
          dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), bt[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ca = 16 * oks + 8 + i;
          dpas_fp8(acc, lda(sA, 2 * ca, lane), lda(sA, 2 * ca + 1, lane), dbt2[i]);
        }
        put_part(slm, sgid, lane, acc);
        bar(c);
        if (sgid < 4 * nun) {  // (unit rh, n-tile t): sum of the 4 K-slice partials
          const int rh = sgid >> 2, t = sgid & 3;
          const float dsc = P.out_s[64 * (g + PG * rh) + 16 * t + lane];
          const int src = rh ? M_SRC2 : M_SRC;
#pragma unroll
          for (int r = 0; r < MAXR; ++r) {
            float v = get_part(slm, 16 * rh + t, r, lane);
#pragma unroll
            for (int k = 1; k < 4; ++k)
              v += get_part(slm, 16 * rh + 4 * k + t, r, lane);
            slm[src + r * 64 + 16 * t + lane] = bf(v * 256.f * slm[M_SX2 + r] * dsc);
          }
        }
      }
      bar(c);
      // AR #1 (both units); every WI L2-prefetches the units' mlp-HC DOWN K slabs (256 rows x 512 B, pitch 16 KB)
      allreduce_units(
          c, P, R, 0, nun, g, 101,
          [&](int hu, int l) {
            return reinterpret_cast<const uint8_t*>(P.mhc_down + 256 * (g + PG * hu)) +
                   static_cast<size_t>(l >> 3) * (HH * 2) + (l & 7) * 64;
          },
          MLKR_EXP == 12 ? 0 : 256 * 8);
      }

      // ================= E1: attn HC combine (owned cols) -> res1
      if (lid < 4 * R) {
        const int r = lid >> 2, s = lid & 3;
        float lv[NWG];
#pragma unroll
        for (int j = 0; j < NWG; ++j)
          lv[j] = scr[OFF_INJ1 + (j * MAXR + r) * 4 + s];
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
          const int u = g + PG * hu, dst = hu ? M_DST2 : M_DST;
          for (int r = 0; r < R; ++r) {
            const float h = bf2f(P.hidden[r * HH + s * H + 64 * u + cc]);
            scr[OFF_RES1 + r * HH + s * H + 64 * u + cc] = bf(h + slm[dst + r * 64 + cc] * slm[M_GATE + r * 4 + s]);
          }
        }
      }
    }
    tg = grid_arrive(c);
    if constexpr (NWG == 2 * PG && MLKR_EXP != 15 && MLKR_EXP != 18)
      hc_down_load2(c, P.mhc_down, bt, nullptr);
    else
      hc_down_load(c, P.mhc_down, bt);
#pragma unroll
    for (int s4 = 0; s4 < 4; ++s4)
      pf_rows(lid, P.mhc_up + static_cast<size_t>(s4 * H + 64 * g) * LR, 1, 64 * LR * 2, 0);
    pf_rows(lid, P.gate_w + 64 * g, NE, 128, H * 2);
    grid_wait(c, tg, 5, scr);

    // ================= E2: mlp HC norm + DOWN + inject partials
    if constexpr (NWG == 2 * PG && MLKR_EXP != 15 && MLKR_EXP != 18) {
      hc_down_stage2(
          c,
          R,
          [&](int r, int k) { return scr[OFF_RES1 + r * HH + k]; },
          P.mhc_norm,
          P.mhc_inj,
          bt,
          P.mhc_down,
          scr + OFF_DP2,
          scr + OFF_INJ2,
          scr,
          55);
    } else
    for (int u = g; u < NWG; u += PG) {
      Ctx cu = c;
      cu.g = u;
      if (u != g) {
        bar(c);
        hc_down_load(cu, P.mhc_down, bt);
      }
      hc_down_stage(
          cu,
          R,
          [&](int r, int k) { return scr[OFF_RES1 + r * HH + k]; },
          P.mhc_norm,
          P.mhc_inj,
          bt,
          scr + OFF_DP2,
          scr + OFF_INJ2);
    }
    tg = grid_arrive(c);
    if constexpr (NWG == 2 * PG && MLKR_EXP != 15 && MLKR_EXP != 19)
      hc_up_load2(c, P.mhc_up, bt, nullptr);
    else
      hc_up_load(c, P.mhc_up, bt);
    if (g >= 1 && g <= 8) {
      pf_rows(lid, P.sgu_w + static_cast<size_t>(32 * (g - 1)) * H, 1, 32 * H, 0);
      pf_rows(lid, P.sgu_w + static_cast<size_t>(256 + 32 * (g - 1)) * H, 1, 32 * H, 0);
    }
    pf_rows(lid, P.sd_w + static_cast<size_t>(64 * g) * SI, 1, 64 * SI, 0);
    UInt8v rt[4];
    auto load_rt = [&](int u) {
      const int t = sgid & 15, h = sgid >> 4;
#pragma unroll
      for (int i = 0; i < 2; ++i)
        rt[i] = ldT(P.gate_w, H * 2, NE, (64 * u + 16 * (2 * h + i)) / 2, 16 * t);
    };
    if constexpr (NWG == 2 * PG && MLKR_EXP != 15 && MLKR_EXP != 19) {  // SG (n-tile sgid & 15, unit sgid >> 4): the unit's 4 K chunks
      const int t = sgid & 15, u = g + PG * (sgid >> 4);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        rt[i] = ldT(P.gate_w, H * 2, NE, (64 * u + 16 * i) / 2, 16 * t);
    } else
      load_rt(g);
    grid_wait(c, tg, 6, scr);

    // ================= E3: mlp HC UP + mix -> mixed2, router partial over the owned 64 columns
    if constexpr (NWG == 2 * PG && MLKR_EXP != 15 && MLKR_EXP != 19) {
      hc_up_stage2<true>(
          c,
          R,
          [&](int r, int k) { return scr[OFF_RES1 + r * HH + k]; },
          scr + OFF_DP2,
          P.mhc_norm,
          bt,
          P.mhc_up,
          scr + OFF_MIX2,
          rt,
          scr + OFF_RPART);
    } else
    for (int u = g; u < NWG; u += PG) {
      Ctx cu = c;
      cu.g = u;
      if (u != g) {
        bar(c);
        hc_up_load(cu, P.mhc_up, bt);
        load_rt(u);
      }
      hc_up_stage<true>(
          cu,
          R,
          [&](int r, int k) { return scr[OFF_RES1 + r * HH + k]; },
          scr + OFF_DP2,
          P.mhc_norm,
          bt,
          scr + OFF_MIX2,
          rt,
          scr + OFF_RPART);
    }
    tg = grid_arrive(c);
    // preload F: shared gate_up task tiles (physical WG 1..8 own shared part p = g-1)
    const int ftile = sgid & 3, fks = sgid >> 2;
    const bool has_sh = g >= 1 && g <= 8;
    const int shp = g - 1;
    const int sh_n0 = ftile < 2 ? 32 * shp + 16 * ftile : 256 + 32 * shp + 16 * (ftile - 2);
    if (has_sh) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        bt[i] = ldT(P.sgu_w, H, 512, (256 * fks + 32 * i) / 4, sh_n0);
    }
    const uint32_t sgw0 = *reinterpret_cast<const uint32_t*>(P.sg_w + lid * 4);
    const uint32_t sgw1 = *reinterpret_cast<const uint32_t*>(P.sg_w + lid * 4 + 2);
    grid_wait(c, tg, 7, scr);
