// SPDX-License-Identifier: Apache-2.0

// UP [8192][256] bf16 for the WG's 64 hidden columns x 4 streams (256 rows = 16 tiles: tile tt = sgid / 2 ->
// rows (tt/4)*2048 + wg*64 + (tt%4)*16 + lane; K split in 2: k-blocks ks + 2 i, i < 8)
static inline void hc_up_load_d(sycl::nd_item<1>& it, int wg, const uint16_t* wup, v8u32 (&wv)[8]) {
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  const int tt = sgid / 2, ks = sgid % 2;
  const uint16_t* wr = wup + (size_t)((tt / 4) * HS + wg * 64 + (tt % 4) * 16 + lane) * LOWR + ks * 16;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    wv[i] = *reinterpret_cast<const v8u32*>(wr + i * 32);
}
// gate input g = silu(rbf(gp[0] + gp[1]) / 4) (bf16) of every row -> AK; sigmoid gate x normed own columns, mean
// of the 4 streams -> mixout[r][wg*64 + c] (bf16) and S[S_MID + 4096 + r*64 + c] (float of the bf16)
template <int MP, int NSLOT = 2>
static inline void
hc_up_d(sycl::nd_item<1>& it, int wg, int R, const float* gpart, v8u32 (&wv)[8], float* S, uint16_t* mixout) {
  const int lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  uint16_t* AK = reinterpret_cast<uint16_t*>(S + S_BIG);  // [256][MP] bf16
  float* PP = S + S_BIG + 2048;                           // [32][MP][16]
  if (lid < LOWR) {
    uint16_t v[MP];
#pragma unroll
    for (int r = 0; r < MP; ++r) {
      v[r] = 0;
      if (r < R) {
        float gs = gpart[r * 256 + lid];
#pragma unroll
        for (int j = 1; j < NSLOT; ++j)
          gs += gpart[(j * MR + r) * 256 + lid];
        const float d = rbf(gs);
        v[r] = f2bf(silu(d / (float)HC));
      }
    }
    st_ak<MP>(AK, lid, v);
  }
  wg_bar(it);
  {
    const int ks = sgid % 2;
    typename DT<MP>::C acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int kb = ks + 2 * i;
      acc = mma_b<MP>(lda<MP>(AK + (kb * 16 + lane) * MP), bnat(wv[i]), acc);
    }
#pragma unroll
    for (int m = 0; m < MP; ++m)
      PP[(sgid * MP + m) * 16 + lane] = acc[m];
  }
  wg_bar(it);
  for (int idx = lid; idx < R * 256; idx += WGS) {
    const int r = idx / 256, j = idx % 256;
    const int t2 = j / 16, n = j % 16;
    const float acc = PP[((2 * t2) * MP + r) * 16 + n] + PP[((2 * t2 + 1) * MP + r) * 16 + n];
    S[S_MID + 2048 + r * 256 + j] = sigm(rbf(acc)) * S[S_NW + r * 256 + j];
  }
  wg_bar(it);
  for (int idx = lid; idx < R * 64; idx += WGS) {
    const int r = idx / 64, c = idx % 64;
    const float* pp = S + S_MID + 2048 + r * 256 + c;
    const float t = pp[0] + pp[64] + pp[128] + pp[192];
    const uint16_t m = f2bf(t * 0.25f);
    S[S_MID + 4096 + r * 64 + c] = bf2f(m);
    mixout[r * HS + wg * 64 + c] = m;
  }
  wg_bar(it);
}

// Two-unit UP (NWG == 2 PG): SG half hu = sgid >> 4 takes unit u = pwg + PG hu, n-tile t = sgid & 15 (stream
// t >> 2, columns u*64 + (t & 3)*16 + lane) over the full K = 256 (first 8 k-blocks in wv from hc_up_load2_d).
// The gate input (sum of the NSLOT DOWN partial slots) is unit-independent and built once.
// Outputs as hc_up_d for both units; the mixed float copies at S[S_MID + 4096 + hu*64*MR + r*64 + c].
static inline void hc_up_load2_d(sycl::nd_item<1>& it, int pwg, const uint16_t* wup, v8u32 (&wv)[8]) {
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  const int u = pwg + PG * (sgid >> 4), t = sgid & 15;
  const uint16_t* wr = wup + (size_t)((t >> 2) * HS + u * 64 + (t & 3) * 16 + lane) * LOWR;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    wv[i] = *reinterpret_cast<const v8u32*>(wr + i * 16);
}
template <int MP, int NSLOT>
static inline void hc_up2_d(
    sycl::nd_item<1>& it,
    const int* SI,
    int R,
    const uint16_t* src0,
    const uint16_t* wn0,
    const float* gpart0,
    const uint16_t* wup0,
    const v8u32 (&wv)[8],
    float* S0,
    uint16_t* mixout0) {
  const int z = SI[I_ZERO];
  float* S = S0 + z;
  const uint16_t *src = src0 + z, *wn = wn0 + z, *wup = wup0 + z;
  const float* gpart = gpart0 + z;
  uint16_t* mixout = mixout0 + z;
  const int pwg = SI[I_PWG];
  const int lid = it.get_local_linear_id();
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  uint16_t* AK = reinterpret_cast<uint16_t*>(S + S_BIG);  // [256][MP] bf16
  float* UPS = S + S_BIG + 4096;                          // [2][MR][256] gate x normed
#pragma unroll
  for (int rp = 0; rp < MP; rp += 8) {  // gate input: WI (row rp + lid / 64, k 4 (lid % 64) .. +3)
    const int r = rp + (lid >> 6), n0 = 4 * (lid & 63);
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    if (r < R) {
#pragma unroll
      for (int j = 0; j < NSLOT; ++j) {
        const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(gpart + (j * MR + r) * 256 + n0);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          a[i] = j == 0 ? v[i] : a[i] + v[i];
      }
    }
    if (r < MP) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        AK[(n0 + i) * MP + r] = r < R ? f2bf(silu(rbf(a[i]) / (float)HC)) : (uint16_t)0;
    }
  }
  wg_bar(it);
  {
    const int hu = sgid >> 4, t = sgid & 15;
    typename DT<MP>::C acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc = mma_b<MP>(lda<MP>(AK + (i * 16 + lane) * MP), bnat(wv[i]), acc);
    v8u32 w2[8];
    const uint16_t* wr = wup + (size_t)((t >> 2) * HS + (pwg + PG * hu) * 64 + (t & 3) * 16 + lane) * LOWR;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      w2[i] = *reinterpret_cast<const v8u32*>(wr + (8 + i) * 16);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc = mma_b<MP>(lda<MP>(AK + ((8 + i) * 16 + lane) * MP), bnat(w2[i]), acc);
    const int s = t >> 2, c = (t & 3) * 16 + lane, k = s * HS + (pwg + PG * hu) * 64 + c;
    const float w1 = 1.0f + bf2f(wn[k]);
#pragma unroll
    for (int m = 0; m < MP; ++m) {
      if (m < R) {
        const float nv = bf2f(f2bf((bf2f(src[(size_t)m * HCN + k]) * S[S_SM + SM_RSTD + m * 4 + s]) * w1));
        UPS[(hu * MR + m) * 256 + s * 64 + c] = sigm(rbf(acc[m])) * nv;
      }
    }
  }
  wg_bar(it);
  for (int idx = lid; idx < 2 * R * 64; idx += WGS) {
    const int hu = idx / (R * 64), q = idx - hu * R * 64, r = q / 64, c = q % 64;
    const float* pp = UPS + (hu * MR + r) * 256 + c;
    const float t = pp[0] + pp[64] + pp[128] + pp[192];
    const uint16_t m = f2bf(t * 0.25f);
    S[S_MID + 4096 + hu * (MR * 64) + r * 64 + c] = bf2f(m);
    mixout[r * HS + (pwg + PG * hu) * 64 + c] = m;
  }
  wg_bar(it);
}

// ============================================================================
template <int MP>
static void layer_kernel(sycl::nd_item<1> it, const Ptrs P, float* S, int* SI) {
  const int lid = it.get_local_linear_id();
  const int pwg = it.get_group(0);  // physical WG; `wg` below is the logical unit of the stage's unit loop
  auto sg = it.get_sub_group();
  const int sgid = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  const int R = P.rows;
  constexpr int MPT = MP > TR ? TR : MP;  // DPAS repeat of the stages that run 16 rows as 8-row tiles (K, L)
  uint8_t* scr = P.scratch;
  uint32_t* ctrl = reinterpret_cast<uint32_t*>(scr + OFF_CTRL);
  float* G1 = reinterpret_cast<float*>(scr + OFF_G1);
  float* INJ1 = reinterpret_cast<float*>(scr + OFF_INJ1);
  uint16_t* MIX1 = reinterpret_cast<uint16_t*>(scr + OFF_MIX1);
  float* PC = reinterpret_cast<float*>(scr + OFF_PC);
  float* XSC = reinterpret_cast<float*>(scr + OFF_XSC);
  uint16_t* QH = reinterpret_cast<uint16_t*>(scr + OFF_QH);
  uint16_t* IQ = reinterpret_cast<uint16_t*>(scr + OFF_IQ);
  float* PART = reinterpret_cast<float*>(scr + OFF_PART);
  uint16_t* ATT = reinterpret_cast<uint16_t*>(scr + OFF_ATT);
  uint16_t* RES2 = reinterpret_cast<uint16_t*>(scr + OFF_RES2);
  float* G2 = reinterpret_cast<float*>(scr + OFF_G2);
  float* INJ2 = reinterpret_cast<float*>(scr + OFF_INJ2);
  uint16_t* MIX2 = reinterpret_cast<uint16_t*>(scr + OFF_MIX2);
  float* RP = reinterpret_cast<float*>(scr + OFF_RP);
  float* SGP = reinterpret_cast<float*>(scr + OFF_SGP);
  uint16_t* ACT = reinterpret_cast<uint16_t*>(scr + OFF_ACT);
  uint16_t* SGU = reinterpret_cast<uint16_t*>(scr + OFF_SGU);
  int* HG = reinterpret_cast<int*>(scr + OFF_HG);
  float* SCb = reinterpret_cast<float*>(scr + OFF_SC);

  // ---- launch epoch (device counter advanced by the kernel itself) ----
  if (lid == 0) {
    const uint32_t prev = dev_atomic_u32(ctrl[CTL_LAUNCH]).fetch_add(arrive_inc(it));  // NWG per launch
    SI[I_MISC] = (int)((prev / (uint32_t)NWG) % 65535u + 1u);
    SI[I_ZERO] = 0;
    SI[I_PWG] = pwg;
  }
  sycl::group_barrier(it.get_group());
  fprof(it, ctrl, 0);
  const uint32_t tag = (uint32_t)SI[I_MISC];
  auto pos_of = [&](int r, int a) -> int64_t { return P.positions[(size_t)a * R + r]; };
  // C output of row r, combined projection row c ([index 0..639 | qkv 640..5247]): the 3 K-split partials
  // summed in a fixed order (same order on both ranks)
  auto pcv = [&](int r, int c) -> float {
    return PC[(size_t)r * CROWS_ + c] + PC[(size_t)(MR + r) * CROWS_ + c] + PC[(size_t)(2 * MR + r) * CROWS_ + c];
  };

  // ================= A: attn HC norm + DOWN =================
  constexpr bool HC2D0 = FR_NEW && NWG == 2 * PG && MLKR_EXP != 35 && MLKR_EXP != 36;
  constexpr bool HC2DA = HC2D0 && MLKR_EXP != 39;  // two-unit DOWN in A
  // two-unit DOWN in I: at MP 8 it spills 7 KB kernel-wide (measured slower than the unit loop there)
  constexpr bool HC2D = HC2D0 && MLKR_EXP != 38 && (MP <= 4 || MP == 16 || MLKR_EXP == 42);  // MP 16: SLM needs it
  constexpr bool HC2 = FR_NEW && NWG == 2 * PG && MLKR_EXP != 35 && MLKR_EXP != 37;  // two-unit UP (B, J)
  constexpr int NDS1 = HC2DA ? PG : 2;  // DOWN partial slots B sums
  constexpr int NDS = HC2D ? PG : 2;    // DOWN partial slots J sums
  {
    v8u32 wv[8];
    if constexpr (HC2DA) {
      hc_down_load2_d(it, pwg, P.a_down, wv);
      hc_down2_d<MP>(it, SI, R, P.hidden, P.a_hcn, P.a_inj, P.a_down, S, G1, INJ1, wv);
    } else
    for (int wg = pwg; wg < NWG; wg += PG) {
      if (wg != pwg) wg_bar(it);
      hc_down_load_d(it, wg, P.a_down, wv);
      hc_norm_down_d<MP>(it, wg, R, P.hidden, P.a_hcn, P.a_inj, S, G1, INJ1, wv);
    }
  }
  {
    v8u32 uw[8];
    const uint32_t tg = grid_arrive(it, ctrl);
    if constexpr (HC2)
      hc_up_load2_d(it, pwg, P.a_up, uw);
    else
      hc_up_load_d(it, pwg, P.a_up, uw);  // the first unit's UP rows in flight during the hand-off
    grid_wait(it, ctrl, tg, 1);
    // ================= B: attn HC UP + mix =================
    if constexpr (HC2)
      hc_up2_d<MP, NDS1>(it, SI, R, P.hidden, P.a_hcn, G1, P.a_up, uw, S, MIX1);
    else
    for (int wg = pwg; wg < NWG; wg += PG) {
      if (wg != pwg) {
        wg_bar(it);
        hc_up_load_d(it, wg, P.a_up, uw);
      }
      fill_snw(it, wg, R, P.hidden, P.a_hcn, S);
      hc_up_d<MP, NDS1>(it, wg, R, G1, uw, S, MIX1);
    }
  }
  // C (DPAS): 328 tiles of 16 rows of [index 0..639 | qkv 640..5247] x 3 K-splits = 984 tasks, task T = sgid*32 + wg
  // -> (tile T / 3, split T % 3); split ks streams the 32 B pairs ks + 3 i of its rows (interleaved K chunks)
  constexpr int CKS = 3;
  {
    const uint32_t tg = grid_arrive(it, ctrl);
    // C's first unit measured ~8 us slower than its second on the same bytes (first touch of the weight pages):
    // a few L2 prefetches per lane of both units' rows, issued while the WG waits for the hand-off anyway
    if constexpr (FR_NEW && MLKR_EXP == 45) {  // off: no gain in the non-PROF build (the gap was mostly stamp overhead)
      namespace syclex = sycl::ext::oneapi::experimental;
#pragma unroll
      for (int hu = 0; hu < NWG / PG; ++hu) {
        const int Tc = sgid * NWG + pwg + PG * hu;
        if (Tc < (CROWS_ / 16) * CKS) {
          const int cks = Tc % CKS, crow = (Tc / CKS) * 16 + lane;
          const uint8_t* cw = crow < IDX_N ? P.w_idx + (size_t)crow * HS : P.w_qkv + (size_t)(crow - IDX_N) * HS;
#pragma unroll
          for (int q = 0; q < 4; q += 2)
            syclex::prefetch((void*)(cw + (size_t)(pidx(cks, CKS, q) & ~1) * 32), 64,
                             syclex::properties{syclex::prefetch_hint_L2});
        }
      }
    }
    grid_wait(it, ctrl, tg, 2);
  }

  // ================= C: index + qkv projections (DPAS, W8A8 f16) ==========
  // (the first chunk is no longer preloaded across the hand-off: gemv_pairs rotates its register ring, and a
  // preloaded ring feeding a unit loop is the pattern that miscompiled in the linear rows kernel)
  {
    uint16_t* AK = reinterpret_cast<uint16_t*>(S + S_BIG);
    quant2048_ak<MP, false>(it, MIX1, R, S, AK, S_SM + SM_SC, nullptr);
    if (pwg == 0 && lid < R) XSC[lid] = S[S_SM + SM_SC + lid];
    fprof(it, ctrl, 26);
    for (int wg = pwg; wg < NWG; wg += PG) {
      const int Tc = sgid * NWG + wg;
      const bool cact = Tc < (CROWS_ / 16) * CKS;
      const int cks = Tc % CKS;
      const int crow = (cact ? Tc / CKS : 0) * 16 + lane;
      const uint8_t* cw = crow < IDX_N ? P.w_idx + (size_t)crow * HS : P.w_qkv + (size_t)(crow - IDX_N) * HS;
      const int cnp = cact ? 2 * ((32 - cks + CKS - 1) / CKS) : 0;  // whole 64 B quads ks + 3 j
      v8u32 cwa[4];
#pragma unroll
      for (int q = 0; q < 4; ++q)
        cwa[q] = *reinterpret_cast<const v8u32*>(cw + (size_t)pidx(cks, CKS, q) * 32);
      typename DT<MP>::C acc = 0.f;
      gemv_pairs<MP, false>(cw, cks, CKS, cnp, AK, cwa, acc, lane);
      if (cact) {
#pragma unroll
        for (int r = 0; r < MP; ++r)
          if (r < R) PC[(size_t)(cks * MR + r) * CROWS_ + crow] = acc[r];
      }
      if (wg == pwg) fprof(it, ctrl, 27);
    }
  }
  grid_sync(it, ctrl, 3);

  // ================= D: per-row head prep, KV store, indexer ring / compress =====
  for (int wg = pwg; wg < 4 * R; wg += PG) {  // WG-uniform trip count
    if (wg != pwg) wg_bar(it);
    // role rotated by the WG's iteration (wg / PG): every WG takes each role in turn (a fixed role per WG left the
    // compression role's WGs last); a bijection on (row, role) since PG % 4 == 0
    const int r = wg / 4, role = (wg + wg / PG) % 4;
    const float xsc = XSC[r];
    const int64_t p0 = pos_of(r, 0), p1 = pos_of(r, 1), p2 = pos_of(r, 2);
    auto posax = [&](int ax) -> int64_t { return ax == 0 ? p0 : (ax == 1 ? p1 : p2); };
    if (role == 0) {
      // q heads: thread (head lid/64, 4 dims)
      const int h = lid / 64, d0 = (lid % 64) * 4;
      float xv[4];
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int c = h * 512 + d0 + i;
        xv[i] = rbf(((pcv(r, IDX_N + c) * 256.0f) * xsc) * P.s_qkv[c]);
        ss += xv[i] * xv[i];
      }
      ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
      if (lane == 0) S[S_SM + sgid] = ss;
      wg_bar(it);
      {
        const float t = S[S_SM + h * 4] + S[S_SM + h * 4 + 1] + S[S_SM + h * 4 + 2] + S[S_SM + h * 4 + 3];
        const float rr = 1.0f / sycl::sqrt(t / (float)HD + EPS);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          S[S_BIG + h * HD + d0 + i] = rbf((xv[i] * rr) * (1.0f + bf2f(P.q_norm[d0 + i])));
      }
      wg_bar(it);
      sycl::vec<uint16_t, 4> qo;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = d0 + i;
        float c = 0.f, s = 0.f;
        if (d < 64) {
          const int ii = d & 31;
          const int64_t p = posax((int)P.axis_map[ii]);
          c = rbf(P.cossin[(size_t)p * 64 + ii]);
          s = rbf(P.cossin[(size_t)p * 64 + 32 + ii]);
        }
        qo[i] = f2bf(rope_bf(S, S_BIG + h * HD, d, c, s));
      }
      *reinterpret_cast<sycl::vec<uint16_t, 4>*>(QH + r * HS + h * HD + d0) = qo;
    } else if (role == 1) {
      const bool isk = lid < HD;
      const int d = isk ? lid : lid - HD;
      const float x = rbf(((pcv(r, IDX_N + 4096 + lid) * 256.0f) * xsc) * P.s_qkv[4096 + lid]);
      const float y = head_norm(it, x, HD, isk ? bf2f(P.k_norm[d]) : 0.f, S, isk);
      if (isk) S[S_BIG + d] = y;
      wg_bar(it);
      float val = x;
      if (isk) {
        float c = 0.f, s = 0.f;
        if (d < 64) {
          const int ii = d & 31;
          const int64_t p = posax((int)P.axis_map[ii]);
          c = rbf(P.cossin[(size_t)p * 64 + ii]);
          s = rbf(P.cossin[(size_t)p * 64 + 32 + ii]);
        }
        val = rope_bf(S, S_BIG, d, c, s);
      }
      val = fp4_rt(sg, val);
      const int64_t loc = P.out_loc[r];
      if (isk)
        P.k_cache[(size_t)loc * HD + d] = f2bf(val);
      else
        P.v_cache[(size_t)loc * HD + d] = f2bf(val);
    } else if (role == 2) {
      const int h = lid / ID, d = lid % ID;
      const float x = rbf(((pcv(r, lid) * 256.0f) * xsc) * P.s_idx[lid]);
      const float y = head_norm(it, x, ID, bf2f(P.iq_norm[d]), S, true);
      S[S_BIG + lid] = y;
      wg_bar(it);
      float c = 0.f, s = 0.f;
      if (d < 64) {
        const int ii = d & 31;
        const int64_t p = posax((int)P.axis_map[ii]);
        c = P.cossin[(size_t)p * 64 + ii];
        s = P.cossin[(size_t)p * 64 + 32 + ii];
      }
      IQ[r * 512 + lid] = f2bf(rope_idx(S, S_BIG + h * ID, d, c, s));
    } else {
      // pending ring write of this row's raw key, then compression of the row's group from the
      // post-store ring state (a slot written by any row this step takes that row's new key)
      const int ring = (int)P.ring_slots[r];
      const int wl = P.write_locs[r];
      auto newkey = [&](int rr, int d) -> float {
        return bf2f(f2bf(rbf(((pcv(rr, IH * ID + d) * 256.0f) * XSC[rr]) * P.s_idx[IH * ID + d])));
      };
      int gl[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        gl[j] = (int)P.group_locs[r * 4 + j];
      float pooled = 0.f;
      if (lid < ID) {
        P.key_state[(size_t)ring * ID + lid] = f2bf(newkey(r, lid));
        float t = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int src = -1;
          for (int rr = 0; rr < R; ++rr)
            src = ((int)P.ring_slots[rr] == gl[j]) ? rr : src;
          t += src >= 0 ? newkey(src, lid) : bf2f(P.key_state[(size_t)gl[j] * ID + lid]);
        }
        pooled = rbf(t * 0.25f);
      }
      if (lid < 3) P.rope_pos[(size_t)ring * 3 + lid] = posax(lid);
      const float y = head_norm(it, pooled, ID, lid < ID ? bf2f(P.ik_norm[lid]) : 0.f, S, lid < ID);
      if (lid < ID) S[S_BIG + lid] = y;
      wg_bar(it);
      if (lid < ID) {
        float c = 0.f, s = 0.f;
        if (lid < 64) {
          const int ii = lid & 31;
          const int ax = (int)P.axis_map[ii];
          int src = -1;
          for (int rr = 0; rr < R; ++rr)
            src = ((int)P.ring_slots[rr] == gl[0]) ? rr : src;
          const int64_t p = src >= 0 ? pos_of(src, ax) : P.rope_pos[(size_t)gl[0] * 3 + ax];
          c = P.cossin[(size_t)p * 64 + ii];
          s = P.cossin[(size_t)p * 64 + 32 + ii];
        }
        P.comp_k[(size_t)wl * ID + lid] = f2bf(rope_idx(S, S_BIG, lid, c, s));
      }
    }
  }
  grid_sync(it, ctrl, 4);

  // ================= E: compressed-key MQA scores (every WG: a 1/32 slice of every row) ======
  {
    int* HR = reinterpret_cast<int*>(S + S_MID);  // [row][256] per-row histograms of this unit
    for (int idx = lid; idx < R * 512; idx += WGS)
      S[S_BIG + idx] = bf2f(IQ[idx]);
    const float inv = 1.0f / sycl::sqrt((float)ID);
    for (int wg = pwg; wg < NWG; wg += PG) {
    if (wg != pwg) wg_bar(it);  // the previous unit's HG copy read HR
    for (int idx = lid; idx < R * 256; idx += WGS)
      HR[idx] = 0;
    // the unit's (row, block) items, flattened over the rows so every row's loads are in flight together (a row's
    // slice is short at short contexts): row r's blocks [b0_r, +cnt_r) are items [SI[r], SI[r] + cnt_r), b0_r at
    // SI[MR + r], the item count at SI[2 MR] (SI[0 .. 2 MR] is free until F)
    if (lid <= R) {
      int st = 0, b0 = 0;
      for (int q = 0; q <= lid && q < R; ++q) {
        const int len = sycl::min(P.dec_len[q], P.sc_cap);
        const int bpw = (len + NWG - 1) / NWG;
        b0 = wg * bpw;
        if (q < lid) st += sycl::max(0, sycl::min(len, b0 + bpw) - b0);
      }
      SI[lid == R ? 2 * MR : lid] = st;
      if (lid < R) SI[MR + lid] = b0;
    }
    wg_bar(it);
    const int T = SI[2 * MR];
    for (int jj = sgid; jj < T; jj += 8 * NSG) {
      v8u16 kv[8];
      int ir[8], ib[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int j = sycl::min(jj + u * NSG, T - 1);
        int r = 0;
        for (int rr = 1; rr < R; ++rr)
          r = SI[rr] <= j ? rr : r;
        const int b = SI[MR + r] + (j - SI[r]);
        ir[u] = r;
        ib[u] = b;
        const int page = P.page_table[(size_t)r * P.pt_w + b / CPAGE];
        const size_t row = (size_t)page * CPAGE + (b % CPAGE);
        kv[u] = *reinterpret_cast<const v8u16*>(P.comp_k + row * ID + lane * 8);
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int r = ir[u];
        float tot = 0.f;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
          float dd = 0.f;
#pragma unroll
          for (int j = 0; j < 8; ++j)
            dd += S[S_BIG + r * 512 + h * ID + lane * 8 + j] * bf2f(kv[u][j]);
          dd = sycl::reduce_over_group(sg, dd, sycl::plus<float>());
          tot += sycl::fmax(dd, 0.0f);
        }
        if (lane == 0 && jj + u * NSG < T) {
          const float scv = tot * inv;
          SCb[(size_t)r * P.sc_stride + ib[u]] = scv;
          loc_atomic_i32(HR[r * 256 + (int)(okey(scv) >> 24)]).fetch_add(1);
        }
      }
    }
    wg_bar(it);
    for (int idx = lid; idx < R * 256; idx += WGS)
      HG[(size_t)idx * NWG + wg] = HR[idx];
    }
  }
  grid_sync(it, ctrl, 5);

  // ================= F: per-row top-512 select + partial attention (GW WGs per row) =========
  // 16-row build: two 8-row tiles (rows 8 ft + 0..7), each as the 8-row kernel's F (GW = 4)
  constexpr int FMP = MP > TR ? TR : MP;
  const int Rp = R <= 2 ? 2 : (R <= 4 ? 4 : 8);
  const int GW = NWG / Rp;
  const int BPW = BLOCK_TOPK / GW;  // blocks per WG
  const int NCH = BPW / 16;         // chunks of 64 tokens
  for (int ft = 0; ft < MP / FMP; ++ft) {
    if (ft) wg_bar(it);  // the previous tile's partials are out of SLM
    // first of this WG's VPW consecutive F units (all of one row: GW % VPW == 0). One row (R = 1, GW = 16): every
    // physical WG takes ONE unit of row 0 instead of 8 WGs taking two (the other 8 would wait on a missing row)
    const bool f1 = FR_NEW && R == 1 && VPW == 2 && GW == PG;
    const int fv0 = f1 ? pwg : pwg * VPW;
    const int nfu = f1 ? 1 : VPW;
    const int r = ft * TR + fv0 / GW;
    if (r < R) {
      const int len = sycl::min(P.dec_len[r], P.sc_cap);
      const float* SC = SCb + (size_t)r * P.sc_stride;
      const int* HGr = HG + (size_t)r * 256 * NWG;
      const int K = sycl::min(len, BLOCK_TOPK);
      int* HP = reinterpret_cast<int*>(S + SA);
      const bool regsel = len <= MAXBLK;
      const int E2 = regsel ? SEL_E : ((len + WGS - 1) / WGS + SC_CHUNK - 1) / SC_CHUNK * SC_CHUNK;
      const int c_beg = lid * E2;
      const int c_end = sycl::min(len, c_beg + E2);
      uint32_t key[SEL_E];
#pragma unroll
      for (int i = 0; i < SEL_E; ++i) {
        const int idx = lid * SEL_E + i;
        key[i] = (regsel && idx < len) ? okey(SC[idx]) : 0u;
      }
      uint32_t prefix = 0, mask = 0;
      int rem = K;
      uint32_t* CK = reinterpret_cast<uint32_t*>(S + SCK);
      int* CO = reinterpret_cast<int*>(S + SCO);
      bool clist = false;
      int ncand = 0, cg0 = 0;
      if (lid == 0) SI[I_MISC + 4] = 0;
      for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (pass > 0) {
#pragma unroll
          for (int i = 0; i < 16; ++i)
            HP[sgid * 256 + i * 16 + lane] = 0;
          wg_bar(it);
          int cur = -1, cnt = 0;
          if (regsel) {
#pragma unroll
            for (int i = 0; i < SEL_E; ++i) {
              if (lid * SEL_E + i < len && (key[i] & mask) == prefix) {
                const int b = (int)((key[i] >> shift) & 0xffu);
                if (b == cur) {
                  ++cnt;
                } else {
                  if (cnt) loc_atomic_i32(HP[sgid * 256 + cur]).fetch_add(cnt);
                  cur = b;
                  cnt = 1;
                }
              }
            }
          } else if (clist) {
            for (int j = lid; j < ncand; j += WGS) {
              const uint32_t kk = CK[j];
              if ((kk & mask) == prefix) {
                const int b = (int)((kk >> shift) & 0xffu);
                if (b == cur) {
                  ++cnt;
                } else {
                  if (cnt) loc_atomic_i32(HP[sgid * 256 + cur]).fetch_add(cnt);
                  cur = b;
                  cnt = 1;
                }
              }
            }
          } else {
            for (int c0 = c_beg; c0 < c_end; c0 += SC_CHUNK) {
              sycl::vec<float, 4> sv[SC_CHUNK / 4];
#pragma unroll
              for (int q = 0; q < SC_CHUNK / 4; ++q)
                sv[q] = *reinterpret_cast<const sycl::vec<float, 4>*>(SC + c0 + q * 4);
#pragma unroll
              for (int i = 0; i < SC_CHUNK; ++i) {
                const uint32_t kk = okey(sv[i / 4][i % 4]);
                if (c0 + i < c_end && (kk & mask) == prefix) {
                  const int b = (int)((kk >> shift) & 0xffu);
                  if (b == cur) {
                    ++cnt;
                  } else {
                    if (cnt) loc_atomic_i32(HP[sgid * 256 + cur]).fetch_add(cnt);
                    cur = b;
                    cnt = 1;
                  }
                }
              }
            }
          }
          if (cnt) loc_atomic_i32(HP[sgid * 256 + cur]).fetch_add(cnt);
          wg_bar(it);
        }
        int hv = 0, incl = 0;
        if (lid < 256) {
          const int bin = 255 - lid;
          if (pass == 0) {
            const sycl::vec<int, 4>* hp4 = reinterpret_cast<const sycl::vec<int, 4>*>(HGr + bin * NWG);
            sycl::vec<int, 4> h4[NWG / 4];
#pragma unroll
            for (int q = 0; q < NWG / 4; ++q)
              h4[q] = hp4[q];
#pragma unroll
            for (int q = 0; q < NWG / 4; ++q)
              hv += h4[q][0] + h4[q][1] + h4[q][2] + h4[q][3];
          } else {
#pragma unroll 8
            for (int q = 0; q < NSG; ++q)
              hv += HP[q * 256 + bin];
          }
          incl = sycl::inclusive_scan_over_group(sg, hv, sycl::plus<int>());
          if (lane == SGS - 1) SI[I_MISC + 16 + sgid] = incl;
        }
        wg_bar(it);
        if (lid < 256) {
          for (int q = 0; q < sgid; ++q)
            incl += SI[I_MISC + 16 + q];
        }
        if (lid < 256 && hv > 0 && incl - hv < rem && rem <= incl) {
          SI[I_MISC + 1] = 255 - lid;
          SI[I_MISC + 2] = rem - (incl - hv);
          SI[I_MISC + 3] = hv;
        }
        wg_bar(it);
        prefix |= ((uint32_t)SI[I_MISC + 1]) << shift;
        mask |= 0xffu << shift;
        rem = SI[I_MISC + 2];
        const int bincnt = SI[I_MISC + 3];
        const bool done = rem == bincnt;
        wg_bar(it);
        if (done) break;
        if (pass < 3 && !regsel && !clist && bincnt <= CAND_CAP) {
          for (int c0 = c_beg; c0 < c_end; c0 += SC_CHUNK) {
            sycl::vec<float, 4> sv[SC_CHUNK / 4];
#pragma unroll
            for (int q = 0; q < SC_CHUNK / 4; ++q)
              sv[q] = *reinterpret_cast<const sycl::vec<float, 4>*>(SC + c0 + q * 4);
#pragma unroll
            for (int i = 0; i < SC_CHUNK; ++i) {
              const uint32_t kf = okey(sv[i / 4][i % 4]);
              const uint32_t kk = kf & mask;
              const bool v = c0 + i < c_end;
              cg0 += (v && kk > prefix) ? 1 : 0;
              if (v && kk == prefix) {
                const int w = loc_atomic_i32(SI[I_MISC + 4]).fetch_add(1);
                CK[w] = kf;
                CO[w] = lid;
              }
            }
          }
          ncand = bincnt;
          clist = true;
          wg_bar(it);
        }
      }
      const uint32_t T = prefix;
      const int need_eq = rem;
      int ce = 0, cg = 0;
      if (regsel) {
#pragma unroll
        for (int i = 0; i < SEL_E; ++i) {
          const bool v = lid * SEL_E + i < len;
          cg += (v && (key[i] & mask) > T) ? 1 : 0;
          ce += (v && (key[i] & mask) == T) ? 1 : 0;
        }
      } else if (clist) {
        HP[lid] = 0;
        HP[WGS + lid] = 0;
        wg_bar(it);
        for (int j = lid; j < ncand; j += WGS) {
          const uint32_t kk = CK[j] & mask;
          if (kk > T)
            loc_atomic_i32(HP[CO[j]]).fetch_add(1);
          else if (kk == T)
            loc_atomic_i32(HP[WGS + CO[j]]).fetch_add(1);
        }
        wg_bar(it);
        cg = cg0 + HP[lid];
        ce = HP[WGS + lid];
      } else {
        for (int c0 = c_beg; c0 < c_end; c0 += SC_CHUNK) {
          sycl::vec<float, 4> sv[SC_CHUNK / 4];
#pragma unroll
          for (int q = 0; q < SC_CHUNK / 4; ++q)
            sv[q] = *reinterpret_cast<const sycl::vec<float, 4>*>(SC + c0 + q * 4);
#pragma unroll
          for (int i = 0; i < SC_CHUNK; ++i) {
            const uint32_t kk = okey(sv[i / 4][i % 4]) & mask;
            const bool v = c0 + i < c_end;
            cg += (v && kk > T) ? 1 : 0;
            ce += (v && kk == T) ? 1 : 0;
          }
        }
      }
      int eq_before, cg_before;
      if (len < 65536) {
        const int ex = wg_excl_scan(it, (cg << 16) | ce, SI + I_HIST);
        cg_before = ex >> 16;
        eq_before = ex & 0xffff;
      } else {
        eq_before = wg_excl_scan(it, ce, SI + I_HIST);
        cg_before = wg_excl_scan(it, cg, SI + I_HIST);
      }
      const int take = sycl::max(0, sycl::min(ce, need_eq - eq_before));
      int pos = cg_before + sycl::min(need_eq, eq_before);
      if (regsel) {
        int er = eq_before;
#pragma unroll
        for (int i = 0; i < SEL_E; ++i) {
          const int idx = lid * SEL_E + i;
          const bool v = idx < len;
          bool sel = v && (key[i] & mask) > T;
          if (v && (key[i] & mask) == T) {
            sel = er < need_eq;
            ++er;
          }
          if (sel) {
            if (pos < BLOCK_TOPK) SI[I_SEL + pos] = idx;
            ++pos;
          }
        }
      } else if (cg + take > 0) {
        int er = eq_before;
        for (int c0 = c_beg; c0 < c_end; c0 += SC_CHUNK) {
          sycl::vec<float, 4> sv[SC_CHUNK / 4];
#pragma unroll
          for (int q = 0; q < SC_CHUNK / 4; ++q)
            sv[q] = *reinterpret_cast<const sycl::vec<float, 4>*>(SC + c0 + q * 4);
#pragma unroll
          for (int i = 0; i < SC_CHUNK; ++i) {
            const uint32_t kk = okey(sv[i / 4][i % 4]) & mask;
            const int idx = c0 + i;
            const bool v = idx < c_end;
            bool sel = v && kk > T;
            if (v && kk == T) {
              sel = er < need_eq;
              ++er;
            }
            if (sel) {
              if (pos < BLOCK_TOPK) SI[I_SEL + pos] = idx;
              ++pos;
            }
          }
        }
      }
    for (int wi = fv0 % GW; wi < fv0 % GW + nfu; ++wi) {  // F unit wi of row r (the body starts with a WG barrier)
    // ---- partial attention over this WG's BPW blocks (+ tail tokens on the row's last WG) ----
    // all token slots first; per 64-token chunk the NEXT chunk's K/V rows are in flight during the
    // current chunk's softmax / PV (online softmax across chunks)
