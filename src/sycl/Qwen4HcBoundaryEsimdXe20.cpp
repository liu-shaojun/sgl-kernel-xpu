// Qwen4 hyper-connection boundary (Xe2 / BMG, prefill): one fused op for
//   combined, normed = hc_combine_norm(residual, block_output, inject_logits, norm_weight)
//   mixed            = hc_gate_mix(normed, silu(normed @ down_w^T / S) @ up_w^T)
//   next_inject      = normed @ inject_w^T
// with S=4, H=2048, L=256 and eps=1e-6 fixed at compile time. Kernel body is kernel-optimizer run
// hc-boundary-b60-20261229 node 5 (config K1_FIXUP=1, K1_FIX_LDH=1, K1_FIX_TILE=0, K1_FIX_MAXKS=4, std GRF),
// unchanged except that its intermediates are per-call torch allocations instead of fixed globals.
// The node notes follow.
#define K1_FIX_LDH 1
// ============================================================================
// kernel_slot.cpp -- qwen4_hc_boundary, node 5 (impl_agent, sweep): node 4 + split-K last-arriver fixup in K1.
//   K1_FIXUP=1 (default): after a split K1 WG stores its fp32 partials (ph/psq/pinj) it issues a gpu-scope release
//   fence, barrier, thread 0 takes a ticket (atomic inc on cnt[rbi], one 64 B line per 32-row block) broadcast via
//   SLM, barrier; the WG whose ticket == ksplit-1 (WG-uniform) does an acquire (invalidate) fence and runs the
//   node-4 launch_reduce tile body (red_tile, same code, same fixed ks order) for its 32 rows, then resets cnt[rbi]
//   to 0 (graph-replay safe, no per-call memset, no spin-wait).  launch_reduce is no longer launched.
//   K1_FIXUP=0: node 4 (separate launch_reduce kernel, which now calls the same red_tile<16,1>).
//   K1_FIX_MAXKS (default 4): the fixup runs only when ksplit <= MAXKS (M >= ~256: ksplit 4, one partial per stream);
//   small M (ksplit 8..32, 1-3 row blocks) keeps launch_reduce -- measured: fixup there is 1.5-1.7x slower
//   (2-3 WGs x 16 threads serially summing 32 partials vs the reduce's 64-96 WGs).
//   K1_FIX_LDH 0/1: fixup partial loads L1-uncached / L1-cached.  K1_FIX_TILE 0/1/2: 16x8 x4, 16x16 x2, 32x8 x2 per thread.
//   HCB_HASH=1 env: prints an FNV-1a hash per output of the last call (bitwise A/B vs node 4).
// ---- node 4 header follows ----
// kernel_slot.cpp -- qwen4_hc_boundary, node 4 (impl_agent, sweep): node 3 + K2o epilogue memory
//   choreography (K2_CPF combined fetch timing, K2_ST SLM-staged whole-line mixed stores); see launch_k2o.
// ---- node 3 header follows ----
// Base: node 2 config_10 (K1 BM=32 TR=32 TN=16 KC=128 INJ=0, K2 RT=8 CT=4 HT=1; 1.081 ms).
// Delta (pattern "K1 down GEMM operand swap"):
//   K1_WLOAD=1 (default): hidden^T[256 x BM] += down_w[256 x K] . normed^T.  The A operand is down_w rows
//     in their natural layout (non-transposed lsc_load_2d<bf16,16,H=K1_A_H,NBlocks=K1_A_NB>: full 64 B
//     lines, 1-2 KB per message, already in a_tile layout); the B operand is normed^T as VNNI tiles
//     [8 kpairs][16 tokens] u32 in SLM, hand-packed by the builder with ONE lsc_slm_scatter<u32,VS=8,16 lanes>
//     per 8 rows (register [8 tok][16 u32] == SoA [8 elems][16 lanes] -> lane j writes the 8 tokens of
//     kpair j: the u32 transpose is done by the LSC SoA->AoS store, no register shuffles).  acc = C^T
//     [8 n][16 tok]: rinv is a per-column multiply; act is written with VS=8 u32 scatters (row-major,
//     K2_ORIENT=0) or a plain 2D store (VNNI-tiled actv[L/2][Mpad], K2_ORIENT=1).  The split path
//     (M < SPLIT_THRESHOLD_M) shares the body; its partials are scattered row-major into ph.
//   K1_WLOAD=0: node 2 path unchanged (normed A from SLM, down_w transposed-d32 B).
//   K1_WLOAD=2: FULL path only -- per-call staged dwT[K][L] (transpose kernel) + VNNI-transform B loads
//     in the node-2 orientation; the split path then uses WLOAD=0.
//   K2_ORIENT=1: gate^T = up_w rows (natural full-line A loads) . act^T (VNNI-tiled actv, plain 2D B
//     loads); epilogue reads combined with a transposed-d32 load ([hpair][tok]), mixes in [h][tok] and
//     scatters mixed rows (VS = 4*K2S_NH u32 per token).
//
// Semantics (baseline_hc_boundary.py, S=4, H=2048, L=256, eps=1e-6):
//   combined = bf16(res + bo * 2*sigmoid(inj/4))
//   rinv[r,s] = rsqrt(mean_h(combined^2) + eps)
//   normed    = bf16(combined * rinv * (1 + nw))
//   hidden    = normed @ down_w^T ; act = bf16(silu(bf16(hidden)/4))
//   gate      = bf16(act @ up_w^T); mixed = bf16(mean_s sigmoid(gate_s) * normed_s)
//   next_inj  = normed @ inject_w^T
// K1 uses bf16(combined*(1+nw)) as the GEMM operand and applies rinv per (row,stream) on the fp32
// accumulator (linear), so combined is read exactly once.
//
// Tunables (compile-time defines; verify sweeps them):
//   K1_WLOAD (0/1/2)          K1 down-GEMM weight path (see above), default 1
//   K1_SW_TN / K1_SW_TT       K1_SW_TILE for WLOAD=1: n x tokens per thread (16x32 default, 32x16, 32x32)
//   K1_A_H / K1_A_NB          K1_A_MSG for WLOAD=1: down_w A message rows (16/32, <= K1_SW_TN) x NBlocks (1/2)
//   K1_BM (32/64)             rows per K1 WG on the FULL path (M >= SPLIT_THRESHOLD_M)
//   K1_TR, K1_TN              WLOAD 0/2 per-thread GEMM tile (RG = BM/TR, NG = 256/TN)
//   K1_KC                     A/B-chunk width (k-tiles per chunk = KC/16)
//   K1_INJ_MODE               0 = XVE dots in the builder pass (default); 1 (WLOAD 0/2 only); 2
//   K2_ORIENT (0/1)           K2 orientation (see above), default 0
//   K2_RT / K2_CT / K2_HT     K2_BM_BH: rows-per-WG (16*RT) x h per WG (CT*HT*hw), hw = 16 (ORIENT 0) or 8*K2S_NH
//   K2S_NH (1/2)              K2_ORIENT=1 h-tile per thread = 8*NH
//   SPLIT_THRESHOLD_M         M below which the split-K K1 path is used
//   PFD / PFH1 / K1_SWP / K1_DPF / BF2F_HW / DBG_*   as node 2 (PFD default now 0); HCB_ONLY=1/2 env runs one phase only
//   K1_INJ_MODE 3             XVE lane-partial inject with deferred row reduction (spills under std GRF; not default)
//   K1_PIPE (0/1/2)           one-barrier software-pipelined chunk loop (measured neutral; default 0)
//   K1R_TILE (0/1)            split reduce: 1 = 16 rows x 8/16 cols per thread (default), 0 = node-2 thread-per-row
// Measured defaults (M=4096, ULT, locked 2400 MHz): K1_WLOAD 0, split path (SPLIT_THRESHOLD_M 8192 -> ksplit 4),
//   PFD 0, K1R_TILE 1, K2_ORIENT 1 with K2S_NH 1, K2_CT 2 (RT 8, HT 1): 0.9715 ms.  K1_WLOAD 1 in the same config:
//   0.996 ms (K1 0.643 vs 0.618 ms) -- the swap is correct but does not pay; see the node description.
// ============================================================================
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>
#include <algorithm>
#include <mutex>

#include "sgl_kernel_export.h"

// Kernel names (the library builds without unnamed kernel lambdas).
template <bool FULL, int INJ>
class HcbK1Kernel;
class HcbReduceKernel;
class HcbReduceRowKernel;
class HcbK2Kernel;
class HcbK2oKernel;
class HcbDwTKernel;

namespace hcb {
namespace {
using namespace sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
using CH = xesimd::cache_hint;

constexpr int S = 4, H = 2048, K = S * H, L = 256;
constexpr float EPS = 1e-6f;
#ifndef LDH1
#define LDH1 CH::streaming
#endif
#ifndef DBG_NODPAS
#define DBG_NODPAS 0
#endif
#ifndef DBG_NOCST
#define DBG_NOCST 0
#endif
#ifndef PFD
#define PFD 0
#endif
#ifndef PFH1
#define PFH1 CH::uncached
#endif
#ifndef DBG_NOLD
#define DBG_NOLD 0
#endif
#ifndef STH1
#define STH1 CH::none
#endif
#ifndef STH2
#define STH2 CH::none
#endif

// ---- K1 FULL-path tile config ----
#ifndef K1_WLOAD
#define K1_WLOAD 0
#endif
#ifndef K1_SW_TN
#define K1_SW_TN 16
#endif
#ifndef K1_SW_TT
#define K1_SW_TT 32
#endif
#ifndef K1_A_H
#define K1_A_H 16
#endif
#ifndef K1_A_NB
#define K1_A_NB 2
#endif
#ifndef K2_ORIENT
#define K2_ORIENT 1
#endif
#ifndef K2S_NH
#define K2S_NH 1
#endif
#ifndef K1_BM
#define K1_BM 32
#endif
#ifndef K1_TR
#define K1_TR 32
#endif
#ifndef K1_TN
#define K1_TN 16
#endif
#ifndef K1_KC
#define K1_KC 128
#endif
#ifndef K1_SWP
#define K1_SWP 0
#endif
constexpr bool SWP = K1_SWP;
#ifndef K1_DPF
#define K1_DPF 1
#endif
#ifndef K1_PIPE
#define K1_PIPE 0   // 0 = node-2 chunk loop; 1 = pipelined (DPAS(c) then build(c+1)); 2 = build(c+1) then DPAS(c)
#endif
constexpr bool DPF = K1_DPF;
#ifndef K1_INJ_MODE
#define K1_INJ_MODE 0
#endif
// ---- K1 split-path tile config (node-1 shape) ----
#ifndef K1S_BM
#define K1S_BM 32
#endif
#ifndef K1S_TR
#define K1S_TR 32
#endif
#ifndef K1S_TN
#define K1S_TN 16
#endif
#ifndef K1S_KC
#define K1S_KC 128
#endif

template <int BM_, int TR_, int TN_, int KC_, int WL_>
struct K1Cfg {
  static constexpr int BM = BM_, TR = TR_, TN = TN_, KC = KC_, WL = WL_;
  // WL 0/2 (node-2 orientation): GEMM thread = rows [rg*TR,+TR) x cols [ng*TN,+TN)
  static constexpr int RG = BM / TR;          // GEMM row groups
  static constexpr int NG = L / TN;           // GEMM col groups
  // WL 1 (swapped): GEMM thread = n [ng*STN,+STN) x tokens [tg*STT,+STT)
  static constexpr int STN = K1_SW_TN, STT = K1_SW_TT;
  static constexpr int NG1 = L / STN, TG = BM / STT;
  static constexpr int NH = STN / 8, TTI = STT / 16;           // acc tiles [NH][TTI] of [8 n][16 tok]
  static constexpr int AH = K1_A_H, AB = K1_A_NB, NAM = STN / AH;
  static constexpr int NT = (WL == 1) ? NG1 * TG : RG * NG;    // threads per WG (builders == GEMM threads)
  static constexpr int KT = KC / 16;          // k-tiles per chunk
  static constexpr int NPR = KC / 32;         // builder column pairs (32 cols each)
  static constexpr int NRP = NT / NPR;        // builder row parts
  static constexpr int RPB = BM / NRP;        // rows per builder
  static constexpr int CPS = H / KC;          // chunks per stream
  static constexpr int MI = TR / 8, NJ = TN / 16;
  static constexpr int ACCN = (WL == 1) ? NH * TTI * 128 : MI * NJ * 128;   // per-thread fp32 acc elems
  static constexpr uint32_t ABUF = KT * BM * 32;            // one operand buffer: WL0/2 [KT][BM][16] bf16,
                                                            // WL1 [KT][BM/16][8 kp][16 tok] u32 (same bytes)
  static constexpr uint32_t SLM_A = 0;                      // 2 buffers
  static constexpr uint32_t SLM_SQ = 2 * ABUF;              // [NPR][BM] f32
  static constexpr uint32_t SLM_IJ = SLM_SQ + NPR * BM * 4; // [NPR][BM][4] f32
  static constexpr uint32_t SLM_TOT = SLM_IJ + NPR * BM * 16;
  static_assert(BM % TR == 0 && L % TN == 0 && TR % 8 == 0 && TN % 16 == 0, "tile");
  static_assert(WL != 1 || (BM % STT == 0 && STT % 16 == 0 && STN % 16 == 0 && STN % AH == 0 &&
                            (AH == 16 || AH == 32) && (AB == 1 || AB == 2) && KT % AB == 0), "swapped tile");
  static_assert(NT % NPR == 0 && NRP * RPB == BM && RPB % 8 == 0 && RPB <= 32, "builder mapping");
  static_assert(H % KC == 0 && KC % 32 == 0, "chunk");
  static_assert(NT <= 32 || BM >= 128, "NT>32 -> only 1 WG/XeCore");
  static_assert(SLM_TOT <= 128 * 1024, "SLM per WG");
};
using CF = K1Cfg<K1_BM, K1_TR, K1_TN, K1_KC, K1_WLOAD>;                      // FULL path
using CS = K1Cfg<K1S_BM, K1S_TR, K1S_TN, K1S_KC, (K1_WLOAD == 1 ? 1 : 0)>;   // split path (WLOAD 2 -> 0)

// ---- K2 tile config (tunable: K2_BM_BH) ----
#ifndef K2_RT
#define K2_RT 8       // row threads per WG (16 rows each)
#endif
#ifndef K2_CT
#define K2_CT 2       // col threads per WG
#endif
#ifndef K2_HT
#define K2_HT 1       // 16-wide h tiles per thread
#endif
constexpr int TR2 = 16;
constexpr int BM2 = K2_RT * TR2;
constexpr int K2HW = K2_ORIENT ? 8 * K2S_NH : 16;   // h per thread tile
constexpr int BHW = K2_CT * K2_HT * K2HW;
constexpr int T2 = K2_RT * K2_CT;
static_assert(H % BHW == 0, "K2 col tiling");

// ---- dispatch (tunable: SPLIT_THRESHOLD_M) ----
#ifndef SPLIT_THRESHOLD_M
#define SPLIT_THRESHOLD_M 8192   // node 3: the split-K path (ksplit 4 = one stream per WG, 512 WGs at M=4096) wins at M=4096 too
#endif
#ifndef K1_WG_TARGET
#define K1_WG_TARGET 64
#endif

template <int N>
ESIMD_INLINE simd<uint16_t, N> f2bf(simd<float, N> v) {
  simd<bf16, N> b = v;   // hardware RNE conversion
  return b.template bit_cast_view<uint16_t>();
}
#ifndef BF2F_HW
#define BF2F_HW 1
#endif
template <int N>
ESIMD_INLINE simd<float, N> bf2f(simd<uint16_t, N> b) {
#if BF2F_HW
  simd<bf16, N> h = b.template bit_cast_view<bf16>();   // exact widening (one mov per 16 lanes)
  return simd<float, N>(h);
#else
  simd<uint32_t, N> u = convert<uint32_t>(b) << 16;
  return u.template bit_cast_view<float>();
#endif
}
template <int N>
ESIMD_INLINE simd<float, N> sigm(simd<float, N> x) {
  return inv(1.0f + exp(-x));
}
// [8][32] row-major f32 tile -> [8][16] by adding the two GRF-aligned 16-lane halves of each row (no shuffles)
ESIMD_INLINE simd<float, 128> half8x32(simd<float, 256> q) {
  simd<float, 128> h;
#pragma unroll
  for (int r = 0; r < 8; ++r) h.template select<16, 1>(r * 16) = q.template select<16, 1>(r * 32) + q.template select<16, 1>(r * 32 + 16);
  return h;
}
// [R][16] -> [R] row sums via 2D-region halving
template <int R>
ESIMD_INLINE simd<float, R> rowsum16(simd<float, R * 16> h) {
  auto v16 = h.template bit_cast_view<float, R, 16>();
  simd<float, R * 8> h8 = v16.template select<R, 1, 8, 1>(0, 0) + v16.template select<R, 1, 8, 1>(0, 8);
  auto v8 = h8.template bit_cast_view<float, R, 8>();
  simd<float, R * 4> h4 = v8.template select<R, 1, 4, 1>(0, 0) + v8.template select<R, 1, 4, 1>(0, 4);
  auto v4 = h4.template bit_cast_view<float, R, 4>();
  simd<float, R * 2> h2 = v4.template select<R, 1, 2, 1>(0, 0) + v4.template select<R, 1, 2, 1>(0, 2);
  return h2.template select<R, 2>(0) + h2.template select<R, 2>(1);
}
// per-row dot of an [8][32] tile with a 32-vector -> [8]
ESIMD_INLINE simd<float, 8> rowdot8x32(simd<float, 256> q, simd<float, 32> w) {
  simd<float, 128> h;
#pragma unroll
  for (int r = 0; r < 8; ++r)
    h.template select<16, 1>(r * 16) = q.template select<16, 1>(r * 32) * w.template select<16, 1>(0) +
                                       q.template select<16, 1>(r * 32 + 16) * w.template select<16, 1>(16);
  return rowsum16<8>(h);
}

struct K1Args {
  const uint16_t* res; const uint16_t* bo; const uint16_t* inj; const uint16_t* nw;
  const uint16_t* dw; const uint16_t* iw; const uint16_t* dwT;
  uint16_t* comb;
  // FULL outputs
  uint16_t* act; float* rinv; uint16_t* ninj;
  // split outputs
  float* ph; float* psq; float* pinj; float* gacc;
  uint32_t* cnt;   // node 5 (K1_FIXUP): per-row-block arrival counters, 64 B apart, zeroed once at alloc
  int M; int Mpad; int ksplit;
  int fix;         // node 5: 1 = this launch runs the last-arriver fixup (ksplit <= K1_FIX_MAXKS), launch-uniform
};

// ---- split-K reduce / act tile (node 5: shared by launch_reduce and the K1 last-arriver fixup) ----
#ifndef K1R_TILE
#define K1R_TILE 1
#endif
#ifndef K1_FIXUP
#define K1_FIXUP 1      // 1: last K-split WG of each row block runs the reduce/act epilogue in K1 (no launch_reduce)
#endif
#ifndef K1_FIX_LDH
#define K1_FIX_LDH 0    // fixup partial loads: 0 = L1-uncached (after the gpu invalidate fence), 1 = L1-cached
#endif
#ifndef K1_FIX_MAXKS
#define K1_FIX_MAXKS 4  // fixup only when ksplit <= this (kps = ksplit/4 partials per stream); larger ksplit (small M:
                        // 1-3 row blocks, ksplit 32) keeps launch_reduce, whose 16x8 tiles run on 32x more threads
#endif
#ifndef K1_FIX_TILE
#define K1_FIX_TILE 0   // fixup mapping over 32 rows x 256 cols: 0 = 16x8 tiles (4/thread), 1 = 16x16 (2/thread), 2 = 32x8 (2/thread)
#endif
static_assert(!K1_FIXUP || (K2_ORIENT == 1 && K1R_TILE == 1), "K1_FIXUP needs the K2_ORIENT 1 / K1R_TILE 1 reduce body");

template <int N, bool UC>
ESIMD_INLINE simd<float, N> ldf(const float* p) {
  if constexpr (UC) {
    static_assert(N % 16 == 0, "ldf");
    constexpr int CW = N >= 64 ? 64 : N;
    simd<float, N> v;
#pragma unroll
    for (int i = 0; i < N / CW; ++i)
      v.template select<CW, 1>(i * CW) =
          xesimd::lsc_block_load<float, CW, xesimd::lsc_data_size::default_size, CH::uncached, CH::cached>(p + i * CW);
    return v;
  } else {
    return block_load<float, N>(p);
  }
}

// One RH-row x (8*NCS)-col tile of the split reduce (K2_ORIENT 1 layout): fixed-order sum of the ksplit partials
// per stream (ks = s*kps + p, p ascending), rinv = rsqrt(sq/H + eps), hid += hs*rinv, act = bf16(silu(bf16(hid)/4))
// stored VNNI-tiled into actv[L/2][Mpad]; doinj: also rinv[row][s] and next_inject_logits.  RH=16, NCS=1 is the
// node-4 launch_reduce body verbatim (same per-element expression and loop order).
template <int RH, int NCS, bool UC>
ESIMD_INLINE void red_tile(int M, int Mpad, int ksplit, const float* ph, const float* psq, const float* pinj,
                           uint16_t* act, float* rinv, uint16_t* ninj, int r0, int c0, bool doinj) {
  constexpr int RCW = 8 * NCS;
  constexpr CH L1H = UC ? CH::uncached : CH::cached;
  const int kps = ksplit / S;   // partials per stream
  simd<float, RH * RCW> hid = 0.0f;   // [RCW cols][RH rows]
  simd<float, RH * 4> rv4;            // [row][s]
  simd<float, RH * 4> inj = 0.0f;     // [row][j]
#pragma unroll 1
  for (int s = 0; s < S; ++s) {
    simd<float, RH> sq = 0.0f;
    simd<float, RH * RCW> hs = 0.0f;
    simd<float, RH * 4> is = 0.0f;
#pragma unroll 1
    for (int p = 0; p < kps; ++p) {
      const int ks = s * kps + p;
      sq += ldf<RH, UC>(psq + (size_t)ks * Mpad + r0);
      const float* phk = ph + (size_t)ks * Mpad * L;
#pragma unroll
      for (int cs = 0; cs < NCS; ++cs)
        hs.template select<8 * RH, 1>(cs * 8 * RH) += xesimd::lsc_load_2d<float, 8, RH, 1, true, false, L1H, CH::cached>(
            phk, (uint32_t)(L * 4 - 1), (uint32_t)(Mpad - 1), (uint32_t)(L * 4 - 1), c0 + cs * 8, r0);
      if (doinj) is += ldf<RH * 4, UC>(pinj + ((size_t)ks * Mpad + r0) * 4);
    }
    simd<float, RH> ri = rsqrt(sq * (1.0f / (float)H) + EPS);
    rv4.template select<RH, 4>(s) = ri;
#pragma unroll
    for (int c = 0; c < RCW; ++c) hid.template select<RH, 1>(c * RH) += hs.template select<RH, 1>(c * RH) * ri;
    if (doinj) {
      simd<float, RH * 4> rrep;
#pragma unroll
      for (int j = 0; j < 4; ++j) rrep.template select<RH, 4>(j) = ri;
      inj += is * rrep;
    }
  }
  simd<float, RH * RCW> x = bf2f<RH * RCW>(f2bf<RH * RCW>(hid)) * 0.25f;
  simd<float, RH * RCW> y = x * sigm<RH * RCW>(x);
  simd<uint16_t, RH * RCW> yb = f2bf<RH * RCW>(y);
  // pair p = (col c0+2i, c0+2i+1) -> actv[(c0/2)+i][r0..r0+RH]
  simd<uint32_t, RH * RCW / 2> pk;
#pragma unroll
  for (int i = 0; i < RCW / 2; ++i) {
    simd<uint32_t, RH> lo = yb.template select<RH, 1>((2 * i) * RH);
    simd<uint32_t, RH> hi = yb.template select<RH, 1>((2 * i + 1) * RH);
    pk.template select<RH, 1>(i * RH) = lo | (hi << 16);
  }
  if constexpr (RH == 16) {
    xesimd::lsc_store_2d<uint32_t, 16, RCW / 2>((uint32_t*)act, (uint32_t)(Mpad * 4 - 1), (uint32_t)(L / 2 - 1),
                                                (uint32_t)(Mpad * 4 - 1), r0, c0 / 2, pk);
  } else {
    auto pk2 = pk.template bit_cast_view<uint32_t, RCW / 2, RH>();
#pragma unroll
    for (int hh = 0; hh < RH / 16; ++hh) {
      simd<uint32_t, 16 * RCW / 2> blk = pk2.template select<RCW / 2, 1, 16, 1>(0, hh * 16);
      xesimd::lsc_store_2d<uint32_t, 16, RCW / 2>((uint32_t*)act, (uint32_t)(Mpad * 4 - 1), (uint32_t)(L / 2 - 1),
                                                  (uint32_t)(Mpad * 4 - 1), r0 + hh * 16, c0 / 2, blk);
    }
  }
  if (doinj) {
    block_store<float, RH * 4>(rinv + (size_t)r0 * 4, rv4);
    simd<uint16_t, RH * 4> ib = f2bf<RH * 4>(inj);
    simd<uint32_t, RH * 2> iu = ib.template bit_cast_view<uint32_t>();
#pragma unroll
    for (int g = 0; g < RH * 2 / 16; ++g) {
      simd<uint32_t, 16> off(0, 4);
      off += (uint32_t)r0 * 8u + (uint32_t)(g * 64);
      simd_mask<16> ok = (off / 8u) < (uint32_t)M;
      scatter<uint32_t, 16>((uint32_t*)ninj, off, simd<uint32_t, 16>(iu.template select<16, 1>(g * 16)), ok);
    }
  }
}

// K1: one WG = BM rows x K-range.  FULL: K-range = all 4 streams (acc rescaled by rinv per stream).
// Every thread t: builder of column pair pr = t % NPR, rows [pt*RPB, +RPB) (pt = t / NPR) of each chunk
// (combine -> combined store, sumsq, inject partial, A = bf16(c*(1+w)) -> SLM), then GEMM thread owning
// rows [rg*TR,+TR) x hidden cols [ng*TN,+TN).  Inject + rinv are finished by the pr==0 builders.
template <bool FULL, class C, int INJ>
void launch_k1(sycl::queue& q, const K1Args A) {
  constexpr int BM = C::BM, TR = C::TR, TN = C::TN, KC = C::KC, NG = C::NG, NT = C::NT, KT = C::KT;
  constexpr int NPR = C::NPR, RPB = C::RPB, CPS = C::CPS, MI = C::MI, NJ = C::NJ;
  constexpr int NP = RPB / 8;
  constexpr int WL = FULL ? C::WL : (C::WL == 1 ? 1 : 0);
  constexpr int NG1 = C::NG1, STN = C::STN, STT = C::STT, NH = C::NH, TTI = C::TTI;
  constexpr int AH = C::AH, AB = C::AB, NAM = C::NAM, ACCN = C::ACCN;
  constexpr int NACC = (WL == 1) ? NH * TTI : MI * NJ;   // number of [8][16] fp32 acc tiles per thread
  constexpr bool ORI = K2_ORIENT;
  static_assert(WL != 1 || INJ != 1, "INJ_MODE 1 needs the normed-as-A orientation");
  const int rb = (A.M + BM - 1) / BM;
  const int nwg = rb * (FULL ? 1 : A.ksplit);
  q.submit([&](sycl::handler& h) {
    h.parallel_for<::HcbK1Kernel<FULL, INJ>>(sycl::nd_range<1>((size_t)nwg * NT, NT), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      slm_init<C::SLM_TOT + ((!FULL && K1_FIXUP) ? 64 : 0)>();   // node 5: +64 B ticket broadcast slot
      const int t = (int)it.get_local_id(0);
      const int wg = (int)it.get_group(0);
      const int rbi = FULL ? wg : wg / A.ksplit;
      const int ks = FULL ? 0 : wg % A.ksplit;
      const int row0 = rbi * BM;
      const int rg = t / NG, ng = (WL == 1) ? t % NG1 : t % NG;   // GEMM role (WL1: ng = n group)
      const int tg = t / NG1;                        // WL1: token group
      const int n0 = ng * STN, tok0 = tg * STT;      // WL1 tile origin (n, token-in-block)
      const int pr = t % NPR, pt = t / NPR;          // builder role
      const int brow = pt * RPB;                     // builder first row in the block
      const int M = A.M;
      const uint32_t Hm1 = (uint32_t)M - 1u;
      const int kwidth = FULL ? K : K / A.ksplit;    // multiple of KC
      const int kbeg = ks * kwidth;
      const int s_beg = kbeg / H;
      const int s_end = FULL ? S : s_beg + 1;
      const int nch = FULL ? CPS : kwidth / KC;
      float* gacc = A.gacc + ((size_t)wg * NT + t) * ACCN;

      simd<float, 128> accs[NACC];                   // WL0/2: [MI][NJ] (rows x n); WL1: [NH][TTI] (n x tok)
      simd<float, RPB * 4> injc = 0.0f;              // [RPB][4] over streams (pr==0 builders)
      simd<float, RPB * 4> rinv_all = 0.0f;          // [RPB][4]
      int cg = 0;                                    // global chunk counter (A buffer parity)
      // software pipeline (K1_SWP): the next chunk's residual/block_output tiles are issued right after the
      // chunk barrier so their latency overlaps this chunk's DPAS.  Chunks are contiguous in K, so the next
      // chunk is always kcol + KC (past the end: x out of bounds -> zero fill, never consumed).
      simd<uint16_t, 256> rtn[NP], btn[NP];
      int nkcol = kbeg + pr * 32;
      auto issue_next = [&](int kc) SYCL_ESIMD_FUNCTION {
        const int hc = kc & (H - 1);
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          const int y = row0 + brow + p * 8;
          rtn[p] = xesimd::lsc_load_2d<uint16_t, 32, 8, 1, false, false, LDH1, CH::cached>(
              A.res, (uint32_t)(K * 2 - 1), Hm1, (uint32_t)(K * 2 - 1), kc, y);
          btn[p] = xesimd::lsc_load_2d<uint16_t, 32, 8, 1, false, false, LDH1, CH::cached>(
              A.bo, (uint32_t)(H * 2 - 1), Hm1, (uint32_t)(H * 2 - 1), hc, y);
        }
      };
      if constexpr (SWP) issue_next(nkcol);

#pragma unroll 1
      for (int s = s_beg; s < s_end; ++s) {
#pragma unroll
        for (int i = 0; i < NACC; ++i) accs[i] = 0.0f;
        simd<float, RPB * 4> injp = 0.0f;            // builder: [RPB][4] partial for this stream (XVE mode)
        simd<float, 128> injh[(INJ == 3) ? NP * 4 : 1]; // INJ 3: [p*4+jj] = [8 rows][16] lane partials, row-reduced at stream end
        if constexpr (INJ == 3) {
#pragma unroll
          for (int i = 0; i < NP * 4; ++i) injh[i] = 0.0f;
        }
        simd<float, 128> injd[NP];                   // builder: DPAS-mode partial [8][16] per 8 rows
        simd<float, 128> injg[MI];                   // ng==0 GEMM thread: DPAS-mode partial
        if constexpr (INJ == 2) {
#pragma unroll
          for (int p = 0; p < NP; ++p) injd[p] = 0.0f;
        }
        if constexpr (INJ == 1) {
#pragma unroll
          for (int i = 0; i < MI; ++i) injg[i] = 0.0f;
        }
        simd<float, RPB> wrow;
        {
          simd<uint32_t, RPB> rr(row0 + brow, 1);
          simd_mask<RPB> ok = rr < (uint32_t)M;
          simd<uint32_t, RPB> off = rr * 8u + (uint32_t)((s & ~1) * 2);
          simd<uint32_t, RPB> wv = gather<uint32_t, RPB>((const uint32_t*)A.inj, off, ok);
          wv = (s & 1) ? (wv >> 16) : (wv & 0xFFFFu);
          simd<float, RPB> x = bf2f<RPB>(convert<uint16_t>(wv)) * 0.25f;
          wrow = 2.0f * sigm<RPB>(x);
        }
        simd<float, RPB * 16> sqw = 0.0f;           // builder: [RPB][16] partial sum of squares
        const int c0 = (s == s_beg) ? (kbeg - s * H) / KC : 0;
#if K1_PIPE == 0
#pragma unroll 1
        for (int c = 0; c < nch; ++c, ++cg) {
          const int kch = s * H + (c0 + c) * KC;     // chunk start col
          const uint32_t abase = C::SLM_A + (uint32_t)(cg & 1) * C::ABUF;
          // ---- build: column pair pr (k-tiles 2pr, 2pr+1) x rows [brow, brow+RPB) -> full 64 B lines ----
          {
            const int kcol = kch + pr * 32;
            const int hcol = kcol - s * H;
            if constexpr (PFD > 0) {
#pragma unroll
              for (int p = 0; p < NP; ++p) {
                const int y = row0 + brow + p * 8;
                xesimd::lsc_prefetch_2d<uint16_t, 32, 8, 1, PFH1, CH::cached>(
                    A.res, (uint32_t)(K * 2 - 1), Hm1, (uint32_t)(K * 2 - 1), kcol + PFD * KC, y);
                xesimd::lsc_prefetch_2d<uint16_t, 32, 8, 1, PFH1, CH::cached>(
                    A.bo, (uint32_t)(H * 2 - 1), Hm1, (uint32_t)(H * 2 - 1), (hcol + PFD * KC) & (H - 1), y);
              }
            }
            simd<float, 32> nw1 = 1.0f + bf2f<32>(block_load<uint16_t, 32>(A.nw + kcol));
            simd<float, 32> iwv[4];
            if constexpr (INJ == 0 || INJ == 3) {
#pragma unroll
              for (int jj = 0; jj < 4; ++jj) iwv[jj] = bf2f<32>(block_load<uint16_t, 32>(A.iw + (size_t)jj * K + kcol));
            }
#pragma unroll
            for (int p = 0; p < NP; ++p) {
              const int ro = brow + p * 8;               // row offset inside the block
              const int y = row0 + ro;
              simd<uint16_t, 256> rt, bt;
              if constexpr (SWP) { rt = rtn[p]; bt = btn[p]; } else
              if (DBG_NOLD) { rt = (uint16_t)(0x3f80 + y + kcol); bt = (uint16_t)(0x3f00 + ro); } else {
              rt = xesimd::lsc_load_2d<uint16_t, 32, 8, 1, false, false, LDH1, CH::cached>(
                  A.res, (uint32_t)(K * 2 - 1), Hm1, (uint32_t)(K * 2 - 1), kcol, y);
              bt = xesimd::lsc_load_2d<uint16_t, 32, 8, 1, false, false, LDH1, CH::cached>(
                  A.bo, (uint32_t)(H * 2 - 1), Hm1, (uint32_t)(H * 2 - 1), hcol, y);
              }
              simd<float, 256> cf = bf2f<256>(rt);
              simd<float, 256> bf = bf2f<256>(bt);
#pragma unroll
              for (int r = 0; r < 8; ++r)
                cf.template select<32, 1>(r * 32) += bf.template select<32, 1>(r * 32) * (float)wrow[p * 8 + r];
              simd<uint16_t, 256> cb = f2bf<256>(cf);
              if (!DBG_NOCST) xesimd::lsc_store_2d<uint16_t, 32, 8, STH1, STH2>(A.comb, (uint32_t)(K * 2 - 1), Hm1, (uint32_t)(K * 2 - 1), kcol, y, cb);
              cf = bf2f<256>(cb);
              sqw.template select<128, 1>(p * 128) += half8x32(cf * cf);
#pragma unroll
              for (int r = 0; r < 8; ++r) cf.template select<32, 1>(r * 32) *= nw1;
              if constexpr (INJ == 0) {
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                  injp.template select<8, 4>(p * 32 + jj) += rowdot8x32(cf, iwv[jj]);
                }
              }
              if constexpr (INJ == 3) {
                // deferred horizontal reduction: lane partials only (2 mad per 16 lanes per row per jj)
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
                  for (int r = 0; r < 8; ++r)
                    injh[p * 4 + jj].template select<16, 1>(r * 16) +=
                        cf.template select<16, 1>(r * 32) * iwv[jj].template select<16, 1>(0) +
                        cf.template select<16, 1>(r * 32 + 16) * iwv[jj].template select<16, 1>(16);
                }
              }
              simd<uint16_t, 256> ab = f2bf<256>(cf);
              auto ab2 = ab.template bit_cast_view<uint16_t, 8, 32>();
              simd<uint16_t, 128> lo = ab2.template select<8, 1, 16, 1>(0, 0);
              simd<uint16_t, 128> hi = ab2.template select<8, 1, 16, 1>(0, 16);
              if constexpr (WL == 1) {
                // normed^T VNNI tiles: register [8 tok][16 u32 (kpairs of k-tiles 2pr, 2pr+1)] read as SoA
                // [VS=8 elems = tok][16 lanes = j]; lane j writes tokens ro..ro+7 of kpair j%8 of k-tile
                // 2pr + j/8 at [kt][ro/16][kp][ro%16] -> 8 contiguous u32 (no register transpose).
                simd<uint32_t, 16> jj(0, 1);
                simd<uint32_t, 16> off = (uint32_t)(abase + (2 * pr) * BM * 32 + (ro >> 4) * 512 + (ro & 15) * 4) +
                                         (jj >> 3) * (uint32_t)(BM * 32) + (jj & 7u) * 64u;
                xesimd::lsc_slm_scatter<uint32_t, 8, xesimd::lsc_data_size::u32, 16>(
                    off, ab.template bit_cast_view<uint32_t>());
              } else {
                slm_block_store<uint32_t, 64>(abase + (uint32_t)((2 * pr) * BM + ro) * 32u, lo.template bit_cast_view<uint32_t>());
                slm_block_store<uint32_t, 64>(abase + (uint32_t)((2 * pr + 1) * BM + ro) * 32u, hi.template bit_cast_view<uint32_t>());
              }
              if constexpr (INJ == 2) {
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                  simd<uint32_t, 128> bu = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached, CH::cached>(
                      (const uint32_t*)A.iw, (uint32_t)(K * 2 - 1), 3u, (uint32_t)(K * 2 - 1), (kcol + hh * 16) / 2, 0);
                  simd<bf16, 256> b = bu.template bit_cast_view<bf16>();
                  simd<uint16_t, 128> au = hh ? hi : lo;
                  simd<bf16, 128> a = au.template bit_cast_view<bf16>();
                  injd[p] = xmx::dpas<8, 8, float, float, bf16, bf16>(injd[p], b, a);
                }
              }
            }
          }
          barrier();
          if constexpr (SWP) { nkcol += KC; issue_next(nkcol); }
          // ---- DPAS ----
          if constexpr (WL == 1 && !DBG_NODPAS) {
            // swapped: accs[nh][tt] ([8 n][16 tok]) += down_w[n0+8nh.., k] (A, natural full-line 2D loads,
            // double-buffered one step = AB k-tiles ahead) x normed^T (B, VNNI tiles from SLM)
            constexpr int NSTEP = KT / AB;
            constexpr int MSG = AH * 16 * AB;          // bf16 elems per A message
            simd<uint16_t, NAM * MSG> abuf[2];
            auto loadA = [&](int st, simd<uint16_t, NAM * MSG>& dst) SYCL_ESIMD_FUNCTION {
#pragma unroll
              for (int m = 0; m < NAM; ++m)
                dst.template select<MSG, 1>(m * MSG) =
                    xesimd::lsc_load_2d<uint16_t, 16, AH, AB, false, false, CH::cached, CH::cached>(
                        A.dw, (uint32_t)(K * 2 - 1), (uint32_t)(L - 1), (uint32_t)(K * 2 - 1), kch + st * AB * 16,
                        n0 + m * AH);
            };
            loadA(0, abuf[0]);
#pragma unroll
            for (int st = 0; st < NSTEP; ++st) {
              if (st + 1 < NSTEP) loadA(st + 1, abuf[(st + 1) & 1]);
#pragma unroll
              for (int b = 0; b < AB; ++b) {
                const int kt = st * AB + b;
                simd<uint32_t, 128> bt[TTI];
#pragma unroll
                for (int tt = 0; tt < TTI; ++tt)
                  bt[tt] = slm_block_load<uint32_t, 128>(abase + (uint32_t)(kt * BM * 32 + ((tok0 >> 4) + tt) * 512));
#pragma unroll
                for (int nh = 0; nh < NH; ++nh) {
                  // message m = nh / (AH/8), block b, rows (nh % (AH/8))*8 .. +8
                  constexpr int HPM = AH / 8;
                  simd<uint16_t, 128> au = abuf[st & 1].template select<128, 1>(
                      (nh / HPM) * MSG + b * AH * 16 + (nh % HPM) * 128);
                  simd<bf16, 128> a = au.template bit_cast_view<bf16>();
#pragma unroll
                  for (int tt = 0; tt < TTI; ++tt) {
                    simd<bf16, 256> bb = bt[tt].template bit_cast_view<bf16>();
                    accs[nh * TTI + tt] = xmx::dpas<8, 8, float, float, bf16, bf16>(accs[nh * TTI + tt], bb, a);
                  }
                }
              }
            }
          } else if constexpr (WL != 1) {
          // node-2 orientation: accs[rows rg][cols ng] += A[kt] x down_w^T (WL0: transposed-d32 B loads of
          // down_w; WL2: VNNI-transform B loads of the per-call staged dwT[K][L])
          auto loadB = [&](int kk, int j) SYCL_ESIMD_FUNCTION {
            simd<bf16, 256> r;
            if constexpr (WL == 2) {
              simd<uint16_t, 256> bu = xesimd::lsc_load_2d<uint16_t, 16, 16, 1, false, true, CH::cached, CH::cached>(
                  A.dwT, (uint32_t)(L * 2 - 1), (uint32_t)(K - 1), (uint32_t)(L * 2 - 1), ng * TN + j * 16, kk);
              r = bu.template bit_cast_view<bf16>();
            } else {
              simd<uint32_t, 128> bu = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached, CH::cached>(
                  (const uint32_t*)A.dw, (uint32_t)(K * 2 - 1), (uint32_t)(L - 1), (uint32_t)(K * 2 - 1), kk / 2,
                  ng * TN + j * 16);
              r = bu.template bit_cast_view<bf16>();
            }
            return r;
          };
          if constexpr (DPF && INJ != 1 && !DBG_NODPAS) {
            // register double-buffered operands: k-tile kt+1's A (SLM) / B (L1) loads are issued before
            // k-tile kt's DPAS so their latency hides behind the XMX work
            simd<bf16, 128> a2[2][MI];
            simd<bf16, 256> b2[2][NJ];
#pragma unroll
            for (int kt = 0; kt <= KT; ++kt) {
              if (kt < KT) {
                const int kk = kch + kt * 16;
#pragma unroll
                for (int j = 0; j < NJ; ++j) b2[kt & 1][j] = loadB(kk, j);
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                  simd<uint32_t, 64> au = slm_block_load<uint32_t, 64>(abase + (uint32_t)(kt * BM + rg * TR + i * 8) * 32u);
                  a2[kt & 1][i] = au.template bit_cast_view<bf16>();
                }
              }
              if (kt > 0) {
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
#pragma unroll
                  for (int i = 0; i < MI; ++i)
                    accs[i * NJ + j] = xmx::dpas<8, 8, float, float, bf16, bf16>(accs[i * NJ + j], b2[(kt - 1) & 1][j], a2[(kt - 1) & 1][i]);
                }
              }
            }
          } else
#pragma unroll 2
          for (int kt = 0; kt < (DBG_NODPAS ? 0 : KT); ++kt) {
            const int kk = kch + kt * 16;
            simd<bf16, 128> a[MI];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
              simd<uint32_t, 64> au = slm_block_load<uint32_t, 64>(abase + (uint32_t)(kt * BM + rg * TR + i * 8) * 32u);
              a[i] = au.template bit_cast_view<bf16>();
            }
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
              simd<bf16, 256> b = loadB(kk, j);
#pragma unroll
              for (int i = 0; i < MI; ++i)
                accs[i * NJ + j] = xmx::dpas<8, 8, float, float, bf16, bf16>(accs[i * NJ + j], b, a[i]);
            }
            if constexpr (INJ == 1) {
              if (ng == 0) {
                simd<uint32_t, 128> bu = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached, CH::cached>(
                    (const uint32_t*)A.iw, (uint32_t)(K * 2 - 1), 3u, (uint32_t)(K * 2 - 1), kk / 2, 0);
                simd<bf16, 256> b = bu.template bit_cast_view<bf16>();
#pragma unroll
                for (int i = 0; i < MI; ++i) injg[i] = xmx::dpas<8, 8, float, float, bf16, bf16>(injg[i], b, a[i]);
              }
            }
          }
          }
        }
#else
        // K1_PIPE: one-barrier software pipeline -- chunk c+1 is built (loads, combine, store, SLM write into the
        // other buffer) in the same basic block as chunk c's DPAS, so XVE / XMX / memory overlap inside a thread.
        // Buffer (c+1)&1 was last read by DPAS(c-1), which every thread finished before the previous barrier.
        auto build = [&](int c, int cgv) SYCL_ESIMD_FUNCTION {
          const int kch = s * H + (c0 + c) * KC;     // chunk start col
          const uint32_t abase = C::SLM_A + (uint32_t)(cgv & 1) * C::ABUF;
          // ---- build: column pair pr (k-tiles 2pr, 2pr+1) x rows [brow, brow+RPB) -> full 64 B lines ----
          {
            const int kcol = kch + pr * 32;
            const int hcol = kcol - s * H;
            if constexpr (PFD > 0) {
#pragma unroll
              for (int p = 0; p < NP; ++p) {
                const int y = row0 + brow + p * 8;
                xesimd::lsc_prefetch_2d<uint16_t, 32, 8, 1, PFH1, CH::cached>(
                    A.res, (uint32_t)(K * 2 - 1), Hm1, (uint32_t)(K * 2 - 1), kcol + PFD * KC, y);
                xesimd::lsc_prefetch_2d<uint16_t, 32, 8, 1, PFH1, CH::cached>(
                    A.bo, (uint32_t)(H * 2 - 1), Hm1, (uint32_t)(H * 2 - 1), (hcol + PFD * KC) & (H - 1), y);
              }
            }
            simd<float, 32> nw1 = 1.0f + bf2f<32>(block_load<uint16_t, 32>(A.nw + kcol));
            simd<float, 32> iwv[4];
            if constexpr (INJ == 0 || INJ == 3) {
#pragma unroll
              for (int jj = 0; jj < 4; ++jj) iwv[jj] = bf2f<32>(block_load<uint16_t, 32>(A.iw + (size_t)jj * K + kcol));
            }
#pragma unroll
            for (int p = 0; p < NP; ++p) {
              const int ro = brow + p * 8;               // row offset inside the block
              const int y = row0 + ro;
              simd<uint16_t, 256> rt, bt;
              if constexpr (SWP) { rt = rtn[p]; bt = btn[p]; } else
              if (DBG_NOLD) { rt = (uint16_t)(0x3f80 + y + kcol); bt = (uint16_t)(0x3f00 + ro); } else {
              rt = xesimd::lsc_load_2d<uint16_t, 32, 8, 1, false, false, LDH1, CH::cached>(
                  A.res, (uint32_t)(K * 2 - 1), Hm1, (uint32_t)(K * 2 - 1), kcol, y);
              bt = xesimd::lsc_load_2d<uint16_t, 32, 8, 1, false, false, LDH1, CH::cached>(
                  A.bo, (uint32_t)(H * 2 - 1), Hm1, (uint32_t)(H * 2 - 1), hcol, y);
              }
              simd<float, 256> cf = bf2f<256>(rt);
              simd<float, 256> bf = bf2f<256>(bt);
#pragma unroll
              for (int r = 0; r < 8; ++r)
                cf.template select<32, 1>(r * 32) += bf.template select<32, 1>(r * 32) * (float)wrow[p * 8 + r];
              simd<uint16_t, 256> cb = f2bf<256>(cf);
              if (!DBG_NOCST) xesimd::lsc_store_2d<uint16_t, 32, 8, STH1, STH2>(A.comb, (uint32_t)(K * 2 - 1), Hm1, (uint32_t)(K * 2 - 1), kcol, y, cb);
              cf = bf2f<256>(cb);
              sqw.template select<128, 1>(p * 128) += half8x32(cf * cf);
#pragma unroll
              for (int r = 0; r < 8; ++r) cf.template select<32, 1>(r * 32) *= nw1;
              if constexpr (INJ == 0) {
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                  injp.template select<8, 4>(p * 32 + jj) += rowdot8x32(cf, iwv[jj]);
                }
              }
              if constexpr (INJ == 3) {
                // deferred horizontal reduction: lane partials only (2 mad per 16 lanes per row per jj)
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
                  for (int r = 0; r < 8; ++r)
                    injh[p * 4 + jj].template select<16, 1>(r * 16) +=
                        cf.template select<16, 1>(r * 32) * iwv[jj].template select<16, 1>(0) +
                        cf.template select<16, 1>(r * 32 + 16) * iwv[jj].template select<16, 1>(16);
                }
              }
              simd<uint16_t, 256> ab = f2bf<256>(cf);
              auto ab2 = ab.template bit_cast_view<uint16_t, 8, 32>();
              simd<uint16_t, 128> lo = ab2.template select<8, 1, 16, 1>(0, 0);
              simd<uint16_t, 128> hi = ab2.template select<8, 1, 16, 1>(0, 16);
              if constexpr (WL == 1) {
                // normed^T VNNI tiles: register [8 tok][16 u32 (kpairs of k-tiles 2pr, 2pr+1)] read as SoA
                // [VS=8 elems = tok][16 lanes = j]; lane j writes tokens ro..ro+7 of kpair j%8 of k-tile
                // 2pr + j/8 at [kt][ro/16][kp][ro%16] -> 8 contiguous u32 (no register transpose).
                simd<uint32_t, 16> jj(0, 1);
                simd<uint32_t, 16> off = (uint32_t)(abase + (2 * pr) * BM * 32 + (ro >> 4) * 512 + (ro & 15) * 4) +
                                         (jj >> 3) * (uint32_t)(BM * 32) + (jj & 7u) * 64u;
                xesimd::lsc_slm_scatter<uint32_t, 8, xesimd::lsc_data_size::u32, 16>(
                    off, ab.template bit_cast_view<uint32_t>());
              } else {
                slm_block_store<uint32_t, 64>(abase + (uint32_t)((2 * pr) * BM + ro) * 32u, lo.template bit_cast_view<uint32_t>());
                slm_block_store<uint32_t, 64>(abase + (uint32_t)((2 * pr + 1) * BM + ro) * 32u, hi.template bit_cast_view<uint32_t>());
              }
              if constexpr (INJ == 2) {
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                  simd<uint32_t, 128> bu = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached, CH::cached>(
                      (const uint32_t*)A.iw, (uint32_t)(K * 2 - 1), 3u, (uint32_t)(K * 2 - 1), (kcol + hh * 16) / 2, 0);
                  simd<bf16, 256> b = bu.template bit_cast_view<bf16>();
                  simd<uint16_t, 128> au = hh ? hi : lo;
                  simd<bf16, 128> a = au.template bit_cast_view<bf16>();
                  injd[p] = xmx::dpas<8, 8, float, float, bf16, bf16>(injd[p], b, a);
                }
              }
            }
          }
        };
        auto gemm = [&](int c, int cgv) SYCL_ESIMD_FUNCTION {
          const int kch = s * H + (c0 + c) * KC;     // chunk start col
          const uint32_t abase = C::SLM_A + (uint32_t)(cgv & 1) * C::ABUF;
          // ---- DPAS ----
          if constexpr (WL == 1 && !DBG_NODPAS) {
            // swapped: accs[nh][tt] ([8 n][16 tok]) += down_w[n0+8nh.., k] (A, natural full-line 2D loads,
            // double-buffered one step = AB k-tiles ahead) x normed^T (B, VNNI tiles from SLM)
            constexpr int NSTEP = KT / AB;
            constexpr int MSG = AH * 16 * AB;          // bf16 elems per A message
            simd<uint16_t, NAM * MSG> abuf[2];
            auto loadA = [&](int st, simd<uint16_t, NAM * MSG>& dst) SYCL_ESIMD_FUNCTION {
#pragma unroll
              for (int m = 0; m < NAM; ++m)
                dst.template select<MSG, 1>(m * MSG) =
                    xesimd::lsc_load_2d<uint16_t, 16, AH, AB, false, false, CH::cached, CH::cached>(
                        A.dw, (uint32_t)(K * 2 - 1), (uint32_t)(L - 1), (uint32_t)(K * 2 - 1), kch + st * AB * 16,
                        n0 + m * AH);
            };
            loadA(0, abuf[0]);
#pragma unroll
            for (int st = 0; st < NSTEP; ++st) {
              if (st + 1 < NSTEP) loadA(st + 1, abuf[(st + 1) & 1]);
#pragma unroll
              for (int b = 0; b < AB; ++b) {
                const int kt = st * AB + b;
                simd<uint32_t, 128> bt[TTI];
#pragma unroll
                for (int tt = 0; tt < TTI; ++tt)
                  bt[tt] = slm_block_load<uint32_t, 128>(abase + (uint32_t)(kt * BM * 32 + ((tok0 >> 4) + tt) * 512));
#pragma unroll
                for (int nh = 0; nh < NH; ++nh) {
                  // message m = nh / (AH/8), block b, rows (nh % (AH/8))*8 .. +8
                  constexpr int HPM = AH / 8;
                  simd<uint16_t, 128> au = abuf[st & 1].template select<128, 1>(
                      (nh / HPM) * MSG + b * AH * 16 + (nh % HPM) * 128);
                  simd<bf16, 128> a = au.template bit_cast_view<bf16>();
#pragma unroll
                  for (int tt = 0; tt < TTI; ++tt) {
                    simd<bf16, 256> bb = bt[tt].template bit_cast_view<bf16>();
                    accs[nh * TTI + tt] = xmx::dpas<8, 8, float, float, bf16, bf16>(accs[nh * TTI + tt], bb, a);
                  }
                }
              }
            }
          } else if constexpr (WL != 1) {
          // node-2 orientation: accs[rows rg][cols ng] += A[kt] x down_w^T (WL0: transposed-d32 B loads of
          // down_w; WL2: VNNI-transform B loads of the per-call staged dwT[K][L])
          auto loadB = [&](int kk, int j) SYCL_ESIMD_FUNCTION {
            simd<bf16, 256> r;
            if constexpr (WL == 2) {
              simd<uint16_t, 256> bu = xesimd::lsc_load_2d<uint16_t, 16, 16, 1, false, true, CH::cached, CH::cached>(
                  A.dwT, (uint32_t)(L * 2 - 1), (uint32_t)(K - 1), (uint32_t)(L * 2 - 1), ng * TN + j * 16, kk);
              r = bu.template bit_cast_view<bf16>();
            } else {
              simd<uint32_t, 128> bu = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached, CH::cached>(
                  (const uint32_t*)A.dw, (uint32_t)(K * 2 - 1), (uint32_t)(L - 1), (uint32_t)(K * 2 - 1), kk / 2,
                  ng * TN + j * 16);
              r = bu.template bit_cast_view<bf16>();
            }
            return r;
          };
          if constexpr (DPF && INJ != 1 && !DBG_NODPAS) {
            // register double-buffered operands: k-tile kt+1's A (SLM) / B (L1) loads are issued before
            // k-tile kt's DPAS so their latency hides behind the XMX work
            simd<bf16, 128> a2[2][MI];
            simd<bf16, 256> b2[2][NJ];
#pragma unroll
            for (int kt = 0; kt <= KT; ++kt) {
              if (kt < KT) {
                const int kk = kch + kt * 16;
#pragma unroll
                for (int j = 0; j < NJ; ++j) b2[kt & 1][j] = loadB(kk, j);
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                  simd<uint32_t, 64> au = slm_block_load<uint32_t, 64>(abase + (uint32_t)(kt * BM + rg * TR + i * 8) * 32u);
                  a2[kt & 1][i] = au.template bit_cast_view<bf16>();
                }
              }
              if (kt > 0) {
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
#pragma unroll
                  for (int i = 0; i < MI; ++i)
                    accs[i * NJ + j] = xmx::dpas<8, 8, float, float, bf16, bf16>(accs[i * NJ + j], b2[(kt - 1) & 1][j], a2[(kt - 1) & 1][i]);
                }
              }
            }
          } else
#pragma unroll 2
          for (int kt = 0; kt < (DBG_NODPAS ? 0 : KT); ++kt) {
            const int kk = kch + kt * 16;
            simd<bf16, 128> a[MI];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
              simd<uint32_t, 64> au = slm_block_load<uint32_t, 64>(abase + (uint32_t)(kt * BM + rg * TR + i * 8) * 32u);
              a[i] = au.template bit_cast_view<bf16>();
            }
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
              simd<bf16, 256> b = loadB(kk, j);
#pragma unroll
              for (int i = 0; i < MI; ++i)
                accs[i * NJ + j] = xmx::dpas<8, 8, float, float, bf16, bf16>(accs[i * NJ + j], b, a[i]);
            }
            if constexpr (INJ == 1) {
              if (ng == 0) {
                simd<uint32_t, 128> bu = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached, CH::cached>(
                    (const uint32_t*)A.iw, (uint32_t)(K * 2 - 1), 3u, (uint32_t)(K * 2 - 1), kk / 2, 0);
                simd<bf16, 256> b = bu.template bit_cast_view<bf16>();
#pragma unroll
                for (int i = 0; i < MI; ++i) injg[i] = xmx::dpas<8, 8, float, float, bf16, bf16>(injg[i], b, a[i]);
              }
            }
          }
          }
                };
        build(0, cg);
        barrier();
#pragma unroll 1
        for (int c = 0; c < nch - 1; ++c, ++cg) {
#if K1_PIPE == 1
          gemm(c, cg);
          build(c + 1, cg + 1);
#else
          build(c + 1, cg + 1);
          gemm(c, cg);
#endif
          barrier();
        }
        gemm(nch - 1, cg);
        ++cg;
#endif
        // ---- stream end: publish sumsq / inject partials, reduce over builders (fixed order) ----
        simd<float, RPB> sq = rowsum16<RPB>(sqw);
        if constexpr (INJ == 3) {
#pragma unroll
          for (int p = 0; p < NP; ++p) {
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) injp.template select<8, 4>(p * 32 + jj) = rowsum16<8>(injh[p * 4 + jj]);
          }
        }
        slm_block_store<float, RPB>(C::SLM_SQ + (uint32_t)(pr * BM + brow) * 4u, sq);
        if constexpr (INJ == 2) {
#pragma unroll
          for (int p = 0; p < NP; ++p) {
#pragma unroll
            for (int r = 0; r < 8; ++r) injp.template select<4, 1>((p * 8 + r) * 4) = injd[p].template select<4, 1>(r * 16);
          }
        }
        if constexpr (INJ == 1) {
          // GEMM rows [rg*TR, +TR) -> stored in the IJ slot of pr == 0 (ng==0 threads only)
          if (ng == 0) {
#pragma unroll
            for (int i = 0; i < MI; ++i) {
              simd<float, 32> v;
#pragma unroll
              for (int r = 0; r < 8; ++r) v.template select<4, 1>(r * 4) = injg[i].template select<4, 1>(r * 16);
              slm_block_store<float, 32>(C::SLM_IJ + (uint32_t)((rg * TR + i * 8) * 4) * 4u, v);
            }
          }
        } else {
          slm_block_store<float, RPB * 4>(C::SLM_IJ + (uint32_t)(pr * BM * 4 + brow * 4) * 4u, injp);
        }
        barrier();
        constexpr int TROWS = (WL == 1) ? STT : TR;            // GEMM-thread tokens (rows)
        const int rofs = (WL == 1) ? tok0 : rg * TR;
        simd<float, TROWS> tot = 0.0f;
#pragma unroll
        for (int pp = 0; pp < NPR; ++pp) tot += slm_block_load<float, TROWS>(C::SLM_SQ + (uint32_t)(pp * BM + rofs) * 4u);
        // builder-side (pr == 0): sumsq + inject for rows [brow, +RPB)
        simd<float, RPB> btot = 0.0f;
        simd<float, RPB * 4> bij = 0.0f;
        if (pr == 0) {
#pragma unroll
          for (int pp = 0; pp < NPR; ++pp) btot += slm_block_load<float, RPB>(C::SLM_SQ + (uint32_t)(pp * BM + brow) * 4u);
          if constexpr (INJ == 1) {
            bij = slm_block_load<float, RPB * 4>(C::SLM_IJ + (uint32_t)(brow * 4) * 4u);
          } else {
#pragma unroll
            for (int pp = 0; pp < NPR; ++pp) bij += slm_block_load<float, RPB * 4>(C::SLM_IJ + (uint32_t)(pp * BM * 4 + brow * 4) * 4u);
          }
        }
        if constexpr (FULL) {
          simd<float, TROWS> rv = rsqrt(tot * (1.0f / (float)H) + EPS);
#pragma unroll
          for (int i = 0; i < NACC; ++i) {
            simd<float, 128> v = accs[i];
            if constexpr (WL == 1) {
              // C^T tile [8 n][16 tok]: per-column (token) scale
              const int tt = i % TTI;
#pragma unroll
              for (int r = 0; r < 8; ++r) v.template select<16, 1>(r * 16) *= rv.template select<16, 1>(tt * 16);
            } else {
              const int ii = i / NJ;
#pragma unroll
              for (int r = 0; r < 8; ++r) v.template select<16, 1>(r * 16) *= (float)rv[ii * 8 + r];
            }
            float* gp = gacc + i * 128;
            if (s != 0) v += block_load<float, 128>(gp);
            if (s != S - 1) block_store<float, 128>(gp, v);
            accs[i] = v;
          }
          if (pr == 0) {
            simd<float, RPB> brv = rsqrt(btot * (1.0f / (float)H) + EPS);
            rinv_all.template select<RPB, 4>(s) = brv;
#pragma unroll
            for (int r = 0; r < RPB; ++r)
              injc.template select<4, 1>(r * 4) += bij.template select<4, 1>(r * 4) * (float)brv[r];
          }
        } else {
          if constexpr (WL == 1) {
            // partial hidden, row-major ph[ks][tok][n]: lane tok writes the 8 n values of C^T rows (SoA scatter)
            float* php = A.ph + (size_t)ks * A.Mpad * L;
#pragma unroll
            for (int i = 0; i < NACC; ++i) {
              const int nh = i / TTI, tt = i % TTI;
              simd<uint32_t, 16> tk(0, 1);
              tk += (uint32_t)(row0 + tok0 + tt * 16);
              simd<uint32_t, 16> off = (tk * (uint32_t)L + (uint32_t)(n0 + nh * 8)) * 4u;
              xesimd::lsc_scatter<float, 8, xesimd::lsc_data_size::u32, CH::none, CH::none, 16, uint32_t>(
                  php, off, accs[i], tk < (uint32_t)A.Mpad);
            }
          } else {
#pragma unroll
            for (int i = 0; i < MI; ++i) {
#pragma unroll
              for (int j = 0; j < NJ; ++j)
                xesimd::lsc_store_2d<float, 16, 8>(A.ph + (size_t)ks * A.Mpad * L, (uint32_t)(L * 4 - 1),
                                                   (uint32_t)(A.Mpad - 1), (uint32_t)(L * 4 - 1), ng * TN + j * 16,
                                                   row0 + rg * TR + i * 8, accs[i * NJ + j]);
            }
          }
          if (pr == 0) {
            block_store<float, RPB * 4>(A.pinj + ((size_t)ks * A.Mpad + row0 + brow) * 4, bij);
            block_store<float, RPB>(A.psq + (size_t)ks * A.Mpad + row0 + brow, btot);
          }
        }
      }
      if constexpr (FULL) {
        // act = bf16(silu(bf16(hidden)/4))
        if constexpr (WL == 1) {
#pragma unroll
          for (int tt = 0; tt < TTI; ++tt) {
            // pack n pairs: pk[p][tok] = act[tok][n0+2p] | act[tok][n0+2p+1] << 16, p = nh*4 + i
            simd<uint32_t, STN * 8> pk;
#pragma unroll
            for (int nh = 0; nh < NH; ++nh) {
              simd<float, 128> x = bf2f<128>(f2bf<128>(accs[nh * TTI + tt])) * 0.25f;
              simd<float, 128> y = x * sigm<128>(x);
              simd<uint16_t, 128> yb = f2bf<128>(y);
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                simd<uint32_t, 16> lo16 = yb.template select<16, 1>((2 * i) * 16);
                simd<uint32_t, 16> hi16 = yb.template select<16, 1>((2 * i + 1) * 16);
                pk.template select<16, 1>((nh * 4 + i) * 16) = lo16 | (hi16 << 16);
              }
            }
            const int tokg = row0 + tok0 + tt * 16;
            if constexpr (ORI) {
              // VNNI-tiled actv[L/2][Mpad] u32: rows = n pairs, cols = tokens -> plain 2D store
#pragma unroll
              for (int g = 0; g < STN / 16; ++g)
                xesimd::lsc_store_2d<uint32_t, 16, 8>((uint32_t*)A.act, (uint32_t)(A.Mpad * 4 - 1), (uint32_t)(L / 2 - 1),
                                                      (uint32_t)(A.Mpad * 4 - 1), tokg, n0 / 2 + g * 8,
                                                      simd<uint32_t, 128>(pk.template select<128, 1>(g * 128)));
            } else {
              simd<uint32_t, 16> tk(0, 1);
              tk += (uint32_t)tokg;
#pragma unroll
              for (int g = 0; g < STN / 16; ++g) {
                simd<uint32_t, 16> off = tk * (uint32_t)(L * 2) + (uint32_t)((n0 + g * 16) * 2);
                xesimd::lsc_scatter<uint32_t, 8, xesimd::lsc_data_size::u32, CH::none, CH::none, 16, uint32_t>(
                    (uint32_t*)A.act, off, simd<uint32_t, 128>(pk.template select<128, 1>(g * 128)), tk < (uint32_t)A.Mpad);
              }
            }
          }
        } else {
#pragma unroll
          for (int i = 0; i < MI; ++i) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
              simd<float, 128> x = bf2f<128>(f2bf<128>(accs[i * NJ + j])) * 0.25f;
              simd<float, 128> y = x * sigm<128>(x);
              simd<uint16_t, 128> yb = f2bf<128>(y);
              if constexpr (ORI) {
                // [8 tok][16 n] -> actv[n/2][tok]: pairs of adjacent n of one token are adjacent u16 in yb
                // rows; scatter lane = tok row (8 lanes), VS=8 u32 = 16 n -> transposed SoA mismatch, so
                // write each (tok, pair) u32 with a 2D store of the [8 pair][8 tok] transpose
                simd<uint32_t, 64> yu = yb.template bit_cast_view<uint32_t>();   // [8 tok][8 pair]
                simd<uint32_t, 64> tr;
#pragma unroll
                for (int pp = 0; pp < 8; ++pp) tr.template select<8, 1>(pp * 8) = yu.template select<8, 8>(pp);
                xesimd::lsc_store_2d<uint32_t, 8, 8>((uint32_t*)A.act, (uint32_t)(A.Mpad * 4 - 1), (uint32_t)(L / 2 - 1),
                                                     (uint32_t)(A.Mpad * 4 - 1), row0 + rg * TR + i * 8,
                                                     (ng * TN + j * 16) / 2, tr);
              } else {
                xesimd::lsc_store_2d<uint16_t, 16, 8>(A.act, (uint32_t)(L * 2 - 1), (uint32_t)(A.Mpad - 1),
                                                      (uint32_t)(L * 2 - 1), ng * TN + j * 16, row0 + rg * TR + i * 8, yb);
              }
            }
          }
        }
        if (pr == 0) {
          simd<uint16_t, RPB * 4> ib = f2bf<RPB * 4>(injc);
          simd<uint32_t, RPB * 2> iu = ib.template bit_cast_view<uint32_t>();
#pragma unroll
          for (int g = 0; g < RPB * 2 / 16; ++g) {
            simd<uint32_t, 16> off(0, 4);
            off += (uint32_t)(row0 + brow) * 8u + (uint32_t)(g * 64);
            simd_mask<16> ok = (off / 8u) < (uint32_t)M;
            scatter<uint32_t, 16>((uint32_t*)A.ninj, off, simd<uint32_t, 16>(iu.template select<16, 1>(g * 16)), ok);
          }
          block_store<float, RPB * 4>(A.rinv + (size_t)(row0 + brow) * 4, rinv_all);
        }
      }
      if constexpr (!FULL && K1_FIXUP) if (A.fix) {   // A.fix is launch-uniform: every barrier below is uniform
        // node 5: last-arriver fixup (deterministic-reduction-and-bit-identity s2 ticket form, no waits).
        // Every barrier below is reached by all NT threads: `old` is WG-uniform (broadcast through SLM).
        fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();   // release: own partial stores GPU-visible
        barrier();                                                             // ... for every thread before the inc
        if (t == 0) {
          simd<uint32_t, 1> off((uint32_t)rbi * 64u);                          // one 64 B line per row block
          simd<uint32_t, 1> old = atomic_update<atomic_op::inc, uint32_t, 1>(A.cnt, off, simd_mask<1>(1));
          slm_block_store<uint32_t, 4>(C::SLM_TOT, simd<uint32_t, 4>(old[0]));
        }
        barrier();
        const uint32_t old = slm_block_load<uint32_t, 4>(C::SLM_TOT)[0];
        if (old == (uint32_t)(A.ksplit - 1)) {                                // WG-uniform: last of ksplit arrivals
          fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::gpu>();   // acquire
          constexpr bool UC = (K1_FIX_LDH == 0);
          static_assert(BM == 32 && NT == 16, "fixup tile mapping assumes 32 rows x 16 threads");
          if constexpr (K1_FIX_TILE == 0) {          // 16x8 tiles: 2 row groups x 32 col groups, 4 per thread
#pragma unroll 1
            for (int i = 0; i < 4; ++i) {
              const int r0 = row0 + (i >> 1) * 16, cgi = t + (i & 1) * 16;
              if (r0 < M)
                red_tile<16, 1, UC>(M, A.Mpad, A.ksplit, A.ph, A.psq, A.pinj, A.act, A.rinv, A.ninj, r0, cgi * 8, cgi == 0);
            }
          } else if constexpr (K1_FIX_TILE == 1) {   // 16x16 tiles: 2 row groups x 16 col groups, 2 per thread
#pragma unroll 1
            for (int i = 0; i < 2; ++i) {
              const int r0 = row0 + i * 16;
              if (r0 < M)
                red_tile<16, 2, UC>(M, A.Mpad, A.ksplit, A.ph, A.psq, A.pinj, A.act, A.rinv, A.ninj, r0, t * 16, t == 0);
            }
          } else {                                   // 32x8 tiles: 32 col groups, 2 per thread
#pragma unroll 1
            for (int i = 0; i < 2; ++i) {
              const int cgi = t + i * 16;
              red_tile<32, 1, UC>(M, A.Mpad, A.ksplit, A.ph, A.psq, A.pinj, A.act, A.rinv, A.ninj, row0, cgi * 8, cgi == 0);
            }
          }
          if (t == 0) {   // self-reset: all ksplit increments of this call are already counted; next call is
                          // ordered by the kernel boundary -> graph-replay safe, no per-call memset
            simd<uint32_t, 1> off((uint32_t)rbi * 64u);
            atomic_update<atomic_op::store, uint32_t, 1>(A.cnt, off, simd<uint32_t, 1>(0u), simd_mask<1>(1));
          }
        }
      }
    });
  });
}

// split-mode reduce.  K1R_TILE=1 (default): one thread per 16 rows x RCW hidden cols, vectorized over rows
// (2D loads of the fp32 partials; ORIENT=1 uses a transposed-d32 load so the [col][row] result packs straight
// into actv pair rows).  K1R_TILE=0: node-2 shape, one thread per row.
#ifndef K1R_TILE
#define K1R_TILE 1
#endif
void launch_reduce(sycl::queue& q, int M, int Mpad, int ksplit, const float* ph, const float* psq, const float* pinj,
                   uint16_t* act, float* rinv, uint16_t* ninj) {
 if constexpr (K1R_TILE) {
  constexpr int RCW = K2_ORIENT ? 8 : 16;       // hidden cols per thread
  constexpr int NCG = L / RCW;
  const int nrg = (M + 15) / 16;
  q.submit([&](sycl::handler& h) {
    h.parallel_for<::HcbReduceKernel>(sycl::nd_range<1>((size_t)nrg * NCG, NCG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int cg = (int)it.get_local_id(0);
      const int r0 = (int)it.get_group(0) * 16;
      const int c0 = cg * RCW;
     if constexpr (K2_ORIENT) {
      red_tile<16, 1, false>(M, Mpad, ksplit, ph, psq, pinj, act, rinv, ninj, r0, c0, cg == 0);   // node 5: shared body
     } else {
      const int kps = ksplit / S;   // partials per stream
      simd<float, 16 * RCW> hid = 0.0f;   // ORIENT 1: [RCW cols][16 rows]; ORIENT 0: [16 rows][RCW cols]
      simd<float, 64> rv4;                // [row][s]
      simd<float, 64> inj = 0.0f;         // [row][j]
#pragma unroll 1
      for (int s = 0; s < S; ++s) {
        simd<float, 16> sq = 0.0f;
        simd<float, 16 * RCW> hs = 0.0f;
        simd<float, 64> is = 0.0f;
#pragma unroll 1
        for (int p = 0; p < kps; ++p) {
          const int ks = s * kps + p;
          sq += block_load<float, 16>(psq + (size_t)ks * Mpad + r0);
          const float* phk = ph + (size_t)ks * Mpad * L;
          if constexpr (K2_ORIENT)
            hs += xesimd::lsc_load_2d<float, RCW, 16, 1, true, false, CH::cached, CH::cached>(
                phk, (uint32_t)(L * 4 - 1), (uint32_t)(Mpad - 1), (uint32_t)(L * 4 - 1), c0, r0);
          else
            hs += xesimd::lsc_load_2d<float, RCW, 16, 1, false, false, CH::cached, CH::cached>(
                phk, (uint32_t)(L * 4 - 1), (uint32_t)(Mpad - 1), (uint32_t)(L * 4 - 1), c0, r0);
          if (cg == 0) is += block_load<float, 64>(pinj + ((size_t)ks * Mpad + r0) * 4);
        }
        simd<float, 16> ri = rsqrt(sq * (1.0f / (float)H) + EPS);
        rv4.template select<16, 4>(s) = ri;
        if constexpr (K2_ORIENT) {
#pragma unroll
          for (int c = 0; c < RCW; ++c) hid.template select<16, 1>(c * 16) += hs.template select<16, 1>(c * 16) * ri;
        } else {
#pragma unroll
          for (int r = 0; r < 16; ++r) hid.template select<RCW, 1>(r * RCW) += hs.template select<RCW, 1>(r * RCW) * (float)ri[r];
        }
        if (cg == 0) {
          simd<float, 64> rrep;
#pragma unroll
          for (int j = 0; j < 4; ++j) rrep.template select<16, 4>(j) = ri;
          inj += is * rrep;
        }
      }
      simd<float, 16 * RCW> x = bf2f<16 * RCW>(f2bf<16 * RCW>(hid)) * 0.25f;
      simd<float, 16 * RCW> y = x * sigm<16 * RCW>(x);
      simd<uint16_t, 16 * RCW> yb = f2bf<16 * RCW>(y);
      if constexpr (K2_ORIENT) {
        // pair p = (col c0+2i, c0+2i+1) -> actv[(c0/2)+i][r0..r0+16]
        simd<uint32_t, 8 * RCW> pk;
#pragma unroll
        for (int i = 0; i < RCW / 2; ++i) {
          simd<uint32_t, 16> lo16 = yb.template select<16, 1>((2 * i) * 16);
          simd<uint32_t, 16> hi16 = yb.template select<16, 1>((2 * i + 1) * 16);
          pk.template select<16, 1>(i * 16) = lo16 | (hi16 << 16);
        }
        xesimd::lsc_store_2d<uint32_t, 16, RCW / 2>((uint32_t*)act, (uint32_t)(Mpad * 4 - 1), (uint32_t)(L / 2 - 1),
                                                    (uint32_t)(Mpad * 4 - 1), r0, c0 / 2, pk);
      } else {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
          xesimd::lsc_store_2d<uint16_t, RCW, 8>(act, (uint32_t)(L * 2 - 1), (uint32_t)(Mpad - 1), (uint32_t)(L * 2 - 1),
                                                 c0, r0 + hf * 8, simd<uint16_t, 8 * RCW>(yb.template select<8 * RCW, 1>(hf * 8 * RCW)));
      }
      if (cg == 0) {
        block_store<float, 64>(rinv + (size_t)r0 * 4, rv4);
        simd<uint16_t, 64> ib = f2bf<64>(inj);
        simd<uint32_t, 32> iu = ib.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          simd<uint32_t, 16> off(0, 4);
          off += (uint32_t)r0 * 8u + (uint32_t)(g * 64);
          simd_mask<16> ok = (off / 8u) < (uint32_t)M;
          scatter<uint32_t, 16>((uint32_t*)ninj, off, simd<uint32_t, 16>(iu.template select<16, 1>(g * 16)), ok);
        }
      }
     }
    });
  });
 } else {
  const int nthr = (M + 15) / 16 * 16;
  q.submit([&](sycl::handler& h) {
    h.parallel_for<::HcbReduceRowKernel>(sycl::nd_range<1>((size_t)nthr, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int r = (int)it.get_global_id(0);
      if (r >= M) return;
      const int kps = ksplit / S;   // partials per stream
      simd<float, L> hid = 0.0f;
      simd<float, 4> inj = 0.0f;
      simd<float, 4> rv;
#pragma unroll 1
      for (int s = 0; s < S; ++s) {
        float sq = 0.0f;
        simd<float, L> hs = 0.0f;
        simd<float, 4> is = 0.0f;
#pragma unroll 1
        for (int p = 0; p < kps; ++p) {
          const int ks = s * kps + p;
          sq += psq[(size_t)ks * Mpad + r];
          hs += block_load<float, L>(ph + ((size_t)ks * Mpad + r) * L);
          is += block_load<float, 4>(pinj + ((size_t)ks * Mpad + r) * 4);
        }
        simd<float, 1> sv = sq * (1.0f / (float)H) + EPS;
        const float ri = rsqrt(sv)[0];
        rv[s] = ri;
        hid += hs * ri;
        inj += is * ri;
      }
      simd<float, L> x = bf2f<L>(f2bf<L>(hid)) * 0.25f;
      simd<float, L> y = x * sigm<L>(x);
      if constexpr (K2_ORIENT) {
        // VNNI-tiled actv[L/2][Mpad] u32: pair p of row r at (p * Mpad + r)
        simd<uint16_t, L> yb = f2bf<L>(y);
        simd<uint32_t, L / 2> yu = yb.template bit_cast_view<uint32_t>();
#pragma unroll
        for (int g = 0; g < L / 32; ++g) {
          simd<uint32_t, 16> off(0, 1);
          off = (off + (uint32_t)(g * 16)) * (uint32_t)(Mpad * 4) + (uint32_t)(r * 4);
          scatter<uint32_t, 16>((uint32_t*)act, off, simd<uint32_t, 16>(yu.template select<16, 1>(g * 16)));
        }
      } else {
        block_store<uint16_t, L>(act + (size_t)r * L, f2bf<L>(y));
      }
      block_store<float, 4>(rinv + (size_t)r * 4, rv);
      simd<uint16_t, 4> ib = f2bf<4>(inj);
      simd<uint32_t, 2> iu = ib.template bit_cast_view<uint32_t>();
      block_store<uint32_t, 2>((uint32_t*)ninj + (size_t)r * 2, iu);
    });
  });
 }
}

struct K2Args {
  const uint16_t* act; const uint16_t* uw; const uint16_t* comb; const uint16_t* nw; const float* rinv;
  uint16_t* mixed; int M;
};

void launch_k2(sycl::queue& q, const K2Args A) {
  const int rb = (A.M + BM2 - 1) / BM2;
  const int cb = H / BHW;
  const int nwg = rb * cb;
  q.submit([&](sycl::handler& h) {
    h.parallel_for<::HcbK2Kernel>(sycl::nd_range<1>((size_t)nwg * T2, T2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int t = (int)it.get_local_id(0);
      const int wg = (int)it.get_group(0);
      const int rbi = wg / cb, cbi = wg % cb;
      const int rt = t / K2_CT, ct = t % K2_CT;
      const int M = A.M;
      const int R0 = rbi * BM2 + rt * TR2;
      const uint32_t Hm1 = (uint32_t)M - 1u;
      simd<float, TR2 * 4> rv = block_load<float, TR2 * 4>(A.rinv + (size_t)R0 * 4);   // padded buffer
#pragma unroll 1
      for (int ht = 0; ht < K2_HT; ++ht) {
        const int h0 = cbi * BHW + (ct * K2_HT + ht) * 16;
        simd<float, 128> acc[S][2];
#pragma unroll
        for (int s = 0; s < S; ++s) { acc[s][0] = 0.0f; acc[s][1] = 0.0f; }
#pragma unroll 4
        for (int k = 0; k < L / 16; ++k) {
          simd<uint16_t, 256> at = xesimd::lsc_load_2d<uint16_t, 16, 16, 1, false, false, CH::cached, CH::cached>(
              A.act, (uint32_t)(L * 2 - 1), Hm1, (uint32_t)(L * 2 - 1), k * 16, R0);
          simd<uint16_t, 128> a0u = at.template select<128, 1>(0);
          simd<uint16_t, 128> a1u = at.template select<128, 1>(128);
          simd<bf16, 128> a0 = a0u.template bit_cast_view<bf16>();
          simd<bf16, 128> a1 = a1u.template bit_cast_view<bf16>();
#pragma unroll
          for (int s = 0; s < S; ++s) {
            simd<uint32_t, 128> bu = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached, CH::cached>(
                (const uint32_t*)A.uw, (uint32_t)(L * 2 - 1), (uint32_t)(K - 1), (uint32_t)(L * 2 - 1), k * 8,
                s * H + h0);
            simd<bf16, 256> b = bu.template bit_cast_view<bf16>();
            acc[s][0] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[s][0], b, a0);
            acc[s][1] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[s][1], b, a1);
          }
        }
        // epilogue: mixed = 0.25 * sum_s sigmoid(bf16(gate_s)) * normed_s
        simd<float, 256> mix = 0.0f;
#pragma unroll
        for (int s = 0; s < S; ++s) {
          simd<float, 16> nw1 = 1.0f + bf2f<16>(block_load<uint16_t, 16>(A.nw + s * H + h0));
          simd<uint16_t, 256> ctile = xesimd::lsc_load_2d<uint16_t, 16, 16, 1, false, false, CH::streaming, CH::cached>(
              A.comb, (uint32_t)(K * 2 - 1), Hm1, (uint32_t)(K * 2 - 1), s * H + h0, R0);
          simd<float, 256> cf = bf2f<256>(ctile);
          simd<float, 256> g;
          g.template select<128, 1>(0) = acc[s][0];
          g.template select<128, 1>(128) = acc[s][1];
          g = sigm<256>(bf2f<256>(f2bf<256>(g)));
#pragma unroll
          for (int r = 0; r < 16; ++r) {
            simd<float, 16> nv = cf.template select<16, 1>(r * 16) * rv[r * 4 + s];
            nv = nv * nw1;
            nv = bf2f<16>(f2bf<16>(nv));
            mix.template select<16, 1>(r * 16) += g.template select<16, 1>(r * 16) * nv;
          }
        }
        simd<uint16_t, 256> ob = f2bf<256>(mix * 0.25f);
        xesimd::lsc_store_2d<uint16_t, 16, 8>(A.mixed, (uint32_t)(H * 2 - 1), Hm1, (uint32_t)(H * 2 - 1), h0, R0,
                                              simd<uint16_t, 128>(ob.template select<128, 1>(0)));
        xesimd::lsc_store_2d<uint16_t, 16, 8>(A.mixed, (uint32_t)(H * 2 - 1), Hm1, (uint32_t)(H * 2 - 1), h0, R0 + 8,
                                              simd<uint16_t, 128>(ob.template select<128, 1>(128)));
      }
    });
  });
}

// K2, swapped orientation (K2_ORIENT=1): thread = h [h0, h0+8*NH) x tokens [R0, R0+16) x 4 streams.
// accs[s][nh] = gate^T tile [8 h][16 tok] += up_w[s*H+h0+8nh.., k] (A: natural 2D loads, 16 k x NBlocks 2 =
// full 64 B lines) x act^T (B: VNNI tiles straight from actv[L/2][Mpad] with a plain 2D load, 2 k-tiles).
// Node 4 epilogue memory choreography (tunables):
//   K2_CPF 0: combined^T loaded in the epilogue (node 3); 1: lsc_prefetch_2d of the 4 stream tiles at the top
//          of the h-tile (before the k loop), epilogue load unchanged; 2: the 4 real transposed-d32 loads are
//          issued before the k loop and held in registers across the DPAS mainloop.
//          3: lsc_prefetch_2d issued inside the mainloop at k == K2_CPF_K.  K2_CPF_L1 = prefetch L1 hint,
//          K2_CLH = L1 hint of the combined^T load itself.
//   K2_ST  0: per-thread lsc_scatter of mixed (16 B per token row, node 3); 1: each thread scatters its
//          [h][tok] tile (transposed by the SoA->AoS LSC store) into a WG SLM tile mixed_s[BM2][BHW] bf16
//          (row-major), ONE uniform WG barrier after all h-tiles, then every thread 2D-block-stores RPT2 whole
//          row segments (BHW*2 bytes each; surface height M-1 clips rows >= M in hardware).
#ifndef K2_CPF
#define K2_CPF 0
#endif
#ifndef K2_ST
#define K2_ST 0
#endif
#ifndef K2_CPF_L1
#define K2_CPF_L1 CH::cached      // L1 hint of the K2_CPF 1/3 prefetch (CH::uncached = L3 only)
#endif
#ifndef K2_CPF_K
#define K2_CPF_K 128              // K2_CPF 3: k (of L=256) at which the prefetch is issued
#endif
#ifndef K2_DBG_NOSIG
#define K2_DBG_NOSIG 0            // debug ablation (wrong output): no sigmoid in the K2o epilogue
#endif
#ifndef K2_DBG_NOCL
#define K2_DBG_NOCL 0             // debug ablation (wrong output): no combined^T load in the K2o epilogue
#endif
#ifndef K2_DBG_NODPAS
#define K2_DBG_NODPAS 0           // debug ablation (wrong output): no up-GEMM mainloop loads/DPAS
#endif
#ifndef K2_REV
#define K2_REV 1                  // default 1 (measured 0.9698/0.9706 vs 0.9715/0.9716 ms, bitwise identical). 1: K2o walks row blocks last-to-first, so the combined rows K1 wrote last (still in L3) are read first
#endif
#ifndef K2_CLH
#define K2_CLH CH::streaming      // L1 hint of the combined^T epilogue load (node 3: streaming)
#endif
constexpr uint32_t K2_SLM = K2_ST ? (uint32_t)BM2 * BHW * 2 : 0;
constexpr int RPT2 = BM2 / T2;   // mixed rows stored per thread under K2_ST=1
static_assert(!K2_ST || (BM2 % T2 == 0 && (RPT2 <= 8 || RPT2 % 8 == 0)), "K2_ST row split");
static_assert(!K2_ST || BHW <= 32 || BHW % 32 == 0, "K2_ST width split");
static_assert(K2_SLM <= 64 * 1024, "K2 SLM");
void launch_k2o(sycl::queue& q, const K2Args A, int Mpad) {
  constexpr int NH = K2S_NH, HW = 8 * NH;
  const int rb = (A.M + BM2 - 1) / BM2;
  const int cb = H / BHW;
  const int nwg = rb * cb;
  q.submit([&](sycl::handler& h) {
    h.parallel_for<::HcbK2oKernel>(sycl::nd_range<1>((size_t)nwg * T2, T2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      if constexpr (K2_ST) slm_init<K2_SLM>();
      const int t = (int)it.get_local_id(0);
      const int wg = (int)it.get_group(0);
      const int rbi = K2_REV ? (rb - 1 - wg / cb) : wg / cb, cbi = wg % cb;   // K2_REV: newest K1 rows (L3-hot) first
      const int rt = t / K2_CT, ct = t % K2_CT;
      const int M = A.M;
      const int R0 = rbi * BM2 + rt * TR2;
      const uint32_t Hm1 = (uint32_t)M - 1u;
      simd<float, TR2 * 4> rv4 = block_load<float, TR2 * 4>(A.rinv + (size_t)R0 * 4);   // [tok][4], padded buffer
#pragma unroll 1
      for (int ht = 0; ht < K2_HT; ++ht) {
        const int hl = (ct * K2_HT + ht) * HW;     // h offset inside the WG tile
        const int h0 = cbi * BHW + hl;
#if K2_CPF == 1
#pragma unroll
        for (int s = 0; s < S; ++s)
          xesimd::lsc_prefetch_2d<uint16_t, HW, 16, 1, K2_CPF_L1, CH::cached>(
              A.comb, (uint32_t)(K * 2 - 1), Hm1, (uint32_t)(K * 2 - 1), s * H + h0, R0);
#endif
#if K2_CPF == 2
        simd<uint32_t, HW * 8> ctr[S];
#pragma unroll
        for (int s = 0; s < S; ++s)
          ctr[s] = xesimd::lsc_load_2d<uint32_t, HW / 2, 16, 1, true, false, K2_CLH, CH::cached>(
              (const uint32_t*)A.comb, (uint32_t)(K * 2 - 1), Hm1, (uint32_t)(K * 2 - 1), (s * H + h0) / 2, R0);
#endif
        simd<float, 128> acc[S][NH];
#pragma unroll
        for (int s = 0; s < S; ++s) {
#pragma unroll
          for (int nh = 0; nh < NH; ++nh) acc[s][nh] = 0.0f;
        }
#pragma unroll 2
        for (int k = 0; k < (K2_DBG_NODPAS ? 0 : L); k += 32) {
          simd<uint32_t, 256> bt = xesimd::lsc_load_2d<uint32_t, 16, 16, 1, false, false, CH::cached, CH::cached>(
              (const uint32_t*)A.act, (uint32_t)(Mpad * 4 - 1), (uint32_t)(L / 2 - 1), (uint32_t)(Mpad * 4 - 1), R0, k / 2);
#if K2_CPF == 3
          // mid-mainloop prefetch of the 4 combined stream tiles (uniform scalar condition, no divergence)
          if (k == K2_CPF_K) {
#pragma unroll
            for (int s = 0; s < S; ++s)
              xesimd::lsc_prefetch_2d<uint16_t, HW, 16, 1, K2_CPF_L1, CH::cached>(
                  A.comb, (uint32_t)(K * 2 - 1), Hm1, (uint32_t)(K * 2 - 1), s * H + h0, R0);
          }
#endif
#pragma unroll
          for (int s = 0; s < S; ++s) {
            simd<uint16_t, HW * 32> au = xesimd::lsc_load_2d<uint16_t, 16, HW, 2, false, false, CH::cached, CH::cached>(
                A.uw, (uint32_t)(L * 2 - 1), (uint32_t)(K - 1), (uint32_t)(L * 2 - 1), k, s * H + h0);
#pragma unroll
            for (int b = 0; b < 2; ++b) {
              simd<uint32_t, 128> bu = bt.template select<128, 1>(b * 128);
              simd<bf16, 256> bb = bu.template bit_cast_view<bf16>();
#pragma unroll
              for (int nh = 0; nh < NH; ++nh) {
                simd<uint16_t, 128> a16 = au.template select<128, 1>(b * HW * 16 + nh * 128);
                simd<bf16, 128> a = a16.template bit_cast_view<bf16>();
                acc[s][nh] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[s][nh], bb, a);
              }
            }
          }
        }
        // epilogue in [h][tok]: mixed^T = 0.25 * sum_s sigmoid(bf16(gate_s)) * normed_s
        simd<float, HW * 16> mix = 0.0f;
#pragma unroll
        for (int s = 0; s < S; ++s) {
          simd<float, HW> nw1 = 1.0f + bf2f<HW>(block_load<uint16_t, HW>(A.nw + s * H + h0));
          simd<float, 16> rvs = rv4.template select<16, 4>(s);
          // combined^T as [h pair][tok] u32 (transposed-d32 load: 16 tokens x HW h)
#if K2_CPF == 2
          simd<uint32_t, HW * 8> ct = ctr[s];
#elif K2_DBG_NOCL
          simd<uint32_t, HW * 8> ct = 0x3f803f80u;   // debug ablation only (1.0 bf16 pairs)
#else
          simd<uint32_t, HW * 8> ct = xesimd::lsc_load_2d<uint32_t, HW / 2, 16, 1, true, false, K2_CLH, CH::cached>(
              (const uint32_t*)A.comb, (uint32_t)(K * 2 - 1), Hm1, (uint32_t)(K * 2 - 1), (s * H + h0) / 2, R0);
#endif
#pragma unroll
          for (int hp = 0; hp < HW / 2; ++hp) {
            simd<uint32_t, 16> u = ct.template select<16, 1>(hp * 16);
            simd<uint32_t, 16> ulo = u << 16;
            simd<uint32_t, 16> uhi = u & 0xFFFF0000u;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int hh = 2 * hp + e;                       // h - h0
              simd<float, 16> cf = (e ? uhi : ulo).template bit_cast_view<float>();
              simd<float, 16> nv = cf * rvs;
              nv = nv * (float)nw1[hh];
              nv = bf2f<16>(f2bf<16>(nv));
              simd<float, 16> g = acc[s][hh / 8].template select<16, 1>((hh % 8) * 16);
#if !K2_DBG_NOSIG
              g = sigm<16>(bf2f<16>(f2bf<16>(g)));
#endif
              mix.template select<16, 1>(hh * 16) += g * nv;
            }
          }
        }
        simd<uint16_t, HW * 16> ob = f2bf<HW * 16>(mix * 0.25f);
        simd<uint32_t, HW * 8> pk;
#pragma unroll
        for (int hp = 0; hp < HW / 2; ++hp) {
          simd<uint32_t, 16> lo16 = ob.template select<16, 1>((2 * hp) * 16);
          simd<uint32_t, 16> hi16 = ob.template select<16, 1>((2 * hp + 1) * 16);
          pk.template select<16, 1>(hp * 16) = lo16 | (hi16 << 16);
        }
        simd<uint32_t, 16> tk(0, 1);
#if K2_ST
        // SoA pk[hp][tok] -> AoS row tok of the SLM tile: lane tok writes HW/2 u32 at (rt*16+tok, hl)
        simd<uint32_t, 16> soff = (tk + (uint32_t)(rt * TR2)) * (uint32_t)(BHW * 2) + (uint32_t)(hl * 2);
        xesimd::lsc_slm_scatter<uint32_t, HW / 2, xesimd::lsc_data_size::u32, 16>(soff, pk);
#else
        tk += (uint32_t)R0;
        simd<uint32_t, 16> off = tk * (uint32_t)(H * 2) + (uint32_t)(h0 * 2);
        xesimd::lsc_scatter<uint32_t, HW / 2, xesimd::lsc_data_size::u32, CH::none, CH::none, 16, uint32_t>(
            (uint32_t*)A.mixed, off, pk, tk < (uint32_t)M);
#endif
      }
#if K2_ST
      // one uniform WG barrier (every thread runs the same K2_HT h-tiles; no early exit anywhere above)
      barrier();
      // thread t stores rows [t*RPT2, +RPT2) of the WG tile as whole BHW*2-byte row segments
      constexpr int SW = BHW < 32 ? BHW : 32;          // store width (u16), <= 64 B per row
      constexpr int SH = RPT2 < 8 ? RPT2 : 8;          // store height (rows), <= 8
      simd<uint16_t, RPT2 * BHW> mt = slm_block_load<uint16_t, RPT2 * BHW>((uint32_t)(t * RPT2 * BHW * 2));
      auto mv = mt.template bit_cast_view<uint16_t, RPT2, BHW>();
      const int Y0 = rbi * BM2 + t * RPT2;
#pragma unroll
      for (int r = 0; r < RPT2; r += SH) {
#pragma unroll
        for (int c = 0; c < BHW; c += SW) {
          simd<uint16_t, SH * SW> blk = mv.template select<SH, 1, SW, 1>(r, c);
          xesimd::lsc_store_2d<uint16_t, SW, SH>(A.mixed, (uint32_t)(H * 2 - 1), Hm1, (uint32_t)(H * 2 - 1),
                                                cbi * BHW + c, Y0 + r, blk);
        }
      }
#endif
    });
  });
}

// WLOAD=2 staging: dwT[k][n] = down_w[n][k] (bf16), one thread per 16 n x 16 k tile, per call
void launch_dwT(sycl::queue& q, const uint16_t* dw, uint16_t* dwT) {
  constexpr int NT_ = (L / 16) * (K / 16);
  q.submit([&](sycl::handler& h) {
    h.parallel_for<::HcbDwTKernel>(sycl::nd_range<1>((size_t)NT_, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const int g = (int)it.get_global_id(0);
      const int nb = g % (L / 16), kb = g / (L / 16);
      // transposed-d32: [8 kp][16 n] u32, u32 = (dw[n][2kp], dw[n][2kp+1])
      simd<uint32_t, 128> u = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, CH::cached, CH::cached>(
          (const uint32_t*)dw, (uint32_t)(K * 2 - 1), (uint32_t)(L - 1), (uint32_t)(K * 2 - 1), kb * 8, nb * 16);
      simd<uint16_t, 256> o;   // [16 k][16 n]
#pragma unroll
      for (int kp = 0; kp < 8; ++kp) {
        simd<uint32_t, 16> v = u.template select<16, 1>(kp * 16);
        o.template select<16, 1>((2 * kp) * 16) = convert<uint16_t>(v & 0xFFFFu);
        o.template select<16, 1>((2 * kp + 1) * 16) = convert<uint16_t>(v >> 16);
      }
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
        xesimd::lsc_store_2d<uint16_t, 16, 8>(dwT, (uint32_t)(L * 2 - 1), (uint32_t)(K - 1), (uint32_t)(L * 2 - 1),
                                              nb * 16, kb * 16 + hf * 8, simd<uint16_t, 128>(o.template select<128, 1>(hf * 128)));
    });
  });
}


int choose_ksplit(int M) {
  if (M >= SPLIT_THRESHOLD_M) return 1;
  const int rb = (M + CS::BM - 1) / CS::BM;
  int ks = 4;
  while (ks < 32 && ks < K / CS::KC && rb * ks < K1_WG_TARGET) ks *= 2;
  return ks;
}

// K1_FIXUP row-block arrival counters: one 64 B line per 32-row block, only used while ksplit <= K1_FIX_MAXKS
// (M < SPLIT_THRESHOLD_M), so a fixed SPLIT_THRESHOLD_M / 32 lines cover every M. Zeroed once; the last arriver of
// each block resets its own counter, so no per-call memset is needed and graph replay stays correct. Shared by all
// calls on a device: concurrent calls on two streams of the same device are not supported.
constexpr int CNT_WORDS = SPLIT_THRESHOLD_M / CS::BM * 16;
constexpr int64_t MAX_CHUNK_ROWS = SPLIT_THRESHOLD_M - 128;
static_assert(MAX_CHUNK_ROWS % CS::BM == 0, "chunk rows");
uint32_t* fixup_counters(const at::Tensor& like) {
  static std::mutex mu;
  static std::vector<at::Tensor*> per_device;
  std::lock_guard<std::mutex> lock(mu);
  const int dev = like.get_device();
  if ((int)per_device.size() <= dev) per_device.resize(dev + 1, nullptr);
  if (per_device[dev] == nullptr) {
    // Leaked on purpose: outlives every captured graph and avoids teardown-order issues at exit.
    per_device[dev] = new at::Tensor(at::zeros({CNT_WORDS}, like.options().dtype(at::kInt)));
  }
  return reinterpret_cast<uint32_t*>(per_device[dev]->data_ptr<int32_t>());
}

at::Tensor zero_inject_weight(const at::Tensor& like) {
  static std::mutex mu;
  static std::vector<at::Tensor*> per_device;
  std::lock_guard<std::mutex> lock(mu);
  const int dev = like.get_device();
  if ((int)per_device.size() <= dev) per_device.resize(dev + 1, nullptr);
  if (per_device[dev] == nullptr) per_device[dev] = new at::Tensor(at::zeros({S, K}, like.options()));
  return *per_device[dev];
}
}  // namespace
}  // namespace hcb

namespace at::native::xpu {

SGL_KERNEL_EXPORT void qwen4_hc_boundary(
    at::Tensor& combined,
    at::Tensor& mixed,
    at::Tensor& next_inject_logits,
    const at::Tensor& residual,
    const at::Tensor& block_output,
    const at::Tensor& inject_logits,
    const at::Tensor& norm_weight,
    const at::Tensor& down_w,
    const at::Tensor& up_w,
    const std::optional<at::Tensor>& inject_w,
    double eps,
    int64_t hc_count) {
  using namespace hcb;
  TORCH_CHECK(hc_count == S, "qwen4_hc_boundary: hc_count must be ", S);
  TORCH_CHECK((float)eps == EPS, "qwen4_hc_boundary: eps must be ", EPS);
  const at::Tensor iw = inject_w.has_value() ? *inject_w : zero_inject_weight(residual);
  for (const at::Tensor* t : std::initializer_list<const at::Tensor*>{
           &combined, &mixed, &next_inject_logits, &residual, &block_output, &inject_logits, &norm_weight, &down_w, &up_w,
        &iw}) {
    TORCH_CHECK(t->is_xpu() && t->scalar_type() == at::kBFloat16 && t->is_contiguous(),
                "qwen4_hc_boundary: tensors must be contiguous bf16 XPU tensors");
  }
  const int64_t M = residual.size(0);
  TORCH_CHECK(residual.dim() == 2 && residual.size(1) == K, "residual must be [M, ", K, "]");
  TORCH_CHECK(block_output.dim() == 2 && block_output.size(0) == M && block_output.size(1) == H,
              "block_output must be [M, ", H, "]");
  TORCH_CHECK(inject_logits.dim() == 2 && inject_logits.size(0) == M && inject_logits.size(1) == S,
              "inject_logits must be [M, ", S, "]");
  TORCH_CHECK(norm_weight.numel() == K, "norm_weight must have ", K, " elements");
  TORCH_CHECK(down_w.dim() == 2 && down_w.size(0) == L && down_w.size(1) == K, "down_w must be [", L, ", ", K, "]");
  TORCH_CHECK(up_w.dim() == 2 && up_w.size(0) == K && up_w.size(1) == L, "up_w must be [", K, ", ", L, "]");
  TORCH_CHECK(iw.dim() == 2 && iw.size(0) == S && iw.size(1) == K, "inject_w must be [", S, ", ", K, "]");
  TORCH_CHECK(combined.sizes() == residual.sizes(), "combined must match residual");
  TORCH_CHECK(mixed.dim() == 2 && mixed.size(0) == M && mixed.size(1) == H, "mixed must be [M, ", H, "]");
  TORCH_CHECK(next_inject_logits.sizes() == inject_logits.sizes(), "next_inject_logits must be [M, ", S, "]");
  if (M == 0) return;

  c10::DeviceGuard guard(residual.device());
  auto& q = at::xpu::getCurrentXPUStream().queue();
  // Rows go in chunks below SPLIT_THRESHOLD_M so every chunk takes the split-K path with the in-K1 fixup: at
  // M = 8192 / 16384 that is 1.2x faster than the single-pass path, and it caps the fp32 partials at ~32 MB.
  const int nchunk = (int)((M + MAX_CHUNK_ROWS - 1) / MAX_CHUNK_ROWS);
  const int chunk = (int)((M + nchunk - 1) / nchunk + CS::BM - 1) / CS::BM * CS::BM;
  const int cpad = (chunk + 127) / 128 * 128;
  const int last = (int)(M - (M - 1) / chunk * chunk);
  const int ks_max = std::max(choose_ksplit(std::min<int64_t>(chunk, M)), choose_ksplit(last));
  const auto f32 = residual.options().dtype(at::kFloat);
  // Rows past M of every intermediate are never read for a stored output, so plain empty allocations do.
  at::Tensor act = at::empty({(int64_t)cpad * L}, residual.options());
  at::Tensor rinv = at::empty({(int64_t)cpad * S}, f32);
  at::Tensor ph = at::empty({(int64_t)ks_max * cpad * L}, f32);
  at::Tensor psq = at::empty({(int64_t)ks_max * cpad}, f32);
  at::Tensor pinj = at::empty({(int64_t)ks_max * cpad * S}, f32);

  for (int64_t r0 = 0; r0 < M; r0 += chunk) {
    const int m = (int)std::min<int64_t>(chunk, M - r0);
    const int Mpad = (m + 127) / 128 * 128;
    const int ksplit = choose_ksplit(m);
    K1Args a{};
    a.res = (const uint16_t*)residual.data_ptr() + r0 * K;
    a.bo = (const uint16_t*)block_output.data_ptr() + r0 * H;
    a.inj = (const uint16_t*)inject_logits.data_ptr() + r0 * S;
    a.nw = (const uint16_t*)norm_weight.data_ptr();
    a.dw = (const uint16_t*)down_w.data_ptr();
    a.iw = (const uint16_t*)iw.data_ptr();
    a.dwT = nullptr;
    a.comb = (uint16_t*)combined.data_ptr() + r0 * K;
    a.act = (uint16_t*)act.data_ptr();
    a.rinv = rinv.data_ptr<float>();
    a.ninj = (uint16_t*)next_inject_logits.data_ptr() + r0 * S;
    a.ph = ph.data_ptr<float>();
    a.psq = psq.data_ptr<float>();
    a.pinj = pinj.data_ptr<float>();
    a.gacc = nullptr;
    a.M = m;
    a.Mpad = Mpad;
    a.ksplit = ksplit;
    a.fix = (K1_FIXUP && ksplit <= K1_FIX_MAXKS) ? 1 : 0;
    a.cnt = a.fix ? fixup_counters(residual) : nullptr;
    launch_k1<false, CS, (K1_INJ_MODE == 1 ? 0 : K1_INJ_MODE)>(q, a);
    if (!a.fix) launch_reduce(q, m, Mpad, ksplit, a.ph, a.psq, a.pinj, a.act, a.rinv, a.ninj);

    K2Args b{};
    b.act = a.act;
    b.uw = (const uint16_t*)up_w.data_ptr();
    b.comb = a.comb;
    b.nw = a.nw;
    b.rinv = a.rinv;
    b.mixed = (uint16_t*)mixed.data_ptr() + r0 * H;
    b.M = m;
    if constexpr (K2_ORIENT) launch_k2o(q, b, Mpad);
    else launch_k2(q, b);
  }
}

}  // namespace at::native::xpu
