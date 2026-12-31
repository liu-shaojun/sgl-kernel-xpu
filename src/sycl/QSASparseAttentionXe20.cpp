#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cute/tensor.hpp>
#include <limits>
#include <optional>
#include <sycl/sycl.hpp>

#include "Utils.h"
#include "sgl_kernel_export.h"

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
using Bf16Dpas = cute::XE_DPAS_TT<1, float, cute::bfloat16_t>;
using DpasTraits = cute::MMA_Traits<Bf16Dpas>;
// Qwen3.8-Flash-Next only: 256-wide heads require exactly 16 subgroups of 16 lanes in this mapping.
constexpr int kHeadDim = 256;
constexpr int kTileSize = 16;
constexpr int kShortSplitSize = 64;
constexpr int kLongSplitSize = 128;

template <int SplitSize>
struct QSASplitKernel {
  const bf16* q;
  const bf16* k;
  const bf16* v;
  const int32_t* slots;
  bf16* output;
  float* partial;
  float* stats;
  int64_t rows;
  int64_t heads;
  int64_t kv_heads;
  int64_t cache_tokens;
  int64_t topk;
  int64_t splits;
  float scale;

  [[sycl::reqd_sub_group_size(16)]]
  void operator()(sycl::nd_item<1> item) const {
    const int64_t group = item.get_group(0);
    const int64_t split = group % splits;
    const int64_t head = (group / splits) % heads;
    const int64_t row = group / (splits * heads);
    const int64_t kv_head = head / (heads / kv_heads);
    const int dim = item.get_local_id(0);
    const int dim_tile = dim / kTileSize;
    const int lane = dim % kTileSize;
    auto wg = item.get_group();
    float* scores = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kTileSize]>(wg);
    float* weights = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kTileSize]>(wg);
    int32_t* selected = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[kTileSize]>(wg);
    float* state = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[3]>(wg);
    float* partial_scores = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kTileSize * kTileSize]>(wg);

    float numerator = 0.0f;
    if (dim == 0) {
      state[0] = -INFINITY;
      state[1] = 0.0f;
    }

    const int64_t end = split * SplitSize + sycl::min(static_cast<int64_t>(SplitSize), topk - split * SplitSize);
    for (int64_t start = split * SplitSize; start < end;) {
      const bool valid_column = dim_tile < topk - start;
      const int64_t column = valid_column ? start + dim_tile : 0;
      const int32_t slot = valid_column ? slots[row * topk + column] : -1;
      // Mask invalid cache slots before scoring or gathering K and V.
      if (lane == 0) selected[dim_tile] = slot >= 0 && static_cast<int64_t>(slot) < cache_tokens ? slot : -1;
      // Publish selected slots before other subgroups gather K and V.
      item.barrier(sycl::access::fence_space::local_space);
      const int d = dim_tile * kTileSize;
      const int query_dim = DpasTraits::ALayout{}(lane, 0);
      const cute::bfloat16_t query_value =
          sycl::bit_cast<cute::bfloat16_t>(q[(row * heads + head) * kHeadDim + d + query_dim]);
      cute::bfloat16_t key_values[kTileSize];
      for (int j = 0; j < kTileSize; ++j) {
        // The DPAS B fragment interleaves reduction dimensions and token columns.
        const int coordinate = DpasTraits::BLayout{}(lane, j);
        const int token_idx = coordinate % kTileSize;
        const int key_dim = coordinate / kTileSize;
        const int32_t key_slot = selected[token_idx];
        const int64_t offset = (static_cast<int64_t>(key_slot) * kv_heads + kv_head) * kHeadDim;
        key_values[j] = key_slot >= 0 ? sycl::bit_cast<cute::bfloat16_t>(k[offset + d + key_dim]) : cute::bfloat16_t{};
      }
      float partial_score[1] = {};
      auto query = cute::make_tensor(cute::make_rmem_ptr(&query_value), cute::make_layout(cute::Shape<cute::Int<1>>{}));
      auto key =
          cute::make_tensor(cute::make_rmem_ptr(key_values), cute::make_layout(cute::Shape<cute::Int<kTileSize>>{}));
      auto score =
          cute::make_tensor(cute::make_rmem_ptr(partial_score), cute::make_layout(cute::Shape<cute::Int<1>>{}));
      cute::gemm(cute::MMA_Atom<Bf16Dpas>{}, query, key, score);
      partial_scores[dim_tile * kTileSize + DpasTraits::CLayout{}(lane, 0)] = partial_score[0];
      // Finish writing all subgroup QK partials before summing them into scores.
      item.barrier(sycl::access::fence_space::local_space);
      if (dim < kTileSize) {
        float score = 0.0f;
        for (int i = 0; i < kTileSize; ++i)
          score += partial_scores[i * kTileSize + dim];
        scores[dim] = selected[dim] >= 0 ? score * scale : -INFINITY;
      }
      // Publish every tile score before lane zero computes the softmax.
      item.barrier(sycl::access::fence_space::local_space);

      if (dim == 0) {
        float tile_max = -INFINITY;
        for (int t = 0; t < kTileSize; ++t)
          tile_max = sycl::fmax(tile_max, scores[t]);
        state[2] = 1.0f;
        if (tile_max != -INFINITY) {
          const float next_max = sycl::fmax(state[0], tile_max);
          state[2] = state[0] == -INFINITY ? 0.0f : sycl::exp(state[0] - next_max);
          float tile_sum = 0.0f;
          for (int t = 0; t < kTileSize; ++t) {
            weights[t] = scores[t] == -INFINITY ? 0.0f : sycl::exp(scores[t] - next_max);
            tile_sum += weights[t];
          }
          state[0] = next_max;
          state[1] = state[1] * state[2] + tile_sum;
        } else {
          for (int t = 0; t < kTileSize; ++t)
            weights[t] = 0.0f;
        }
      }
      // Publish weights and the rescaling factor before all lanes update P*V.
      item.barrier(sycl::access::fence_space::local_space);
      numerator *= state[2];
      const int prob_idx = DpasTraits::ALayout{}(lane, 0);
      const cute::bfloat16_t probability = sycl::bit_cast<cute::bfloat16_t>(static_cast<bf16>(weights[prob_idx]));
      cute::bfloat16_t value_fragments[kTileSize];
      for (int j = 0; j < kTileSize; ++j) {
        const int coordinate = DpasTraits::BLayout{}(lane, j);
        const int token_idx = coordinate / kTileSize;
        const int value_dim = dim_tile * kTileSize + coordinate % kTileSize;
        const int32_t value_slot = selected[token_idx];
        const int64_t offset = (static_cast<int64_t>(value_slot) * kv_heads + kv_head) * kHeadDim;
        value_fragments[j] =
            value_slot >= 0 ? sycl::bit_cast<cute::bfloat16_t>(v[offset + value_dim]) : cute::bfloat16_t{};
      }
      float weighted_value[1] = {};
      auto prob = cute::make_tensor(cute::make_rmem_ptr(&probability), cute::make_layout(cute::Shape<cute::Int<1>>{}));
      auto values = cute::make_tensor(
          cute::make_rmem_ptr(value_fragments), cute::make_layout(cute::Shape<cute::Int<kTileSize>>{}));
      auto value =
          cute::make_tensor(cute::make_rmem_ptr(weighted_value), cute::make_layout(cute::Shape<cute::Int<1>>{}));
      cute::gemm(cute::MMA_Atom<Bf16Dpas>{}, prob, values, value);
      numerator += weighted_value[0];
      // Finish reading shared slots and weights before the next tile overwrites them.
      if (end - start <= kTileSize) break;
      item.barrier(sycl::access::fence_space::local_space);
      start += kTileSize;
    }

    if (splits == 1) {
      output[(row * heads + head) * kHeadDim + dim] = static_cast<bf16>(state[1] > 0.0f ? numerator / state[1] : 0.0f);
    } else {
      const int64_t index = split * rows * heads + row * heads + head;
      partial[index * kHeadDim + dim] = numerator;
      if (dim == 0) {
        stats[index * 2] = state[0];
        stats[index * 2 + 1] = state[1];
      }
    }
  }
};

// Prefill path: one WG per (row, kv head) runs all G <= 8 query heads of the group as the DPAS M rows, so each
// selected K / V row is gathered once per row instead of once per (head, split).
#if defined(__clang__)
typedef short qsa_s8 __attribute__((ext_vector_type(8)));
typedef int qsa_i8 __attribute__((ext_vector_type(8)));
typedef float qsa_f8 __attribute__((ext_vector_type(8)));
typedef uint32_t qsa_u8 __attribute__((ext_vector_type(8)));
#else
// Host pass stand-ins; the device pass never runs them.
template <typename T>
struct qsa_v8 {
  T v[8];
  qsa_v8() = default;
  qsa_v8(T x) {
    for (int i = 0; i < 8; ++i)
      v[i] = x;
  }
  T& operator[](int i) {
    return v[i];
  }
  const T& operator[](int i) const {
    return v[i];
  }
};
typedef qsa_v8<short> qsa_s8;
typedef qsa_v8<int> qsa_i8;
typedef qsa_v8<float> qsa_f8;
typedef qsa_v8<uint32_t> qsa_u8;
#endif
}  // namespace
#if defined(__clang__)
typedef int qsa_i2 __attribute__((ext_vector_type(2)));
#else
struct qsa_i2 { int x, y; };
#endif
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL qsa_f8 intel_sub_group_bf16_bf16_matrix_mad_k16(qsa_s8 a, qsa_i8 b, qsa_f8 acc);
typedef unsigned short qsa_us4 __attribute__((ext_vector_type(4)));
// IGC 2D block-read builtin (LSC 2D load, 4 rows x 16 u16, NBlocks=1; same builtin cute's XE_2D_U16x4x16_LD_N uses)
// args: base, width_bytes-1, height_rows-1, pitch_bytes-1, {x elems, y rows}; lane n gets rows 0..3 of column n
SYCL_EXTERNAL extern "C" qsa_us4 __builtin_IB_subgroup_block_read_flat_u16_m4k16v1(
    intptr_t baseoffset, int width_minus_one, int height_minus_one, int pitch_minus_one, qsa_i2 coord);
// 4 token rows x 16 bf16 cols -> VNNI pairs: dst[0] = {V[r0][n],V[r0+1][n]}, dst[1] = {V[r0+2][n],V[r0+3][n]}
inline void qsa_v2d_load_4x16(const void* base, int width_b, int pitch_b, int x, uint32_t* dst) {
  qsa_i2 c;
  c.x = x;
  c.y = 0;
  const qsa_us4 r = __builtin_IB_subgroup_block_read_flat_u16_m4k16v1(
      reinterpret_cast<intptr_t>(base), width_b - 1, 3, pitch_b - 1, c);
  dst[0] = static_cast<uint32_t>(r[0]) | (static_cast<uint32_t>(r[1]) << 16);
  dst[1] = static_cast<uint32_t>(r[2]) | (static_cast<uint32_t>(r[3]) << 16);
}
#else
inline void qsa_v2d_load_4x16(const void*, int, int, int, uint32_t* dst) {
  dst[0] = dst[1] = 0;
}
inline qsa_f8 intel_sub_group_bf16_bf16_matrix_mad_k16(qsa_s8, qsa_i8, qsa_f8 c) {
  return c;
}
#endif
namespace {

constexpr int kPrefillGroup = 8;    // DPAS M rows = query heads per kv head (padded)
constexpr int kPrefillChunk = 256;  // tokens per WG iteration: 16 subgroups x 16 tokens
constexpr int kPrefillMinRows = 128;
// decode rows from which the grouped split-K kernel replaces QSASplitKernel (env SGL_QSA_DECODE_GQA_MIN_ROWS, 0 = off)
constexpr int kDecodeGqaMinRows = 1;

struct QSAPrefillKernel {
  const bf16* q;
  const bf16* k;
  const bf16* v;
  const int32_t* slots;
  bf16* output;
  int64_t heads;
  int64_t kv_heads;
  int64_t cache_tokens;
  int64_t topk;
  float scale;
  int use_v2d;  // host-checked: V base 64 B aligned and row pitch a multiple of 64 B
  // Split-K (decode): WG (row, kv head, split) reads tokens [split * split_tokens, +split_tokens) and,
  // with splits > 1, writes unnormalized partials and (max, sum) stats in QSAMergeKernel's layout.
  int64_t splits = 1;
  int64_t split_tokens = 0;  // a multiple of kPrefillChunk; 0 = all of topk
  float* partial = nullptr;
  float* stats = nullptr;
  int64_t rows = 0;

  [[sycl::reqd_sub_group_size(16)]]
  void operator()(sycl::nd_item<1> item) const {
    const int64_t split = item.get_group(0) % splits;
    const int64_t group = item.get_group(0) / splits;
    const int64_t kv_head = group % kv_heads;
    const int64_t row = group / kv_heads;
    const int G = static_cast<int>(heads / kv_heads);
    const int64_t begin = split * split_tokens;
    const int64_t end = split_tokens > 0 ? sycl::min(topk, begin + split_tokens) : topk;
    const int lid = item.get_local_id(0);
    auto sg = item.get_sub_group();
    const int sgid = sg.get_group_linear_id();
    const int lane = sg.get_local_linear_id();
    auto wg = item.get_group();
    // Q and P in the DPAS A layout: element (m, k) at [k * 8 + m]
    uint16_t* qk = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint16_t[kHeadDim * kPrefillGroup]>(wg);
    uint16_t* pk = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint16_t[kPrefillChunk * kPrefillGroup]>(wg);
    float* sc = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kPrefillGroup * kPrefillChunk]>(wg);
    int32_t* sel = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[kPrefillChunk]>(wg);
    // per head: running max, running sum, rescale of this chunk
    float* st = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[3 * kPrefillGroup]>(wg);
    // per 16-token tile of the chunk: 1 = four valid 4-token runs (2D V path)
    int32_t* runok = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[kPrefillChunk / 16]>(wg);

    const uint16_t* qrow = reinterpret_cast<const uint16_t*>(q) + (row * heads + kv_head * G) * kHeadDim;
    for (int i = lid; i < kHeadDim * kPrefillGroup; i += kHeadDim) {
      const int m = i / kHeadDim, d = i % kHeadDim;
      qk[d * kPrefillGroup + m] = m < G ? qrow[m * kHeadDim + d] : uint16_t{0};
    }
    if (lid < kPrefillGroup) {
      st[lid] = -INFINITY;
      st[kPrefillGroup + lid] = 0.0f;
    }
    const uint16_t* kb16 = reinterpret_cast<const uint16_t*>(k);
    const uint16_t* vb16 = reinterpret_cast<const uint16_t*>(v);
    const int64_t kv_stride = kv_heads * kHeadDim;
    const int d0 = sgid * 16;
    qsa_f8 o = 0.0f;

    for (int64_t c0 = begin; c0 < end; c0 += kPrefillChunk) {
      // this lane's token of the subgroup's 16-token tile
      const int64_t t = c0 + sgid * 16 + lane;
      int32_t slot = t < end ? slots[row * topk + t] : -1;
      if (slot >= 0 && static_cast<int64_t>(slot) >= cache_tokens) slot = -1;
      sel[sgid * 16 + lane] = slot;
      {
        // run check for this subgroup's 16-token tile (subgroup-uniform result)
        const int32_t head = sycl::select_from_group(sg, slot, lane & ~3);
        const bool ok = slot >= 0 && head >= 0 && slot == head + (lane & 3);
        const bool all = sycl::all_of_group(sg, ok);
        if (lane == 0) runok[sgid] = (all && use_v2d) ? 1 : 0;
      }
      item.barrier(sycl::access::fence_space::local_space);  // Q (first chunk) and the slots are visible

      // S[m][token] for the subgroup's 16 tokens over all 256 dims
      {
        const qsa_u8* krow = reinterpret_cast<const qsa_u8*>(kb16 + (slot >= 0 ? slot : 0) * kv_stride + kv_head * kHeadDim);
        qsa_f8 s = 0.0f;
#pragma unroll
        for (int kb = 0; kb < kHeadDim / 16; ++kb) {
          qsa_u8 kw = slot >= 0 ? krow[kb] : qsa_u8(0u);
          const qsa_s8 a = *reinterpret_cast<const qsa_s8*>(qk + (kb * 16 + lane) * kPrefillGroup);
          s = intel_sub_group_bf16_bf16_matrix_mad_k16(a, sycl::bit_cast<qsa_i8>(kw), s);
        }
#pragma unroll
        for (int m = 0; m < kPrefillGroup; ++m)
          sc[m * kPrefillChunk + sgid * 16 + lane] = slot >= 0 ? s[m] * scale : -INFINITY;
      }
      item.barrier(sycl::access::fence_space::local_space);

      // online softmax: subgroup m < 8 owns head m
      if (sgid < kPrefillGroup) {
        const int m = sgid;
        float x[kPrefillChunk / 16];
        float tmax = -INFINITY;
#pragma unroll
        for (int i = 0; i < kPrefillChunk / 16; ++i) {
          x[i] = sc[m * kPrefillChunk + i * 16 + lane];
          tmax = sycl::fmax(tmax, x[i]);
        }
        tmax = sycl::reduce_over_group(sg, tmax, sycl::maximum<float>());
        const float old_max = st[m];
        const float next_max = sycl::fmax(old_max, tmax);
        float alpha = 1.0f, psum = 0.0f;
        if (next_max != -INFINITY) {
          alpha = old_max == -INFINITY ? 0.0f : sycl::exp(old_max - next_max);
#pragma unroll
          for (int i = 0; i < kPrefillChunk / 16; ++i) {
            const float p = x[i] == -INFINITY ? 0.0f : sycl::exp(x[i] - next_max);
            psum += p;
            pk[(i * 16 + lane) * kPrefillGroup + m] = sycl::bit_cast<uint16_t>(static_cast<bf16>(p));
          }
        } else {
#pragma unroll
          for (int i = 0; i < kPrefillChunk / 16; ++i)
            pk[(i * 16 + lane) * kPrefillGroup + m] = 0;
        }
        psum = sycl::reduce_over_group(sg, psum, sycl::plus<float>());
        sycl::group_barrier(sg);
        if (lane == 0) {
          st[m] = next_max;
          st[kPrefillGroup + m] = st[kPrefillGroup + m] * alpha + psum;
          st[2 * kPrefillGroup + m] = alpha;
        }
      }
      item.barrier(sycl::access::fence_space::local_space);

      // O[m][d0 + lane] = O * alpha + P[m][chunk] V[chunk][d0 + lane]
#pragma unroll
      for (int m = 0; m < kPrefillGroup; ++m)
        o[m] *= st[2 * kPrefillGroup + m];
      const int64_t nt = sycl::min(static_cast<int64_t>(kPrefillChunk), end - c0);
      const int v_pitch_b = static_cast<int>(kv_stride * 2);
      const int v_x = static_cast<int>(kv_head * kHeadDim + d0);
      // one 16-token AV step; runok[kb] (subgroup-uniform) picks the 2D-run supply or node 0's masked gather
      auto av_step = [&](int kb) {
        qsa_i8 vb;
        if (runok[kb]) {
          uint32_t w[8];
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const int32_t r0 = sel[kb * 16 + 4 * g];
            qsa_v2d_load_4x16(vb16 + static_cast<int64_t>(r0) * kv_stride, v_pitch_b, v_pitch_b, v_x, w + 2 * g);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j)
            vb[j] = static_cast<int>(w[j]);
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int32_t s0 = sel[kb * 16 + 2 * j], s1 = sel[kb * 16 + 2 * j + 1];
            const uint32_t lo = s0 >= 0 ? vb16[s0 * kv_stride + kv_head * kHeadDim + d0 + lane] : 0u;
            const uint32_t hi = s1 >= 0 ? vb16[s1 * kv_stride + kv_head * kHeadDim + d0 + lane] : 0u;
            vb[j] = static_cast<int>(lo | (hi << 16));
          }
        }
        const qsa_s8 a = *reinterpret_cast<const qsa_s8*>(pk + (kb * 16 + lane) * kPrefillGroup);
        o = intel_sub_group_bf16_bf16_matrix_mad_k16(a, vb, o);
      };
      const int nkb = static_cast<int>((nt + 15) / 16);
      int kb = 0;
      for (; kb + 1 < nkb; kb += 2) {
        if (runok[kb] & runok[kb + 1]) {
          // two 16-token steps = eight 4x16 2D loads in flight before the first DPAS
          uint32_t w[16];
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            const int32_t r0 = sel[kb * 16 + 4 * g];
            qsa_v2d_load_4x16(vb16 + static_cast<int64_t>(r0) * kv_stride, v_pitch_b, v_pitch_b, v_x, w + 2 * g);
          }
          qsa_i8 vb0, vb1;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            vb0[j] = static_cast<int>(w[j]);
            vb1[j] = static_cast<int>(w[8 + j]);
          }
          const qsa_s8 a0 = *reinterpret_cast<const qsa_s8*>(pk + (kb * 16 + lane) * kPrefillGroup);
          const qsa_s8 a1 = *reinterpret_cast<const qsa_s8*>(pk + ((kb + 1) * 16 + lane) * kPrefillGroup);
          o = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, vb0, o);
          o = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, vb1, o);
        } else {
          av_step(kb);
          av_step(kb + 1);
        }
      }
      if (kb < nkb) av_step(kb);
      item.barrier(sycl::access::fence_space::local_space);  // slots / scores / P free for the next chunk
    }

    if (splits > 1) {
#pragma unroll
      for (int m = 0; m < kPrefillGroup; ++m) {
        if (m < G) {
          const int64_t index = split * rows * heads + row * heads + kv_head * G + m;
          partial[index * kHeadDim + d0 + lane] = o[m];
          if (sgid == 0 && lane == 0) {
            stats[index * 2] = st[m];
            stats[index * 2 + 1] = st[kPrefillGroup + m];
          }
        }
      }
      return;
    }
    bf16* orow = output + (row * heads + kv_head * G) * kHeadDim + d0 + lane;
#pragma unroll
    for (int m = 0; m < kPrefillGroup; ++m) {
      if (m < G) {
        const float l = st[kPrefillGroup + m];
        orow[m * kHeadDim] = static_cast<bf16>(l > 0.0f ? o[m] / l : 0.0f);
      }
    }
  }
};

struct QSAMergeKernel {
  const float* partial;
  const float* stats;
  bf16* output;
  int64_t heads;
  int64_t rows;
  int64_t splits;

  void operator()(sycl::nd_item<1> item) const {
    const int64_t group = item.get_group(0);
    const int dim = item.get_local_id(0);
    float maximum = -INFINITY;
    for (int64_t split = 0; split < splits; ++split) {
      const int64_t index = split * rows * heads + group;
      maximum = sycl::fmax(maximum, stats[index * 2]);
    }
    float sum = 0.0f;
    float numerator = 0.0f;
    if (maximum != -INFINITY) {
      for (int64_t split = 0; split < splits; ++split) {
        const int64_t index = split * rows * heads + group;
        if (stats[index * 2 + 1] > 0.0f) {
          const float weight = sycl::exp(stats[index * 2] - maximum);
          sum += weight * stats[index * 2 + 1];
          numerator += weight * partial[index * kHeadDim + dim];
        }
      }
    }
    output[group * kHeadDim + dim] = static_cast<bf16>(sum > 0.0f ? numerator / sum : 0.0f);
  }
};

}  // namespace

SGL_KERNEL_EXPORT at::Tensor qsa_sparse_attention(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const at::Tensor& token_slots,
    std::optional<double> softmax_scale) {
  CHECK_INPUT(3, q);
  CHECK_INPUT(3, k_cache);
  CHECK_INPUT(3, v_cache);
  CHECK_INPUT(2, token_slots);
  TORCH_CHECK(
      q.device() == k_cache.device() && q.device() == v_cache.device() && q.device() == token_slots.device(),
      "QSA tensors must be on the same XPU device");
  CHECK_SHAPE(token_slots, q.size(0), token_slots.size(1));
  TORCH_CHECK(
      q.scalar_type() == at::kBFloat16 && k_cache.scalar_type() == at::kBFloat16 &&
          v_cache.scalar_type() == at::kBFloat16,
      "QSA only supports BF16 Q/K/V");
  TORCH_CHECK(token_slots.scalar_type() == at::kInt, "QSA token_slots must be int32");
  TORCH_CHECK(
      q.size(2) == kHeadDim && k_cache.size(2) == kHeadDim && v_cache.size(2) == kHeadDim,
      "QSA head dimension must be 256");
  CHECK_SAME_SHAPE(k_cache, v_cache);
  TORCH_CHECK(
      q.size(1) > 0 && k_cache.size(1) > 0 && q.size(1) % k_cache.size(1) == 0,
      "QSA requires matching K/V caches and query heads divisible by KV heads");
  const double scale = softmax_scale.value_or(0.0) == 0.0 ? 1.0 / std::sqrt(kHeadDim) : *softmax_scale;
  TORCH_CHECK(std::isfinite(scale), "QSA softmax scale must be finite");

  c10::DeviceGuard guard(q.device());
  auto out = at::empty_like(q);
  const int64_t rows = q.size(0);
  const int64_t heads = q.size(1);
  const int64_t kv_heads = k_cache.size(1);
  const int64_t topk = token_slots.size(1);
  if (rows == 0) return out;
  if (topk == 0) return at::zeros_like(q);
  auto& queue = at::xpu::getCurrentXPUStream().queue();
  static const bool prefill_enabled = [] {
    const char* e = std::getenv("SGL_QSA_PREFILL_KERNEL");
    return e == nullptr || e[0] != '0';
  }();
  if (prefill_enabled && rows >= kPrefillMinRows && heads / kv_heads <= kPrefillGroup &&
      k_cache.stride(0) == kv_heads * kHeadDim && v_cache.stride(0) == kv_heads * kHeadDim) {
    // V operand 2D block loads need a 64 B aligned surface base (every token row start) and a pitch in [64 B, 2^24);
    // otherwise every tile keeps the per-token masked gather.
    const int64_t v_pitch_b = kv_heads * kHeadDim * static_cast<int64_t>(sizeof(bf16));
    const int use_v2d = ((reinterpret_cast<uintptr_t>(v_cache.data_ptr()) & 63u) == 0 && (v_pitch_b & 63) == 0 &&
                         v_pitch_b < (int64_t{1} << 24))
                            ? 1
                            : 0;
    queue.submit([&](sycl::handler& cgh) {
      cgh.parallel_for(
          sycl::nd_range<1>(static_cast<size_t>(rows) * kv_heads * kHeadDim, kHeadDim),
          QSAPrefillKernel{
              reinterpret_cast<const bf16*>(q.data_ptr<at::BFloat16>()),
              reinterpret_cast<const bf16*>(k_cache.data_ptr<at::BFloat16>()),
              reinterpret_cast<const bf16*>(v_cache.data_ptr<at::BFloat16>()),
              token_slots.data_ptr<int32_t>(),
              reinterpret_cast<bf16*>(out.data_ptr<at::BFloat16>()),
              heads,
              kv_heads,
              k_cache.size(0),
              topk,
              static_cast<float>(scale),
              use_v2d});
    });
    return out;
  }
  // Decode: the grouped kernel with split-K gathers each selected K / V row once per (row, kv head)
  // for all query heads of the group, instead of once per (head, split) as QSASplitKernel does.
  static const int64_t decode_gqa_min_rows = [] {
    const char* e = std::getenv("SGL_QSA_DECODE_GQA_MIN_ROWS");
    return e != nullptr ? std::strtoll(e, nullptr, 10) : int64_t{kDecodeGqaMinRows};
  }();
  if (decode_gqa_min_rows > 0 && rows >= decode_gqa_min_rows && heads / kv_heads <= kPrefillGroup &&
      k_cache.stride(0) == kv_heads * kHeadDim && v_cache.stride(0) == kv_heads * kHeadDim) {
    const int64_t v_pitch_b = kv_heads * kHeadDim * static_cast<int64_t>(sizeof(bf16));
    const int use_v2d = ((reinterpret_cast<uintptr_t>(v_cache.data_ptr()) & 63u) == 0 && (v_pitch_b & 63) == 0 &&
                         v_pitch_b < (int64_t{1} << 24))
                            ? 1
                            : 0;
    static const int64_t split_tokens = [] {
      const char* e = std::getenv("SGL_QSA_DECODE_GQA_SPLIT");
      const int64_t v = e != nullptr ? std::strtoll(e, nullptr, 10) : int64_t{kPrefillChunk};
      return std::max<int64_t>(kPrefillChunk, v / kPrefillChunk * kPrefillChunk);
    }();
    const int64_t dsplits = (topk - 1) / split_tokens + 1;
    at::Tensor dpartial, dstats;
    if (dsplits > 1) {
      dpartial = at::empty({dsplits, rows, heads, kHeadDim}, q.options().dtype(at::kFloat));
      dstats = at::empty({dsplits, rows, heads, 2}, q.options().dtype(at::kFloat));
    }
    QSAPrefillKernel kernel{
        reinterpret_cast<const bf16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const bf16*>(k_cache.data_ptr<at::BFloat16>()),
        reinterpret_cast<const bf16*>(v_cache.data_ptr<at::BFloat16>()),
        token_slots.data_ptr<int32_t>(),
        reinterpret_cast<bf16*>(out.data_ptr<at::BFloat16>()),
        heads,
        kv_heads,
        k_cache.size(0),
        topk,
        static_cast<float>(scale),
        use_v2d};
    kernel.splits = dsplits;
    kernel.split_tokens = dsplits > 1 ? split_tokens : 0;
    kernel.partial = dsplits > 1 ? dpartial.data_ptr<float>() : nullptr;
    kernel.stats = dsplits > 1 ? dstats.data_ptr<float>() : nullptr;
    kernel.rows = rows;
    queue.submit([&](sycl::handler& cgh) {
      cgh.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kv_heads * dsplits * kHeadDim, kHeadDim), kernel);
    });
    if (dsplits > 1) {
      queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(rows) * heads * kHeadDim, kHeadDim),
            QSAMergeKernel{
                dpartial.data_ptr<float>(),
                dstats.data_ptr<float>(),
                reinterpret_cast<bf16*>(out.data_ptr<at::BFloat16>()),
                heads,
                rows,
                dsplits});
      });
    }
    return out;
  }
  const int split_size = topk <= 512 ? kShortSplitSize : kLongSplitSize;
  const int64_t splits = (topk - 1) / split_size + 1;
  TORCH_CHECK(
      rows <= std::numeric_limits<int64_t>::max() / topk &&
          rows <= std::numeric_limits<int64_t>::max() / kHeadDim / heads / splits,
      "QSA slot or partial-buffer offsets exceed int64");
  at::Tensor partial, stats;
  if (splits > 1) {
    partial = at::empty({splits, rows, heads, kHeadDim}, q.options().dtype(at::kFloat));
    stats = at::empty({splits, rows, heads, 2}, q.options().dtype(at::kFloat));
  }

  auto launch_split = [&]<int SplitSize>() {
    queue.submit([&](sycl::handler& cgh) {
      cgh.parallel_for(
          sycl::nd_range<1>(static_cast<size_t>(rows) * heads * splits * kHeadDim, kHeadDim),
          QSASplitKernel<SplitSize>{
              reinterpret_cast<const bf16*>(q.data_ptr<at::BFloat16>()),
              reinterpret_cast<const bf16*>(k_cache.data_ptr<at::BFloat16>()),
              reinterpret_cast<const bf16*>(v_cache.data_ptr<at::BFloat16>()),
              token_slots.data_ptr<int32_t>(),
              reinterpret_cast<bf16*>(out.data_ptr<at::BFloat16>()),
              splits > 1 ? partial.data_ptr<float>() : nullptr,
              splits > 1 ? stats.data_ptr<float>() : nullptr,
              rows,
              heads,
              kv_heads,
              k_cache.size(0),
              topk,
              splits,
              static_cast<float>(scale)});
    });
  };
  if (topk <= 512) {
    launch_split.template operator()<kShortSplitSize>();
  } else {
    launch_split.template operator()<kLongSplitSize>();
  }
  if (splits > 1) {
    queue.submit([&](sycl::handler& cgh) {
      cgh.parallel_for(
          sycl::nd_range<1>(static_cast<size_t>(rows) * heads * kHeadDim, kHeadDim),
          QSAMergeKernel{
              partial.data_ptr<float>(),
              stats.data_ptr<float>(),
              reinterpret_cast<bf16*>(out.data_ptr<at::BFloat16>()),
              heads,
              rows,
              splits});
    });
  }
  return out;
}
