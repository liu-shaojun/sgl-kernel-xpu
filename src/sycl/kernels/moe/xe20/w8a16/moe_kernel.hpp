/***************************************************************************************************
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/

// 8-bit FP8 E4M3 weight, BF16 activation grouped GEMM for Xe2 (BMG).
// Weights use column-major inner layout `(N, K)` with `Stride<_1, int>`
// so LSC hardware performs native 64B VNNI loads (`XE_LOAD_2D_VNNI`).

#pragma once

#include "../common/block_2d_copy_d.hpp"
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/float8.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/platform/platform.h"
#include "cutlass/util/packed_stride.hpp"
#include "ko_tuning.h"
#include "moe_mainloop.hpp"

#pragma clang diagnostic ignored "-Wpass-failed"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// [impl node 3] KO_B_CACHE=1: an L1-uncached / L3-cached variant of cute's 8-bit VNNI 2D block
// load, used only for the fp8 weight (B) register loads; same payload, same register layout.
namespace cute {
template <int Bits, int Height, int Width, int BlockWidth = Width>
struct KO_XE_LOAD_2D_VNNI_L1UC : XE_Copy_Op_2D_Base<Bits, Height, Width, Width / BlockWidth> {
  static_assert(Bits == 8 || Bits == 16, "Unsupported data size");
  template <typename T>
  CUTE_HOST_DEVICE static void copy(const int* payload, T* dst) {
#ifdef CUTE_ARCH_COPY_XE_ENABLED
    using namespace intel;
    auto& dv = *reinterpret_cast<storage_vector_t<T, Width * Height * Bits / sg_size>*>(dst);
    asm("lsc_load_block2d.ugm.uc.ca (M1, 1)  %0:d%2.%3x%4x%5nt flat[%1+(0,0)]"
        : "=rw"(dv)
        : "rw.u"(payload), "P"(Bits), "P"(Width / BlockWidth), "P"(BlockWidth), "P"(Height));
#else
    CUTE_INVALID_CONTROL_PATH("Cannot use Xe block 2D copy atom on non-Xe hardware");
#endif
  }
  using PREFETCH = XE_PREFETCH_2D<Bits, Height, Width>;
};
template <int B, int H, int W, int BW>
struct is_xe_block_2d_atom<KO_XE_LOAD_2D_VNNI_L1UC<B, H, W, BW>> : std::true_type {};
template <class XMode, class YMode, typename ValType, typename TiledStrides, int CopyBits, int Height, int Width,
          int BlockWidth>
struct Copy_Traits<KO_XE_LOAD_2D_VNNI_L1UC<CopyBits, Height, Width, BlockWidth>, XMode, YMode, ValType, TiledStrides>
    : Xe2DLoadTraitsBase<KO_XE_LOAD_2D_VNNI_L1UC<CopyBits, Height, Width, BlockWidth>, XMode, YMode, ValType,
                         TiledStrides> {
  using Super = Xe2DLoadTraitsBase<KO_XE_LOAD_2D_VNNI_L1UC<CopyBits, Height, Width, BlockWidth>, XMode, YMode,
                                   ValType, TiledStrides>;
  using Super::Super;
  static constexpr int BV = 32 / CopyBits;
  using DstLayout = XeInterleavedLayout<Layout<Shape<Int<BV>, Int<BlockWidth>, Int<Height / BV>, Int<Width / BlockWidth>>,
                                               Stride<Int<Width>, _1, Int<Width * BV>, Int<BlockWidth>>>,
                                        CopyBits, sizeof_bits_v<ValType>>;
  using RefLayout = DstLayout;
  using SrcLayout = decltype(replace<0>(RefLayout{}, Layout<Shape<intel::_SGSize>, Stride<_0>>{}));
};
}  // namespace cute

// [impl node 4] KO_XTP_L3=1: L1-uncached / L3-cached 2D block prefetch for the cross-tile
// prefetch (brings the next tile's first blocks into L3 only). Mirrors cute's XE_PREFETCH_2D
// traits and make_block_2d_prefetch(tiled_copy) with a different cache-control suffix.
namespace cute {
template <int Bits, int Height, int Width, int BlockWidth = Width>
struct KO_XE_PREFETCH_2D_L3 : XE_Copy_Op_2D_Base<Bits, Height, Width> {
  CUTE_HOST_DEVICE static void copy(const int* payload) {
#ifdef CUTE_ARCH_COPY_XE_ENABLED
    asm("lsc_load_block2d.ugm.uc.ca (M1, 1)  %%null:d%1.%2x%3nn flat[%0+(0,0)]"
        :: "rw.u"(payload), "P"(Bits), "P"(Width), "P"(Height));
#else
    CUTE_INVALID_CONTROL_PATH("Cannot use Xe block 2D copy atom on non-Xe hardware");
#endif
  }
  using PREFETCH = KO_XE_PREFETCH_2D_L3;
};
template <int B, int H, int W, int BW>
struct is_xe_block_2d_atom<KO_XE_PREFETCH_2D_L3<B, H, W, BW>> : std::true_type {};
template <class XMode, class YMode, typename ValType, typename TiledStrides, int CopyBits, int Height, int Width,
          int BlockWidth>
struct Copy_Traits<KO_XE_PREFETCH_2D_L3<CopyBits, Height, Width, BlockWidth>, XMode, YMode, ValType, TiledStrides>
    : Xe2DTraitsBase<KO_XE_PREFETCH_2D_L3<CopyBits, Height, Width, BlockWidth>, XMode, YMode, ValType, TiledStrides> {
  using DstLayout = XeInterleavedLayout<Layout<Shape<Int<Width>, Int<Height>>>, CopyBits, sizeof_bits_v<ValType>>;
  using RefLayout = DstLayout;
  using SrcLayout = decltype(replace<0>(RefLayout{}, Layout<Shape<intel::_SGSize>, Stride<_0>>{}));
  using Op = KO_XE_PREFETCH_2D_L3<CopyBits, Height, Width, BlockWidth>;
  using Super = Xe2DTraitsBase<Op, XMode, YMode, ValType, TiledStrides>;
  using Traits = typename Super::Traits;
  using ThrID = typename Super::ThrID;
  using Super::Super;
  using AtomShape = Shape<Int<Op::AtomHeight>, Int<Op::AtomWidth>>;
  using BlockShape = AtomShape;
  template <class SEngine, class SLayout, class DEngine, class DLayout>
  CUTE_DEVICE friend constexpr void copy_unpack(
      Traits const& traits, Tensor<SEngine, SLayout> const& src, Tensor<DEngine, DLayout>& dst) {
    using SrcLayoutT = typename Traits::SrcLayout;
    static_assert(is_counting_layout_v<SLayout>, "Source tensor must be a coordinate tensor.");
    static_assert(size(SLayout{}) * Super::ValBits == size<1>(SrcLayoutT{}), "Source tensor size does not match copy atom size.");
    traits.template update_payload<Super::ValBits>(src.data().coord_);
    Op::copy(traits.payload);
  }
};
template <class Copy_Atom, class LayoutCopy_TV, class ShapeTiler_MN>
CUTE_HOST_DEVICE auto ko_make_l3_prefetch(TiledCopy<Copy_Atom, LayoutCopy_TV, ShapeTiler_MN> const& tiled_copy) {
  using TCopy = TiledCopy<Copy_Atom, LayoutCopy_TV, ShapeTiler_MN>;
  using ValType = typename Copy_Atom::ValType;
  constexpr int SGCount = typename TCopy::TiledNumThr{} / typename TCopy::AtomNumThr{};
  auto& traits = detail::as_block_2d_traits(tiled_copy);
  auto x_mode = traits.get_x_mode();
  auto y_mode = traits.get_y_mode();
  using XM = decltype(x_mode);
  using YM = decltype(y_mode);
  using Shp = ShapeTiler_MN;
  constexpr auto shape_x = get<XM::value>(Shp{});
  constexpr auto shape_y = get<YM::value>(Shp{});
  constexpr auto width = cute::gcd(shape_x, 512 / sizeof_bits_v<ValType>);
  constexpr int n_sg_x = cute::gcd(SGCount, ceil_div(shape_x, width));
  constexpr int n_sg_y = SGCount / n_sg_x;
  constexpr auto height = cute::min(32, ceil_div(shape_y, n_sg_y));
  using CopyType = int_byte_t<sizeof(ValType)>;
  using CopyOp = KO_XE_PREFETCH_2D_L3<sizeof_bits_v<CopyType>, height,
                                      ceil_div(width * sizeof_bits_v<ValType>, sizeof_bits_v<CopyType>)>;
  return make_block_2d_prefetch<ValType, SGCount>(CopyOp{}, Shp{}, traits.tiled_strides, x_mode, y_mode).with(traits);
}
}  // namespace cute

// [impl node 4] KO_ST: bf16 output 2D block store with an explicit cache policy; same payload
// and register layout as cute's XE_STORE_2D (traits copied from copy_traits_xe_2d.hpp).
namespace cute {
template <int Bits, int Height, int Width, int Policy>
struct KO_XE_STORE_2D_CH : XE_Copy_Op_2D_Base<Bits, Height, Width> {
  static_assert(Height <= 8, "Height exceeds hardware limits");
  template <typename T>
  CUTE_HOST_DEVICE static void copy(const int* payload, const T* src) {
#ifdef CUTE_ARCH_COPY_XE_ENABLED
    using namespace intel;
    auto& sv = *reinterpret_cast<const storage_vector_t<T, Width * Height * Bits / sg_size>*>(src);
    if constexpr (Policy == 1) {
      asm("lsc_store_block2d.ugm.uc.wb (M1, 1) flat[%1+(0,0)] %0:d%2.%3x%4nn"
          :: "rw"(sv), "rw.u"(payload), "P"(Bits), "P"(Width), "P"(Height));
    } else {
      asm("lsc_store_block2d.ugm.st.wb (M1, 1) flat[%1+(0,0)] %0:d%2.%3x%4nn"
          :: "rw"(sv), "rw.u"(payload), "P"(Bits), "P"(Width), "P"(Height));
    }
#else
    CUTE_INVALID_CONTROL_PATH("Cannot use Xe block 2D copy atom on non-Xe hardware");
#endif
  }
};
template <int B, int H, int W, int P>
struct is_xe_block_2d_atom<KO_XE_STORE_2D_CH<B, H, W, P>> : std::true_type {};
template <class XMode, class YMode, typename ValType, typename TiledStrides, int CopyBits, int Height, int Width,
          int Policy>
struct Copy_Traits<KO_XE_STORE_2D_CH<CopyBits, Height, Width, Policy>, XMode, YMode, ValType, TiledStrides>
    : Xe2DTraitsBase<KO_XE_STORE_2D_CH<CopyBits, Height, Width, Policy>, XMode, YMode, ValType, TiledStrides> {
  using SrcLayout = XeInterleavedLayout<Layout<Shape<Int<Width>, Int<Height>>>, CopyBits, sizeof_bits_v<ValType>>;
  using RefLayout = SrcLayout;
  using DstLayout = decltype(replace<0>(RefLayout{}, Layout<Shape<intel::_SGSize>, Stride<_0>>{}));
  using Op = KO_XE_STORE_2D_CH<CopyBits, Height, Width, Policy>;
  using Super = Xe2DTraitsBase<Op, XMode, YMode, ValType, TiledStrides>;
  using Traits = typename Super::Traits;
  using ThrID = typename Super::ThrID;
  using Super::Super;
  template <class SEngine, class SLayout, class DEngine, class DLayout>
  CUTE_DEVICE friend constexpr void copy_unpack(
      Traits const& traits, Tensor<SEngine, SLayout> const& src, Tensor<DEngine, DLayout>& dst) {
    using SType = typename SEngine::value_type;
    constexpr auto SBits = sizeof_bits_v<SType>;
    static_assert(is_counting_layout_v<DLayout>, "Destination tensor must be a coordinate tensor.");
    static_assert(is_rmem_v<SEngine>, "Source tensor must be in registers.");
    static_assert(size(SLayout{}) * SBits == size<1>(SrcLayout{}), "Source tensor size does not match copy atom size.");
    static_assert(size(DLayout{}) * SBits == size<1>(DstLayout{}), "Destination tensor size does not match copy atom size.");
    traits.template update_payload<SBits>(dst.data().coord_);
    Op::copy(traits.payload, recast_ptr<int_byte_t<bits_to_bytes(Super::ValBits)>>(&*src.data()));
  }
};
}  // namespace cute

namespace moe_w8a16 {
template <class Op>
struct ko_st_op {
  using type = Op;
};
#if KO_ST > 0
template <int B, int H, int W>
struct ko_st_op<cute::XE_STORE_2D<B, H, W>> {
  using type = cute::KO_XE_STORE_2D_CH<B, H, W, KO_ST>;
};
#endif
template <class Op>
struct ko_b_load_op {
  using type = Op;
};
template <int B, int H, int W, int BW>
struct ko_b_load_op<cute::XE_LOAD_2D_VNNI<B, H, W, BW>> {
  using type = cute::KO_XE_LOAD_2D_VNNI_L1UC<B, H, W, BW>;
};
}  // namespace moe_w8a16

namespace moe_w8a16 {
using namespace cute;

template <
    typename TileShape,
    typename SubgroupLayout,
    typename TensorA,
    typename TensorBPacked,
    typename TensorD,
    typename TiledMMA>
class W8A16Kernel {
 public:
  using ElementA = cutlass::bfloat16_t;
  using ElementBPacked = typename TensorBPacked::element_type;
  using ElementD = cutlass::bfloat16_t;
  using TiledCopyA = decltype(make_block_2d_copy_A(TiledMMA{}, TensorA{}));
  using TiledCopyBDefault = decltype(make_block_2d_copy_B(TiledMMA{}, TensorBPacked{}));
#if KO_B_CACHE
  using TiledCopyBPacked = decltype(make_block_2d_copy_B(
      typename ko_b_load_op<typename TiledCopyBDefault::Traits::CopyOp>::type{}, TiledMMA{}, TensorBPacked{}));
#else
  using TiledCopyBPacked = TiledCopyBDefault;
#endif
  using TiledCopyD = decltype(moe_xe20::make_moe_block_2d_copy_D<
      typename ko_st_op<decltype(moe_xe20::select_block_2d_store_D<cutlass::bfloat16_t>(TiledMMA{}))>::type>(
      TiledMMA{}, TensorD{}));
  using SGPerWG = decltype(product(take<1, 4>(shape(typename TiledMMA::ThrLayoutVMNK{}))));

  constexpr static int Stages = 2;
  using MainloopDispatchPolicy = moe_w8a16::W8A16MainloopPolicy<Stages>;
  using CollectiveMainloop = W8A16Mainloop<
      MainloopDispatchPolicy,
      TiledCopyA,
      TiledCopyBPacked,
      TiledCopyD,
      TensorA,
      TensorBPacked,
      TensorD,
      TiledMMA>;

  struct Params {
    const uint8_t* Activations;    // [M_total, K] bf16 bytes
    const uint8_t* PackedWeights;  // [num_experts, N, K] with stride (expert_stride_b, 1, ld_b)
    const void* WeightScales;      // Scalar, 128x128 FP32 block, or 1x32 MXFP8 scales
    const float* Bias;
    ElementD* Outputs;
    const int32_t* M_per_group;
    const int32_t N;
    const int32_t K;
    const int32_t num_experts;
    int32_t* workspace;
    TiledMMA mma;
    int32_t ld_b;
    int64_t expert_stride_b;
    int64_t expert_stride_s;
    int64_t scale_n_stride;
    int64_t scale_k_stride;
    int32_t scale_mode;
    int32_t group_size;
    int32_t n_block_shift = 0;
    bool scale_is_bf16 = false;
    bool static_scheduler = false;
  };

  auto make_A_tensor(uint8_t* ptr_A, int M, int K) {
    auto* bf16_ptr = reinterpret_cast<cutlass::bfloat16_t*>(ptr_A);
    return make_tensor(make_gmem_ptr(bf16_ptr), make_layout(make_shape(M, K), make_stride(K, _1{})));
  }

  auto make_B_tensors(uint8_t* ptr_B, int N, int K, int ld_b) {
    auto* b_ptr = reinterpret_cast<ElementBPacked*>(ptr_B);
    return make_tensor(make_gmem_ptr(b_ptr), make_layout(make_shape(N, K), make_stride(_1{}, ld_b)));
  }

  auto make_D_tensors(ElementD* ptr_D, int64_t pre_rows, int M, int N) {
    return make_tensor(
        make_gmem_ptr<ElementD>(ptr_D + pre_rows * N), make_layout(make_shape(M, N), make_stride(N, _1{})));
  }

  CUTLASS_DEVICE void operator()(Params const& params, sycl::nd_item<3> item, int32_t* slm_mem) {
    auto N = params.N;
    auto K = params.K;
    auto M_per_group = params.M_per_group;
    auto num_experts = params.num_experts;
    auto mma = params.mma;
    auto workspace = params.workspace;

    auto wg_tile = mma.tile_mnk();
    auto wg_tile_m = get<0>(wg_tile);
    auto wg_tile_n = get<1>(wg_tile);

    int group_id = item.get_group_linear_id();
    int N_pad = ceil_div(N, wg_tile_n) * wg_tile_n;
    int n_tiles = N_pad / wg_tile_n;
    int group_m_id = (group_id * wg_tile_n) / N_pad;
    int group_range = item.get_group_range(1);
    int32_t thr_id = int32_t(item.get_local_linear_id());

    const int32_t mode = params.scale_mode;
    const bool is_mxfp8 = (mode == static_cast<int32_t>(ScaleMode::BlockMXFP8));
    const int scale_elem_bytes = is_mxfp8 ? 1 : (params.scale_is_bf16 ? 2 : 4);

    int sched_slot = 0;
    int64_t pre_rows = 0;
    int pre_tiles = 0;
#if KO_XTP > 0
    // [impl node 4] lookahead-1 claim: the WG always knows the tile after the current one.
    // Claim order is node 3's (WG w starts at tile w, then group_range + atomic tickets);
    // every claimed id is processed until the first out-of-range one (ids one WG claims
    // increase, so all later ones are out of range too). Dynamic: one extra WG barrier per
    // launch here, still one per tile below. Static: next = cur + group_range (node 3 walk).
    const bool dyn = !params.static_scheduler;
    int nxt_id = group_id + group_range;
    if (dyn) {
      if (thr_id == 0) slm_mem[sched_slot] = cutlass::atomicAdd(workspace, 1);
      item.barrier(sycl::access::fence_space::local_space);
      nxt_id = group_range + slm_mem[sched_slot];
      sched_slot ^= 1;
    }
    bool skip_pf = false;
    auto locate = [&](int gid, int& e, int64_t& pr, int& pt) -> bool {
      const int gm = gid / n_tiles;
      bool found = false;
      while (e < num_experts) {
        const int Me = M_per_group[e];
        const int mt = (Me + wg_tile_m - 1) / wg_tile_m;
        if (gm < pt + mt) {
          found = true;
          break;
        }
        pr += Me;
        pt += mt;
        ++e;
      }
      return found;
    };
#endif
    for (int i = 0; i < num_experts; ++i) {
      int M = M_per_group[i];
      int expert_m_tiles = (M + wg_tile_m - 1) / wg_tile_m;
      int64_t cumsum_rows_for_experts = M + pre_rows;
      int cumsum_tiles_for_experts = expert_m_tiles + pre_tiles;

      if (group_m_id >= cumsum_tiles_for_experts) {
        pre_rows = cumsum_rows_for_experts;
        pre_tiles = cumsum_tiles_for_experts;
        continue;
      }

      int expert_id = i;
      int ld_b = params.ld_b;
      int64_t B_offset = static_cast<int64_t>(expert_id) * params.expert_stride_b;
      int64_t S_byte_offset = static_cast<int64_t>(expert_id) * params.expert_stride_s * scale_elem_bytes;

      uint8_t* ptr_A_curr_batch = const_cast<uint8_t*>(params.Activations) + pre_rows * K * sizeof(ElementA);
      uint8_t* ptr_B_curr_batch = const_cast<uint8_t*>(params.PackedWeights) + B_offset;
      const uint8_t* ptr_S_curr_batch = static_cast<const uint8_t*>(params.WeightScales) + S_byte_offset;
      const float* ptr_Bias_curr_batch =
          params.Bias == nullptr ? nullptr : params.Bias + static_cast<int64_t>(expert_id) * N;

      auto A_tensor = make_A_tensor(ptr_A_curr_batch, M, K);
      auto B_tensor = make_B_tensors(ptr_B_curr_batch, N, K, ld_b);
      auto D_tensor = make_D_tensors(params.Outputs, pre_rows, M, N);

      while (group_m_id < cumsum_tiles_for_experts) {
#if KO_CLAIM_EFF
        // [impl node 4] KO_CLAIM=1: issue the next claim before the mainloop (thread 0 only);
        // the value is consumed (SLM store) right before the end-of-tile barrier.
        int claimed = 0;
        if (!params.static_scheduler && thr_id == 0) claimed = cutlass::atomicAdd(workspace, 1);
#endif
        // M-inner (B-stationary) tile ordering within each expert keeps concurrent
        // WGs hitting L2 on the same N-strip of weights and scales when expert_m_tiles > 1.
        int local_tile = group_id - pre_tiles * n_tiles;
        int n_coord = (expert_m_tiles > 1) ? (local_tile / expert_m_tiles) : local_tile;
        int m_coord = (expert_m_tiles > 1) ? (local_tile % expert_m_tiles) : 0;

        auto tile_coord = make_coord(m_coord, n_coord, _, 0);
#if KO_XTP > 0
        int ne = i, npt = pre_tiles;
        int64_t npr = pre_rows;
#ifdef KO_DBG_NOLOC
        const bool nvalid = false;
#else
        const bool nvalid = dyn && locate(nxt_id, ne, npr, npt);
#endif
        const int nM = nvalid ? M_per_group[ne] : 1;
        const int n_m_tiles = (nM + wg_tile_m - 1) / wg_tile_m;
        const int n_local = nxt_id - npt * n_tiles;
        const int nn_coord = (n_m_tiles > 1) ? (n_local / n_m_tiles) : n_local;
        const int nm_coord = (n_m_tiles > 1) ? (n_local % n_m_tiles) : 0;
        auto A_next = make_A_tensor(const_cast<uint8_t*>(params.Activations) + npr * K * sizeof(ElementA), nM, K);
        auto B_next = make_B_tensors(
            const_cast<uint8_t*>(params.PackedWeights) + static_cast<int64_t>(ne) * params.expert_stride_b, N, K, ld_b);
#endif
        CollectiveMainloop mainloop;
        mainloop(
            A_tensor,
            B_tensor,
            ptr_S_curr_batch,
            params.scale_n_stride,
            params.scale_k_stride,
            D_tensor,
            tile_coord,
            mma,
            thr_id,
            ptr_Bias_curr_batch,
            N,
            params.scale_mode,
            params.group_size,
            params.n_block_shift,
            params.scale_is_bf16,
#if KO_XTP > 0 && defined(KO_DBG_SELFPF)
            A_tensor,
            B_tensor,
            m_coord,
            n_coord,
            dyn,
            false);
#elif KO_XTP > 0
            A_next,
            B_next,
            nm_coord,
            nn_coord,
            nvalid,
            skip_pf);
#ifdef KO_DBG_KEEPPF
        skip_pf = false;
#else
        skip_pf = nvalid;
#endif
#else
            A_tensor,
            B_tensor,
            0,
            0,
            false,
            false);
#endif

        if (params.static_scheduler) {
          group_id += group_range;
        } else {
          // [impl node 3] slot = tile parity: thread 0 writes slot p^1 for the next tile only
          // after the barrier that every thread passes after reading slot p.
          if (thr_id == 0) {
#if KO_CLAIM_EFF
            slm_mem[sched_slot] = claimed;
#else
            slm_mem[sched_slot] = cutlass::atomicAdd(workspace, 1);
#endif
          }
          item.barrier(sycl::access::fence_space::local_space);
#if KO_XTP > 0
          group_id = nxt_id;
          nxt_id = group_range + slm_mem[sched_slot];
#else
          group_id = group_range + slm_mem[sched_slot];
#endif
          sched_slot ^= 1;
        }
        group_m_id = (group_id * wg_tile_n) / N_pad;
      }
      pre_rows = cumsum_rows_for_experts;
      pre_tiles = cumsum_tiles_for_experts;
    }
  };
};

}  // namespace moe_w8a16
