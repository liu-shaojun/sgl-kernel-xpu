// SPDX-License-Identifier: Apache-2.0
//
// TP2 bf16 all-reduce through pinned host memory, for two Xe2 GPUs without peer
// access. Each rank owns a region of the shared host mapping (imported into its
// Level Zero driver): two data slots and two flag words (the slot alternates per
// call). One call is a copy and two kernels on the current stream:
//   put : uncached EU stores of x into this rank's slot (SGL_HOST_AR_DMA_PUT=1: a copy)
//   flag: one uncached store of the call's sequence number
// The sequence number lives in a device counter (one int32 per HostAllReduce) that the
// flag kernel advances, so a captured graph replays with fresh numbers: put reads
// counter + 1 for its slot, flag stores counter + 1 and advances the counter, get waits
// for the counter's (new) value.
//   get : spin on the peer's flag, then x = x + peer (fp32 add, one RNE rounding:
//         a + b == b + a, so both ranks get identical bits)
// Write-then-read phases instead of a fused duplex kernel: on client platforms
// (two x8 root ports) concurrent read+write traffic to host memory measured slower
// than the two directions back to back, and a fence before an in-kernel flag did
// not order the data stores ahead of it.
// The double-buffered slots need no read-done flag: call n+2 reuses call n's slot
// only after this rank finished call n+1, which needs the peer's call n+1 flag,
// which the peer stores only after it finished reading call n.
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cstdint>
#include <cstdlib>
#include <sycl/sycl.hpp>

#include "sgl_kernel_export.h"

namespace {

namespace syclex = sycl::ext::oneapi::experimental;
#ifdef __clang__
typedef uint32_t v4u __attribute__((ext_vector_type(4)));
#else  // host compiler pass (g++): layout twin, never executed
struct alignas(16) v4u {
  uint32_t x, y, z, w;
};
#endif

#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL v4u __builtin_IB_lsc_load_global_uint4(__attribute__((opencl_global)) const v4u*, int, int);
extern "C" SYCL_EXTERNAL void __builtin_IB_lsc_store_global_uint4(__attribute__((opencl_global)) v4u*, int, v4u, int);
extern "C" SYCL_EXTERNAL uint32_t
__builtin_IB_lsc_load_global_uint(__attribute__((opencl_global)) const uint32_t*, int, int);
extern "C" SYCL_EXTERNAL void __builtin_IB_lsc_store_global_uint(__attribute__((opencl_global)) uint32_t*, int, uint32_t, int);
#endif

constexpr int kL1UC_L3UC = 1;  // LSC_LDCC_L1UC_L3UC / LSC_STCC_L1UC_L3UC
constexpr int kWGS = 512;
constexpr int kGetWGs = 16;
constexpr int kPutWGs = 32;

class HostArPut;
class HostArFlag;
class HostArGet;

template <class T>
inline auto glob(T* p) {
  return syclex::static_address_cast<sycl::access::address_space::global_space>(p).get_decorated();
}

inline v4u load_uc(const v4u* p) {
#ifdef __SYCL_DEVICE_ONLY__
  return __builtin_IB_lsc_load_global_uint4(glob(p), 0, kL1UC_L3UC);
#else
  return *p;
#endif
}
inline void store_uc(v4u* p, v4u v) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_lsc_store_global_uint4(glob(p), 0, v, kL1UC_L3UC);
#else
  *p = v;
#endif
}
inline uint32_t load32_uc(const uint32_t* p) {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile("" ::: "memory");  // keeps the poll load inside the loop
  return __builtin_IB_lsc_load_global_uint(glob(p), 0, kL1UC_L3UC);
#else
  return *p;
#endif
}
inline void store32_uc(uint32_t* p, uint32_t v) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_lsc_store_global_uint(glob(p), 0, v, kL1UC_L3UC);
#else
  *p = v;
#endif
}

// two packed bf16: fp32 add, round to nearest even (inputs are finite activations;
// NaN payloads may differ from a bf16 add but stay NaN)
inline uint32_t add_bf16x2(uint32_t a, uint32_t b) {
  const float lo = sycl::bit_cast<float>(a << 16) + sycl::bit_cast<float>(b << 16);
  const float hi = sycl::bit_cast<float>(a & 0xffff0000u) + sycl::bit_cast<float>(b & 0xffff0000u);
  auto rn = [](float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
  };
  return rn(lo) | (rn(hi) << 16);
}

}  // namespace

// Poll budget of the get kernel's wait for the peer flag (one uncached host load per
// poll, ~1 us): a peer that never arrives turns into a reported error instead of a
// silent hang. SGL_HOST_AR_MAX_POLLS overrides it; 0 waits forever.
static uint32_t max_polls() {
  static const uint32_t v = [] {
    const char* e = std::getenv("SGL_HOST_AR_MAX_POLLS");
    return e != nullptr ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) : (1u << 27);
  }();
  return v;
}

// The put through the copy engine (a plain memcpy, ~10% faster per call) hung the
// engine (xe "Engine reset: engine_class=bcs", then DEVICE_LOST or a silent stall) every
// few runs when writing this imported shared mapping; the EU kernel is the default.
static bool dma_put() {
  static const bool v = [] {
    const char* e = std::getenv("SGL_HOST_AR_DMA_PUT");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

// region of one rank: [slot 0][slot 1][flag 0 (64 B)][flag 1 (64 B)]; word 8 of a flag
// line is the error word: the seq of a call whose wait gave up, word 9 the peer flag then.
SGL_KERNEL_EXPORT void host_allreduce(
    at::Tensor& x, at::Tensor& counter, int64_t own_base, int64_t peer_base, int64_t slot_bytes) {
  TORCH_CHECK(x.is_xpu() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(), "host_allreduce: contiguous bf16 XPU");
  TORCH_CHECK(
      counter.is_xpu() && counter.scalar_type() == at::kInt && counter.numel() == 1 && counter.device() == x.device(),
      "host_allreduce: counter must be one int32 on x's device");
  const int64_t nbytes = x.numel() * 2;
  TORCH_CHECK(nbytes % 16 == 0 && nbytes <= slot_bytes, "host_allreduce: size");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "host_allreduce: alignment");
  if (nbytes == 0) return;
  uint32_t* ctr = reinterpret_cast<uint32_t*>(counter.data_ptr<int32_t>());
  const uintptr_t own = static_cast<uintptr_t>(own_base);
  const uintptr_t peer = static_cast<uintptr_t>(peer_base);
  const uintptr_t sb = static_cast<uintptr_t>(slot_bytes);
  const uint32_t polls = max_polls();
  v4u* xv = reinterpret_cast<v4u*>(x.data_ptr());
  const size_t nv = nbytes / 16;
  auto& q = at::xpu::getCurrentXPUStream().queue();

  // put: uncached stores into the host slot; each work-item reads its last store back
  // so its writes have landed before the kernel ends and the flag kernel starts.
  if (dma_put()) {
    // the copy engine cannot read the device counter: this debug path stays eager-only
    const uint32_t c = counter.item<int32_t>();
    q.memcpy(reinterpret_cast<void*>(own + ((c + 1u) & 1u) * sb), xv, nbytes);
  } else {
    q.parallel_for<HostArPut>(sycl::nd_range<1>(kPutWGs * kWGS, kWGS), [=](sycl::nd_item<1> it) {
      v4u* od = reinterpret_cast<v4u*>(own + ((*ctr + 1u) & 1u) * sb);
      const size_t st = it.get_global_range(0);
      size_t last = SIZE_MAX;
      for (size_t i = it.get_global_id(0); i < nv; i += st) {
        store_uc(od + i, xv[i]);
        last = i;
      }
      if (last != SIZE_MAX) {
        const v4u r = load_uc(od + last);
        // never true for real data; keeps the read-back load from being dropped
        if (r.x == 0x12345678u && r.y == 0x9abcdef0u && r.z == 1u && r.w == 2u) xv[0] = r;
      }
    });
  }
  q.single_task<HostArFlag>([=] {
    const uint32_t s = *ctr + 1u;
    store32_uc(reinterpret_cast<uint32_t*>(own + 2 * sb + (s & 1u) * 64), s);
    *ctr = s;
  });
  q.parallel_for<HostArGet>(sycl::nd_range<1>(kGetWGs * kWGS, kWGS), [=](sycl::nd_item<1> it) {
    const uint32_t s = *ctr;
    const uintptr_t slot = s & 1u;
    const v4u* pd = reinterpret_cast<const v4u*>(peer + slot * sb);
    const uint32_t* pf = reinterpret_cast<const uint32_t*>(peer + 2 * sb + slot * 64);
    uint32_t* err = reinterpret_cast<uint32_t*>(own + 2 * sb + slot * 64) + 8;
    if (it.get_local_id(0) == 0) {
      uint32_t n = 0, f;
      while ((f = load32_uc(pf)) != s) {
        if (polls != 0 && ++n >= polls) {
          if (it.get_group(0) == 0) {
            store32_uc(err + 1, f);
            store32_uc(err, s);
          }
          break;
        }
      }
    }
    sycl::group_barrier(it.get_group());
    const size_t st = it.get_global_range(0);
    for (size_t i = it.get_global_id(0); i < nv; i += st) {
      const v4u a = xv[i], p = load_uc(pd + i);
      v4u r;
      r.x = add_bf16x2(a.x, p.x);
      r.y = add_bf16x2(a.y, p.y);
      r.z = add_bf16x2(a.z, p.z);
      r.w = add_bf16x2(a.w, p.w);
      xv[i] = r;
    }
  });
}

