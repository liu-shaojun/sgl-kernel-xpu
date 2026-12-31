// SPDX-License-Identifier: Apache-2.0
//
// Mailbox word transport for TP2 GPUs without peer access (e.g. two cards on
// different root ports of a client CPU): both ranks' mailboxes live in one
// pinned host-memory region imported into each rank's Level Zero driver, and
// every access bypasses the GPU caches. Xe2 has no atomics on host memory
// (usm_atomic_host_allocations = 0), and the GPU L3 caches host lines without
// snooping, so sends are L1/L3-uncached stores and polls are L1/L3-uncached
// LSC loads behind an asm memory clobber (an annotated_ptr uncached load is
// hoisted out of a poll loop).
#pragma once
#include <sycl/sycl.hpp>

#include <cstdint>

namespace sgl_kernel::stage::xe20::host_mbox {

#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL uint32_t
__builtin_IB_lsc_load_global_uint(__attribute__((opencl_global)) const uint32_t*, int, int);
#endif

// LSC_LDCC_L1UC_L3UC
constexpr int kLoadUncached = 1;

inline uint32_t load32(const uint32_t* p) {
#ifdef __SYCL_DEVICE_ONLY__
  const auto gp = sycl::ext::oneapi::experimental::static_address_cast<sycl::access::address_space::global_space>(p);
  asm volatile("" ::: "memory");
  return __builtin_IB_lsc_load_global_uint(gp.get_decorated(), 0, kLoadUncached);
#else
  return *p;
#endif
}

// Two 32-bit uncached loads: a 64-bit uncached LSC load of host memory measured
// ~100x slower on B60. The mailbox words carry the tag in both halves, so a word
// read as two halves of different writes never matches.
inline uint64_t load64(const uint64_t* p) {
  const uint32_t* h = reinterpret_cast<const uint32_t*>(p);
  const uint32_t lo = load32(h), hi = load32(h + 1);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

// One uncached store per lane; the callers run 16-wide sub-groups with every
// lane of the sub-group active (SIMD16 vISA, as the upstream P2P mb_put).
inline void store64(uint64_t* p, uint64_t w) {
#ifdef __SYCL_DEVICE_ONLY__
  const uint64_t a = reinterpret_cast<uint64_t>(p);
  asm volatile(
      "{\n"
      ".decl HM_A v_type=G type=uq num_elts=16 alias=<%0,0>\n"
      ".decl HM_D v_type=G type=uq num_elts=16 alias=<%1,0>\n"
      "lsc_store.ugm.uc.uc.uc (M1, 16) flat[HM_A]:a64 HM_D:d64\n"
      "}\n"
      :
      : "rw"(a), "rw"(w)
      : "memory");
#else
  *p = w;
#endif
}

inline void store32(uint32_t* p, uint32_t v) {
#ifdef __SYCL_DEVICE_ONLY__
  const uint64_t a = reinterpret_cast<uint64_t>(p);
  asm volatile(
      "{\n"
      ".decl HM_A v_type=G type=uq num_elts=16 alias=<%0,0>\n"
      ".decl HM_D v_type=G type=ud num_elts=16 alias=<%1,0>\n"
      "lsc_store.ugm.uc.uc.uc (M1, 16) flat[HM_A]:a64 HM_D:d32\n"
      "}\n"
      :
      : "rw"(a), "rw"(v)
      : "memory");
#else
  *p = v;
#endif
}

}  // namespace sgl_kernel::stage::xe20::host_mbox
