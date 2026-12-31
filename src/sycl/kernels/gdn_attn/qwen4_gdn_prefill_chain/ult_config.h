// Build configuration for gdn_prefill_chain_kernel.inc inside sgl-kernel-xpu.
//
// gdn_prefill_chain_kernel.inc is the verified kernel source byte for byte (kernel_optimizer run
// gdn-chain-b60-20261229, node 3, sha256 8fc38db93b664b8241a55653409183c2682cfcc08b5a0a792025edde88285270).
// It was written against the unit test's generated ult_config.h and includes it by that name. This file
// supplies the only three things the kernel takes from it:
//   ULT_DIM_QUERY_START_LOC_0  length of query_start_loc, a compile-time key of the kernel (NSEQ = value - 1).
//                              The op is built for one sequence per call, the shape that was verified.
//   ULT_N_IN                   number of inputs; only kernel_slot_run, the unit test's entry point, uses it.
//   ult_in_dim                 only kernel_slot_alloc_intermediates, the unit test's allocator, calls it.
// The op (src/sycl/Qwen4GdnPrefillChainEsimdXe20.cpp) calls the kernel's launchers itself and never calls
// kernel_slot_run or kernel_slot_alloc_intermediates.
#pragma once

#define ULT_DIM_QUERY_START_LOC_0 2LL
#define ULT_N_IN 11

static inline long long ult_in_dim(int, int) {
  return 0;
}
