// SPDX-License-Identifier: Apache-2.0
// The 16-row build (rows 9..16) of the multi-row full-attention decoder-layer kernel: the same source as
// full_rows_kernel.hpp with FR_MAXR 16 in namespace dlfdm16 (one MP 16 instantiation; the weight-streaming stages
// A, B, C, H, I, J run all 16 rows per weight load, F, G, K, L as two 8-row tiles). Included after
// full_rows_kernel.hpp by the same translation unit (qwen4_full_rows.cpp).
#pragma once

#define FR_MAXR 16
#define FR_NS dlfdm16
#include "full_rows_kernel.part1.inc"
#include "full_rows_kernel.part2.inc"
#include "full_rows_kernel.part3.inc"
#include "full_rows_kernel.part4.inc"
#include "full_rows_kernel.part5.inc"
#undef FR_MAXR
#undef FR_NS
