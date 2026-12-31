// SPDX-License-Identifier: Apache-2.0
// The 9..16-row build of the multi-row linear-attention decoder-layer kernel (rows in two row tiles
// of 8; the two-unit PG == 16 path), a library of its own behind the mlkr_linear16_* entry points of
// mlkr_linear_api.h. Same source as qwen4_linear_rows_kernel.cpp (the 1..8-row build), so the two
// builds share the scratch control words and the in-kernel all-reduce protocol: one instance's
// scratch and mailbox (sized for the larger build) serve both.
#define MLKR_MAXR 16
#define MLKR_NS mlkr16
#define MLKR_CNAME(name) mlkr_linear16_##name
#include "decoder_layer_linear_decode.part1.inc"
#include "decoder_layer_linear_decode.part2.inc"
#include "decoder_layer_linear_decode.part3.inc"
