/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Compile-time schedule knobs of the Xe2 W8A16 MoE grouped GEMM (moe_mainloop.hpp / moe_kernel.hpp).
// Defaults are the measured-best configuration (kernel_optimizer run moe-w8a16-b60-20261228, node 4,
// config 1: KO_CLAIM=1 KO_XTP=0 KO_ST=0, DQ_PIPE=0 RLA=0 BAR_EVERY=1 B_CACHE=0); every knob can be
// overridden with -D. The history below documents each knob and what it measured.
#pragma once

// ============================================================================
// kernel_slot.cpp -- CANDIDATE node 4 (impl_agent, step 13), delta on node 3 (sweep)
// ============================================================================
// Pattern: persistent cross-tile pipelining on the dynamic (work-stealing) scheduler +
// epilogue store cache-policy sweep. In-tile mainloop, tile 128x128x32 / 4x4 SGs, SG-row
// skip, dequant, DPAS order and scale/epilogue math are node 3's defaults (bitwise).
// Sweep knobs (compile-time; -D or edit the defaults below):
//   KO_CLAIM   tile_claim_point: 0 = atomic claim at tile end (node 3);
//              1 = the atomic for the next claim is issued by thread 0 at the START of the
//                  tile (before the mainloop) and its result is only written to the
//                  double-buffered SLM slot right before the existing end-of-tile barrier,
//                  so the atomic round trip overlaps the mainloop. No new barrier.
//   KO_XTP     cross_tile_prefetch: 0 = cold next-tile prologue (node 3);
//              1 = L1 2D prefetch of the NEXT tile's first Stages k-blocks of A and B issued
//                  at the start of the current tile's last Stages k-blocks (all 16 SGs incl.
//                  row-skipped ones issue their cooperative share; A rows past the next
//                  expert's row count are cut by the 2D surface height; skipped when there is
//                  no next tile); the next tile then skips its own prologue prefetch;
//              2 = same prefetch, issued after the K loop right before the epilogue.
//              KO_XTP > 0 needs the next tile id one tile early: the scheduler claims one
//              tile ahead (lookahead 1: the id published at the end-of-tile barrier of tile t
//              is the tile AFTER t+1; one extra WG barrier per kernel launch for the first
//              claim, none per tile). Implies KO_CLAIM=1.
//   KO_ST      epilogue_store_policy for the bf16 output 2D block stores:
//              0 = default (node 3); 1 = L1-uncached / L3 write-back (.uc.wb);
//              2 = L1 streaming / L3 write-back (.st.wb).
// Static (decode, round-robin) scheduler: unchanged for every knob value except KO_ST.
// ============================================================================
#ifndef KO_CLAIM
#define KO_CLAIM 1  // default = best measured (focus 1.188 -> 1.167 ms)
#endif
#ifndef KO_XTP
#define KO_XTP 0
#endif
#ifndef KO_ST
#define KO_ST 0
#endif
#if !(KO_XTP >= 0 && KO_XTP <= 2)
#error "KO_XTP must be 0, 1 or 2"
#endif
#if !(KO_ST >= 0 && KO_ST <= 2)
#error "KO_ST must be 0, 1 or 2"
#endif
// Sub-knobs of cross_tile_prefetch (impl-side, default = the design's full form):
//   KO_XTP_WHAT  0 = A and B, 1 = A only, 2 = B only;  KO_XTP_DEPTH = k-blocks (<= Stages).
#ifndef KO_XTP_WHAT
#define KO_XTP_WHAT 0
#endif
#ifndef KO_XTP_L3
#define KO_XTP_L3 0
#endif
#ifndef KO_XTP_DEPTH
#define KO_XTP_DEPTH 2
#endif
#if KO_XTP == 1 && KO_RLA
#error "KO_XTP=1 is implemented on the KO_RLA=0 K loop only"
#endif
#if KO_XTP > 0
#define KO_CLAIM_EFF 1
#else
#define KO_CLAIM_EFF KO_CLAIM
#endif
// ============================================================================
// (node 3 header follows)
// ============================================================================
// kernel_slot.cpp -- CANDIDATE node 3 (impl_agent, step 10), delta on node 1 (sweep)
// ============================================================================
// Pattern: register-level software pipelining of the fp8 dequant against DPAS in the
// ScalarSingle/ScalarGateUp (epilogue-scale) K loop + mainloop barrier-frequency knob.
// Tile, grid, scheduler, SG row skip, epilogue and numerics are node 1's (bitwise: every
// accumulator still receives its DPAS in ascending k order).
// Sweep knobs (compile-time; -D or edit the defaults below):
//   KO_DQ_PIPE    0 = node 1 schedule (dequant the whole 32-deep k-block, then all DPAS)
//                 1 = two 16-deep half-steps: dequant(kk+1) issued after DPAS(kk)
//                 2 = four (n-atom x kk) quarter-steps: dequant(p+1) issued after DPAS(p)
//   KO_RLA        0 = A/B fragments loaded right before use (node 1)
//                 1 = next k-block's A (bf16) and B (fp8) register loads issued at the top of
//                     the current block into a second register buffer (loop unrolled so the
//                     buffers alternate statically; last block peeled, block top branch-free)
//   KO_BAR_EVERY  mainloop work-group split-barrier frequency in k-blocks: 1 (node 1), 2, 4,
//                 or 0 = no mainloop barrier. The SG-skip path follows the same rule, so every
//                 thread of the WG executes the same number of arrive/wait pairs.
//   KO_B_CACHE    0 = default cached fp8 weight register loads; 1 = L1-uncached / L3-cached
//                 (lsc_load_block2d.ugm.uc.ca) for the weight (B) register loads; A unchanged.
// Always on in the epilogue-scale loop (all knob values): body unrolled by 2 (or BAR) with one
// TiledCopy payload per unrolled copy site (two copies through one payload in one basic block
// were merged by the compiler -> wrong results), and a branch-free clamped L1 prefetch.
// Measured (focus, locked 2400 MHz, node 1 = 1.2043 ms): default 0/0/1/0 1.188 ms;
// DQ_PIPE 1: 1.229, 2: 1.232; BAR_EVERY 2: 1.281, 0: 1.292; B_CACHE 1: 1.436;
// RLA 1/2 spill (see #error). All bitwise equal to the reference (max_abs_err 0).
// The scheduler's next-tile slot in SLM is double-buffered (slot = tile parity) so a WG
// running without mainloop barriers can never overwrite a value a slow thread has not read.
// ============================================================================
#ifndef KO_DQ_PIPE
#define KO_DQ_PIPE 0
#endif
#ifndef KO_RLA
#define KO_RLA 0
#endif
#if KO_RLA && !defined(KO_ALLOW_SPILL)
#error "KO_RLA=1 spills ~11 KB and KO_RLA=2 (B-only) ~1.3 KB of GRF at 256 GRF (tile 128x128, 4x4 SGs); define KO_ALLOW_SPILL to build it anyway"
#endif
#ifndef KO_BAR_EVERY
#define KO_BAR_EVERY 1
#endif
#ifndef KO_B_CACHE
#define KO_B_CACHE 0
#endif
#if !(KO_DQ_PIPE >= 0 && KO_DQ_PIPE <= 2)
#error "KO_DQ_PIPE must be 0, 1 or 2"
#endif
#if !(KO_BAR_EVERY == 0 || KO_BAR_EVERY == 1 || KO_BAR_EVERY == 2 || KO_BAR_EVERY == 4)
#error "KO_BAR_EVERY must be 0, 1, 2 or 4"
#endif
// ============================================================================
// (node 1 header follows)
// ============================================================================
// Pattern: partial-M-tile sub-group row skip.
//   * W8A16Mainloop: a sub-group whose 32-row M slice lies entirely past the expert's
//     row count (rows_valid = M_e - m_coord*BLK_M) runs a barrier+prefetch-only K loop
//     (same k_tile_count split-barrier arrive/wait pairs, keeps its share of the
//     cooperative A/B prefetches, which measured essential: dropping them -> 1.42 ms)
//     and returns before the epilogue (no A/B load, no dequant, no DPAS, no store).
//     Applies to every scale mode and tile (the branch is before the scale-mode split).
//   * ScalarSingle/GateUp path: a partially valid sub-group issues DPAS only for its
//     8-row atoms holding valid rows (K loop instantiated per valid-atom count 1..4,
//     selected once per tile); the full-SG K loop is the original one. Bit-identical.
//   * perf tuning: prefetch depth Stages 3 -> 2 (focus 1.222 -> 1.205 ms, all cases
//     equal or faster).
// Everything else (tile ids, grid, scheduler, dequant, host dispatch) is node 0.
