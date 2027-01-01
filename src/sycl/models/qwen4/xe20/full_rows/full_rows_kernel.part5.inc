// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// Host side: decoder_layer_full_decode() launches one layer instance (one kernel launch per call per
// rank).
// ============================================================================
namespace FR_NS {
template <int MP>
class decoder_layer_full_decode_mr_k;

// One instance per decoder layer (its own scratch / epoch / mailbox).
struct DlfdInstance {
  uint8_t* scratch = nullptr;
  size_t scratch_bytes = 0;
  uint32_t* mb_own = nullptr;
  uint32_t* mb_peer = nullptr;
  int rows = 0, slot_stride = 0, slot_width = 0, pt_w = 0, sc_cap = 0, sc_stride = 0;
};

// One launch of the MP-row instantiation. The kernel lambda sits directly in this function template, as
// the 1-row kernel's does: the host pass and the device pass of the compiler then lay out its captures
// (the parameter block and the two local accessors) alike.
template <int MP>
void decoder_layer_full_decode_launch(sycl::queue& q, const Ptrs& P) {
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> slmf(sycl::range<1>(SLM_F), h);
    sycl::local_accessor<int, 1> slmi(sycl::range<1>(SLM_I), h);
    namespace syclex = sycl::ext::oneapi::experimental;
    syclex::properties kprops{
        syclex::sub_group_size<16>,
        syclex::work_group_size<WGS>,
        sycl::ext::intel::experimental::grf_size<DLFD_GRF>};
    h.parallel_for<decoder_layer_full_decode_mr_k<MP>>(
        sycl::nd_range<1>(PG * WGS, WGS), kprops, [=](sycl::nd_item<1> it) {
          float* S = &slmf[0];
          int* SI = &slmi[0];
          layer_kernel<MP>(it, P, S, SI);
        });
  });
}

void decoder_layer_full_decode(
    sycl::queue& q, const DlfdInstance& I, void* const* in, void* out, void* state, int rank) {
  Ptrs P;
  P.w_qkv = (const uint8_t*)in[0];
  P.s_qkv = (const float*)in[1];
  P.w_o = (const uint8_t*)in[2];
  P.s_o = (const float*)in[3];
  P.w13 = (const uint8_t*)in[6];
  P.w2 = (const uint8_t*)in[7];
  P.s13 = (const float*)in[8];
  P.s2 = (const float*)in[9];
  P.w_gate = (const uint16_t*)in[10];
  P.w_sgu = (const uint8_t*)in[11];
  P.s_sgu = (const float*)in[12];
  P.w_sdn = (const uint8_t*)in[13];
  P.s_sdn = (const float*)in[14];
  P.w_sgate = (const uint16_t*)in[15];
  P.q_norm = (const uint16_t*)in[16];
  P.k_norm = (const uint16_t*)in[17];
  P.w_idx = (const uint8_t*)in[18];
  P.s_idx = (const float*)in[19];
  P.iq_norm = (const uint16_t*)in[20];
  P.ik_norm = (const uint16_t*)in[21];
  P.a_hcn = (const uint16_t*)in[22];
  P.a_down = (const uint16_t*)in[23];
  P.a_up = (const uint16_t*)in[24];
  P.a_inj = (const uint16_t*)in[25];
  P.m_hcn = (const uint16_t*)in[26];
  P.m_down = (const uint16_t*)in[27];
  P.m_up = (const uint16_t*)in[28];
  P.m_inj = (const uint16_t*)in[29];
  P.cossin = (const float*)in[30];
  P.axis_map = (const int64_t*)in[31];
  P.positions = (const int64_t*)in[36];
  P.hidden = (const uint16_t*)in[37];
  P.k_cache = (uint16_t*)in[39];
  P.v_cache = (uint16_t*)in[40];
  P.key_state = (uint16_t*)in[41];
  P.rope_pos = (int64_t*)in[42];
  P.comp_k = (uint16_t*)in[43];
  P.a_seqlen = (const int32_t*)in[44];
  P.a_tok2b = (const int32_t*)in[45];
  P.a_slot = (const int32_t*)in[46];
  P.i_seqlen = (const int32_t*)in[47];
  P.write_locs = (const int32_t*)in[52];
  P.page_table = (const int32_t*)in[55];
  P.dec_len = (const int32_t*)in[56];
  P.dec_lpos = (const int32_t*)in[57];
  P.ring_slots = (const int64_t*)in[58];
  P.group_locs = (const int64_t*)in[59];
  P.out_loc = (const int64_t*)in[63];
  P.out = (uint16_t*)out;
  P.state = (uint16_t*)state;
  P.scratch = I.scratch;
  P.mb_own = I.mb_own;
  P.mb_peer = I.mb_peer;
  P.rank = rank;
  P.rows = I.rows;
  P.slot_stride = I.slot_stride;
  P.slot_width = I.slot_width;
  P.pt_w = I.pt_w;
  P.sc_cap = I.sc_cap;
  P.sc_stride = I.sc_stride;
  // one launch per call: the row count picks the instantiation (2 | 3-4 | 5-8 rows; the 16-row build: 9-16 rows)
  if constexpr (MR == 16) {
    decoder_layer_full_decode_launch<16>(q, P);
  } else {
    if (I.rows <= 2)
      decoder_layer_full_decode_launch<2>(q, P);
    else if (I.rows <= 4)
      decoder_layer_full_decode_launch<4>(q, P);
    else
      decoder_layer_full_decode_launch<8>(q, P);
  }
}
}  // namespace FR_NS
