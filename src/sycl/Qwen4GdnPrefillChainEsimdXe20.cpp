// Fused Qwen4 GDN (gated delta net) prefill chain for one layer on one TP=2 rank (Xe2).
//
// torch.ops.sgl_kernel.qwen4_gdn_prefill_chain replaces the plain-extend chain
//   Triton qkvz/ba split -> causal_conv1d_fwd (+SiLU) -> Triton qkv split -> gated_delta_rule
//   -> Triton gated RMSNorm
// with one launch (M > 64 tokens), two launches (16 < M <= 64) or one small-M launch (M <= 16).
// Shapes: 8 k-heads, 16 v-heads, head dim 128, conv width 4.
//   qkvz [M, 6144] bf16 ([q 1024 | k 1024 | v 2048 | z 2048]), ba [M, 32] bf16 ([b 16 | a 16]),
//   conv_weight [4096, 4] bf16, A_log [16] fp32, dt_bias [16] bf16, norm_weight [128] bf16,
//   conv_state [pool, 4096, 3] bf16 and ssm_state [pool, 16, 128, 128] fp32 (updated in place at
//   cache_indices), query_start_loc [2] int32, cache_indices [1] int32, has_initial_state [1] bool/uint8.
//   Returns y [M, 2048] bf16 = gated-RMSNorm output (the out_proj input).
//
// The kernel is gdn_prefill_chain_kernel.inc, unchanged from the verified source; this file only adds the
// op: input checks, the per-(device, queue) workspace and the launch choice of the kernel's own entry point
// (kernel_slot_run) with its defaults. Built with -doubleGRF (src/BuildOnLinux.cmake), the mode it was
// verified in.
//
// Supported: one sequence per call (query_start_loc has 2 entries) and 1 <= M <= 4096 tokens. Callers keep
// the existing chain for other calls (sgl_kernel.gdn_attn.qwen4_gdn_prefill_chain_supported).
//
// Not graph-capture safe: every call with M > 64 passes a new host-side epoch to the kernel (the
// producer -> consumer ready flags are compared against it), so a replayed graph would wait on flags
// that are never set to the recorded value. The plain-extend path runs eagerly.
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <sycl/sycl.hpp>
#include <vector>

#include "sgl_kernel_export.h"
#include "sycl/kernels/gdn_attn/qwen4_gdn_prefill_chain/gdn_prefill_chain_kernel.inc"

namespace {

constexpr int64_t kMaxTokens = 4096;  // largest verified call (the 4096-token prefill chunk)
constexpr int64_t kPoolDims = 3;

// Workspace of one (device, queue): the kernel's intermediate tensors (Qn, Kn, W, U, O2, gcum; head-major,
// 64-token padded rows) and the producer -> consumer ready flags. The flags are zeroed once and every call
// that uses them takes a new epoch, so they are never cleared per call. Grown on demand; the old buffers
// are freed after the queue drains. Calls on one queue are ordered, so one workspace per queue suffices.
struct Workspace {
  sycl::queue queue;
  int64_t rows = 0;  // padded rows per head the buffers hold (Mp)
  gdnko::WS ws{};
  void* ws_base = nullptr;
  uint32_t* flags = nullptr;
  int64_t flag_lines = 0;
  uint32_t epoch = 0;
};

std::mutex g_ws_mutex;
std::vector<Workspace*> g_ws;  // never freed: lives until process exit (device memory goes with the context)

size_t ws_bytes(int64_t rows) {
  const size_t Mp = static_cast<size_t>(rows);
  const size_t plane = Mp * gdnko::HD * sizeof(uint16_t);
  return (2 * gdnko::NK + 2 * gdnko::NV) * plane + gdnko::NV * Mp * gdnko::CH * sizeof(uint16_t) +
         gdnko::NV * Mp * sizeof(float);
}

// The one-launch producer/consumer path spins on ready flags and needs every consumer and a producer
// resident at once; a context switch on the engine (another process on the GPU) stops new work-group
// dispatch and deadlocks it (engine reset). Opt-in only; the default two-launch path never waits.
bool fused_launch_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("SGL_QWEN4_GDN_FUSED_LAUNCH");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}

Workspace& get_workspace(sycl::queue& q, int64_t rows, int64_t flag_lines) {
  Workspace* w = nullptr;
  for (Workspace* e : g_ws) {
    if (e->queue == q) {
      w = e;
      break;
    }
  }
  if (w == nullptr) {
    w = new Workspace{q};
    g_ws.push_back(w);
  }
  if (rows > w->rows) {
    if (w->ws_base != nullptr) {
      q.wait();
      sycl::free(w->ws_base, q);
      w->ws_base = nullptr;
    }
    const size_t bytes = ws_bytes(rows);
    void* base = sycl::malloc_device(bytes, q);
    TORCH_CHECK(base != nullptr, "qwen4_gdn_prefill_chain: workspace allocation of ", bytes, " bytes failed");
    // padding rows are written by every call; the zero fill only keeps never-touched memory defined
    q.memset(base, 0, bytes);
    const size_t Mp = static_cast<size_t>(rows);
    char* p = static_cast<char*>(base);
    auto take = [&](size_t n) {
      char* r = p;
      p += n;
      return r;
    };
    const size_t plane_k = gdnko::NK * Mp * gdnko::HD * sizeof(uint16_t);
    const size_t plane_v = gdnko::NV * Mp * gdnko::HD * sizeof(uint16_t);
    w->ws.Qn = reinterpret_cast<uint16_t*>(take(plane_k));
    w->ws.Kn = reinterpret_cast<uint16_t*>(take(plane_k));
    w->ws.W = reinterpret_cast<uint16_t*>(take(plane_v));
    w->ws.U = reinterpret_cast<uint16_t*>(take(plane_v));
    w->ws.O2 = reinterpret_cast<uint16_t*>(take(gdnko::NV * Mp * gdnko::CH * sizeof(uint16_t)));
    w->ws.gcum = reinterpret_cast<float*>(take(gdnko::NV * Mp * sizeof(float)));
    w->ws_base = base;
    w->rows = rows;
  }
  if (flag_lines > w->flag_lines) {
    if (w->flags != nullptr) {
      q.wait();
      sycl::free(w->flags, q);
      w->flags = nullptr;
    }
    const size_t bytes = static_cast<size_t>(flag_lines) * 64;
    w->flags = static_cast<uint32_t*>(sycl::malloc_device(bytes, q));
    TORCH_CHECK(w->flags != nullptr, "qwen4_gdn_prefill_chain: flag allocation failed");
    q.memset(w->flags, 0, bytes);
    w->flag_lines = flag_lines;
    w->epoch = 0;
  }
  return *w;
}

void check_tensor(const at::Tensor& t, const char* name, at::ScalarType dtype, std::initializer_list<int64_t> shape) {
  TORCH_CHECK(t.is_xpu(), "qwen4_gdn_prefill_chain: ", name, " must be an XPU tensor");
  TORCH_CHECK(
      t.scalar_type() == dtype, "qwen4_gdn_prefill_chain: ", name, " must be ", dtype, ", got ", t.scalar_type());
  TORCH_CHECK(t.is_contiguous(), "qwen4_gdn_prefill_chain: ", name, " must be contiguous");
  TORCH_CHECK(
      t.sizes().equals(at::IntArrayRef(shape)),
      "qwen4_gdn_prefill_chain: ",
      name,
      " must have shape ",
      at::IntArrayRef(shape),
      ", got ",
      t.sizes());
}

}  // namespace

SGL_KERNEL_EXPORT at::Tensor qwen4_gdn_prefill_chain(
    const at::Tensor& qkvz,
    const at::Tensor& ba,
    const at::Tensor& conv_weight,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& norm_weight,
    at::Tensor& conv_state,
    at::Tensor& ssm_state,
    const at::Tensor& query_start_loc,
    const at::Tensor& cache_indices,
    const at::Tensor& has_initial_state,
    double eps) {
  using namespace gdnko;
  TORCH_CHECK(qkvz.dim() == 2, "qwen4_gdn_prefill_chain: qkvz must be [M, 6144]");
  const int64_t M = qkvz.size(0);
  TORCH_CHECK(M >= 1 && M <= kMaxTokens, "qwen4_gdn_prefill_chain: M must be in [1, ", kMaxTokens, "], got ", M);
  TORCH_CHECK(std::fabs(eps - 1e-6) <= 1e-12, "qwen4_gdn_prefill_chain: eps must be 1e-6 (built into the kernel)");
  check_tensor(qkvz, "qkvz", at::kBFloat16, {M, QKVZ_W});
  check_tensor(ba, "ba", at::kBFloat16, {M, BA_W});
  TORCH_CHECK(
      conv_weight.numel() == CONV_C * 4 && conv_weight.size(0) == CONV_C && conv_weight.size(-1) == 4,
      "qwen4_gdn_prefill_chain: conv_weight must be [4096, 4] or [4096, 1, 4]");
  check_tensor(conv_weight.reshape({CONV_C, 4}), "conv_weight", at::kBFloat16, {CONV_C, 4});
  TORCH_CHECK(conv_weight.is_contiguous(), "qwen4_gdn_prefill_chain: conv_weight must be contiguous");
  check_tensor(A_log, "A_log", at::kFloat, {NV});
  check_tensor(dt_bias, "dt_bias", at::kBFloat16, {NV});
  check_tensor(norm_weight, "norm_weight", at::kBFloat16, {HD});
  TORCH_CHECK(conv_state.dim() == kPoolDims, "qwen4_gdn_prefill_chain: conv_state must be [pool, 4096, 3]");
  const int64_t pool = conv_state.size(0);
  TORCH_CHECK(pool >= 1, "qwen4_gdn_prefill_chain: empty conv_state pool");
  check_tensor(conv_state, "conv_state", at::kBFloat16, {pool, CONV_C, 3});
  TORCH_CHECK(ssm_state.dim() == 4, "qwen4_gdn_prefill_chain: ssm_state must be [pool, 16, 128, 128]");
  check_tensor(ssm_state, "ssm_state", at::kFloat, {ssm_state.size(0), NV, HD, HD});
  check_tensor(query_start_loc, "query_start_loc", at::kInt, {NSEQ + 1});
  check_tensor(cache_indices, "cache_indices", at::kInt, {NSEQ});
  TORCH_CHECK(
      has_initial_state.scalar_type() == at::kBool || has_initial_state.scalar_type() == at::kByte,
      "qwen4_gdn_prefill_chain: has_initial_state must be bool or uint8");
  check_tensor(has_initial_state, "has_initial_state", has_initial_state.scalar_type(), {NSEQ});
  const auto dev = qkvz.device();
  for (const at::Tensor* t : std::initializer_list<const at::Tensor*>{
           &ba,
           &conv_weight,
           &A_log,
           &dt_bias,
           &norm_weight,
           &conv_state,
           &ssm_state,
           &query_start_loc,
           &cache_indices,
           &has_initial_state}) {
    TORCH_CHECK(t->device() == dev, "qwen4_gdn_prefill_chain: all tensors must be on ", dev);
  }

  at::Tensor y = at::empty({M, Y_W}, qkvz.options());
  sycl::queue& q = c10::xpu::getCurrentXPUStream(dev.index()).queue();

  // kernel_slot_alloc_intermediates / make_params of the kernel source, per call
  const int nch = static_cast<int>((M + CH - 1) / CH) + NSEQ;
  const int Mp = nch * CH;

  std::lock_guard<std::mutex> lock(g_ws_mutex);
  // Sized for the largest M on first use, so a running server never regrows (q.wait + realloc) mid-prefill.
  const int nch_cap = static_cast<int>((kMaxTokens + CH - 1) / CH) + NSEQ;
  Workspace& w = get_workspace(q, static_cast<int64_t>(nch_cap) * CH, static_cast<int64_t>(nch_cap) * NK + 1);

  Params p{};
  p.qkvz = static_cast<const uint16_t*>(qkvz.data_ptr());
  p.ba = static_cast<const uint16_t*>(ba.data_ptr());
  p.convw = static_cast<const uint16_t*>(conv_weight.data_ptr());
  p.A_log = A_log.data_ptr<float>();
  p.dt_bias = static_cast<const uint16_t*>(dt_bias.data_ptr());
  p.normw = static_cast<const uint16_t*>(norm_weight.data_ptr());
  p.conv_state = static_cast<uint16_t*>(conv_state.data_ptr());
  p.ssm = ssm_state.data_ptr<float>();
  p.qsl = query_start_loc.data_ptr<int>();
  p.cidx = cache_indices.data_ptr<int>();
  p.hinit = static_cast<const uint8_t*>(has_initial_state.data_ptr());
  p.y = static_cast<uint16_t*>(y.data_ptr());
  p.Qn = w.ws.Qn;
  p.Kn = w.ws.Kn;
  p.W = w.ws.W;
  p.U = w.ws.U;
  p.O2 = w.ws.O2;
  p.gcum = w.ws.gcum;
  p.Mp = Mp;
  p.M = static_cast<int>(M);
  p.nch_max = nch;
  p.diag = 0;
  p.flags = w.flags;
  p.epoch = 0;
  p.fdiag = 0;
  p.cons_stride = GDN_CONS_STRIDE < 1 ? 1 : GDN_CONS_STRIDE;
  p.cons_at = ((nch * GDN_CONS_PCT) / 100) * NK;

  // kernel_slot_run's default dispatch
  if (M <= GDN_SMALL_M) {
    qwen4_gdn_prefill_chain__small(q, p);  // token-serial single launch
  } else if (FUSED_OK && M > CH && fused_launch_enabled()) {
    if (++w.epoch == 0) {  // 2^32 calls: restart the epochs from zeroed flags
      q.memset(w.flags, 0, static_cast<size_t>(w.flag_lines) * 64);
      w.epoch = 1;
    }
    p.epoch = w.epoch;
    qwen4_gdn_prefill_chain__fused(q, p);  // one producer/consumer launch
  } else {
    qwen4_gdn_prefill_chain__phase0(q, p);
    qwen4_gdn_prefill_chain__phase2(q, p);
  }
  return y;
}
