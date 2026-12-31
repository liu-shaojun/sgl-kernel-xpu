"""Tests for ``torch.ops.sgl_kernel.qwen4_gdn_prefill_chain``: the fused Qwen4 GDN prefill chain of one
layer on one TP=2 rank (8 k-heads, 16 v-heads, head dim 128, conv width 4), from the in_proj outputs
(qkvz, ba) to the gated-RMSNorm output, with conv_state / ssm_state updated in place.

The reference is the eager fp32 chain with a per-token sequential delta rule (no intermediate bf16
rounding). On the real layer-10 weights the production chain itself (Triton split -> causal_conv1d_fwd ->
Triton qkv split -> gated_delta_rule -> Triton gated RMSNorm) is up to 0.082 (y, |y| up to 8.7) and 0.0025
(ssm_state, |S| up to 0.8) away from it at M = 4096. The synthetic inputs below drive the state larger
(|S| up to 2.2), where the production chain is up to 0.0085 away on ssm_state, so the state bound scales
with max|S|: 0.01 * max(1, max|S|). y is bounded by 0.17 (about 2x the chain's own worst error).
conv_state is a copy of inputs and must match exactly; pool slots other than cache_indices[0] must not
change. The production-chain comparison (SGL_QWEN4_GDN_CHAIN_BUFFERS) uses the fixed 0.005.

Optionally, set SGL_QWEN4_GDN_CHAIN_BUFFERS to a directory holding <case>/{qkvz,ba,query_start_loc,
cache_indices,has_initial_state,y,conv_state_out,ssm_state_out}.bin and weights/{conv_weight,A_log,dt_bias,
norm_weight,conv_state_in,ssm_state_in}.bin (outputs of the production chain on real layer weights) to
also compare against the chain's own outputs.
"""

import os

import pytest
import sgl_kernel  # noqa: F401
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available()
    or not hasattr(torch.ops.sgl_kernel, "qwen4_gdn_prefill_chain"),
    reason="Requires an Xe2 XPU build with the qwen4_gdn_prefill_chain op",
)

from sgl_kernel.gdn_attn import (  # noqa: E402
    qwen4_gdn_prefill_chain,
    qwen4_gdn_prefill_chain_supported,
)

NK, NV, DK, DV, KW, EPS = 8, 16, 128, 128, 4, 1e-6
QD, VD = NK * DK, NV * DV
C = 2 * QD + VD
Y_TOL = 0.17
SSM_TOL = 0.005  # vs the production chain's outputs on real weights
SSM_REL_TOL = 0.01  # vs the fp32 reference on synthetic inputs, times max(1, max|S|)
DEV = "xpu"


def reference_fp32(
    qkvz,
    ba,
    conv_weight,
    A_log,
    dt_bias,
    norm_weight,
    conv_state,
    ssm_state,
    query_start_loc,
    cache_indices,
    has_initial_state,
):
    qkvz, ba = qkvz.float().cpu(), ba.float().cpu()
    w = conv_weight.float().cpu().reshape(C, KW)
    conv_new, ssm_new = (
        conv_state.float().cpu().clone(),
        ssm_state.float().cpu().clone(),
    )
    M = qkvz.shape[0]
    y = torch.empty(M, VD)
    qsl, ci, his = (
        query_start_loc.cpu().tolist(),
        cache_indices.cpu().tolist(),
        has_initial_state.cpu().tolist(),
    )
    A = -torch.exp(A_log.float().cpu())
    for s_i in range(len(ci)):
        s, e, slot = qsl[s_i], qsl[s_i + 1], ci[s_i]
        L = e - s
        x = qkvz[s:e, :C]
        zz = qkvz[s:e, C:].view(L, NV, DV)
        bb, aa = ba[s:e, :NV], ba[s:e, NV:]
        hist = conv_new[slot].t() if his[s_i] else torch.zeros(KW - 1, C)
        xp = torch.cat([hist, x], 0)
        conv = F.silu(sum(xp[i : i + L] * w[:, i] for i in range(KW)))
        conv_new[slot] = xp[-(KW - 1) :].t()
        q, k, v = conv.split([QD, QD, VD], -1)
        q = q.reshape(L, NK, DK)
        k = k.reshape(L, NK, DK)
        v = v.reshape(L, NV, DV)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * DK**-0.5
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        q = q.repeat_interleave(NV // NK, 1)
        k = k.repeat_interleave(NV // NK, 1)
        beta = torch.sigmoid(bb)
        decay = torch.exp(A * F.softplus(aa + dt_bias.float().cpu()))
        S = ssm_new[slot].clone() if his[s_i] else torch.zeros(NV, DV, DK)
        o = torch.empty(L, NV, DV)
        for t in range(L):
            kt, qt = k[t], q[t]
            S = S * decay[t][:, None, None]
            delta = beta[t][:, None] * (v[t] - torch.einsum("hvk,hk->hv", S, kt))
            S = S + delta[:, :, None] * kt[:, None, :]
            o[t] = torch.einsum("hvk,hk->hv", S, qt)
        ssm_new[slot] = S
        on = (
            o
            * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS)
            * norm_weight.float().cpu()
        )
        y[s:e] = (on * torch.sigmoid(zz)).reshape(L, VD)
    return y, conv_new, ssm_new


def make_inputs(M, pool, slot, has_init, seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    qkvz = r(M, 6144).to(torch.bfloat16)
    ba = r(M, 32).to(torch.bfloat16)
    conv_weight = (r(C, KW) * 0.5).to(torch.bfloat16)
    A_log = torch.rand(NV, generator=g) * 2.0 - 1.0
    dt_bias = (r(NV) * 0.5).to(torch.bfloat16)
    norm_weight = (1.0 + 0.1 * r(DV)).to(torch.bfloat16)
    conv_state = r(pool, C, KW - 1).to(torch.bfloat16)
    ssm_state = r(pool, NV, DV, DK) * 0.05
    qsl = torch.tensor([0, M], dtype=torch.int32)
    cidx = torch.tensor([slot], dtype=torch.int32)
    hinit = torch.tensor([has_init], dtype=torch.bool)
    return [
        qkvz,
        ba,
        conv_weight,
        A_log,
        dt_bias,
        norm_weight,
        conv_state,
        ssm_state,
        qsl,
        cidx,
        hinit,
    ]


def run_and_check(inputs, y_ref, conv_ref, ssm_ref, slot, ssm_tol=None):
    dev = [t.to(DEV) for t in inputs]
    conv_in, ssm_in = dev[6].clone(), dev[7].clone()
    assert qwen4_gdn_prefill_chain_supported(dev[0], dev[8])
    y = qwen4_gdn_prefill_chain(*dev)
    torch.xpu.synchronize()
    y_err = (y.float().cpu() - y_ref.float()).abs().max().item()
    conv_out, ssm_out = dev[6].cpu(), dev[7].cpu()
    assert y.shape == (inputs[0].shape[0], VD) and y.dtype == torch.bfloat16
    assert y_err <= Y_TOL, f"y max_abs_err {y_err}"
    assert torch.equal(conv_out.float(), conv_ref.float()), "conv_state differs"
    ssm_err = (ssm_out[slot] - ssm_ref[slot]).abs().max().item()
    if ssm_tol is None:
        ssm_tol = SSM_REL_TOL * max(1.0, ssm_ref[slot].abs().max().item())
    assert ssm_err <= ssm_tol, f"ssm_state max_abs_err {ssm_err} > {ssm_tol}"
    others = [i for i in range(conv_in.shape[0]) if i != slot]
    for i in others:  # slots other than cache_indices[0] are untouched, bit for bit
        assert torch.equal(conv_out[i], conv_in[i].cpu())
        assert torch.equal(ssm_out[i], ssm_in[i].cpu())
    return y_err, ssm_err


# M covers the three launch paths: <= 16 (small path), 17..64 (two launches), > 64 (one fused launch),
# including partial 64-token chunks and the boundaries of the production chain's own dispatch.
@pytest.mark.parametrize(
    "M,has_init",
    [
        (1, True),
        (3, True),
        (16, False),
        (17, True),
        (64, False),
        (65, True),
        (200, True),
        (511, False),
        (512, True),
        (904, True),
    ],
)
def test_vs_fp32_reference(M, has_init):
    slot = 1
    inputs = make_inputs(M, pool=3, slot=slot, has_init=has_init, seed=M)
    y_ref, conv_ref, ssm_ref = reference_fp32(*inputs)
    run_and_check(inputs, y_ref, conv_ref, ssm_ref, slot)


def test_repeated_calls_and_sizes():
    # the workspace and the ready flags are reused across calls and sizes
    for M in (300, 1000, 70, 1000, 300):
        slot = 2
        inputs = make_inputs(M, pool=3, slot=slot, has_init=True, seed=1000 + M)
        y_ref, conv_ref, ssm_ref = reference_fp32(*inputs)
        run_and_check(inputs, y_ref, conv_ref, ssm_ref, slot)


def test_refuses_unsupported():
    inputs = [t.to(DEV) for t in make_inputs(32, pool=2, slot=0, has_init=True, seed=7)]
    qsl2 = torch.tensor([0, 16, 32], dtype=torch.int32, device=DEV)
    assert not qwen4_gdn_prefill_chain_supported(inputs[0], qsl2)
    bad = list(inputs)
    bad[8], bad[9], bad[10] = (
        qsl2,
        torch.tensor([0, 1], dtype=torch.int32, device=DEV),
        torch.tensor([True, True], device=DEV),
    )
    with pytest.raises(RuntimeError):
        qwen4_gdn_prefill_chain(*bad)
    big = torch.zeros(4097, 6144, dtype=torch.bfloat16, device=DEV)
    assert not qwen4_gdn_prefill_chain_supported(big, inputs[8])
    with pytest.raises(RuntimeError):
        qwen4_gdn_prefill_chain(
            inputs[0],
            inputs[1],
            inputs[2],
            inputs[3],
            inputs[4],
            inputs[5],
            inputs[6],
            inputs[7],
            inputs[8],
            inputs[9],
            inputs[10],
            1e-5,
        )


BUF = os.environ.get("SGL_QWEN4_GDN_CHAIN_BUFFERS")


def _load(path, dtype, shape):
    return torch.from_file(
        path, size=int(torch.Size(shape).numel()), dtype=dtype
    ).reshape(shape)


@pytest.mark.skipif(not BUF, reason="SGL_QWEN4_GDN_CHAIN_BUFFERS not set")
@pytest.mark.parametrize(
    "case,M",
    [("focus_m4096", 4096), ("tail_m904", 904), ("small_m64", 64), ("single_m1", 1)],
)
def test_vs_production_chain(case, M):
    wd, cd = os.path.join(BUF, "weights"), os.path.join(BUF, case)
    bf, f32, i32 = torch.bfloat16, torch.float32, torch.int32
    inputs = [
        _load(f"{cd}/qkvz.bin", bf, (M, 6144)),
        _load(f"{cd}/ba.bin", bf, (M, 32)),
        _load(f"{wd}/conv_weight.bin", bf, (C, KW)),
        _load(f"{wd}/A_log.bin", f32, (NV,)),
        _load(f"{wd}/dt_bias.bin", bf, (NV,)),
        _load(f"{wd}/norm_weight.bin", bf, (DV,)),
        _load(f"{wd}/conv_state_in.bin", bf, (2, C, KW - 1)),
        _load(f"{wd}/ssm_state_in.bin", f32, (2, NV, DV, DK)),
        _load(f"{cd}/query_start_loc.bin", i32, (2,)),
        _load(f"{cd}/cache_indices.bin", i32, (1,)),
        _load(f"{cd}/has_initial_state.bin", torch.uint8, (1,)),
    ]
    y_ref = _load(f"{cd}/y.bin", bf, (M, VD))
    conv_ref = _load(f"{cd}/conv_state_out.bin", bf, (2, C, KW - 1))
    ssm_ref = _load(f"{cd}/ssm_state_out.bin", f32, (2, NV, DV, DK))
    slot = int(inputs[9][0])
    run_and_check(inputs, y_ref, conv_ref, ssm_ref, slot, ssm_tol=SSM_TOL)
