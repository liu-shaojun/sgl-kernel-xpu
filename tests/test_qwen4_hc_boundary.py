import pytest
import torch
import torch.nn.functional as F
from sgl_kernel import hc_boundary, hc_combine_norm, hc_gate_mix, hc_silu

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available()
    or not hasattr(torch.ops.sgl_kernel, "qwen4_hc_boundary"),
    reason="Xe2 XPU build required",
)

device = torch.device("xpu")
S, H, L, EPS = 4, 2048, 256, 1e-6
# Max abs error of mixed / next_inject_logits against the fp32 reference (the unfused chain is ~0.06).
TOL = 0.13


def make_weights(seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)

    def randn(*shape, std, mean=0.0):
        return (torch.randn(*shape, generator=g) * std + mean).to(torch.bfloat16)

    # Scales of the real Qwen4-35B-A3B hyper-connection weights.
    return dict(
        norm_weight=randn(S * H, std=0.34, mean=-0.16).to(device),
        down_w=randn(L, S * H, std=0.073).to(device),
        up_w=randn(S * H, L, std=0.147, mean=0.012).to(device),
        inject_w=randn(S, S * H, std=0.044).to(device),
    )


def make_inputs(M: int, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    residual = (torch.randn(M, S * H, generator=g) * 4).to(torch.bfloat16)
    block_output = torch.randn(M, H, generator=g).to(torch.bfloat16)
    inject_logits = (torch.randn(M, S, generator=g) * 2).to(torch.bfloat16)
    return residual.to(device), block_output.to(device), inject_logits.to(device)


def unfused(residual, block_output, inject_logits, norm_weight, down_w, up_w, inject_w):
    combined, normed = hc_combine_norm(
        residual, block_output, inject_logits, norm_weight, EPS, S
    )
    gate = F.linear(hc_silu(F.linear(normed, down_w), S), up_w)
    mixed = hc_gate_mix(normed, gate, S)
    return combined, mixed, F.linear(normed, inject_w)


def reference_fp32(residual, block_output, inject_logits, norm_weight, down_w, up_w, inject_w):
    M = residual.shape[0]
    weight = 2 * torch.sigmoid(inject_logits.float() / S)
    combined = residual.float().view(M, S, H) + block_output.float()[:, None] * weight[..., None]
    c = combined.to(torch.bfloat16).float()
    normed = c * torch.rsqrt(c.pow(2).mean(-1, keepdim=True) + EPS)
    normed = normed * (1 + norm_weight.float().view(1, S, H))
    normed = normed.to(torch.bfloat16).float().view(M, S * H)
    gate = F.silu(normed @ down_w.float().t() / S) @ up_w.float().t()
    mixed = (torch.sigmoid(gate) * normed).view(M, S, H).mean(1)
    return mixed, normed @ inject_w.float().t()


@pytest.mark.parametrize("M", [1, 31, 64, 65, 904, 2047, 4096, 4100, 8192, 16411])
def test_hc_boundary(M):
    w = make_weights(0)
    residual, block_output, inject_logits = make_inputs(M, M)
    args = (residual, block_output, inject_logits, w["norm_weight"], w["down_w"], w["up_w"], w["inject_w"])

    combined, mixed, next_inject = hc_boundary(*args, EPS, S)
    ref_combined, _, _ = unfused(*args)
    ref_mixed, ref_inject = reference_fp32(*args)

    assert torch.equal(combined, ref_combined)
    assert mixed.shape == (M, H) and next_inject.shape == (M, S)
    assert (mixed.float() - ref_mixed).abs().max().item() <= TOL
    assert (next_inject.float() - ref_inject).abs().max().item() <= TOL

    # Deterministic, including the split-K last-arriver reduction.
    again = hc_boundary(*args, EPS, S)
    assert torch.equal(again[1], mixed) and torch.equal(again[2], next_inject)


@pytest.mark.parametrize("M", [7, 904])
def test_hc_boundary_no_inject_and_out(M):
    w = make_weights(1)
    residual, block_output, inject_logits = make_inputs(M, M + 1)
    args = (residual, block_output, inject_logits, w["norm_weight"], w["down_w"], w["up_w"])

    out = torch.empty_like(residual)
    combined, mixed, next_inject = hc_boundary(*args, None, EPS, S, combined=out)
    assert next_inject is None
    assert combined.data_ptr() == out.data_ptr()
    ref = hc_boundary(*args, w["inject_w"], EPS, S)
    assert torch.equal(combined, ref[0]) and torch.equal(mixed, ref[1])


def test_hc_boundary_empty():
    w = make_weights(2)
    residual, block_output, inject_logits = make_inputs(0, 0)
    args = (residual, block_output, inject_logits, w["norm_weight"], w["down_w"], w["up_w"], w["inject_w"])
    combined, mixed, next_inject = hc_boundary(*args, EPS, S)
    assert combined.shape == (0, S * H) and mixed.shape == (0, H) and next_inject.shape == (0, S)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
