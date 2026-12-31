from typing import Optional, Tuple

import torch


def hc_silu(input: torch.Tensor, hc_count: int) -> torch.Tensor:
    r"""HyperConnection mix activation: ``silu(input / hc_count)``.

    ``input`` is a contiguous BF16 tensor of any shape.
    """
    out = torch.empty_like(input)
    torch.ops.sgl_kernel.qwen4_hc_silu(out, input, hc_count)
    return out


def hc_gate_mix(input: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    r"""HyperConnection input mix: ``mean_s(sigmoid(gate_s) * input_s)``.

    ``input`` and ``gate`` are contiguous BF16 ``(tokens, hc_count * hidden)``;
    the result is ``(tokens, hidden)``.
    """
    if input.dim() != 2 or hc_count <= 0:
        raise ValueError("input must be 2D and hc_count positive")
    out = input.new_empty(input.shape[0], input.shape[1] // hc_count)
    torch.ops.sgl_kernel.qwen4_hc_gate_mix(out, input, gate, hc_count)
    return out


def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: Optional[torch.Tensor],
    hc_count: int,
) -> torch.Tensor:
    r"""HyperConnection combine: ``residual_s + block_output * 2 * sigmoid(injection_s / hc_count)``.

    ``residual`` is contiguous BF16 ``(tokens, hc_count * hidden)``,
    ``block_output`` is ``(tokens, hidden)`` and ``injection`` is the
    ``(tokens, hc_count)`` output of the inject projection. With
    ``injection=None`` the weight is 1.
    """
    out = torch.empty_like(residual)
    torch.ops.sgl_kernel.qwen4_hc_combine(
        out, residual, block_output, injection, hc_count
    )
    return out


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""``hc_combine`` fused with the next grouped Gemma RMSNorm.

    Returns ``(combined, normalized)``, where ``normalized`` is the per-stream
    ``combined * rsqrt(mean(combined^2) + eps) * (1 + weight)`` of the
    BF16-rounded ``combined``. ``weight`` is BF16 with ``hidden`` or
    ``hc_count * hidden`` elements.
    """
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    torch.ops.sgl_kernel.qwen4_hc_combine_norm(
        combined, normalized, residual, block_output, injection, weight, eps, hc_count
    )
    return combined, normalized


def hc_boundary(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    inject_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    down_w: torch.Tensor,
    up_w: torch.Tensor,
    inject_w: Optional[torch.Tensor],
    eps: float,
    hc_count: int,
    combined: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    r"""One hyper-connection boundary between two sub-layers (Xe2 only).

    Fuses ``hc_combine_norm`` with the next sub-layer's input mix and inject
    projection::

        combined, normed = hc_combine_norm(residual, block_output, inject_logits, norm_weight, eps, hc_count)
        mixed = hc_gate_mix(normed, F.linear(hc_silu(F.linear(normed, down_w), hc_count), up_w), hc_count)
        next_inject_logits = F.linear(normed, inject_w)

    and returns ``(combined, mixed, next_inject_logits)`` without materializing
    ``normed``; ``combined`` is bit-identical to ``hc_combine_norm``'s. Only
    ``hc_count=4``, hidden 2048, low rank 256 and ``eps=1e-6`` are supported, all
    operands contiguous BF16: ``residual`` ``(M, 8192)``, ``block_output``
    ``(M, 2048)``, ``inject_logits`` ``(M, 4)``, ``norm_weight`` 8192 elements,
    ``down_w`` ``(256, 8192)``, ``up_w`` ``(8192, 256)``, ``inject_w`` ``(4, 8192)``.
    With ``inject_w=None`` the inject projection is skipped and None is returned
    for it. ``combined``, when given, receives the combined streams.

    Calls on one device share a small persistent counter buffer, created on the
    first call: make that call before any graph capture, and do not run two
    calls concurrently on different streams of the same device.
    """
    if combined is None:
        combined = torch.empty_like(residual)
    mixed = residual.new_empty(residual.shape[0], residual.shape[1] // hc_count)
    next_inject_logits = inject_logits.new_empty(inject_logits.shape)
    torch.ops.sgl_kernel.qwen4_hc_boundary(
        combined,
        mixed,
        next_inject_logits,
        residual,
        block_output,
        inject_logits,
        norm_weight,
        down_w,
        up_w,
        inject_w,
        eps,
        hc_count,
    )
    return combined, mixed, (next_inject_logits if inject_w is not None else None)
