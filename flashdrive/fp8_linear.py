"""Per-row FP8 linear on sgl-kernel for the Alpamayo 2 Super VLM.

sglang's B300 daily-driver FP8 path: weights quantized per output row offline,
activations quantized per token in the forward, GEMM via
``sgl_kernel.fp8_scaled_mm``. Batch-1 decode is weight-bandwidth-bound, so this
halves the dominant byte stream with per-row (not per-tensor) accuracy.

Replaces ``nn.Linear`` / ``FusedLinear`` modules in place; sgl-kernel ops are
torch custom ops, so they graph-break under torch.compile (fine — the decode
and action bodies are compiled piecewise and manually captured).
"""

import torch
import torch.nn as nn

from flashdrive.fusion import FusedLinear

_FP8_MAX = 448.0  # float8_e4m3fn


def _register_sglk_fakes() -> None:
    """Give the sgl-kernel ops fake impls so torch.compile can trace them.

    Their schemas carry correct mutation annotations but ship without meta
    kernels; without these the fullgraph-compiled prefill dies on first trace.
    """
    import sgl_kernel  # noqa: F401

    def fake(name, fn):
        try:
            torch.library.register_fake(f"sgl_kernel::{name}", fn)
        except RuntimeError:
            pass  # already registered

    fake(
        "fp8_scaled_mm",
        lambda mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None: mat_a.new_empty(
            (mat_a.shape[0], mat_b.shape[1]), dtype=out_dtype
        ),
    )
    fake("sgl_per_token_quant_fp8", lambda input, output_q, output_s: None)
    fake("rmsnorm", lambda output, input, weight, eps, enable_pdl: None)
    fake("fused_add_rmsnorm", lambda input, residual, weight, eps, enable_pdl: None)
    fake("silu_and_mul", lambda out, input: None)


try:
    _register_sglk_fakes()
except ImportError:
    pass


class Fp8RowLinear(nn.Module):
    """Per-row-FP8 weight + per-token-FP8 activation linear (sgl-kernel GEMM).

    Built from the ``nn.Linear`` or ``FusedLinear`` it replaces; a fused
    module's output split is preserved.
    """

    def __init__(self, linear: nn.Module) -> None:
        super().__init__()
        if getattr(linear, "bias", None) is not None:
            raise ValueError("Fp8RowLinear supports bias-free projections only.")
        self.output_sizes = getattr(linear, "output_sizes", None)

        with torch.no_grad():
            weight = linear.weight.detach()  # (N, K)
            scale = weight.abs().amax(dim=1).float().clamp(min=1e-12) / _FP8_MAX  # (N,)
            quantized = (weight.float() / scale[:, None]).clamp(-_FP8_MAX, _FP8_MAX)
            self.register_buffer("weight_fp8", quantized.to(torch.float8_e4m3fn))
            self.register_buffer("weight_scale", scale)
        self.out_features = self.weight_fp8.shape[0]
        self.in_features = self.weight_fp8.shape[1]

    def forward(self, x: torch.Tensor):
        from sgl_kernel import fp8_scaled_mm, sgl_per_token_quant_fp8

        x_2d = x.reshape(-1, self.in_features)
        x_fp8 = torch.empty_like(x_2d, dtype=torch.float8_e4m3fn)
        x_scale = torch.empty(x_2d.shape[0], dtype=torch.float32, device=x.device)
        sgl_per_token_quant_fp8(x_2d.to(torch.bfloat16), x_fp8, x_scale)
        out = fp8_scaled_mm(
            x_fp8, self.weight_fp8.t(), x_scale, self.weight_scale, torch.bfloat16
        )
        out = out.reshape(*x.shape[:-1], self.out_features)
        if self.output_sizes is not None:
            return torch.split(out, self.output_sizes, dim=-1)
        return out

    def forward_concat(self, x: torch.Tensor) -> torch.Tensor:
        """The concatenated projection, for consumers fusing the split away."""
        sizes, self.output_sizes = self.output_sizes, None
        try:
            return self.forward(x)
        finally:
            self.output_sizes = sizes

    def forward_prequant(self, x_fp8: torch.Tensor, x_scale: torch.Tensor):
        """GEMM on caller-quantized input (e.g. a fused norm+quant producer).

        ``x_fp8`` is (M, K) float8_e4m3fn, ``x_scale`` (M,) float32.
        """
        from sgl_kernel import fp8_scaled_mm

        out = fp8_scaled_mm(x_fp8, self.weight_fp8.t(), x_scale, self.weight_scale, torch.bfloat16)
        if self.output_sizes is not None:
            return torch.split(out, self.output_sizes, dim=-1)
        return out


def quantize_vlm_fp8(model: nn.Module) -> int:
    """Swap every decoder-layer linear of the VLM language model to Fp8RowLinear.

    Run after fusion (consumes FusedLinear too). lm_head, embeddings, the vision
    tower, and the action expert stay bf16. Returns the number of swaps.
    """
    swapped = 0
    for layer in model.vlm.model.language_model.layers:
        for parent in layer.modules():
            for name, child in list(parent.named_children()):
                if isinstance(child, (nn.Linear, FusedLinear)):
                    setattr(parent, name, Fp8RowLinear(child).to(child.weight.device))
                    swapped += 1
    return swapped


def quantize_expert_fp8(model: nn.Module) -> int:
    """Swap the action expert's decoder-layer linears to Fp8RowLinear.

    Run after expert fusion. The action in/out projections and norms stay as
    they are — only the expert LM's q/k/v/o and MLP projections quantize.
    Fp8RowLinear casts its input to bf16 internally, which also covers the
    expert's fp32-under-autocast entry points. Returns the number of swaps.
    """
    swapped = 0
    for layer in model.expert_lm.layers:
        for parent in layer.modules():
            for name, child in list(parent.named_children()):
                if isinstance(child, (nn.Linear, FusedLinear)):
                    setattr(parent, name, Fp8RowLinear(child).to(child.weight.device))
                    swapped += 1
    return swapped
