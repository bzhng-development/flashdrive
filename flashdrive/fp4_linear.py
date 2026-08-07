"""NVFP4 W4A4 linear on flashinfer's cutlass ``mm_fp4`` for the a2-super VLM.

Weights: block-16 e2m1 with e4m3 scale factors + a per-tensor global scale
(data-free, from the weight amax). Activations: fp4-quantized per call against
a *static* per-linear input global scale calibrated from the window-0 eager
prefill (amax hooks, margin 1.05) — the only data-dependent quantity in the
recipe. Measured 78.0us vs 93.6us (FP8) per layer-set at M=1 on B300;
accuracy is gated on the 120-window minADE (modelopt AWQ is the upgrade path
if plain max calibration degrades it).
"""

import logging
import os

import torch
import torch.nn as nn

from flashdrive.fusion import FusedLinear

logger = logging.getLogger(__name__)

_FP4_GLOBAL = 448.0 * 6.0
# Per-call activation global scale (an amax kernel per GEMM, graph-safe)
# instead of the window-0 static calibration: removes outlier clipping at
# ~0.5ms/token, for isolating static-scale error from intrinsic fp4 noise.
_DYNAMIC_ACT_SCALE = os.environ.get("FLASHDRIVE_FP4_DYNAMIC", "0") == "1"
# cute-dsl wins M<=64 on the bench, but A/B in the full pipeline before
# trusting it inside manually captured graphs.
_CUTEDSL_SMALL_M = os.environ.get("FLASHDRIVE_FP4_CUTEDSL", "1") == "1"


class Fp4Linear(nn.Module):
    """W4A4 NVFP4 linear (flashinfer cutlass ``mm_fp4``).

    Built from the ``nn.Linear`` / ``FusedLinear`` it replaces; the fused
    split is preserved. ``input_global_scale`` starts as a placeholder and is
    frozen by ``finalize_fp4_calibration``.
    """

    def __init__(self, linear: nn.Module) -> None:
        super().__init__()
        if getattr(linear, "bias", None) is not None:
            raise ValueError("Fp4Linear supports bias-free projections only.")
        from flashinfer.fp4_quantization import fp4_quantize

        self.output_sizes = getattr(linear, "output_sizes", None)
        with torch.no_grad():
            weight = linear.weight.detach().to(torch.bfloat16)
            w_amax = weight.abs().amax().float().clamp(min=1e-12)
            w_gs = (_FP4_GLOBAL / w_amax).view(1)
            w_fp4, w_sf = fp4_quantize(weight, w_gs)
            self.register_buffer("weight_fp4_t", w_fp4.t())
            self.register_buffer("weight_sf_t", w_sf.t())
            self.register_buffer("weight_global_scale", w_gs)
            # Placeholder until calibration freezes the real input amax.
            self.register_buffer("input_global_scale", torch.ones(1, device=weight.device))
            self.register_buffer("alpha", (1.0 / w_gs).view(1))
        self.out_features = linear.weight.shape[0]
        self.in_features = linear.weight.shape[1]
        self.calibrated_amax = 0.0

    def freeze_input_scale(self) -> None:
        amax = max(self.calibrated_amax, 1e-6) * 1.05
        self.input_global_scale.fill_(_FP4_GLOBAL / amax)
        self.alpha.copy_((1.0 / (self.weight_global_scale * self.input_global_scale)).view(1))

    # Dynamo cannot trace mm_fp4 (flashinfer's autotuner uses PEP-585
    # generics); the step body is not fullgraph, and replays are CUDA-graph
    # captured, so the graph break costs nothing at decode time.
    @torch.compiler.disable
    def forward(self, x: torch.Tensor):
        from flashinfer.fp4_quantization import fp4_quantize
        from flashinfer.gemm import mm_fp4

        x_2d = x.reshape(-1, self.in_features).to(torch.bfloat16)
        if _DYNAMIC_ACT_SCALE:
            x_gs = _FP4_GLOBAL / x_2d.abs().amax().float().clamp(min=1e-6).view(1)
            alpha = 1.0 / (self.weight_global_scale * x_gs)
        else:
            x_gs, alpha = self.input_global_scale, self.alpha
        x_fp4, x_sf = fp4_quantize(x_2d, x_gs)
        # Swept at our shapes on B300: cute-dsl 61.1us vs cutlass 82.8 per
        # layer-set at M=1; at M=1460 cutlass+autotune wins (360 vs 370).
        # Same weight prep for both, so switch per call on M.
        backend = "cute-dsl" if _CUTEDSL_SMALL_M and x_2d.shape[0] <= 64 else "cutlass"
        out = mm_fp4(
            x_fp4,
            self.weight_fp4_t,
            x_sf,
            self.weight_sf_t,
            alpha,
            torch.bfloat16,
            backend=backend,
        )
        out = out.reshape(*x.shape[:-1], self.out_features)
        if self.output_sizes is not None:
            return torch.split(out, self.output_sizes, dim=-1)
        return out

    def forward_concat(self, x: torch.Tensor) -> torch.Tensor:
        sizes, self.output_sizes = self.output_sizes, None
        try:
            return self.forward(x)
        finally:
            self.output_sizes = sizes


def quantize_vlm_fp4(model: nn.Module) -> int:
    """Swap every decoder-layer linear of the VLM language model to Fp4Linear
    and arm input-amax calibration hooks (freeze via finalize_fp4_calibration).
    Run before the first window; lm_head / embeddings / expert stay bf16.

    FLASHDRIVE_FP4_FP8_LAYERS (e.g. "0,1,62,63") keeps those decoder layers on
    Fp8RowLinear — the quantization-sensitive ends of the stack at ~0.25ms.
    """
    from flashdrive.fp8_linear import Fp8RowLinear

    fp8_layers = {
        int(i)
        for i in os.environ.get("FLASHDRIVE_FP4_FP8_LAYERS", "").split(",")
        if i.strip()
    }
    swapped = 0
    hooks = []
    for idx, layer in enumerate(model.vlm.model.language_model.layers):
        if idx in fp8_layers:
            for parent in layer.modules():
                for name, child in list(parent.named_children()):
                    if isinstance(child, (nn.Linear, FusedLinear)):
                        setattr(parent, name, Fp8RowLinear(child).to(child.weight.device))
            continue
        for parent in layer.modules():
            for name, child in list(parent.named_children()):
                if isinstance(child, (nn.Linear, FusedLinear)):
                    fp4 = Fp4Linear(child).to(child.weight.device)
                    setattr(parent, name, fp4)
                    swapped += 1

                    def hook(module, args, kwargs=None, fp4=fp4):
                        x = args[0]
                        fp4.calibrated_amax = max(
                            fp4.calibrated_amax, x.detach().abs().amax().item()
                        )

                    hooks.append(fp4.register_forward_pre_hook(hook))
    model._fp4_hooks = hooks
    return swapped


def finalize_fp4_calibration(model: nn.Module) -> None:
    """Freeze input scales from the calibration amax and drop the hooks."""
    hooks = getattr(model, "_fp4_hooks", None)
    if not hooks:
        return
    for hook in hooks:
        hook.remove()
    model._fp4_hooks = []
    count = 0
    for module in model.vlm.model.language_model.modules():
        if isinstance(module, Fp4Linear):
            module.freeze_input_scale()
            count += 1
    logger.info("FP4 input scales frozen (%d linears).", count)
