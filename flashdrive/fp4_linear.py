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


_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _pack_e2m1_with_scales(
    weight: torch.Tensor, block_amax: torch.Tensor, w_gs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack (N, K) weights to e2m1 nibble pairs against calibrated block
    scales (e.g. modelopt's MSE-swept amaxes), plus the e4m3 scale factors in
    the row-major layout ``nvfp4_block_scale_interleave`` consumes.

    Dequant contract matches fp4_quantize: W_hat = e2m1 * sf_e4m3 / w_gs.
    A reconstruction check guards the nibble order / scale conventions.
    """
    w = weight.detach().float()
    sf_e4m3 = (block_amax.to(w.device).float() / 6.0 * w_gs).to(torch.float8_e4m3fn)
    sf_dec = (sf_e4m3.float() / w_gs).repeat_interleave(16, dim=1).clamp(min=1e-30)
    scaled = (w / sf_dec).clamp(-6.0, 6.0)
    bounds = torch.tensor(_E2M1_BOUNDS, device=w.device)
    code = torch.bucketize(scaled.abs(), bounds).to(torch.uint8) | (
        (scaled < 0).to(torch.uint8) << 3
    )
    packed = code[:, 0::2] | (code[:, 1::2] << 4)

    mags = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w.device)
    dec = mags[(code & 0x7).long()] * torch.where((code & 0x8) != 0, -1.0, 1.0)
    rel = ((dec * sf_dec - w).abs().mean() / w.abs().mean().clamp(min=1e-12)).item()
    if rel > 0.5:
        raise ValueError(f"e2m1 packing reconstruction off (rel={rel:.3f}) — convention bug")
    return packed, sf_e4m3


class Fp4Linear(nn.Module):
    """W4A4 NVFP4 linear (flashinfer cutlass ``mm_fp4``).

    Built from the ``nn.Linear`` / ``FusedLinear`` it replaces; the fused
    split is preserved. ``input_global_scale`` starts as a placeholder and is
    frozen by ``finalize_fp4_calibration``. ``weight_block_amax`` (N, K/16)
    overrides the data-free block scales with calibrated ones (modelopt MSE
    sweep) — the weight is then packed here instead of by fp4_quantize.
    """

    def __init__(self, linear: nn.Module, weight_block_amax: torch.Tensor | None = None) -> None:
        super().__init__()
        if getattr(linear, "bias", None) is not None:
            raise ValueError("Fp4Linear supports bias-free projections only.")
        from flashinfer.fp4_quantization import fp4_quantize

        self.output_sizes = getattr(linear, "output_sizes", None)
        with torch.no_grad():
            weight = linear.weight.detach().to(torch.bfloat16)
            w_amax = weight.abs().amax().float().clamp(min=1e-12)
            w_gs = (_FP4_GLOBAL / w_amax).view(1)
            if weight_block_amax is not None:
                from flashinfer.fp4_quantization import nvfp4_block_scale_interleave

                w_fp4, sf_rowmajor = _pack_e2m1_with_scales(weight, weight_block_amax, w_gs)
                w_sf = nvfp4_block_scale_interleave(sf_rowmajor.view(torch.uint8).contiguous())
            else:
                w_fp4, w_sf = fp4_quantize(weight, w_gs)
            self.register_buffer("weight_fp4_t", w_fp4.t())
            self.register_buffer("weight_sf_t", w_sf.t())
            self.register_buffer("weight_global_scale", w_gs)
            # Placeholder until calibration freezes the real input amax.
            self.register_buffer("input_global_scale", torch.ones(1, device=weight.device))
            # Reciprocal for the cute-dsl norm+quant producer, whose
            # global_scale convention is amax/(448*6) — the inverse of
            # fp4_quantize's (448*6)/amax (fp4_common.py: sf = amax/(6*gs)).
            self.register_buffer("input_global_scale_inv", torch.ones(1, device=weight.device))
            self.register_buffer("alpha", (1.0 / w_gs).view(1))
        self.out_features = linear.weight.shape[0]
        self.in_features = linear.weight.shape[1]
        self.calibrated_amax = 0.0

    def freeze_input_scale(self) -> None:
        amax = max(self.calibrated_amax, 1e-6) * 1.05
        self.input_global_scale.fill_(_FP4_GLOBAL / amax)
        self.input_global_scale_inv.fill_(amax / _FP4_GLOBAL)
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

    @torch.compiler.disable
    def forward_prequant(self, x_fp4: torch.Tensor, x_sf: torch.Tensor):
        """GEMM on caller-quantized fp4 input (e.g. the fused add+norm+quant
        producer). ``x_fp4`` (M, K/2) e2m1-packed, ``x_sf`` swizzled e4m3
        block scales quantized against ``input_global_scale``."""
        from flashinfer.gemm import mm_fp4

        # mm_fp4's conversion path keys off fp4_quantize's uint8 convention;
        # an e2m1x2-typed activation (add_rmsnorm_fp4quant) skips it and the
        # WEIGHT reaches the kernel unconverted. Normalize to uint8.
        if x_fp4.dtype != torch.uint8:
            x_fp4 = x_fp4.view(torch.uint8)
        if x_sf.dtype != torch.uint8:
            x_sf = x_sf.view(torch.uint8)
        backend = "cute-dsl" if _CUTEDSL_SMALL_M and x_fp4.shape[0] <= 64 else "cutlass"
        out = mm_fp4(
            x_fp4,
            self.weight_fp4_t,
            x_sf,
            self.weight_sf_t,
            self.alpha,
            torch.bfloat16,
            backend=backend,
        )
        if self.output_sizes is not None:
            return torch.split(out, self.output_sizes, dim=-1)
        return out


def _probe_imported_weights(fp4: "Fp4Linear", original: nn.Module) -> None:
    """One-time GEMM sanity check for imported block scales: a wrong swizzle
    or nibble order reads as garbage here, not as a subtle minADE drop."""
    x = torch.randn(8, fp4.in_features, dtype=torch.bfloat16, device=fp4.weight_fp4_t.device)
    ref = torch.nn.functional.linear(x, original.weight.to(torch.bfloat16))
    out = fp4.forward_concat(x)
    rel = ((out.float() - ref.float()).abs().mean() / ref.float().abs().mean()).item()
    logger.info("imported-weight GEMM probe rel_err=%.4f (fp4-typical ~0.1)", rel)
    if rel > 0.5:
        raise ValueError(f"imported weight scales produce garbage GEMM (rel={rel:.3f})")


def _geomean(scales: list[torch.Tensor]) -> torch.Tensor:
    return torch.exp(torch.stack([s.log() for s in scales]).mean(0))


def _fold_layer_prescales(
    layer: nn.Module,
    scales: dict[str, torch.Tensor],
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    """Fold AWQ input pre-scales into the producers so runtime stays scale-free.

    modelopt convention: effective input is ``x * s``; compensating weight fold
    is columns ``/= s``. Producers: norm gammas for qkv / gate_up, v rows for o
    (s group-reduced over the q-heads sharing each kv head — v only has Hkv
    channels), up rows for down. Linears sharing an input merge by geomean.
    """
    device = layer.input_layernorm.weight.device
    s_qkv = _geomean([scales["q_proj"], scales["k_proj"], scales["v_proj"]]).to(device)
    s_gu = _geomean([scales["gate_proj"], scales["up_proj"]]).to(device)
    s_down = scales["down_proj"].to(device)
    group = num_q_heads // num_kv_heads
    s_o_kv = torch.exp(
        scales["o_proj"].to(device).log().view(num_kv_heads, group, head_dim).mean(1)
    )  # (Hkv, D); q-heads are kv-major (transformers repeat_kv layout)
    s_o_eff = s_o_kv.repeat_interleave(group, dim=0).flatten()

    def scale_(param: torch.Tensor, factor: torch.Tensor, dim: int) -> None:
        shaped = factor if dim == -1 else factor.unsqueeze(1)
        param.copy_((param.float() * shaped.float()).to(param.dtype))

    with torch.no_grad():
        attn, mlp = layer.self_attn, layer.mlp
        scale_(layer.input_layernorm.weight, s_qkv, dim=-1)
        scale_(layer.post_attention_layernorm.weight, s_gu, dim=-1)
        scale_(attn.qkv_proj.weight, 1.0 / s_qkv, dim=-1)
        v_start = attn.qkv_proj.output_sizes[0] + attn.qkv_proj.output_sizes[1]
        scale_(attn.qkv_proj.weight[v_start:], s_o_kv.flatten(), dim=0)
        scale_(attn.o_proj.weight, 1.0 / s_o_eff, dim=-1)
        scale_(mlp.gate_up_proj.weight, 1.0 / s_gu, dim=-1)
        scale_(mlp.gate_up_proj.weight[mlp.gate_up_proj.output_sizes[0] :], s_down, dim=0)
        scale_(mlp.down_proj.weight, 1.0 / s_down, dim=-1)


def quantize_vlm_fp4(model: nn.Module, prescales_path: str | None = None) -> int:
    """Swap every decoder-layer linear of the VLM language model to Fp4Linear
    and arm input-amax calibration hooks (freeze via finalize_fp4_calibration).
    Run before the first window; lm_head / embeddings / expert stay bf16.

    FLASHDRIVE_FP4_FP8_LAYERS (e.g. "0,1,62,63") keeps those decoder layers on
    Fp8RowLinear — the quantization-sensitive ends of the stack at ~0.25ms.

    ``prescales_path`` (from scripts/calibrate_fp4_ptq.py) folds modelopt
    AWQ-lite activation pre-scales into producers/weights before quantizing
    (FP8 layers skip the fold — they keep the unfolded weights).
    """
    from flashdrive.fp8_linear import Fp8RowLinear

    prescales = weight_scales = None
    if prescales_path is not None:
        payload = torch.load(prescales_path, map_location="cpu", weights_only=True)
        if payload["convention"] == "input_multiplier":
            prescales = payload["prescales"]
            logger.info("AWQ pre-scales loaded for %d layers.", len(prescales))
        elif payload["convention"] == "block_amax_div6":
            weight_scales = payload["weight_scales"]
            logger.info("MSE weight block scales loaded for %d layers.", len(weight_scales))
        else:
            raise ValueError(f"unknown calibration convention {payload['convention']!r}")

    text_config = model.vlm.config.get_text_config(decoder=True)
    num_q_heads = text_config.num_attention_heads
    num_kv_heads = text_config.num_key_value_heads
    head_dim = text_config.head_dim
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
        if prescales is not None:
            _fold_layer_prescales(
                layer,
                scales=prescales[idx],
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
            )
        layer_wamax: dict[str, torch.Tensor] = {}
        if weight_scales is not None:
            ws = weight_scales[idx]
            layer_wamax = {
                "qkv_proj": torch.cat([ws["q_proj"], ws["k_proj"], ws["v_proj"]]),
                "o_proj": ws["o_proj"],
                "gate_up_proj": torch.cat([ws["gate_proj"], ws["up_proj"]]),
                "down_proj": ws["down_proj"],
            }
        for parent in layer.modules():
            for name, child in list(parent.named_children()):
                if isinstance(child, (nn.Linear, FusedLinear)):
                    fp4 = Fp4Linear(child, weight_block_amax=layer_wamax.get(name)).to(
                        child.weight.device
                    )
                    if layer_wamax and swapped == 0:
                        _probe_imported_weights(fp4, child)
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
    if os.environ.get("FLASHDRIVE_FP4_NORM_QUANT", "0") == "1":
        enabled = 0
        for layer in model.vlm.model.language_model.layers:
            if isinstance(layer.mlp.gate_up_proj, Fp4Linear):
                layer.fp4_norm_quant = True
                enabled += 1
        logger.info("add+norm+fp4quant fusion enabled on %d layers.", enabled)
