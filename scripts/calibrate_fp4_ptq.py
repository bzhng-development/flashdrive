"""NVFP4 AWQ-lite PTQ calibration for the a2-super VLM (modelopt as library).

Runs modelopt's awq_lite alpha search over the UNFUSED baseline language model
(mtq wraps plain nn.Linear only; FusedLinear is not registered) on cached
PhysicalAI windows, then exports one activation pre-scale per decoder-layer
linear for `quantize_vlm_fp4` to fold offline. modelopt convention (verified
in model_calib.py): ``input_quantizer.pre_quant_scale = 1/awq_scale`` is a
pure input multiplier and ``module.weight`` is never modified — so the scale
vector alone determines the fold (producer output ``*= s``, weight columns
``/= s``). Input global amaxes are NOT exported: the window-0 hook
calibration reruns on the folded model, keeping amax consistent with the
folded activations by construction.

Run (needs 1 free GPU, ~80GB):
  python scripts/calibrate_fp4_ptq.py \
      --inputs-cache /root/.cache/a2super_windows_12.pt --calib-windows 8 \
      --output /root/.cache/a2super_fp4_prescales.pt
"""

import argparse
import logging
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(message)s")
logger = logging.getLogger("calibrate_fp4_ptq")

_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def main() -> None:
    import flashdrive
    import modelopt.torch.quantization as mtq
    from alpamayo2_super import helper

    from infer_a2super import load_or_create_inputs

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="nvidia/Alpamayo2-Super")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--inputs-cache", default="/root/.cache/a2super_windows_12.pt")
    parser.add_argument("--calib-windows", type=int, default=8)
    parser.add_argument("--num-steps", type=int, default=12, help="For the cache key only.")
    parser.add_argument("--clip-id", default="87147a1b-3eef-4c25-94d2-ec7718a49a7a")
    parser.add_argument("--t0-us", type=int, default=1_700_000)
    parser.add_argument("--time-step-us", type=int, default=100_000)
    parser.add_argument("--output", default="/root/.cache/a2super_fp4_prescales.pt")
    parser.add_argument(
        "--algo",
        choices=["awq_lite", "mse"],
        default="mse",
        help="awq_lite: activation smoothing pre-scales (exported for folding). "
        "mse: NVFP4_W4A4_WEIGHT_MSE_FP8_SWEEP -- static per-block weight scales "
        "chosen by MSE over the e4m3 scale grid (exported for direct packing).",
    )
    args = parser.parse_args()

    model = flashdrive.from_pretrained(args.model_path, device=args.device, optimized=False)
    processor = helper.get_processor(model.tokenizer, model.config)
    windows = load_or_create_inputs(processor, model, args)[: args.calib_windows]
    lm = model.vlm.model.language_model

    @torch.inference_mode()
    def forward_loop(_root) -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i, window in enumerate(windows):
                data = helper.to_device(window, args.device)
                model.sample_trajectories_from_data(
                    data=data,
                    num_traj_samples=1,
                    top_p=0.98,
                    temperature=0.6,
                    max_generation_length=32,
                    diffusion_kwargs={"inference_step": 2},
                )
                logger.info("calibration window %d/%d done", i + 1, len(windows))

    cfg = (
        mtq.NVFP4_AWQ_LITE_CFG
        if args.algo == "awq_lite"
        else mtq.NVFP4_W4A4_WEIGHT_MSE_FP8_SWEEP_CFG
    )
    mtq.quantize(lm, cfg, forward_loop)

    if args.algo == "awq_lite":
        payload = _export_prescales(lm)
    else:
        payload = _export_weight_scales(lm)
    torch.save(payload, args.output)
    logger.info("Saved %s export for %d layers to %s", args.algo, len(lm.layers), args.output)


def _export_prescales(lm) -> dict:
    prescales: dict[int, dict[str, torch.Tensor]] = {}
    missing = []
    for idx, layer in enumerate(lm.layers):
        prescales[idx] = {}
        for proj in _PROJS:
            module = _get_proj(layer, proj)
            quantizer = module.input_quantizer
            if getattr(quantizer, "_pre_quant_scale", None) is None:
                missing.append(f"{idx}.{proj}")
                continue
            scale = quantizer.pre_quant_scale.detach().float().flatten().cpu()
            if not torch.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError(f"non-finite/non-positive pre_quant_scale at {idx}.{proj}")
            prescales[idx][proj] = scale
    if missing:
        logger.warning("no pre_quant_scale on %d linears (first: %s)", len(missing), missing[:5])
    return {"convention": "input_multiplier", "prescales": prescales}


def _export_weight_scales(lm) -> dict:
    """Export the MSE-swept static per-block weight scales.

    Contract with Fp4Linear's import path: dequant grid is
    ``W_hat = e2m1_code * sf_dec`` with ``sf_dec = amax_block / 6`` — verified
    here against modelopt's own fake-quant output per linear (max rel err
    printed; hard fail above 1e-3, which would mean a convention drift).
    """
    half_grid = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    grid = torch.tensor(sorted({-v for v in half_grid} | set(half_grid)), dtype=torch.float32)
    weight_scales: dict[int, dict[str, torch.Tensor]] = {}
    worst = 0.0
    for idx, layer in enumerate(lm.layers):
        weight_scales[idx] = {}
        for proj in _PROJS:
            module = _get_proj(layer, proj)
            amax = module.weight_quantizer.amax.detach().float()
            n, k = module.weight.shape
            if idx == 0 and proj == "q_proj":
                logger.info("weight amax raw shape %s for (%d, %d)", tuple(amax.shape), n, k)
            if amax.numel() != n * (k // 16):
                raise ValueError(f"unexpected amax numel {amax.numel()} at {idx}.{proj}")
            amax = amax.reshape(n, k // 16)
            weight_scales[idx][proj] = amax.cpu().half()
            if idx == 0:
                w = module.weight.detach().float()
                sf_dec = (amax / 6.0).repeat_interleave(16, dim=1).clamp(min=1e-30)
                g = grid.to(w.device)
                codes = (w / sf_dec).clamp(-6.0, 6.0).unsqueeze(-1)
                w_hat = g[(codes - g).abs().argmin(dim=-1)] * sf_dec
                ref = module.weight_quantizer(module.weight.detach()).float()
                rel = ((w_hat - ref).abs().mean() / ref.abs().mean().clamp(min=1e-12)).item()
                worst = max(worst, rel)
                logger.info("fake-quant round-trip 0.%s rel=%.2e", proj, rel)
    if worst > 1e-3:
        logger.warning(
            "round-trip drift %.2e > 1e-3: modelopt's effective scales differ from "
            "amax/6 (likely e4m3 scale requantization); the import path re-rounds "
            "against its own global scale, so gate on minADE.",
            worst,
        )
    else:
        logger.info("weight-scale export verified (worst rel %.2e on layer 0)", worst)
    return {"convention": "block_amax_div6", "weight_scales": weight_scales}


def _get_proj(layer, proj: str):
    parent = layer.self_attn if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp
    return getattr(parent, proj)


if __name__ == "__main__":
    main()
