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
    from alpamayo2_super.inference import helper

    from infer_a2super import load_or_create_inputs

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="nvidia/Alpamayo2-Super")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--inputs-cache", default="/root/.cache/a2super_windows_12.pt")
    parser.add_argument("--calib-windows", type=int, default=8)
    parser.add_argument("--num-steps", type=int, default=12, help="For the cache key only.")
    parser.add_argument("--clip-id", default="87147a1b-3eef-4c25-94d2-ec7718a49a7a")
    parser.add_argument("--output", default="/root/.cache/a2super_fp4_prescales.pt")
    args = parser.parse_args()

    model = flashdrive.from_pretrained(args.model_path, device=args.device, optimized=False)
    windows = load_or_create_inputs(args, model)[: args.calib_windows]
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

    mtq.quantize(lm, mtq.NVFP4_AWQ_LITE_CFG, forward_loop)

    prescales: dict[int, dict[str, torch.Tensor]] = {}
    missing = []
    for idx, layer in enumerate(lm.layers):
        prescales[idx] = {}
        for proj in _PROJS:
            parent = layer.self_attn if proj.endswith(("q_proj", "k_proj", "v_proj", "o_proj")) else layer.mlp
            module = getattr(parent, proj)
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

    torch.save({"convention": "input_multiplier", "prescales": prescales}, args.output)
    logger.info(
        "Saved pre-scales for %d layers x %d projs to %s",
        len(prescales),
        len(prescales.get(0, {})),
        args.output,
    )


if __name__ == "__main__":
    main()
