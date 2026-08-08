"""Alpamayo 2 Super end-to-end inference: load a clip, run the model, report minADE + latency.

Mirrors ``scripts/infer.py``'s methodology (same default clip, window stride,
warmup handling, and LATENCY_SUMMARY report) so numbers are directly comparable
with the Alpamayo 1 / 1.5 runs. ``--optimized`` runs the FlashDrive stack
(streaming + compiled AR decode + expert fusion, bf16); the default runs the
original model through the ``alpamayo2_super`` package's native path.
"""

import argparse
import functools
import logging
import socket
import time
from collections.abc import Callable
from typing import Any

# PhysicalAI-AV streaming reads have no timeout and can hang on a dead
# connection indefinitely; make stalls raise so hf_hub's backoff retries them.
socket.setdefaulttimeout(60)

import numpy as np
import physical_ai_av
import torch
from alpamayo2_super import helper
from alpamayo2_super.input_profiles import select_task_input
from alpamayo2_super.load_physical_aiavdataset import load_physical_aiavdataset

import flashdrive
from flashdrive.streaming import convert_to_streaming_window

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Enable TF32 matmul for better perf on Ampere+ GPUs (matches scripts/infer.py).
torch.set_float32_matmul_precision("high")

NUM_VIEWS = 6  # Trajectory-task camera profile (DRIVING_SIX_CAMERA_FOUR_FRAME).


def create_inputs(
    processor: Any,
    model: Any,
    num_steps: int,
    clip_id: str,
    t0_us: int,
    time_step_us: int,
) -> list[dict]:
    """Build per-window model inputs up front, so data loading stays out of the timed loop.

    Inlines ``helper.prepare_model_inputs`` with the processor hoisted out of the
    loop (the helper re-instantiates it per call). Windows come out in the full
    (non-streaming) form; optimized runs convert windows 1+ afterwards.
    """
    avdi = physical_ai_av.PhysicalAIAVDatasetInterface()
    ego_keys = ("ego_history_xyz", "ego_history_rot", "ego_future_xyz", "ego_future_rot")

    inputs_list = []
    for window_idx in range(num_steps):
        t0 = t0_us + window_idx * time_step_us
        data = load_physical_aiavdataset(clip_id, t0_us=t0, avdi=avdi)
        data = select_task_input(data, "trajectory")

        messages = helper.create_messages(data, model.config)
        has_assistant_content = messages[-1]["role"] == "assistant" and bool(
            messages[-1]["content"]
        )
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=not has_assistant_content,
            add_vision_id=False,
            continue_final_message=has_assistant_content,
        )
        images = data["image_frames"].flatten(0, 1)
        images = (images.float() / 255.0) if images.dtype == torch.uint8 else images.float()
        tokenized = dict(
            processor(
                text=text,
                images=images,
                videos=None,
                padding=False,
                return_tensors="pt",
                do_rescale=False,
            )
        )
        inputs_list.append({"tokenized_data": tokenized, **{k: data[k] for k in ego_keys}})

    return inputs_list


def load_or_create_inputs(
    processor: Any,
    model: Any,
    args: argparse.Namespace,
) -> list[dict]:
    """Window inputs, cached across runs: dataset streaming + preprocessing costs
    ~25s per window, and the same raw windows serve baseline and optimized runs."""
    import pathlib

    meta = {"clip_id": args.clip_id, "t0_us": args.t0_us, "time_step_us": args.time_step_us}
    cache = pathlib.Path(args.inputs_cache) if args.inputs_cache else None
    if cache is not None and cache.exists():
        payload = torch.load(cache, weights_only=False)
        if payload["meta"] == meta and len(payload["windows"]) >= args.num_steps:
            logger.info("Loaded %d cached windows from %s", args.num_steps, cache)
            return payload["windows"][: args.num_steps]
        logger.warning("Inputs cache %s does not match this run; rebuilding.", cache)

    windows = create_inputs(
        processor, model, args.num_steps, args.clip_id, args.t0_us, args.time_step_us
    )
    if cache is not None:
        torch.save({"meta": meta, "windows": windows}, cache)
        logger.info("Saved %d windows to %s", len(windows), cache)
    return windows


def compute_min_ade(gt_future_xyz: torch.Tensor, pred_xyz: torch.Tensor) -> tuple[float, int]:
    """Return (min ADE, sample index) of the predicted trajectories vs ground truth."""
    gt_xy = gt_future_xyz.cpu()[0, 0, :, :2].T.numpy()
    pred_xy = pred_xyz.cpu().numpy()[0, 0, :, :, :2].transpose(0, 2, 1)
    diff = np.linalg.norm(pred_xy - gt_xy[None, ...], axis=1).mean(-1)
    return float(diff.min()), int(diff.argmin())


def make_sample_fn(
    model: Any,
    optimized: bool,
    device: str,
    num_traj_samples: int,
    diffusion_steps: int,
    max_new_tokens: int,
    cache_steps: list[int] | None,
) -> Callable[[dict], tuple]:
    """Bind the per-run rollout once, so the benchmark loop stays mode-blind."""
    diffusion_kwargs: dict[str, Any] = {"inference_step": diffusion_steps}
    if cache_steps:
        diffusion_kwargs |= {"int_method": "euler_with_cache", "cache_steps": cache_steps}
    if optimized:
        rollout = functools.partial(
            model.sample_trajectories_streaming,
            max_new_tokens=max_new_tokens,
            diffusion_kwargs=diffusion_kwargs,
        )
    else:
        rollout = functools.partial(
            model.sample_trajectories_from_data,
            top_p=0.98,
            temperature=0.6,
            max_generation_length=max_new_tokens,
            diffusion_kwargs=diffusion_kwargs,
        )

    def sample(model_inputs: dict) -> tuple:
        data = helper.to_device(model_inputs, device)
        result = rollout(data=data, num_traj_samples=num_traj_samples, return_extra=True)
        if optimized:
            pred_xyz, pred_rot, extra = result
        else:
            pred_xyz, pred_rot, _, extra = result
        return pred_xyz, pred_rot, extra

    return sample


@torch.inference_mode()
def run_inference(sample: Callable, model_inputs: dict, log: bool = True) -> float:
    """Run one rollout; return its minADE."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred_xyz, _, extra = sample(model_inputs)
    if pred_xyz is None:  # streaming first prefill only caches KV
        return float("inf")

    min_ade, min_ade_idx = compute_min_ade(model_inputs["ego_future_xyz"], pred_xyz)
    if log:
        logger.info("Chain-of-Causation:\n%s", extra["cot"][0][0][min_ade_idx])
        logger.info("MinADE: %.4f", min_ade)
    return min_ade


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="nvidia/Alpamayo2-Super")
    parser.add_argument(
        "--optimized",
        action="store_true",
        help="Run the FlashDrive stack instead of the original model.",
    )
    parser.add_argument("--num-steps", type=int, default=120, help="Total windows to run.")
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=3,
        help="Initial windows excluded from the metrics. Must be >= 1 on optimized runs: "
        "window 0 only prefills the streaming cache and returns no trajectories.",
    )
    parser.add_argument("--num-traj-samples", type=int, default=1)
    parser.add_argument(
        "--diffusion-steps",
        type=int,
        default=10,
        help="Expert diffusion integration steps (upstream smoke default).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="CoT budget; the original model's default is max(256, tokens_per_future_traj). "
        "Smaller budgets shrink the static cache and per-step masks.",
    )
    parser.add_argument(
        "--cache-steps",
        default="",
        help="Comma-separated diffusion steps that reuse the cached velocity "
        "(adaptive action caching). Optimized runs only.",
    )
    parser.add_argument(
        "--clip-id",
        default="87147a1b-3eef-4c25-94d2-ec7718a49a7a",
        help="PhysicalAI-AV clip to evaluate (same default as scripts/infer.py).",
    )
    parser.add_argument("--t0-us", type=int, default=1_700_000, help="Clip start time (us).")
    parser.add_argument("--time-step-us", type=int, default=100_000, help="Window stride (us).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--torch-compile",
        default="max-autotune",
        help="Compile mode for the optimized rollout's primitives; 'none' runs eager.",
    )
    parser.add_argument(
        "--inputs-cache",
        default=None,
        help="Path to a torch.save'd raw-window cache; created on first use.",
    )
    parser.add_argument(
        "--fp8-vlm",
        action="store_true",
        help="Quantize the VLM decoder layers to dynamic FP8. Decode is "
        "weight-bandwidth-bound at batch 1, so this targets the 32B weight "
        "stream; lm_head and the action expert stay bf16.",
    )
    parser.add_argument(
        "--fp8-backend",
        choices=["sglk", "torchao"],
        default="sglk",
        help="FP8 path: sgl-kernel per-row scaled GEMM (sglang's B300 path), "
        "or torchao dynamic per-tensor (works without sgl-kernel).",
    )
    parser.add_argument(
        "--fp4-vlm",
        action="store_true",
        help="NVFP4 W4A4 VLM decoder linears (flashinfer cutlass mm_fp4); "
        "input scales calibrate on the window-0 prefill. Overrides --fp8-vlm.",
    )
    parser.add_argument(
        "--fp4-prescales",
        default=None,
        help="modelopt AWQ-lite pre-scale export (scripts/calibrate_fp4_ptq.py) "
        "to fold into the FP4 layers before quantizing.",
    )
    parser.add_argument(
        "--fp8-expert",
        action="store_true",
        help="Quantize the action expert's decoder linears to per-row FP8 "
        "(sgl-kernel), same scheme as the VLM sglk path.",
    )
    args = parser.parse_args()

    torch_compile = None if args.torch_compile.lower() == "none" else args.torch_compile
    model = flashdrive.from_pretrained(
        args.model_path, device=args.device, optimized=args.optimized, torch_compile=torch_compile
    )
    cache_steps = [int(s) for s in args.cache_steps.split(",") if s] or None
    if cache_steps and not args.optimized:
        parser.error("--cache-steps requires --optimized (euler_with_cache lives in FlashDrive).")

    if args.fp8_expert:
        from flashdrive.fp8_linear import quantize_expert_fp8

        logger.info("Expert layers quantized to per-row FP8 (%d).", quantize_expert_fp8(model))
    if args.fp4_vlm:
        from flashdrive.fp4_linear import quantize_vlm_fp4

        swapped = quantize_vlm_fp4(model, prescales_path=args.fp4_prescales)
        logger.info("VLM decoder layers quantized to NVFP4 W4A4 (%d).", swapped)
    elif args.fp8_vlm and args.fp8_backend == "sglk":
        from flashdrive.fp8_linear import quantize_vlm_fp8

        swapped = quantize_vlm_fp8(model)
        logger.info("VLM decoder layers quantized to per-row FP8 (sgl-kernel, %d).", swapped)
        import os as _os2

        if _os2.environ.get("FLASHDRIVE_NORM_QUANT", "0") == "1":
            model.setup_norm_quant()
    elif args.fp8_vlm:
        # Per-tensor scaling: the rowwise-scaled _scaled_mm in torch cu128 hits a
        # CUTLASS sm90-only TMA kernel on sm103; per-tensor routes through cuBLASLt.
        from torchao.quantization import (
            Float8DynamicActivationFloat8WeightConfig,
            PerTensor,
            quantize_,
        )

        from flashdrive.fusion import FusedLinear

        quantize_(
            model.vlm.model.language_model.layers,
            Float8DynamicActivationFloat8WeightConfig(granularity=PerTensor()),
            filter_fn=lambda m, fqn: isinstance(m, (torch.nn.Linear, FusedLinear)),
        )
        logger.info("VLM decoder layers quantized to dynamic FP8 (per-tensor).")

    processor = helper.get_processor(model.tokenizer, model.config)
    sample = make_sample_fn(
        model,
        args.optimized,
        args.device,
        args.num_traj_samples,
        args.diffusion_steps,
        args.max_new_tokens,
        cache_steps,
    )

    logger.info("Loading inputs...")
    all_inputs = load_or_create_inputs(processor, model, args)
    if args.optimized:
        all_inputs = [
            model_inputs
            if window_idx == 0
            else convert_to_streaming_window(
                model_inputs,
                model.vlm.config.vision_start_token_id,
                model.vlm.config.vision_end_token_id,
                num_views=NUM_VIEWS,
            )
            for window_idx, model_inputs in enumerate(all_inputs)
        ]

    torch.cuda.manual_seed_all(args.seed)

    logger.info("Warmup")
    for model_inputs in all_inputs[: args.warmup_steps]:
        run_inference(sample, model_inputs, log=False)
    logger.info("Warmup completed")

    # nsys steady-state capture: with --capture-range=cudaProfilerApi the
    # profiler records only the timed windows, skipping load/compile/warmup.
    import os as _os

    profile_windows = _os.environ.get("FLASHDRIVE_CUDA_PROFILER") == "1"
    if profile_windows:
        torch.cuda.profiler.start()

    min_ades, latencies = [], []
    for step, model_inputs in enumerate(all_inputs[args.warmup_steps :], args.warmup_steps + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        min_ades.append(run_inference(sample, model_inputs))
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)
        logger.info(
            "Step %d/%d completed | Latency: %.1f ms", step, len(all_inputs), latencies[-1]
        )

    if profile_windows:
        torch.cuda.profiler.stop()

    logger.info("Average MinADE: %.4f", np.mean(min_ades))
    logger.info(
        "LATENCY_SUMMARY ms: mean=%.1f median=%.1f min=%.1f p90=%.1f n=%d",
        np.mean(latencies),
        np.median(latencies),
        np.min(latencies),
        np.percentile(latencies, 90),
        len(latencies),
    )


if __name__ == "__main__":
    main()
