"""Isolate the compiled AR decode-step cost: graph replay vs per-step staging.

Warms the rollout on three windows, then times 32 decode-step calls two ways:
(A) exactly as the loop does (fresh host cache_position tensor per step) and
(B) with a pre-staged device cache_position. The A-B gap is host staging.
"""

import sys

import torch

import flashdrive
from flashdrive.streaming import convert_to_streaming_window

CACHE = sys.argv[1] if len(sys.argv) > 1 else "/root/.cache/a2super_windows_12.pt"
MODE = sys.argv[2] if len(sys.argv) > 2 else "max-autotune"

model = flashdrive.from_pretrained("nvidia/Alpamayo2-Super", optimized=True, torch_compile=MODE)

payload = torch.load(CACHE, weights_only=False)
windows = payload["windows"][:4]
vs, ve = model.vlm.config.vision_start_token_id, model.vlm.config.vision_end_token_id
windows = [
    w if i == 0 else convert_to_streaming_window(w, vs, ve, num_views=6)
    for i, w in enumerate(windows)
]


def to_cuda(obj):
    if isinstance(obj, torch.Tensor):
        return obj.to("cuda")
    if isinstance(obj, dict):
        return {k: to_cuda(v) for k, v in obj.items()}
    return obj


@torch.inference_mode()
def run(window):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model.sample_trajectories_streaming(
            to_cuda(window), num_traj_samples=1, diffusion_kwargs={"inference_step": 10}
        )


for window in windows:
    run(window)
torch.cuda.synchronize()

token = torch.tensor([[9906]], device="cuda")
position_ids = model.streaming_position_ids
base = model.prefill_seq_length
N = 32


@torch.inference_mode()
def bench(label, step_fn):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(N):
            step_fn(i)
    end.record()
    torch.cuda.synchronize()
    print(f"{label}: {start.elapsed_time(end) / N:.2f} ms/step")


bench(
    "A loop-style (fresh host cache_position)",
    lambda i: model._ar_decode_step(
        token, position_ids, torch.tensor([base + i], device="cuda"), 0.6, 0.98
    ),
)

staged = torch.tensor([base], device="cuda")
bench(
    "B pre-staged device cache_position",
    lambda i: model._ar_decode_step(token, position_ids, staged, 0.6, 0.98),
)

# C: replay wait only — same as B but also read the sampled token like the loop does.
bench(
    "C staged + .item() sync per step",
    lambda i: model._ar_decode_step(token, position_ids, staged, 0.6, 0.98)[0, 0].item(),
)

with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(10):
            model._ar_decode_step(token, position_ids, staged, 0.6, 0.98)
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=95))
