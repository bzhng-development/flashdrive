"""Kernel-level profile of one optimized Alpamayo 2 Super window.

Loads the cached windows, warms the compiled rollout on three windows, then
profiles window 4 and prints the top CUDA kernels — for finding where the
decode/action stages spend their time.
"""

import sys

import torch

import flashdrive
from flashdrive.streaming import convert_to_streaming_window

CACHE = sys.argv[1] if len(sys.argv) > 1 else "/root/.cache/a2super_windows_12.pt"

model = flashdrive.from_pretrained("nvidia/Alpamayo2-Super", optimized=True)

payload = torch.load(CACHE, weights_only=False)
windows = payload["windows"][:5]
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


for window in windows[:4]:
    run(window)
torch.cuda.synchronize()

with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
) as prof:
    run(windows[4])
    torch.cuda.synchronize()

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30, max_name_column_width=80))
