"""flashinfer bf16 GEMM backends vs cuBLAS at the a2-super batch-1 decode shapes."""

import numpy as np
import torch
import torch.nn.functional as F

import flashinfer.gemm as g
from flashinfer.testing.utils import bench_gpu_time_with_cupti

SHAPES = [(5120, 10240, "qkv"), (8192, 5120, "o"), (5120, 55296, "gate_up"), (27648, 5120, "down")]


def bench(label, fn):
    try:
        fn()
        torch.cuda.synchronize()
        times = bench_gpu_time_with_cupti(fn, use_cuda_graph=True)
        return f"{np.median(times) * 1000:8.1f} us"
    except Exception as exc:  # noqa: BLE001
        return f"FAIL {str(exc)[:40]}"


total = {}
for k, n, name in SHAPES:
    x = torch.randn(1, k, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    wt = w.t().contiguous().t()  # column-major variant for kernels wanting NT
    rows = {
        "cublas F.linear": lambda x=x, w=w: F.linear(x, w),
        "mm_bf16": lambda x=x, w=w: g.mm_bf16(x, w.t()),
        "tinygemm_bf16": lambda x=x, w=w: g.tinygemm_bf16(x, w.t()),
        "tgv_gemm_sm100": lambda x=x, w=w: g.tgv_gemm_sm100(x, w.t()),
    }
    print(f"--- {name}: (1x{k}) @ ({k}x{n}) ---")
    for label, fn in rows.items():
        result = bench(label, fn)
        print(f"  {label:18s} {result}")
