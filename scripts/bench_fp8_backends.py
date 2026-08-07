"""FP8 GEMM bake-off at the a2-super shapes: sgl-kernel cutlass ptpc vs
torch._scaled_mm (rowwise=ptpc via cuBLASLt outer-vec on Blackwell, and
per-tensor) vs flashinfer mm_fp8. M=1 (decode GEMV) and M=1460 (prefill)."""

import numpy as np
import torch

from flashinfer.testing.utils import bench_gpu_time_with_cupti

SHAPES = [(5120, 10240, "qkv"), (8192, 5120, "o"), (5120, 55296, "gate_up"), (27648, 5120, "down")]


def bench(fn):
    try:
        fn()
        torch.cuda.synchronize()
        t = bench_gpu_time_with_cupti(fn, use_cuda_graph=True)
        return np.median(t) * 1000  # us
    except Exception as exc:  # noqa: BLE001
        return f"FAIL {str(exc)[:52]}"


def fmt(v):
    return f"{v:9.1f}" if isinstance(v, float) else f"{v:>9s}"[:40]


for M in (1, 1460):
    print(f"===== M={M} =====")
    totals = {}
    for K, N, name in SHAPES:
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
        w_fp8 = (w / w.abs().amax(dim=1, keepdim=True) * 448).to(torch.float8_e4m3fn)
        scale_w_row = (w.abs().amax(dim=1) / 448.0).float()  # (N,)
        x_fp8 = (x / x.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) * 448).to(
            torch.float8_e4m3fn
        )
        scale_x_row = (x.abs().amax(dim=1) / 448.0).float().clamp(min=1e-12)  # (M,)

        rows = {}

        import sgl_kernel

        wt = w_fp8.t()
        rows["sglk cutlass ptpc"] = lambda: sgl_kernel.fp8_scaled_mm(
            x_fp8, wt, scale_x_row, scale_w_row, torch.bfloat16
        )

        sa_col = scale_x_row.view(M, 1)
        sb_row = scale_w_row.view(1, N)
        rows["torch _scaled_mm rowwise"] = lambda: torch._scaled_mm(
            x_fp8, w_fp8.t(), scale_a=sa_col, scale_b=sb_row, out_dtype=torch.bfloat16
        )

        sa_t = scale_x_row.max().reshape(())
        sb_t = scale_w_row.max().reshape(())
        rows["torch _scaled_mm per-tensor"] = lambda: torch._scaled_mm(
            x_fp8, w_fp8.t(), scale_a=sa_t, scale_b=sb_t, out_dtype=torch.bfloat16
        )

        try:
            import flashinfer.gemm as fg

            rows["flashinfer mm_fp8"] = lambda: fg.mm_fp8(
                x_fp8, w_fp8.t(), scale_x_row.max(), scale_w_row.max()
            )
        except Exception:
            pass

        print(f"--- {name} (M{M} K{K} N{N}) ---")
        for label, fn in rows.items():
            v = bench(fn)
            print(f"  {label:28s} {fmt(v)}")
            if isinstance(v, float):
                totals[label] = totals.get(label, 0.0) + v
    print(f"  == layer-set totals (us): "
          + ", ".join(f"{k}={v:.1f}" for k, v in totals.items()))
