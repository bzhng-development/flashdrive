"""Minimal repro: BatchDecode cuda-graph wrapper with run-time lengths shorter than plan."""

import flashinfer
import torch

L, H_qo, H_kv, D = 4901, 64, 8, 128
k = torch.randn(L, 1, H_kv, D, dtype=torch.bfloat16, device="cuda")
v = torch.randn(L, 1, H_kv, D, dtype=torch.bfloat16, device="cuda")
q = torch.randn(1, H_qo, D, dtype=torch.bfloat16, device="cuda")
ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
indptr = torch.tensor([0, L], dtype=torch.int32, device="cuda")
indices = torch.arange(L, dtype=torch.int32, device="cuda")
last_len = torch.ones(1, dtype=torch.int32, device="cuda")

for tc in (False, True):
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws,
        "NHD",
        use_cuda_graph=True,
        use_tensor_cores=tc,
        paged_kv_indptr_buffer=indptr,
        paged_kv_indices_buffer=indices,
        paged_kv_last_page_len_buffer=last_len,
    )
    indptr[1] = L
    w.plan(
        indptr, indices, last_len, H_qo, H_kv, D, 1,
        data_type=torch.bfloat16, q_data_type=torch.bfloat16,
    )
    for run_len in (L, 4581, 100, 1):
        indptr[1] = run_len
        try:
            w.run(q, (k, v))
            torch.cuda.synchronize()
            print(f"tc={tc} run_len={run_len}: OK")
        except Exception as exc:  # noqa: BLE001
            print(f"tc={tc} run_len={run_len}: FAIL {str(exc)[:110]}")
            raise SystemExit(1)

w2 = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
    ws,
    "NHD",
    use_cuda_graph=True,
    paged_kv_indptr_buffer=indptr,
    paged_kv_indices_buffer=indices,
    paged_kv_last_page_len_buffer=last_len,
)
indptr[1] = L
w2.plan(
    indptr, indices, last_len, H_qo, H_kv, D, 1,
    data_type=torch.bfloat16, q_data_type=torch.bfloat16,
)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    indptr[1] = 4581
    w2.run(q, (k, v))
    torch.cuda.synchronize()
    print("autocast+inference_mode shorter len: OK")
