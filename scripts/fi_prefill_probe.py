"""Probe: BatchPrefill paged wrapper, cuda-graph mode, device-varied kv_len, q=64 non-causal.

Expert-shaped: 16 qo heads, 8 kv heads, head_dim 128, kv up to 4901 pages of size 1.
Checks graph replay at two lengths against sdpa references.
"""

import flashinfer
import torch
import torch.nn.functional as F

L, Q, H_qo, H_kv, D = 4901, 64, 16, 8, 128
k = torch.randn(L, 1, H_kv, D, dtype=torch.bfloat16, device="cuda")
v = torch.randn(L, 1, H_kv, D, dtype=torch.bfloat16, device="cuda")
q = torch.randn(Q, H_qo, D, dtype=torch.bfloat16, device="cuda")
ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")

qo_indptr = torch.tensor([0, Q], dtype=torch.int32, device="cuda")
kv_indptr = torch.tensor([0, L], dtype=torch.int32, device="cuda")
kv_indices = torch.arange(L, dtype=torch.int32, device="cuda")
last_len = torch.ones(1, dtype=torch.int32, device="cuda")

w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
    ws,
    "NHD",
    use_cuda_graph=True,
    qo_indptr_buf=qo_indptr,
    paged_kv_indptr_buf=kv_indptr,
    paged_kv_indices_buf=kv_indices,
    paged_kv_last_page_len_buf=last_len,
)
w.plan(
    qo_indptr,
    kv_indptr,
    kv_indices,
    last_len,
    H_qo,
    H_kv,
    D,
    1,
    causal=False,
    q_data_type=torch.bfloat16,
    kv_data_type=torch.bfloat16,
)

out = w.run(q, (k, v))
torch.cuda.synchronize()
print("eager run OK", tuple(out.shape))

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    out = w.run(q, (k, v))


def reference(n: int) -> torch.Tensor:
    qs = q.permute(1, 0, 2).unsqueeze(0).float()
    ks = k[:n, 0].permute(1, 0, 2).unsqueeze(0).float()
    vs = v[:n, 0].permute(1, 0, 2).unsqueeze(0).float()
    ref = F.scaled_dot_product_attention(qs, ks, vs, enable_gqa=True)
    return ref[0].permute(1, 0, 2)


for n in (L, 3000, 500):
    kv_indptr[1] = n
    graph.replay()
    torch.cuda.synchronize()
    err = (out.float() - reference(n)).abs().max().item()
    print(f"replay kv_len={n}: max err {err:.4f} -> {'OK' if err < 0.05 else 'MISMATCH'}")

print("--- replan-per-window then replay ---")
for n in (L, 4600, 4800, 3000, 500):
    kv_indptr[1] = n
    w.plan(
        qo_indptr,
        kv_indptr,
        kv_indices,
        last_len,
        H_qo,
        H_kv,
        D,
        1,
        causal=False,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    graph.replay()
    torch.cuda.synchronize()
    err = (out.float() - reference(n)).abs().max().item()
    print(f"replan+replay kv_len={n}: max err {err:.4f} -> {'OK' if err < 0.05 else 'MISMATCH'}")
