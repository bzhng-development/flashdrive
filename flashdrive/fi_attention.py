"""flashinfer-backed decode attention for FlashDrive (sglang-style).

At batch 1 with an additive mask, torch has no fast GQA decode path: transformers'
sdpa glue repeat_kv-materializes the whole cache and lands in a prefill-tiled
sm80 fmha kernel, and the streaming design re-ropes the full key cache every
token. `FlashInferDecode` replaces all of that for the CoT decode:

* per-layer roped-K / V scratches in flashinfer's page layout (page_size=1),
  re-roped ONCE per window instead of once per token;
* a `BatchDecodeWithPagedKVCacheWrapper` in CUDA-graph mode — the attended
  length lives in device buffers (no mask), updated between replays;
* one manually captured CUDA graph for the whole decode step (embed -> 64
  layers -> lm_head -> sample), replayed per token.

The patched `Qwen3VLTextAttention.forward` diverts to `attend_decode` when its
layer has an active `_fi_ctx`; prefill, the expert, and every non-a2 path keep
the sdpa route.
"""

import logging
import os
from typing import Any

import torch

logger = logging.getLogger(__name__)

_WORKSPACE_BYTES = 128 * 1024 * 1024


def _capture_graph(body) -> Any:
    """Capture ``body`` as a replayable graph.

    Prefers sglang's Breakable CUDA Graph (segments split at
    ``eager_on_graph`` break points, one shared pinned mempool) so future
    eager islands — wrapper replans, host-side updates — can live inside a
    capture; a plain ``torch.cuda.CUDAGraph`` is the fallback when sglang is
    not installed. Both return an object with ``.replay()``.
    """
    try:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (  # noqa: E501
            BreakableCUDAGraph,
            BreakableCUDAGraphCapture,
        )
    except ImportError:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        return graph

    graph = BreakableCUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with BreakableCUDAGraphCapture(cuda_graph=graph, stream=stream):
        body()
    torch.cuda.current_stream().wait_stream(stream)
    return graph


class _LayerContext:
    """Per-attention-layer handle onto the shared fast-attention state.

    ``q_len`` selects the flavor: 1 = VLM CoT decode (BatchDecode wrapper),
    ``num_action_tokens`` = expert diffusion step (BatchPrefill wrapper,
    replanned per window). Both share the roped-K/V scratches — the expert
    attends the VLM cache by construction (same KV geometry, same layers).
    """

    def __init__(self, shared: "FlashInferDecode", layer_idx: int, q_len: int) -> None:
        self.shared = shared
        self.layer_idx = layer_idx
        self.q_len = q_len  # primary flavor: 1 = decode, num_action_tokens = expert
        self.active = False

    def matches(self, seq_len: int) -> bool:
        if seq_len == self.q_len:
            return True
        # VLM contexts also serve the streaming-window prefill.
        return self.q_len == 1 and seq_len == self.shared.window_q_len

    def attend(
        self,
        q_roped: torch.Tensor,  # (1, num_qo_heads, q_len, head_dim)
        k_roped_cur: torch.Tensor,  # (1, num_kv_heads, q_len, head_dim)
        v_cur: torch.Tensor,  # (1, num_kv_heads, q_len, head_dim)
        cache_position: torch.Tensor,  # (q_len,)
    ) -> torch.Tensor:
        """Write the current tokens' roped K / V into the scratches and attend
        the planned pages. Returns (1, q_len, num_qo_heads * head_dim)."""
        shared = self.shared
        k_scratch, v_scratch = shared.k_scratch[self.layer_idx], shared.v_scratch[self.layer_idx]
        # The expert's action_in_proj emits fp32 under autocast; the scratches
        # and kernels are bf16, so cast at the boundary.
        dtype = k_scratch.dtype
        # Scratch layout: (num_pages, page_size=1, H, D); write the q_len pages.
        # (1, H, q_len, D) -> (q_len, 1, H, D) so dim 0 indexes pages.
        k_scratch.index_copy_(0, cache_position, k_roped_cur.permute(2, 0, 1, 3).to(dtype))
        v_scratch.index_copy_(0, cache_position, v_cur.permute(2, 0, 1, 3).to(dtype))
        if shared.kv_fp8 and self.q_len == 1:
            fp8 = torch.float8_e4m3fn
            shared.k_scratch_fp8[self.layer_idx].index_copy_(
                0, cache_position, k_roped_cur.permute(2, 0, 1, 3).clamp(-448.0, 448.0).to(fp8)
            )
            shared.v_scratch_fp8[self.layer_idx].index_copy_(
                0, cache_position, v_cur.permute(2, 0, 1, 3).clamp(-448.0, 448.0).to(fp8)
            )
        seq_len = q_roped.shape[2]
        paged = (shared.paged_k[self.layer_idx], shared.paged_v[self.layer_idx])
        if seq_len == 1:
            if shared.kv_fp8:
                paged = (shared.paged_k_fp8[self.layer_idx], shared.paged_v_fp8[self.layer_idx])
            out = shared.wrapper.run(q_roped[:, :, 0].to(dtype), paged, **shared.run_kwargs)
        elif seq_len == shared.window_q_len and self.q_len == 1:
            out = shared.prefill_wrapper.run(
                q_roped[0].permute(1, 0, 2).to(dtype), paged, **shared.run_kwargs
            )
        else:
            # Expert wrapper plans at page_size=1 over the slot-major view.
            out = shared.expert_wrapper.run(
                q_roped[0].permute(1, 0, 2).to(dtype), (k_scratch, v_scratch), **shared.run_kwargs
            )
        return out.reshape(1, seq_len, -1)

    @torch.compiler.disable
    def attend_fused(
        self,
        qkv: torch.Tensor,  # (q_len, (Hq + 2*Hkv) * D) bf16, packed q|k|v
        cos_sin: torch.Tensor,  # (q_len, 2, D) float32 gathered rows
        cache_position: torch.Tensor,  # (q_len,)
        *,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        eps: float,
        cache_layer,
    ) -> torch.Tensor:
        """Single-kernel pre-attention (norm + rope + cache + scratch stores)
        followed by the wrapper attention. Returns (1, q_len, Hq * D).

        Kept out of torch.compile: functionalization of the custom op's
        mutations through permuted views of the external caches silently drops
        the writes — the graph break keeps them real (manual capture still
        records the kernels).
        """
        shared = self.shared
        seq_len = qkv.shape[0]
        num_slots = shared.padded_len
        head_dim = shared.head_dim
        num_kv = shared.num_kv_heads

        k_hot = shared.k_scratch[self.layer_idx].view(num_slots, num_kv, head_dim)
        v_hot = shared.v_scratch[self.layer_idx].view(num_slots, num_kv, head_dim)
        # HF StaticCache is (B, H, L, D); expose batch 0 as a strided
        # (page, head, D) view — the kernel honors the strides.
        k_cache = cache_layer.keys[0].permute(1, 0, 2)
        v_cache = cache_layer.values[0].permute(1, 0, 2)

        num_q_heads = (qkv.shape[1] - 2 * num_kv * head_dim) // head_dim
        q_out = qkv.new_empty(seq_len, num_q_heads * head_dim)
        # VLM contexts (q_len flavor 1 — decode AND streaming prefill calls)
        # must dual-write the fp8 mirror: decode attends it. Expert contexts
        # write slots only their own fa2 bf16 attention reads.
        use_fp8 = shared.kv_fp8 and self.q_len == 1
        if use_fp8:
            shared.fused_store_fp8kv(
                qkv,
                q_out,
                k_cache,
                k_hot,
                v_cache,
                v_hot,
                shared.k_scratch_fp8[self.layer_idx].view(num_slots, num_kv, head_dim),
                shared.v_scratch_fp8[self.layer_idx].view(num_slots, num_kv, head_dim),
                q_norm_weight,
                k_norm_weight,
                cos_sin,
                cache_position,
                eps,
            )
        else:
            shared.fused_store(
                qkv,
                q_out,
                k_cache,
                k_hot,
                v_cache,
                v_hot,
                q_norm_weight,
                k_norm_weight,
                cos_sin,
                cache_position,
                eps,
            )

        q = q_out.view(seq_len, num_q_heads, head_dim)
        paged = (shared.paged_k[self.layer_idx], shared.paged_v[self.layer_idx])
        if seq_len == 1:
            if use_fp8:
                paged = (shared.paged_k_fp8[self.layer_idx], shared.paged_v_fp8[self.layer_idx])
            out = shared.wrapper.run(q, paged, **shared.run_kwargs)
        elif seq_len == shared.window_q_len and self.q_len == 1:
            out = shared.prefill_wrapper.run(q, paged, **shared.run_kwargs)
        else:
            # Expert wrapper plans at page_size=1 over the slot-major view.
            out = shared.expert_wrapper.run(
                q,
                (shared.k_scratch[self.layer_idx], shared.v_scratch[self.layer_idx]),
                **shared.run_kwargs,
            )
        return out.reshape(1, seq_len, -1)


class FlashInferDecode:
    """Shared decode-attention state + the captured decode-step graph."""

    def __init__(self, model: torch.nn.Module) -> None:
        import flashinfer

        self.model = model
        self.flashinfer = flashinfer
        device = next(model.parameters()).device
        self.device = device

        text_config = model.vlm.config.get_text_config(decoder=True)
        self.num_layers = text_config.num_hidden_layers
        self.num_qo_heads = text_config.num_attention_heads
        self.num_kv_heads = text_config.num_key_value_heads
        self.head_dim = getattr(
            text_config, "head_dim", text_config.hidden_size // self.num_qo_heads
        )

        self.layer_contexts: list[_LayerContext] = []
        self.k_scratch: torch.Tensor | None = None
        self.v_scratch: torch.Tensor | None = None
        self.kv_fp8 = False
        self.wrapper = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._rope_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        # PDL between the scratch writes and the attention kernel, when this
        # flashinfer version's run() supports it.
        import inspect

        run_params = inspect.signature(
            flashinfer.BatchDecodeWithPagedKVCacheWrapper.run
        ).parameters
        self.run_kwargs = {"enable_pdl": True} if "enable_pdl" in run_params else {}

        # Fully fused pre-attention kernel (sglang jit), when that branch of
        # sglang is importable; FLASHDRIVE_FUSED_QKV=0 disables.
        import os

        self.fused_store = None
        self.use_fused_qkv = False
        self.fused_store_fp8kv = None
        if os.environ.get("FLASHDRIVE_FUSED_QKV", "1") != "0":
            try:
                from sglang.kernels.ops.elementwise.fused_qk_norm_rope_store import (
                    fused_qk_norm_rope_store,
                    fused_qk_norm_rope_store_fp8kv,
                )

                self.fused_store = fused_qk_norm_rope_store
                self.fused_store_fp8kv = fused_qk_norm_rope_store_fp8kv
                self.use_fused_qkv = True
                logger.info("fused_qk_norm_rope_store enabled for pre-attention.")
            except ImportError:
                pass

    # ============================ Wiring ============================

    def install(self) -> None:
        """Attach layer contexts: VLM decoder layers (decode flavor) and the
        expert LM layers (diffusion-step flavor, same shared scratches)."""
        for idx, layer in enumerate(self.model.vlm.model.language_model.layers):
            ctx = _LayerContext(self, idx, q_len=1)
            layer.self_attn._fi_ctx = ctx
            self.layer_contexts.append(ctx)
        self.expert_contexts: list[_LayerContext] = []
        num_action_tokens = self.model.num_action_tokens
        for idx, layer in enumerate(self.model.expert_lm.layers):
            ctx = _LayerContext(self, idx, q_len=num_action_tokens)
            layer.self_attn._fi_ctx = ctx
            self.expert_contexts.append(ctx)

    def _set_active(self, active: bool) -> None:
        for ctx in self.layer_contexts:
            ctx.active = active

    def _set_expert_active(self, active: bool) -> None:
        for ctx in self.expert_contexts:
            ctx.active = active

    # ============================ Stream setup ============================

    def setup_stream(self, max_cache_len: int) -> None:
        """Allocate scratches/buffers and plan the wrapper for this stream."""
        import flashinfer

        device = self.device
        self.max_cache_len = max_cache_len
        # Backend: trtllm-gen sweeps both decode (5.9 vs 8.0us/layer) and
        # streaming prefill (56.5 vs 106.8us/layer) at our shapes, but its
        # cubins are sm100-family only and want >=16-token pages. The scratch
        # stays slot-major and contiguous, so 16-token NHD pages are the SAME
        # bytes — only plan arithmetic and the run() view change.
        backend = os.environ.get("FLASHDRIVE_ATTN_BACKEND", "auto")
        if backend == "auto":
            major = torch.cuda.get_device_capability(device)[0]
            backend = "trtllm-gen" if major == 10 else "fa2"
        self.attn_backend = backend
        ps = self.page_size = 16 if backend == "trtllm-gen" else 1
        self.padded_len = (max_cache_len + ps - 1) // ps * ps
        num_pages = self.padded_len // ps
        shape = (self.padded_len, 1, self.num_kv_heads, self.head_dim)
        self.k_scratch = torch.zeros(self.num_layers, *shape, dtype=torch.bfloat16, device=device)
        self.v_scratch = torch.zeros(self.num_layers, *shape, dtype=torch.bfloat16, device=device)
        # Paged reinterpret-views handed to the wrappers (writes stay slot-major).
        paged_shape = (self.num_layers, num_pages, ps, self.num_kv_heads, self.head_dim)
        self.paged_k = self.k_scratch.view(paged_shape)
        self.paged_v = self.v_scratch.view(paged_shape)

        # FP8 KV cache (decode only): e4m3 mirrors of the hot scratches, scale
        # 1.0 — post-norm K sits at O(1) and V well inside e4m3's ±448 finite
        # range, so scale calibration buys nothing. Every hot-scratch writer
        # (refresh, fused store, legacy attend) dual-writes; the bf16 copies
        # stay exact for the fa2 prefill/expert consumers. Measured NEGATIVE
        # at our shape (B300, 1×64q/8kv/128, kv~1.7k): trtllm-gen decode is
        # overhead-bound, not bandwidth-bound (whole KV read ~0.9us of DRAM
        # time), and the fp8 path runs 7.2 vs 5.9us/layer bf16 — default off.
        self.kv_fp8 = (
            backend == "trtllm-gen" and os.environ.get("FLASHDRIVE_FP8_KV", "0") == "1"
        )
        if self.kv_fp8:
            self.k_scratch_fp8 = torch.zeros(
                self.num_layers, *shape, dtype=torch.float8_e4m3fn, device=device
            )
            self.v_scratch_fp8 = torch.zeros(
                self.num_layers, *shape, dtype=torch.float8_e4m3fn, device=device
            )
            self.paged_k_fp8 = self.k_scratch_fp8.view(paged_shape)
            self.paged_v_fp8 = self.v_scratch_fp8.view(paged_shape)
            logger.info("fp8 (e4m3) KV cache enabled for trtllm-gen decode.")

        self._workspace = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        self._indptr_buf = torch.tensor([0, num_pages], dtype=torch.int32, device=device)
        self._indices_buf = torch.arange(num_pages, dtype=torch.int32, device=device)
        self._last_page_len_buf = torch.full((1,), ps, dtype=torch.int32, device=device)
        # Precomputed per-length rows: indptr row n = [0, ceil(n/ps)] and the
        # matching last-page length, copied into the device buffers per step.
        lengths = torch.arange(max_cache_len + 1, dtype=torch.int32, device=device)
        pages_of = (lengths + ps - 1) // ps
        self._indptr_table = torch.stack([torch.zeros_like(lengths), pages_of], dim=1)
        self._last_page_table = (lengths - (pages_of - 1).clamp(min=0) * ps).clamp(min=1)

        # Tensor-core decode path: the CUDA-cores kernel requires run-time
        # lengths to match plan(), while the tensor-core / trtllm-gen kernels
        # read lengths from device buffers — the only variants compatible with
        # replaying one captured graph across growing KV lengths.
        self.wrapper = self.flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            self._workspace,
            kv_layout="NHD",
            use_cuda_graph=True,
            use_tensor_cores=True,
            backend=backend,
            paged_kv_indptr_buffer=self._indptr_buf,
            paged_kv_indices_buffer=self._indices_buf,
            paged_kv_last_page_len_buffer=self._last_page_len_buf,
        )
        self.wrapper.plan(
            self._indptr_buf,
            self._indices_buf,
            self._last_page_len_buf,
            self.num_qo_heads,
            self.num_kv_heads,
            self.head_dim,
            ps,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.float8_e4m3fn if self.kv_fp8 else torch.bfloat16,
        )
        self._graph = None

        # Expert wrapper: BatchPrefill over the same pages. Its kv length is
        # constant within a window, so it is REPLANNED once per window before
        # replaying the captured action graph (plan writes into stable device
        # buffers the captured kernels read; verified exact for all lengths —
        # device-side length variation alone silently corrupts this kernel).
        # The expert stays on fa2 page_size=1: its non-causal prefix pattern is
        # unswept on trtllm-gen and its kernel is a few us — not worth the risk.
        expert_config = self.model.expert_lm.config
        self._e_num_qo_heads = expert_config.num_attention_heads
        num_action_tokens = self.model.num_action_tokens
        self._e_qo_indptr = torch.tensor([0, num_action_tokens], dtype=torch.int32, device=device)
        self._e_kv_indptr = torch.tensor([0, max_cache_len], dtype=torch.int32, device=device)
        self._e_indices_buf = torch.arange(self.padded_len, dtype=torch.int32, device=device)
        self._e_last_page_len = torch.ones(1, dtype=torch.int32, device=device)
        # Slot-granularity rows [0, n] for the expert's page_size=1 plans.
        slot_lengths = torch.arange(max_cache_len + 1, dtype=torch.int32, device=device)
        self._slot_indptr_table = torch.stack(
            [torch.zeros_like(slot_lengths), slot_lengths], dim=1
        )
        self.window_q_len = 0  # set when the streaming prefill wrapper is planned
        self._p_graph = None
        self._e_workspace = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        self.expert_wrapper = self.flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self._e_workspace,
            kv_layout="NHD",
            use_cuda_graph=True,
            backend="fa2",
            qo_indptr_buf=self._e_qo_indptr,
            paged_kv_indptr_buf=self._e_kv_indptr,
            paged_kv_indices_buf=self._e_indices_buf,
            paged_kv_last_page_len_buf=self._e_last_page_len,
        )
        self._plan_expert(max_cache_len)
        self._a_graph = None
        self._a_signature = None

    def refresh_scratches(self) -> None:
        """Re-rope the whole key cache into the scratches (once per window).

        Slot positions are fixed within a window, so the roped keys only change
        when the streaming shift moves frames — never during decode.
        """
        from flashdrive._backbone import apply_rotary_pos_emb_single

        language_model = self.model.vlm.model.language_model
        position_ids = self.model.streaming_position_ids
        if self._rope_cache is None:
            probe = torch.empty(1, dtype=torch.bfloat16, device=self.device)
            self._rope_cache = language_model.rotary_emb(probe, position_ids)
        cos, sin = self._rope_cache

        L = self.max_cache_len
        for idx, layer in enumerate(self.model._past_key_values.layers):
            keys = layer.keys[:1]  # (1, H, L, D), un-roped
            roped = apply_rotary_pos_emb_single(keys, cos, sin)
            self.k_scratch[idx][:L].copy_(roped[0].permute(1, 0, 2).unsqueeze(1))
            self.v_scratch[idx][:L].copy_(layer.values[0].permute(1, 0, 2).unsqueeze(1))
        if self.kv_fp8:
            # Full-tensor mirrors (2 kernels, not 2/layer); clamp keeps the
            # cast finite — torch's e4m3 cast overflows to inf, not saturate.
            self.k_scratch_fp8.copy_(self.k_scratch.clamp(-448.0, 448.0))
            self.v_scratch_fp8.copy_(self.v_scratch.clamp(-448.0, 448.0))

    # ============================ Captured prefill ============================

    def _plan_prefill(self) -> None:
        """Plan the streaming-prefill wrapper: one bottom-right-aligned causal
        request per kept region (each view's last frame + the traj/text tail).

        The extended-ranges streaming mask is exactly causal-by-cache-slot
        (verified combinatorially), so each region's rows attend pages
        ``[0, region_end)`` with aligned causal — no mask. Region boundaries are
        fixed per stream: plan once, capture once.
        """
        model = self.model
        regions = [view[-1] for view in model._frame_ranges] + [model._traj_text_range]
        q_lens = [end - start for start, end in regions]
        ends = [end for _, end in regions]
        device = self.device

        self.window_q_len = sum(q_lens)
        ps = self.page_size
        pages_per_req = [(end + ps - 1) // ps for end in ends]
        qo_indptr = torch.tensor(
            [0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32, device=device
        )
        kv_indptr = torch.tensor(
            [0, *torch.tensor(pages_per_req).cumsum(0).tolist()],
            dtype=torch.int32,
            device=device,
        )
        kv_indices = torch.cat(
            [torch.arange(n, dtype=torch.int32, device=device) for n in pages_per_req]
        )
        last_page_len = torch.tensor(
            [end - (n - 1) * ps for end, n in zip(ends, pages_per_req)],
            dtype=torch.int32,
            device=device,
        )

        # The windowed causal batch needs larger split-kv temporaries.
        self._p_workspace = torch.empty(4 * _WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        self.prefill_wrapper = self.flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self._p_workspace,
            kv_layout="NHD",
            use_cuda_graph=True,
            backend=self.attn_backend,
            qo_indptr_buf=qo_indptr,
            paged_kv_indptr_buf=kv_indptr,
            paged_kv_indices_buf=kv_indices,
            paged_kv_last_page_len_buf=last_page_len,
        )
        self.prefill_wrapper.plan(
            qo_indptr,
            kv_indptr,
            kv_indices,
            last_page_len,
            self.num_qo_heads,
            self.num_kv_heads,
            self.head_dim,
            ps,
            causal=True,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )

    def _prefill_body(self) -> None:
        """The streaming-window prefill + first-token sample (captured)."""
        model = self.model
        language_model = model.vlm.model.language_model
        output = language_model(
            inputs_embeds=self._p_embeds_buf,
            position_ids=model.streaming_position_ids,
            past_key_values=model._past_key_values,
            cache_position=model.streaming_cache_position,
            visual_pos_masks=self._p_vpm_buf,
            deepstack_visual_embeds=self._p_deep_bufs,
            # The fi layers never read a mask; a dummy skips causal-mask build.
            streaming_attention_mask=self._p_dummy_mask,
            use_cache=True,
        )
        logits = model.vlm.lm_head(output.last_hidden_state[:, -1])
        from flashdrive.a2super import _sample_with_bias

        self._p_out_buf.copy_(
            _sample_with_bias(
                logits,
                model._ar_logits_bias,
                self._temperature,
                self._top_p,
                sample_offset=model._ar_sample_offset,
            )
        )

    def prefill_step(
        self,
        inputs_embeds: torch.Tensor,
        visual_pos_masks: torch.Tensor,
        deepstack_image_embeds: list[torch.Tensor],
        temperature: float,
        top_p: float,
        compile_mode: str | None,
    ) -> torch.Tensor:
        """Run the captured streaming prefill; returns the first CoT token."""
        if self._p_graph is None:
            self._plan_prefill()
            self._temperature, self._top_p = temperature, top_p
            device = self.device
            self._p_embeds_buf = torch.empty_like(inputs_embeds)
            self._p_vpm_buf = torch.empty_like(visual_pos_masks)
            self._p_deep_bufs = [torch.empty_like(t) for t in deepstack_image_embeds]
            self._p_out_buf = torch.zeros(1, 1, dtype=torch.long, device=device)
            self._p_dummy_mask = torch.zeros(1, 1, 1, 1, dtype=torch.bfloat16, device=device)

            runner = self._prefill_body
            if compile_mode is not None:
                mode = "max-autotune-no-cudagraphs" if "max-autotune" in compile_mode else compile_mode
                runner = torch.compile(self._prefill_body, mode=mode)
            self._p_embeds_buf.copy_(inputs_embeds)
            self._p_vpm_buf.copy_(visual_pos_masks)
            for buf, t in zip(self._p_deep_bufs, deepstack_image_embeds, strict=True):
                buf.copy_(t)
            self._set_active(True)
            try:
                for _ in range(3 if compile_mode is not None else 1):
                    runner()
                torch.cuda.synchronize()
                self._p_graph = _capture_graph(runner)
            finally:
                self._set_active(False)
            return self._p_out_buf

        self._p_embeds_buf.copy_(inputs_embeds)
        self._p_vpm_buf.copy_(visual_pos_masks)
        for buf, t in zip(self._p_deep_bufs, deepstack_image_embeds, strict=True):
            buf.copy_(t)
        self.model._bump_sample_offset()
        self._set_active(True)
        try:
            self._p_graph.replay()
        finally:
            self._set_active(False)
        return self._p_out_buf

    # ============================ Captured decode step ============================

    def _step_body(self) -> None:
        """One eager decode step over the fast attention path (captured)."""
        model = self.model
        language_model = model.vlm.model.language_model
        inputs_embeds = language_model.embed_tokens(self._token_buf)
        output = language_model(
            inputs_embeds=inputs_embeds,
            position_ids=model.streaming_position_ids,
            attention_mask=None,
            past_key_values=model._past_key_values,
            cache_position=self._slot_buf,
            use_cache=True,
        )
        logits = model.vlm.lm_head(output.last_hidden_state[:, -1])
        from flashdrive.a2super import _sample_with_bias

        self._out_buf.copy_(
            _sample_with_bias(
                logits,
                model._ar_logits_bias,
                self._temperature,
                self._top_p,
                sample_offset=model._ar_sample_offset,
            )
        )

    def capture(self, temperature: float, top_p: float, compile_mode: str | None = None) -> None:
        """Warm up and capture the decode-step graph (once per stream).

        With ``compile_mode``, the step body is torch.compile'd first (no
        inductor cudagraphs — the flashinfer call graph-breaks, which is fine)
        so the eager glue between GEMVs fuses, then the compiled callable is
        captured into the manual graph.
        """
        device = self.device
        self._temperature = temperature
        self._top_p = top_p
        self._token_buf = torch.zeros(1, 1, dtype=torch.long, device=device)
        self._slot_buf = torch.zeros(1, dtype=torch.long, device=device)
        self._out_buf = torch.zeros(1, 1, dtype=torch.long, device=device)

        runner = self._step_body
        if compile_mode is not None:
            mode = "max-autotune-no-cudagraphs" if "max-autotune" in compile_mode else compile_mode
            runner = torch.compile(self._step_body, mode=mode)

        self._set_active(True)
        try:
            # Scratch state is restored by the next refresh; the warmup slot
            # write lands in padding (last slot) to keep real slots clean.
            self._slot_buf.fill_(self.max_cache_len - 1)
            self._update_length(self.max_cache_len)
            for _ in range(3 if compile_mode is not None else 1):
                runner()
            torch.cuda.synchronize()
            self._graph = _capture_graph(runner)
        finally:
            self._set_active(False)

    def _update_length(self, kv_len: int) -> None:
        self._indptr_buf.copy_(self._indptr_table[kv_len])
        if self.attn_backend == "trtllm-gen":
            self._last_page_len_buf.copy_(self._last_page_table[kv_len : kv_len + 1])
            # The trtllm-gen kernel reads per-request lengths from the
            # wrapper's device buffer, not from indptr/last-page.
            self.wrapper._kv_lens_buffer[:1].fill_(kv_len)

    # ============================ Expert action graph ============================

    def _plan_expert(self, kv_len: int) -> None:
        self._e_kv_indptr.copy_(self._slot_indptr_table[kv_len])
        self.expert_wrapper.plan(
            self._e_qo_indptr,
            self._e_kv_indptr,
            self._e_indices_buf,
            self._e_last_page_len,
            self._e_num_qo_heads,
            self.num_kv_heads,
            self.head_dim,
            1,  # page_size
            causal=False,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )

    def _action_body(self) -> None:
        """The full action-expert diffusion sampling (captured once per stream)."""
        from flashdrive.diffusion import euler_with_cache

        model = self.model
        num_action_tokens = model.num_action_tokens
        action_dims = model.action_space.get_action_space_dims()

        def step_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            action_embeds = model.action_in_proj(x, t)
            if action_embeds.dim() == 2:
                action_embeds = action_embeds.view(x.shape[0], num_action_tokens, -1)
            hidden = model.expert_lm(
                inputs_embeds=action_embeds,
                position_ids=model.streaming_position_ids,
                past_key_values=model._past_key_values,
                cache_position=self._a_cache_position,
                # The fi layers never read a mask; a dummy skips the per-step
                # (1, 1, q, max_cache_len) causal-mask construction.
                streaming_attention_mask=self._a_dummy_mask,
                use_cache=True,
            ).last_hidden_state[:, -num_action_tokens:]
            return model.action_out_proj(hidden).view(-1, *action_dims)

        result = euler_with_cache(
            model.diffusion,
            noise=self._a_noise,
            batch_size=1,
            step_fn=step_fn,
            device=self.device,
            cache_steps=self._a_cache_steps,
            inference_step=self._a_inference_step,
        )
        self._a_out.copy_(result)

    def run_action(
        self,
        cache_position: torch.Tensor,
        diffusion_kwargs: dict | None,
        compile_mode: str | None,
    ) -> torch.Tensor:
        """Replan for this window's action span and replay the action graph."""
        model = self.model
        diffusion_kwargs = dict(diffusion_kwargs or {})
        signature = (
            diffusion_kwargs.get("inference_step", model.diffusion.num_inference_steps),
            tuple(diffusion_kwargs.get("cache_steps", ())),
        )

        action_start = int(cache_position[0])
        self._plan_expert(action_start + model.num_action_tokens)

        if self._a_graph is None:
            self._a_inference_step, cache_steps = signature[0], list(signature[1])
            self._a_cache_steps = cache_steps
            self._a_signature = signature
            self._a_cache_position = cache_position.clone()
            action_dims = model.action_space.get_action_space_dims()
            self._a_noise = torch.empty(
                1, *action_dims, dtype=torch.bfloat16, device=self.device
            )
            self._a_out = torch.empty_like(self._a_noise)
            self._a_dummy_mask = torch.zeros(1, 1, 1, 1, dtype=torch.bfloat16, device=self.device)
            # Pre-allocate the velocity cache so no allocation lands mid-capture.
            model.diffusion._cached_velocity = torch.empty_like(self._a_noise)

            runner = self._action_body
            if compile_mode is not None:
                mode = "max-autotune-no-cudagraphs" if "max-autotune" in compile_mode else compile_mode
                runner = torch.compile(self._action_body, mode=mode)
            self._a_noise.normal_()
            self._set_expert_active(True)
            try:
                for _ in range(3 if compile_mode is not None else 1):
                    runner()
                torch.cuda.synchronize()
                self._a_graph = _capture_graph(runner)
            finally:
                self._set_expert_active(False)
        elif signature != self._a_signature:
            raise ValueError(
                f"diffusion_kwargs changed after capture: {signature} != {self._a_signature}"
            )

        self._a_cache_position.copy_(cache_position)
        self._a_noise.normal_()
        self._set_expert_active(True)
        try:
            self._a_graph.replay()
        finally:
            self._set_expert_active(False)
        return self._a_out.clone()

    def step(self, token: torch.Tensor, slot: int) -> torch.Tensor:
        """Replay the decode step: write `token`'s KV at `slot`, attend slots
        [0, slot], sample the next token."""
        self._token_buf.copy_(token)
        self._slot_buf.fill_(slot)
        self._update_length(slot + 1)
        self.model._bump_sample_offset()
        self._set_active(True)
        try:
            self._graph.replay()
        finally:
            self._set_active(False)
        return self._out_buf
