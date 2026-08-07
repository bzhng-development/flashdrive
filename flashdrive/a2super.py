"""Alpamayo 2 Super support for FlashDrive.

`A2SuperMixin` adapts the FlashDrive rollout to the ``alpamayo2_super``
release: the expert LM and action modules live under ``self.expert`` (an
``ExpertModel`` wrapper), trajectory tokens come from ``config.traj_ids``, and
the CoT decodes through `ARDecodeMixin` — a compiled autoregressive loop, since
no DFlash draft (or PARO quantized) companion checkpoint exists for this
release. Streaming, the static cache, expert fusion, action caching, and the
compile/cudagraph machinery are shared with the Alpamayo 1 / 1.5 rollouts.
"""

import logging
import os
from typing import Any

import numpy as np
import torch
from alpamayo2_super.models.token_utils import extract_text_tokens
from alpamayo2_super.models.utils import fuse_traj_tokens

from flashdrive._backbone import StaticCache, patch_backbone

logger = logging.getLogger(__name__)

# FLASHDRIVE_STAGE_TIMING=1 logs a per-window encode/prefill/decode/action
# breakdown (CUDA-event timed), for directing latency work.
_STAGE_TIMING = os.environ.get("FLASHDRIVE_STAGE_TIMING", "") == "1"


class _StageTimer:
    """CUDA-event stage timer; no-op unless FLASHDRIVE_STAGE_TIMING=1."""

    def __init__(self) -> None:
        self._events: list[tuple[str, torch.cuda.Event]] = []
        if _STAGE_TIMING:
            self.mark("start")

    def mark(self, name: str) -> None:
        if _STAGE_TIMING:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self._events.append((name, event))

    def log(self, **extra: Any) -> None:
        if not _STAGE_TIMING:
            return
        self._events[-1][1].synchronize()
        stages = [
            f"{name}={prev.elapsed_time(event):.1f}ms"
            for (_, prev), (name, event) in zip(self._events, self._events[1:], strict=False)
        ]
        extras = [f"{key}={value}" for key, value in extra.items()]
        logger.info("STAGES %s", " ".join(stages + extras))


def _sample_with_bias(
    logits: torch.Tensor,
    bias: torch.Tensor,
    temperature: float,
    top_p: float = 1.0,
    sample_offset: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample one token per row with an additive logits bias (id-level masking).

    The bias carries ``-inf`` on the ids the original model's logits processors
    forbid during CoT decoding. Greedy at ``temperature=0``; otherwise nucleus
    sampling. With ``sample_offset`` (a device scalar the caller bumps before
    each graph replay), the vocab-size sort/cumsum/scatter chain is replaced by
    flashinfer's rejection sampler; otherwise the transformers-equivalent
    ``TopPLogitsWarper`` path runs.
    """
    logits = logits + bias
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    if sample_offset is not None:
        from flashinfer.sampling import top_p_sampling_from_probs

        probs = torch.softmax(logits.float() / temperature, dim=-1)
        tokens = top_p_sampling_from_probs(
            probs, top_p, seed=sample_offset.new_zeros(1), offset=sample_offset
        )
        return tokens.view(-1, 1).to(torch.long)
    probs = torch.softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
        outside = (sorted_probs.cumsum(dim=-1) - sorted_probs) > top_p
        sorted_probs[outside] = 0.0
        probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
    return torch.multinomial(probs, num_samples=1)


class ARDecodeMixin:
    """Plain autoregressive CoT decode over the streaming static cache.

    One compiled graph for the streaming prefill (+ first-token sample) and one
    for the single-token decode step; the loop pays one graph replay and one
    device sync per generated token.
    """

    def setup_kernel_fusions(self) -> None:
        """Enable sgl-kernel norm/act fusions on the VLM and expert layers.

        Single-kernel rmsnorm + fused residual-add norm (both PDL) and fused
        SiLU·mul in the MLP. No-op if sgl_kernel is unavailable.
        """
        import sgl_kernel  # noqa: F401

        from flashdrive.fp8_linear import _register_sglk_fakes

        _register_sglk_fakes()
        for layers in (self.vlm.model.language_model.layers, self.expert_lm.layers):
            for layer in layers:
                layer.fuse_norms = True
                if layer.mlp.fuse_gate_up:
                    layer.mlp.fuse_act = True
        logger.info("sgl-kernel norm/act fusions enabled.")

    def setup_norm_quant(self) -> None:
        """Arm static-scale calibration for the fused add+norm+quant MLP path.

        Hooks record the post-attention-norm output amax per VLM layer during
        the first (eager) full prefill; ``_finalize_norm_quant`` then freezes
        ``scale = amax * 1.05 / 448`` and enables the fused path (flashinfer
        ``fused_add_rmsnorm_quant`` + prequantized gate_up).
        """
        from flashdrive.fp8_linear import Fp8RowLinear

        self._norm_quant_amax: dict[int, float] = {}
        self._norm_quant_hooks = []
        for idx, layer in enumerate(self.vlm.model.language_model.layers):
            if not isinstance(layer.mlp.gate_up_proj, Fp8RowLinear):
                continue

            def hook(module, args, output, idx=idx):
                amax = output.detach().abs().amax().item()
                self._norm_quant_amax[idx] = max(self._norm_quant_amax.get(idx, 0.0), amax)

            self._norm_quant_hooks.append(
                layer.post_attention_layernorm.register_forward_hook(hook)
            )
        logger.info("norm+quant calibration armed on %d layers.", len(self._norm_quant_hooks))

    def _finalize_norm_quant(self) -> None:
        if not getattr(self, "_norm_quant_hooks", None):
            return
        for hook in self._norm_quant_hooks:
            hook.remove()
        self._norm_quant_hooks = []
        device = next(self.parameters()).device
        max_seq = self.prefill_seq_length
        for idx, layer in enumerate(self.vlm.model.language_model.layers):
            amax = self._norm_quant_amax.get(idx)
            if amax is None:
                continue
            scale = max(amax, 1e-6) * 1.05 / 448.0
            layer.norm_quant_scale = torch.tensor([scale], dtype=torch.float32, device=device)
            layer.norm_quant_scale_vec = torch.full(
                (max_seq,), scale, dtype=torch.float32, device=device
            )
        logger.info("norm+quant static scales frozen (%d layers).", len(self._norm_quant_amax))

    def setup_flashinfer_decode(self) -> None:
        """Wire the flashinfer decode fast path (sglang-style paged GQA decode).

        Requires ``setup_ardecode`` (logits bias). Falls back silently at call
        sites when never set up — the compiled sdpa decode path remains.
        """
        from flashdrive.fi_attention import FlashInferDecode

        self._fi = FlashInferDecode(self)
        self._fi.install()
        logger.info("flashinfer decode fast path installed.")

    def setup_ardecode(self) -> None:
        """Build the CoT logits bias. Requires ``setup_rollout`` (traj token ids).

        Mirrors the original model's processors: the discrete-trajectory id span
        and the text EOS ids are masked; the trajectory-start anchor stays
        samplable and terminates decoding.
        """
        device = next(self.parameters()).device
        vocab_size = self.vlm.get_input_embeddings().weight.shape[0]
        bias = torch.zeros(vocab_size, dtype=torch.bfloat16, device=device)

        traj_ids = self.config.traj_ids
        span_start = min(traj_ids["history_id0"], traj_ids["future_id0"])
        bias[span_start : span_start + self.config.traj_vocab_size] = float("-inf")

        eos_ids = self.vlm.generation_config.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        for eos_id in eos_ids or []:
            if eos_id != self.traj_start_token_id:
                bias[eos_id] = float("-inf")
        self._ar_logits_bias = bias

        # flashinfer rejection-sampler top-p (replaces the vocab-size
        # sort/cumsum chain in the captured graphs); the offset buffer is
        # bumped host-side before every replay for fresh randomness.
        self._ar_sample_offset = None
        self._ar_sample_step = 0
        if os.environ.get("FLASHDRIVE_FI_SAMPLING", "1") != "0":
            try:
                from flashinfer.sampling import top_p_sampling_from_probs  # noqa: F401

                self._ar_sample_offset = torch.zeros(1, dtype=torch.int64, device=device)
                logger.info("flashinfer top-p sampling enabled.")
            except ImportError:
                pass

    def _bump_sample_offset(self) -> None:
        if self._ar_sample_offset is not None:
            self._ar_sample_step += 1
            self._ar_sample_offset.fill_(self._ar_sample_step)

    # =========================== Compiled primitives ===========================

    def _ar_prefill(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
        visual_pos_masks: torch.Tensor,
        deepstack_image_embeds: list[torch.Tensor],
        streaming_attention_mask: torch.Tensor,
        temperature: float,
        top_p: float,
    ) -> torch.Tensor:
        """Streaming-window prefill; returns the first sampled CoT token (1, 1)."""

        def ar_prefill_fn(b: dict[str, Any]) -> torch.Tensor:
            output = self.vlm.model.language_model(
                inputs_embeds=b["inputs_embeds"],
                position_ids=b["position_ids"],
                past_key_values=self._past_key_values,
                cache_position=b["cache_position"],
                visual_pos_masks=b["visual_pos_masks"],
                deepstack_visual_embeds=b["deepstack_embeds"],
                streaming_attention_mask=b["streaming_mask"],
                use_cache=True,
            )
            logits = self.vlm.lm_head(output.last_hidden_state[:, -1])
            return _sample_with_bias(logits, self._ar_logits_bias, temperature, top_p)

        return self._compiled_step(
            "ar_prefill",
            {
                "inputs_embeds": inputs_embeds,
                "position_ids": position_ids,
                "cache_position": cache_position,
                "visual_pos_masks": visual_pos_masks,
                "deepstack_embeds": deepstack_image_embeds,
                "streaming_mask": streaming_attention_mask,
            },
            ar_prefill_fn,
        )

    def _ar_decode_step(
        self,
        token: torch.Tensor,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
        temperature: float,
        top_p: float,
    ) -> torch.Tensor:
        """One decode step: write ``token``'s KV at ``cache_position``, sample the next.

        The attention mask is built in-graph from ``cache_position``: slots up to
        and including the current one are attended (all written), later slots —
        empty padding or the previous window's stale decode/action KV — are
        masked.
        """
        max_cache_len = self.max_cache_len

        def ar_decode_fn(b: dict[str, Any]) -> torch.Tensor:
            inputs_embeds = self.vlm.model.language_model.embed_tokens(b["token"])
            slots = torch.arange(max_cache_len, device=inputs_embeds.device)
            attention_mask = torch.where(
                slots <= b["cache_position"], 0.0, torch.finfo(torch.bfloat16).min
            )
            attention_mask = attention_mask.view(1, 1, 1, -1).to(inputs_embeds.dtype)
            output = self.vlm.model.language_model(
                inputs_embeds=inputs_embeds,
                position_ids=b["position_ids"],
                attention_mask=attention_mask,
                past_key_values=self._past_key_values,
                cache_position=b["cache_position"],
                use_cache=True,
            )
            logits = self.vlm.lm_head(output.last_hidden_state[:, -1])
            return _sample_with_bias(logits, self._ar_logits_bias, temperature, top_p)

        return self._compiled_step(
            "ar_decode_step",
            {
                "token": token,
                "position_ids": position_ids,
                "cache_position": cache_position,
            },
            ar_decode_fn,
        )

    # =========================== Decode loop ===========================

    def _ar_generate(
        self,
        *,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        visual_pos_masks: torch.Tensor,
        deepstack_image_embeds: list[torch.Tensor],
        position_ids: torch.Tensor,
        streaming_attention_mask: torch.Tensor,
        cache_position: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        timer: "_StageTimer | None" = None,
    ) -> tuple[torch.Tensor, int]:
        """Streaming prefill + AR decode until the trajectory-start anchor.

        Returns ``(output_ids, action_start_slot)``: the full window sequence
        ending in the anchor (appended if the budget ran out first), and the
        cache slot where the action block begins. The anchor's KV is written by
        a final decode step before returning, so the action expert can attend it.
        """
        device = input_ids.device
        num_input_tokens = self.prefill_seq_length

        fi = getattr(self, "_fi", None)
        if fi is not None:
            # The maskless prefill attends the scratches, so they must hold the
            # shifted prior windows' roped KV before the window runs; the
            # prefill then writes its own tokens' roped KV as it goes.
            fi.refresh_scratches()

        # Graph outputs are reused buffers: clone every kept token.
        if fi is not None:
            token = fi.prefill_step(
                inputs_embeds,
                visual_pos_masks,
                deepstack_image_embeds,
                temperature,
                top_p,
                compile_mode=self._torch_compile,
            ).clone()
        else:
            token = self._ar_prefill(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                cache_position=cache_position,
                visual_pos_masks=visual_pos_masks,
                deepstack_image_embeds=deepstack_image_embeds,
                streaming_attention_mask=streaming_attention_mask,
                temperature=temperature,
                top_p=top_p,
            ).clone()
        if timer is not None:
            timer.mark("prefill")

        if fi is not None:
            if fi._graph is None:
                fi.capture(temperature, top_p, compile_mode=self._torch_compile)

        def decode_step(prev: torch.Tensor, slot: int) -> torch.Tensor:
            if fi is not None:
                return fi.step(prev, slot).clone()
            return self._ar_decode_step(
                prev, position_ids, torch.tensor([slot], device=device), temperature, top_p
            ).clone()

        generated = [token]
        anchor = self.traj_start_token_id
        for step in range(max_new_tokens):
            if generated[-1][0, 0].item() == anchor:
                break
            generated.append(decode_step(generated[-1], num_input_tokens + step))

        if generated[-1][0, 0].item() != anchor:
            generated.append(torch.tensor([[anchor]], device=device, dtype=torch.long))

        # The anchor was sampled but never fed through the model; one more step
        # writes its KV (the sampled output is discarded).
        anchor_slot = num_input_tokens + len(generated) - 1
        decode_step(generated[-1], anchor_slot)

        if timer is not None:
            timer.mark("decode")
        output_ids = torch.cat([input_ids, *generated], dim=-1)
        return output_ids, anchor_slot + 1


class A2SuperMixin:
    """Release adapter: FlashDrive rollout hooks for ``Alpamayo2Super``."""

    # ==================== Adapter surface (see FlashDriveBaseMixin) ====================

    @property
    def expert_lm(self) -> torch.nn.Module:
        return self.expert.expert

    @property
    def _expert_non_causal(self) -> bool:
        return self.config.expert_config.expert_non_causal_attention

    @property
    def action_space(self) -> Any:
        return self.expert.action_space

    @property
    def action_in_proj(self) -> torch.nn.Module:
        return self.expert.action_in_proj

    @property
    def action_out_proj(self) -> torch.nn.Module:
        return self.expert.action_out_proj

    @property
    def diffusion(self) -> Any:
        return self.expert.diffusion

    def fuse_traj_tokens(self, input_ids: torch.Tensor, traj_data: dict[str, Any]) -> torch.Tensor:
        return fuse_traj_tokens(
            self.history_traj_tokenizer,
            self.future_traj_tokenizer,
            input_ids,
            traj_data,
            self.config.traj_ids,
        )

    def _extract_text_tokens(self, output_ids: torch.Tensor) -> dict[str, np.ndarray]:
        return extract_text_tokens(self.tokenizer, output_ids)

    def _action(
        self,
        total_samples: int,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cache_position: torch.Tensor,
        diffusion_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Route the action-expert diffusion through the flashinfer graph when
        available (batch 1); the compiled sdpa path handles everything else."""
        fi = getattr(self, "_fi", None)
        if fi is None or total_samples != 1:
            return super()._action(
                total_samples, position_ids, attention_mask, cache_position, diffusion_kwargs
            )
        return fi.run_action(cache_position, diffusion_kwargs, compile_mode=self._torch_compile)

    def setup_rollout(self) -> None:
        """Patch the backbone (VLM and expert LM share the Qwen3-VL classes) and
        initialize the rollout's shared state from the release's config ids."""
        self._past_key_values = None
        self.traj_start_token_id = self.config.traj_ids["future_start"]
        self.vision_start_token_id = self.vlm.config.vision_start_token_id
        self.vision_end_token_id = self.vlm.config.vision_end_token_id
        patch_backbone(self)

    # =========================== Entry point ===========================

    @torch.inference_mode()
    def sample_trajectories_streaming(
        self,
        data: dict[str, Any],
        max_new_tokens: int = 256,
        temperature: float = 0.6,
        top_p: float = 0.98,
        num_traj_samples: int = 1,
        num_traj_sets: int = 1,
        diffusion_kwargs: dict[str, Any] | None = None,
        return_extra: bool = False,
    ):
        """FlashDrive rollout for Alpamayo 2 Super: streaming prefill + AR decode
        + action-expert diffusion.

        Same stream contract as the Alpamayo 1 / 1.5 rollout: the first call
        per stream only prefills the KV cache and returns ``(None, None)``, and
        fixes the stream's budget and sampling parameters.
        """
        tokenized = data["tokenized_data"]
        input_ids = tokenized["input_ids"]
        pixel_values = tokenized["pixel_values"]
        image_grid_thw = tokenized["image_grid_thw"]
        attention_mask = tokenized.get("attention_mask")
        ego_history_xyz = data["ego_history_xyz"]
        ego_history_rot = data["ego_history_rot"]

        batch_size, num_traj_groups, _, _ = ego_history_xyz.shape
        num_samples = num_traj_samples * num_traj_sets
        if num_traj_groups != 1:
            raise ValueError(f"Only one trajectory group is supported, got {num_traj_groups}.")

        input_ids = self.fuse_traj_tokens(
            input_ids, {"ego_history_xyz": ego_history_xyz, "ego_history_rot": ego_history_rot}
        )

        # ---- first window: size + allocate the stream state, prefill KV, bail out ----
        if self._past_key_values is None:
            self.prefill_seq_length = input_ids.shape[1]
            # Decode slots sit between the prompt and the action block: the
            # prefill's first sampled token + max_new_tokens loop steps + the
            # appended anchor when the budget exhausts without one.
            self.max_cache_len = (
                self.prefill_seq_length + max_new_tokens + 2 + self.num_action_tokens
            )
            self._past_key_values = StaticCache(
                config=self.vlm.config,
                max_cache_len=self.max_cache_len,
                max_batch_size=num_samples * batch_size,
            )
            if getattr(self, "_fi", None) is not None:
                self._fi.setup_stream(self.max_cache_len)
            if getattr(self, "_fp4_hooks", None):
                # Tune GEMM tactics at the real prefill shapes while the
                # calibration pass runs; tactics cache per shape bucket.
                from flashinfer.autotuner import autotune

                with autotune(True):
                    self._first_prefill(
                        input_ids, attention_mask, pixel_values, image_grid_thw
                    )
            else:
                self._first_prefill(input_ids, attention_mask, pixel_values, image_grid_thw)
            self._finalize_norm_quant()
            from flashdrive.fp4_linear import finalize_fp4_calibration

            finalize_fp4_calibration(self)
            self._shift_streaming_kv_cache()
            return (None, None, None) if return_extra else (None, None)

        # ---- streaming prefill inputs (drop everything before the first frame) ----
        timer = _StageTimer()
        first_vision_start = torch.where(input_ids == self.vision_start_token_id)[1][0].item()
        input_ids = input_ids[:, first_vision_start:]
        image_embeds, deepstack_image_embeds = self._encode(pixel_values, image_grid_thw)
        inputs_embeds, image_mask = self._embed_tokens_with_images(input_ids, image_embeds)
        timer.mark("encode")

        # ---- autoregressive CoT decode ----
        output_ids, action_start = self._ar_generate(
            timer=timer,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=image_mask[..., 0],
            deepstack_image_embeds=deepstack_image_embeds,
            position_ids=self.streaming_position_ids,
            streaming_attention_mask=self._ensure_streaming_attention_mask(),
            cache_position=self.streaming_cache_position,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        # ---- shared action-expert tail ----
        if num_samples > 1:
            self._past_key_values.expand_batch()

        result = self._sample_actions_and_format(
            action_start_pos=torch.tensor([action_start] * num_samples, device=output_ids.device),
            num_traj_samples=num_traj_samples,
            num_traj_sets=num_traj_sets,
            ego_history_xyz=ego_history_xyz,
            ego_history_rot=ego_history_rot,
            output_ids=output_ids,
            diffusion_kwargs=diffusion_kwargs,
            return_extra=return_extra,
        )
        timer.mark("action")

        self._shift_streaming_kv_cache()
        timer.mark("shift")
        timer.log(new_tokens=action_start - self.prefill_seq_length)
        return result
