"""FlashDrive replacements for the Qwen3-VL backbone runtime.

Drop-in patched vision/text modules applied by ``patch_backbone`` (streaming
RoPE + attention mask, fuse-aware projections, DFlash hidden-state capture,
fullgraph-compilable), and the ``StaticCache`` shared by every FlashDrive
rollout. A torch 2.9 Conv3D -> Linear patch-embed fix is applied globally at
import time (see the bottom of the module); the original-model path needs it too.
"""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.cache_utils as cache_utils
import transformers.models.qwen3_vl.modeling_qwen3_vl as qwen3vl
from transformers import PretrainedConfig
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLVisionConfig,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    apply_rotary_pos_emb_vision,
    rotate_half,
)


class StaticLayer(cache_utils.StaticLayer):
    """Upstream ``StaticLayer`` with a pre-sized batch and partial-batch updates.

    The cache is allocated for the full multi-sample decode batch even when the
    batch-1 prefill initializes it, and ``expand_batch`` fans the prompt KV out to
    every sample; everything else is inherited.
    """

    def __init__(self, max_cache_len: int, max_batch_size: int = 1) -> None:
        super().__init__(max_cache_len=max_cache_len)
        self._max_batch_size = max_batch_size

    def lazy_initialization(self, key_states: torch.Tensor) -> None:
        # Allocate for the configured decode batch even when the batch-1 prefill
        # triggers initialization (expand is a zero-copy view; upstream only reads
        # its shape/dtype/device).
        batch = max(self._max_batch_size, key_states.shape[0])
        super().lazy_initialization(key_states.expand(batch, -1, -1, -1))

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the caches in place and return the incoming batch's slots.

        The source batch may be smaller than the cache's (the batch=1 prefill
        writing into a multi-sample cache); writes and reads always cover the
        leading ``src_batch`` slots, which is the full cache during decode.
        """
        if not self.is_initialized:
            self.lazy_initialization(key_states)

        cache_position = cache_kwargs["cache_position"]
        batch = key_states.shape[0]
        self.keys[:batch].index_copy_(2, cache_position, key_states)
        self.values[:batch].index_copy_(2, cache_position, value_states)
        return self.keys[:batch], self.values[:batch]

    def expand_batch(self) -> None:
        """Copy batch 0's KV to all other batch slots.

        Call this after prefill (batch=1) and before multi-sample decode,
        so all samples start with the same prompt KV.
        """
        # max_batch_size is the allocated batch, set by upstream lazy_initialization
        # from the expanded key_states (>= self._max_batch_size).
        if self.is_initialized and self.max_batch_size > 1:
            self.keys[1:].copy_(self.keys[:1].expand(self.max_batch_size - 1, -1, -1, -1))
            self.values[1:].copy_(self.values[:1].expand(self.max_batch_size - 1, -1, -1, -1))


class StaticCache(cache_utils.Cache):
    """Pre-allocated fixed-size KV cache: one :class:`StaticLayer` per decoder layer."""

    def __init__(
        self, config: PretrainedConfig, max_cache_len: int, max_batch_size: int = 1
    ) -> None:
        config = config.get_text_config(decoder=True)
        super().__init__(
            layers=[
                StaticLayer(max_cache_len=max_cache_len, max_batch_size=max_batch_size)
                for _ in range(config.num_hidden_layers)
            ]
        )

    def expand_batch(self) -> None:
        """Copy batch 0's KV to all batch slots. Call before multi-sample decode."""
        for layer in self.layers:
            layer.expand_batch()


_PATCHED_CLASSES: dict[type, type] = {}


def _drop_in(cls: type) -> type:
    """Register a patched class as the drop-in replacement for its direct base.

    Keyed by the exact base class, so patching is precise and idempotent (a
    patched module's type is never a key).
    """
    _PATCHED_CLASSES[cls.__base__] = cls
    return cls


class Qwen3VLVisionPatchEmbed(qwen3vl.Qwen3VLVisionPatchEmbed):
    def __init__(self, config: Qwen3VLVisionConfig) -> None:
        nn.Module.__init__(self)
        self.in_features = config.in_channels * config.temporal_patch_size * config.patch_size**2
        self.proj = nn.Linear(self.in_features, config.hidden_size, bias=True)

        # Hook to convert Conv3d weights [out, in, t, h, w] -> Linear [out, in*t*h*w]
        def convert_conv3d_weights(
            state_dict: dict[str, torch.Tensor], prefix: str, *args: Any
        ) -> None:
            weight_key = prefix + "weight"
            if weight_key in state_dict and state_dict[weight_key].ndim == 5:
                state_dict[weight_key] = state_dict[weight_key].flatten(1).contiguous()

        self.proj._register_load_state_dict_pre_hook(convert_conv3d_weights, with_module=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden_states.reshape(-1, self.in_features))


@_drop_in
class Qwen3VLVisionAttention(qwen3vl.Qwen3VLVisionAttention):
    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        **kwargs: Any,
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[0]
        # Frames are equal-sized, so the varlen layout folds into equal chunks
        # (a batched sdpa instead of flash-attn's varlen kernel).
        num_chunks = cu_seqlens.numel() - 1
        chunk_size = seq_len // num_chunks

        qkv = self.qkv(hidden_states).reshape(seq_len, 3, self.num_heads, -1)
        query, key, value = qkv.permute(1, 0, 2, 3).unbind(0)

        query, key = apply_rotary_pos_emb_vision(query, key, *position_embeddings)

        query = query.reshape(num_chunks, chunk_size, self.num_heads, -1).transpose(1, 2)
        key = key.reshape(num_chunks, chunk_size, self.num_heads, -1).transpose(1, 2)
        value = value.reshape(num_chunks, chunk_size, self.num_heads, -1).transpose(1, 2)

        output = F.scaled_dot_product_attention(query, key, value, scale=self.scaling)
        output = self.proj(output.transpose(1, 2).reshape(seq_len, -1))

        return output


@_drop_in
class Qwen3VLVisionModel(qwen3vl.Qwen3VLVisionModel):
    def reset_shape_caches(self) -> None:
        """Drop the shape-specific forward caches (call when the frame count changes)."""
        for attr in ("_cached_pos_embeds", "_cached_position_embeddings", "_cached_cu_seqlens"):
            if hasattr(self, attr):
                delattr(self, attr)

    def _init_shape_caches(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> None:
        seq_len = hidden_states.size(0)

        self._cached_pos_embeds = self.fast_pos_embed_interpolate(grid_thw)

        rotary_emb = self.rot_pos_emb(grid_thw).reshape(seq_len, -1)
        rotary_emb = torch.cat((rotary_emb, rotary_emb), dim=-1)
        self._cached_position_embeddings = (rotary_emb.cos(), rotary_emb.sin())

        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0])
        cu_seqlens = cu_seqlens.cumsum(dim=0, dtype=torch.int32)
        self._cached_cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

    def forward(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        hidden_states = self.patch_embed(hidden_states)

        if not hasattr(self, "_cached_pos_embeds"):
            self._init_shape_caches(hidden_states, grid_thw)

        hidden_states = (hidden_states + self._cached_pos_embeds).reshape(hidden_states.size(0), -1)

        deepstack_features = []
        for layer_idx, block in enumerate(self.blocks):
            hidden_states = block(
                hidden_states,
                cu_seqlens=self._cached_cu_seqlens,
                position_embeddings=self._cached_position_embeddings,
            )
            if layer_idx in self.deepstack_visual_indexes:
                merger_idx = self.deepstack_visual_indexes.index(layer_idx)
                deepstack_features.append(self.deepstack_merger_list[merger_idx](hidden_states))
        return self.merger(hidden_states), deepstack_features


def apply_rotary_pos_emb_single(
    tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embeddings to a single tensor (query or key)."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (tensor * cos) + (rotate_half(tensor) * sin)


@_drop_in
class Qwen3VLTextAttention(qwen3vl.Qwen3VLTextAttention):
    """Patched Qwen3VL text attention: streaming RoPE + optional fused QKV projection.

    Keys/values are cached un-roped; RoPE is applied per-query against the cached
    (padded) position table, which is what lets the streaming KV shift work.
    """

    # Class defaults; setup_expert_fusion / FlashInferDecode.install set the
    # instance attributes.
    fuse_qkv = False
    _fi_ctx = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values: cache_utils.Cache | None = None,
        *,
        cache_position: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        # Fully fused pre-attention: one kernel does per-head QK norm, RoPE,
        # the un-roped cache write, and the roped/hot scratch writes
        # (sglang jit fused_qk_norm_rope_store) — replacing the norm / rope /
        # update / index_copy chain below.
        fi_ctx = self._fi_ctx
        if (
            fi_ctx is not None
            and fi_ctx.active
            and fi_ctx.shared.use_fused_qkv
            and self.fuse_qkv
            and hidden_states.shape[0] == 1
            and fi_ctx.matches(hidden_states.shape[1])
        ):
            qkv_concat = self.qkv_proj.forward_concat(hidden_states)[0].to(torch.bfloat16)
            cos, sin = position_embeddings
            cos_sin = torch.stack(
                (cos[0, cache_position], sin[0, cache_position]), dim=1
            ).float()
            attn_output = fi_ctx.attend_fused(
                qkv_concat,
                cos_sin,
                cache_position,
                q_norm_weight=self.q_norm.weight,
                k_norm_weight=self.k_norm.weight,
                eps=self.q_norm.variance_epsilon,
                cache_layer=past_key_values.layers[self.layer_idx],
            )
            return self.o_proj(attn_output), None

        if self.fuse_qkv:
            query_states, key_states, value_states = self.qkv_proj(hidden_states)
        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)
        query_states = self.q_norm(query_states.reshape(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(key_states.reshape(hidden_shape)).transpose(1, 2)
        value_states = value_states.reshape(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        cos_q, sin_q = cos[:, cache_position, :], sin[:, cache_position, :]

        raw_key_states, raw_value_states = key_states, value_states

        # Store the un-roped keys and values in cache
        if past_key_values is not None:
            cache_kwargs = {"cache_position": cache_position}
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        # flashinfer fast path (CoT decode / expert diffusion step):
        # length-limited GQA attention over the roped-K/V scratches — no mask,
        # no repeat_kv, no full-cache re-rope.
        fi_ctx = self._fi_ctx
        if (
            fi_ctx is not None
            and fi_ctx.active
            and hidden_states.shape[0] == 1
            and fi_ctx.matches(hidden_states.shape[1])
        ):
            q_roped = apply_rotary_pos_emb_single(query_states, cos_q, sin_q)
            k_roped_cur = apply_rotary_pos_emb_single(raw_key_states, cos_q, sin_q)
            attn_output = fi_ctx.attend(q_roped, k_roped_cur, raw_value_states, cache_position)
            return self.o_proj(attn_output), None

        query_states = apply_rotary_pos_emb_single(query_states, cos_q, sin_q)
        key_states = apply_rotary_pos_emb_single(key_states, cos, sin)

        # GQA-native SDPA. transformers' sdpa glue only uses enable_gqa when no
        # attention mask is given; FlashDrive always passes one, which routed
        # every call through a repeat_kv materialization of the whole cache plus
        # a prefill-tiled fmha kernel — the dominant decode cost at batch 1.
        # Every FlashDrive path provides an explicit additive mask (or, maskless
        # with q=1, attends everything), so is_causal is always False here.
        if attention_mask is not None and attention_mask.ndim == 4:
            attention_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attention_mask,
            dropout_p=0.0 if not self.training else self.attention_dropout,
            scale=self.scaling,
            is_causal=False,
            enable_gqa=True,
        )
        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, None


@_drop_in
class Qwen3VLTextMLP(qwen3vl.Qwen3VLTextMLP):
    """Qwen3VL text MLP with optional fused gate/up projection and fused SiLU·mul."""

    # Class defaults; setup_expert_fusion / setup_kernel_fusions set the
    # instance attributes.
    fuse_gate_up = False
    fuse_act = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fuse_gate_up and self.fuse_act:
            import sgl_kernel

            concat = self.gate_up_proj.forward_concat(x)
            flat = concat.reshape(-1, concat.shape[-1])
            fused = sgl_kernel.silu_and_mul(flat).reshape(*concat.shape[:-1], -1)
            return self.down_proj(fused)
        if self.fuse_gate_up:
            gate, up = self.gate_up_proj(x)
        else:
            gate = self.gate_proj(x)
            up = self.up_proj(x)
        return self.down_proj(self.act_fn(gate) * up)


@_drop_in
class Qwen3VLTextDecoderLayer(qwen3vl.Qwen3VLTextDecoderLayer):
    """Decoder layer with sgl-kernel norm fusion (opt-in per instance).

    Replaces the eager RMSNorm chains with single-kernel ``rmsnorm`` and fuses
    the attention residual-add into the post-attention norm
    (``fused_add_rmsnorm``), both with PDL. Off by default; enabled by the
    Alpamayo 2 Super setup — the sgl-kernel ops are torch-library ops, so they
    stay traceable under the compiled prefill.
    """

    fuse_norms = False
    # Static-scale add+norm+quant fusion for the post-attention norm feeding a
    # prequantized gate_up. Set by setup_norm_quant after calibration:
    # norm_quant_scale (1,) fp32 and norm_quant_scale_vec (max_seq,) fp32.
    norm_quant_scale = None
    norm_quant_scale_vec = None

    # add+norm+fp4-quant fusion for Fp4Linear MLPs (cute-dsl kernel); enabled
    # per layer by setup_fp4_norm_quant after window-0 calibration freezes the
    # input scale (the fused path bypasses the calibration pre-hook).
    fp4_norm_quant = False

    @torch.compiler.disable
    def _fused_add_norm_fp4quant_mlp(
        self, attn_out: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        """attn residual-add + post-norm + fp4 quant in one cute-dsl kernel,
        then the MLP on the prequantized input. Returns mlp_out; ``residual``
        is mutated in place to (attn_out + residual)."""
        from flashinfer.norm import add_rmsnorm_fp4quant

        mlp = self.mlp
        gate_up = mlp.gate_up_proj
        y_fp4, sf = add_rmsnorm_fp4quant(
            attn_out,
            residual,
            self.post_attention_layernorm.weight,
            # Same (448*6)/amax convention as fp4_quantize — verified by byte
            # diff (99.2% fp4 / 92.4% sf match incl. padding rows); the
            # "inverse" reading of the raw cute-dsl internals was wrong for
            # this wrapper.
            global_scale=gate_up.input_global_scale,
            eps=self.post_attention_layernorm.variance_epsilon,
            is_sf_swizzled_layout=True,
            enable_pdl=True,
        )
        gate, up = gate_up.forward_prequant(y_fp4, sf)
        return mlp.down_proj(mlp.act_fn(gate) * up)

    @torch.compiler.disable
    def _fused_add_norm_quant_mlp(
        self, attn_out: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        """attn residual-add + post-norm + fp8 quant in one kernel, then the
        MLP on the prequantized input. Returns mlp_out; ``residual`` is
        mutated in place to (attn_out + residual)."""
        from flashinfer.norm import fused_add_rmsnorm_quant

        seq = attn_out.shape[0]
        x_fp8 = torch.empty(seq, attn_out.shape[1], dtype=torch.float8_e4m3fn, device=attn_out.device)
        fused_add_rmsnorm_quant(
            x_fp8,
            attn_out,
            residual,
            self.post_attention_layernorm.weight,
            self.norm_quant_scale,
            eps=self.post_attention_layernorm.variance_epsilon,
            enable_pdl=True,
        )
        mlp = self.mlp
        gate_up = mlp.gate_up_proj.forward_prequant(x_fp8, self.norm_quant_scale_vec[:seq])
        if isinstance(gate_up, tuple):
            gate, up = gate_up
            fused = mlp.act_fn(gate) * up
        else:
            import sgl_kernel

            fused = sgl_kernel.silu_and_mul(gate_up)
        return mlp.down_proj(fused)

    def forward(
        self,
        hidden_states: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        if self.fp4_norm_quant:
            shape = hidden_states.shape
            flat = hidden_states.reshape(-1, shape[-1])
            normed = self.input_layernorm(hidden_states)
            attn_out, _ = self.self_attn(hidden_states=normed, **kwargs)
            attn_flat = attn_out.reshape(-1, shape[-1]).contiguous()
            residual = flat.contiguous().clone() if not flat.is_contiguous() else flat.clone()
            mlp_out = self._fused_add_norm_fp4quant_mlp(attn_flat, residual)
            return (residual + mlp_out.reshape(-1, shape[-1])).reshape(shape)
        if self.norm_quant_scale is not None:
            shape = hidden_states.shape
            flat = hidden_states.reshape(-1, shape[-1])
            normed = self.input_layernorm(hidden_states)
            attn_out, _ = self.self_attn(hidden_states=normed, **kwargs)
            attn_flat = attn_out.reshape(-1, shape[-1]).contiguous()
            residual = flat.contiguous().clone() if not flat.is_contiguous() else flat.clone()
            mlp_out = self._fused_add_norm_quant_mlp(attn_flat, residual)
            return (residual + mlp_out.reshape(-1, shape[-1])).reshape(shape)
        if not self.fuse_norms:
            return super().forward(hidden_states, **kwargs)

        import sgl_kernel

        # The expert enters in fp32 (action_in_proj under autocast); the norm
        # kernels are bf16/fp16-only, and the projections cast anyway.
        if hidden_states.dtype not in (torch.bfloat16, torch.float16):
            hidden_states = hidden_states.to(torch.bfloat16)
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1])
        normed = sgl_kernel.rmsnorm(
            flat.contiguous(),
            self.input_layernorm.weight,
            eps=self.input_layernorm.variance_epsilon,
            enable_pdl=True,
        ).reshape(shape)

        attn_out, _ = self.self_attn(hidden_states=normed, **kwargs)

        # fused: attn_out <- norm(attn_out + hidden); hidden <- attn_out + hidden
        attn_flat = attn_out.reshape(-1, shape[-1]).contiguous()
        residual = flat.contiguous()
        sgl_kernel.fused_add_rmsnorm(
            attn_flat,
            residual,
            self.post_attention_layernorm.weight,
            eps=self.post_attention_layernorm.variance_epsilon,
            enable_pdl=True,
        )
        mlp_out = self.mlp(attn_flat.reshape(shape))
        return residual.reshape(shape) + mlp_out


@_drop_in
class Qwen3VLTextModel(qwen3vl.Qwen3VLTextModel):
    # Class default; set_capture_layer_ids sets the instance attribute. The action
    # expert's text model keeps the default (it never captures).
    _capture_layer_ids: frozenset[int] = frozenset()

    def reset_shape_caches(self) -> None:
        """Drop the shape-specific forward caches (call when the frame count changes)."""
        if hasattr(self, "_cached_deepstack_indices"):
            del self._cached_deepstack_indices

    def set_capture_layer_ids(self, layer_ids: list[int]) -> None:
        """Configure which layers' hidden states to return in ``hidden_states``
        (fixed before compilation, so the capture check traces as static control flow)."""
        self._capture_layer_ids = frozenset(layer_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: cache_utils.Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.Tensor | None = None,
        visual_pos_masks: torch.Tensor | None = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
        streaming_attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        # The mrope table is (3, batch, seq); downstream wants the (batch, seq) temporal row.
        position_ids = position_ids[0]

        if inputs_embeds.shape[1] > 1:  # prefill, attention handles decode by default
            if streaming_attention_mask is not None:
                attention_mask = streaming_attention_mask
            else:
                attention_mask = create_causal_mask(
                    config=self.config,
                    input_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    cache_position=cache_position,
                    past_key_values=past_key_values,
                    position_ids=position_ids,
                )

        if deepstack_visual_embeds is not None and not hasattr(self, "_cached_deepstack_indices"):
            self._cached_deepstack_indices = visual_pos_masks.flatten().nonzero(as_tuple=True)[0]

        hidden_states = inputs_embeds
        captured: list[torch.Tensor] = []
        for layer_idx, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
            # Capture specific layers for DFlash draft context (compile-friendly)
            if layer_idx in self._capture_layer_ids:
                captured.append(hidden_states)
            if deepstack_visual_embeds is not None and layer_idx < len(deepstack_visual_embeds):
                flat_hidden = hidden_states.view(-1, hidden_states.shape[-1])
                flat_hidden.index_add_(
                    0, self._cached_deepstack_indices, deepstack_visual_embeds[layer_idx]
                )

        return BaseModelOutputWithPast(
            last_hidden_state=self.norm(hidden_states),
            past_key_values=past_key_values,
            hidden_states=tuple(captured) if captured else None,
        )


def patch_backbone(model: nn.Module) -> None:
    """Swap the Qwen3-VL modules for their FlashDrive replacements.

    Every ``@_drop_in`` class has the same parameters and buffers as its base, so
    patching is a pure ``__class__`` reassignment: no weight copies, no device moves.
    """
    for module in model.modules():
        patched = _PATCHED_CLASSES.get(type(module))
        if patched is not None:
            module.__class__ = patched


# Applied at import time (the original-model path needs it too): the Conv3d patch_embed
# is extremely slow on Blackwell with torch 2.9, so swap in the Linear version globally.
# Still needed as of transformers 4.57 (upstream remains Conv3d-based).
qwen3vl.Qwen3VLVisionPatchEmbed = Qwen3VLVisionPatchEmbed
