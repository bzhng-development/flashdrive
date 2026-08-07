"""Compose the FlashDrive feature patches onto a base Alpamayo model.

FlashDrive never edits upstream code; it patches at runtime, one mechanism per
level:

* the model instance: :func:`from_pretrained` synthesizes a subclass
  mixing the feature mixins ahead of the original class in the MRO;
* backbone submodules: ``patch_backbone`` swaps each Qwen3-VL module's
  ``__class__`` to a registered drop-in subclass (:mod:`flashdrive._backbone`);
* the Conv3D patch-embed: replaced module-globally at import time, the one
  patch the original-model path needs too (:mod:`flashdrive._backbone`).

Each mixin lives in its own module:

* :class:`flashdrive._base.FlashDriveBaseMixin` — shared scaffold
* :class:`flashdrive._compile.TorchCompileMixin` — torch.compile/cudagraph machinery
* :class:`flashdrive.streaming.StreamingMixin` — streaming
* :class:`flashdrive.dflash.DFlashMixin` — speculative decoding
* :class:`flashdrive.quantization.ParoQuantMixin` — W4A8 quantization
* :class:`flashdrive.fusion.ExpertFusionMixin` — expert projection fusion
"""

import logging

import torch
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
from transformers import PretrainedConfig

from flashdrive._base import FlashDriveBaseMixin
from flashdrive._compile import TorchCompileMixin
from flashdrive.dflash import DFlashMixin
from flashdrive.fusion import ExpertFusionMixin
from flashdrive.quantization import ParoQuantMixin
from flashdrive.streaming import StreamingMixin

# Library convention: attach a no-op handler so importing FlashDrive never emits
# logs unless the application configures logging itself.
logging.getLogger(__name__).addHandler(logging.NullHandler())


class FlashDriveMixin(
    FlashDriveBaseMixin,
    TorchCompileMixin,
    StreamingMixin,
    DFlashMixin,
    ParoQuantMixin,
    ExpertFusionMixin,
):
    """All FlashDrive feature patches composed into a single mixin.

    Each mixin contributes one ``setup_*`` method; :func:`from_pretrained` applies
    them in dependency order (``setup_rollout`` first — it patches the backbone
    forwards the other setups build on). Mixins never call each other, and shared
    state has one writer: the base owns the cache and prompt token ids, streaming
    publishes the position tables, dflash publishes the block size.
    """


# The supported Alpamayo backbones, mapped to whether their streaming attention
# mask uses extended vision ranges: the Cosmos (Alpamayo 1.5) prompt places
# camera-name / frame-label text between vision blocks, so each view's KV range
# extends back over those tokens; Qwen3-VL (Alpamayo 1 / R1) packs frames
# back-to-back and uses tight per-frame ranges. Adding a backbone is one new row.
_EXTENDED_VISION_RANGES = {
    AlpamayoR1: False,
    Alpamayo1_5: True,
}

# Alpamayo 2 Super support is optional: its package is not a FlashDrive
# dependency, and its rollout composes a different mixin stack (AR decode, no
# PARO / DFlash companions). Camera-id + frame-num labels sit between its
# vision blocks, so it uses extended ranges and a 6-view streaming layout.
try:
    from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super

    from flashdrive.a2super import A2SuperMixin, ARDecodeMixin

    _EXTENDED_VISION_RANGES[Alpamayo2Super] = True
    _A2SUPER_NUM_VIEWS = 6

    class FlashDriveA2SuperMixin(
        A2SuperMixin,
        FlashDriveBaseMixin,
        TorchCompileMixin,
        StreamingMixin,
        ARDecodeMixin,
        ExpertFusionMixin,
    ):
        """FlashDrive stack for Alpamayo 2 Super (bf16, AR decode)."""

except ImportError:
    Alpamayo2Super = None


def resolve_model_class(model_path: str) -> type:
    """Resolve the Alpamayo model class from a checkpoint's ``model_type``."""
    model_type = PretrainedConfig.get_config_dict(model_path)[0]["model_type"]
    model_classes = {cls.config_class.model_type: cls for cls in _EXTENDED_VISION_RANGES}
    if model_type not in model_classes:
        raise ValueError(
            f"Unsupported model type {model_type!r}; supported: {sorted(model_classes)}."
        )
    return model_classes[model_type]


def _is_optimized(model_path: str) -> bool:
    """True for a z-lab (optimized) checkpoint; the originals live under nvidia."""
    return model_path.split("/", 1)[0].lower() == "z-lab"


def from_pretrained(
    model_path: str,
    device: str | torch.device = "cuda",
    torch_compile: str | None = "max-autotune",
    optimized: bool | None = None,
) -> torch.nn.Module:
    """Load an Alpamayo model from ``model_path`` — optimized FlashDrive or original.

    A ``z-lab`` checkpoint loads the full FlashDrive stack, fetching its ``-PARO``
    / ``-DFlash`` companions by suffix; an upstream ``nvidia`` checkpoint loads
    the original model. ``optimized`` overrides that org-prefix heuristic —
    Alpamayo 2 Super has no z-lab release, so its FlashDrive stack (streaming +
    AR decode + fusion + compile, bf16) loads from the upstream checkpoint with
    ``optimized=True``. Either way the Alpamayo release is resolved from the
    checkpoint's config and the model runs on sdpa (no flash-attn).
    ``torch_compile`` sets the compile mode for the rollout's primitives
    (``None`` = eager); it is ignored for the original model.
    """
    # Everything runs on sdpa, so nothing needs flash-attn. The alpamayo loader
    # builds the VLM from the custom ``attn_implementation``, transformers' load
    # gate reads the standard ``_attn_implementation``, and the wrapper class never
    # declared ``_supports_sdpa`` despite delegating to sdpa-capable submodels.
    model_cls = resolve_model_class(model_path)
    model_cls._supports_sdpa = True
    config = model_cls.config_class.from_pretrained(model_path)
    # The Alpamayo 2 Super release config ships an empty ``_name_or_path``; its
    # tokenizer/processor resolution reads it, so pin it to the load path.
    config._name_or_path = model_path
    config.attn_implementation = config._attn_implementation = "sdpa"
    model = model_cls.from_pretrained(model_path, config=config, dtype=torch.bfloat16)
    model = model.to(device).eval()
    if optimized is None:
        optimized = _is_optimized(model_path)
    if not optimized:
        return model

    if Alpamayo2Super is not None and model_cls is Alpamayo2Super:
        model.__class__ = type(
            f"FlashDrive{model_cls.__name__}", (FlashDriveA2SuperMixin, model_cls), {}
        )
        model.setup_rollout()
        model.setup_torch_compile(torch_compile)
        model.setup_streaming(
            extended_vision_ranges=_EXTENDED_VISION_RANGES[model_cls],
            num_views=_A2SUPER_NUM_VIEWS,
        )
        model.setup_ardecode()
        model.setup_expert_fusion()
        model.setup_backbone_fusion()
        import os

        # Measured negative under compile+capture (functionalization copies,
        # broken inductor fusion regions); opt-in for experimentation only.
        if os.environ.get("FLASHDRIVE_SGLK_FUSIONS", "0") == "1":
            try:
                model.setup_kernel_fusions()
            except ImportError:
                logging.getLogger(__name__).info(
                    "sgl_kernel not installed; norms/activation stay on the compiled path."
                )
        try:
            model.setup_flashinfer_decode()
        except ImportError:
            logging.getLogger(__name__).info(
                "flashinfer not installed; CoT decode uses the compiled sdpa path."
            )
        return model

    model.__class__ = type(f"FlashDrive{model_cls.__name__}", (FlashDriveMixin, model_cls), {})
    model.setup_rollout()
    model.setup_torch_compile(torch_compile)
    model.setup_streaming(extended_vision_ranges=_EXTENDED_VISION_RANGES[model_cls])
    model.setup_paroquant(f"{model_path}-PARO")
    model.setup_expert_fusion()
    model.setup_dflash(f"{model_path}-DFlash")
    return model


__all__ = ["FlashDriveMixin", "from_pretrained", "resolve_model_class"]
