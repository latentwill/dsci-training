"""Lazy, namespaced model adapters. Importing this package loads no model weights."""

from .base import (
    AdapterSpec,
    BackwardSafeOffload,
    FrozenBatch,
    NativeCondition,
    TrainingAdapter,
    TrainingExample,
)


def create_adapter(model, config=None, **kwargs):
    if not isinstance(model, str):
        config = model
        model = model.get("model") if isinstance(model, dict) else model.model
    if model == "flux-klein-9b":
        model = "flux-klein-9b-base"
    if model == "krea2":
        from .krea2 import Krea2Adapter

        cls = Krea2Adapter
    elif model == "qwen-image-2.1":
        from .qwen21 import Qwen21Adapter

        cls = Qwen21Adapter
    elif model == "qwen-image":
        from .qwen_image import QwenImageAdapter

        cls = QwenImageAdapter
    elif model in ("z-image-base", "z-image-turbo"):
        from .z_image import ZImageAdapter, ZImageTurboAdapter

        cls = ZImageTurboAdapter if model == "z-image-turbo" else ZImageAdapter
    elif model == "anima":
        from .anima import AnimaAdapter

        cls = AnimaAdapter
    elif model in ("flux-klein-9b-base", "flux-klein-9b-distilled"):
        from .flux_klein import FluxKleinAdapter, FluxKleinDistilledAdapter

        cls = FluxKleinDistilledAdapter if model.endswith("distilled") else FluxKleinAdapter
    else:
        raise ValueError(f"Unknown training adapter {model!r}")
    return cls(config=config, **kwargs)


get_adapter = create_adapter

__all__ = [
    "AdapterSpec",
    "BackwardSafeOffload",
    "FrozenBatch",
    "NativeCondition",
    "TrainingAdapter",
    "TrainingExample",
    "create_adapter",
    "get_adapter",
]
