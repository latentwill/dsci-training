"""Explicit model identities and latest best-results defaults."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    id: str
    family: str
    variant: str
    checkpoint: str
    backend: str
    tokens: int
    lr: float | None
    bank_shape: tuple[int, ...]
    injection: str
    schedule: str = "constant"
    status: str = "supported"
    revision: str | None = None
    memory_modes: tuple[str, ...] = ("auto", "standard", "low")

    @property
    def qualification(self) -> str:
        return self.status

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_MODELS = (
    ModelSpec(
        "krea2",
        "krea2",
        "raw",
        "krea/Krea-2-Raw",
        "krea2",
        5,
        0.0003,
        (12, 2560),
        "layerwise-pre-fusion",
        revision="6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603",
    ),
    ModelSpec(
        "qwen-image",
        "qwen-image",
        "base",
        "Qwen/Qwen-Image",
        "qwen-image",
        5,
        0.000185,
        (3584,),
        "qwen2.5-vl-append",
        schedule="one-cycle",
        revision="75e0b4be04f60ec59a75f475837eced720f823b6",
    ),
    ModelSpec(
        "qwen-image-2.1",
        "qwen-image-2.1",
        "base",
        "Qwen/Qwen-Image-2.1",
        "qwen-image-2.1",
        4,
        0.00075,
        (4096,),
        "post_encoder_pre_txt_in",
        revision="b3179ad355be050328e483a9dfdd9e60cd62adfa",
    ),
    ModelSpec(
        "z-image-base",
        "z-image",
        "base",
        "Tongyi-MAI/Z-Image",
        "z-image",
        4,
        0.0001,
        (2560,),
        "qwen3-pre-caption-projection-append",
        revision="04cc4abb7c5069926f75c9bfde9ef43d49423021",
    ),
    ModelSpec(
        "z-image-turbo",
        "z-image",
        "turbo",
        "Tongyi-MAI/Z-Image-Turbo",
        "z-image",
        4,
        0.00015,
        (2560,),
        "qwen3-pre-caption-projection-append",
        revision="f332072aa78be7aecdf3ee76d5c247082da564a6",
    ),
    ModelSpec(
        "anima",
        "anima",
        "base-v1.0",
        "circlestone-labs/Anima",
        "anima",
        16,
        0.0001,
        (1024,),
        "anima-post-text-adapter",
        revision="f973fc41ec7545364ac9776c2440285f43ff2a30",
    ),
    ModelSpec(
        "flux-klein-9b-base",
        "flux-klein",
        "base-9b",
        "black-forest-labs/FLUX.2-klein-base-9B",
        "flux-klein",
        16,
        0.003,
        (12288,),
        "qwen3-8b-stacked-layers-9-18-27",
        revision="32773329fbe7e81a90ef971740e8ba4b0364ecf3",
    ),
    ModelSpec(
        "flux-klein-9b-distilled",
        "flux-klein",
        "distilled-9b",
        "black-forest-labs/FLUX.2-klein-9B",
        "flux-klein",
        16,
        0.001,
        (12288,),
        "qwen3-8b-stacked-layers-9-18-27",
    ),
)
MODELS = {entry.id: entry for entry in _MODELS}
ALIASES = {"flux-klein-9b": "flux-klein-9b-base"}


def list_models() -> tuple[ModelSpec, ...]:
    return _MODELS


def get_model(model_id: str) -> ModelSpec:
    if not isinstance(model_id, str):
        raise ValueError("model must be a model ID string")
    canonical = ALIASES.get(model_id, model_id)
    try:
        return MODELS[canonical]
    except KeyError:
        raise ValueError(
            f"Unknown model {model_id!r}. Choose: {', '.join(MODELS)}. "
            "Krea Turbo is inference-only and is not a training target."
        ) from None
