"""Strict configuration resolution without importing the training runtime."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .registry import get_model


RECIPES: dict[str, dict[str, Any]] = {
    "qwen-style-one-cycle-v1": {
        "model": "qwen-image",
        "tokens": 5,
        "lr": 0.000185,
        "optimizer": "adamw",
        "schedule": "one-cycle",
        "weight_decay": 0.0,
    },
    "qwen21-vivid-v1": {
        "model": "qwen-image-2.1",
        "tokens": 4,
        "lr": 0.00075,
        "optimizer": "adamw",
        "schedule": "constant",
        "weight_decay": 0.0,
    },
    "krea-raw-paired-v1": {
        "model": "krea2",
        "tokens": 5,
        "lr": 0.0003,
        "optimizer": "adamw",
        "schedule": "constant",
        "weight_decay": 0.0,
    },
    "z-base-fresh-v1": {
        "model": "z-image-base",
        "tokens": 4,
        "lr": 0.0001,
        "optimizer": "adamw",
        "schedule": "constant",
        "weight_decay": 0.0,
    },
    "z-turbo-direct-v1": {
        "model": "z-image-turbo",
        "tokens": 4,
        "lr": 0.00015,
        "optimizer": "adamw",
        "schedule": "constant",
        "weight_decay": 0.0,
    },
    "klein-base-d2-v1": {
        "model": "flux-klein-9b-base",
        "tokens": 16,
        "lr": 0.003,
        "optimizer": "adamw",
        "schedule": "constant",
        "weight_decay": 0.0,
    },
    "anima-v1": {
        "model": "anima",
        "tokens": 16,
        "lr": 0.0001,
        "optimizer": "adamw",
        "schedule": "constant",
        "weight_decay": 0.0,
    },
}

LOW_MEMORY_THRESHOLD_BYTES = 36 * 1024**3


def effective_memory_mode(config: Any) -> str:
    """Resolve ``auto`` based on accelerator VRAM: >=36 GiB uses resident ``standard`` mode."""
    if isinstance(config, Mapping):
        requested = config.get("memory", "auto")
        device = str(config.get("device", "cuda")).lower()
    else:
        requested = getattr(config, "memory", "auto")
        device = str(getattr(config, "device", "cuda")).lower()
    if requested != "auto":
        return str(requested)
    if not device.startswith("cuda"):
        return "standard"
    try:
        import torch

        if torch.cuda.is_available():
            target = torch.device(device)
            index = target.index if target.index is not None else torch.cuda.current_device()
            total = int(torch.cuda.get_device_properties(index).total_memory)
            return "standard" if total >= LOW_MEMORY_THRESHOLD_BYTES else "low"
    except Exception:
        pass
    return "standard"


@dataclass(frozen=True)
class TrainingConfig:
    model: str
    data: Path
    output: Path
    steps: int
    tokens: int
    lr: float
    schema_version: int = 1
    optimizer: str = "adamw"
    schedule: str = "constant"
    warmup_steps: int = 0
    lr_end_ratio: float = 0.0
    resolution: int = 512
    batch_size: int = 1
    accumulation: int = 1
    save_every: int = 250
    preview_every: int = 0
    seed: int = 42
    init_from: Path | None = None
    model_path: str | None = None
    revision: str | None = None
    memory: str = "auto"
    device: str = "cuda"
    precision: str = "bfloat16"
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    recipe: str | None = None
    caption_mode: str = "paired"
    allow_empty_captions: bool = False
    offline: bool = False
    origins: dict[str, str] = field(default_factory=dict, compare=False)

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        for key in ("data", "output", "init_from"):
            if values[key] is not None:
                values[key] = str(values[key])
        return values

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> TrainingConfig:
        clean = dict(values)
        origins = clean.pop("origins", {})
        if not isinstance(origins, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in origins.items()
        ):
            raise ValueError("origins must map field names to source strings")
        config = resolve_config(overrides=clean)
        return cls(**{**config.__dict__, "origins": origins or config.origins})


_KEYS = {item.name for item in fields(TrainingConfig)} - {"origins"}
_PATH_KEYS = {"data", "output", "init_from"}


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = value
    return result


def read_config(path: Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    if path.stat().st_size > 1_048_576:
        raise ValueError("Configuration exceeds the 1 MiB size limit")
    content = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        result = json.loads(content, object_pairs_hook=_unique_pairs)
    elif path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        class UniqueLoader(yaml.SafeLoader):
            pass

        def mapping(loader: Any, node: Any) -> dict[str, Any]:
            loader.flatten_mapping(node)
            return _unique_pairs(
                [
                    (loader.construct_object(k), loader.construct_object(v))
                    for k, v in node.value
                ]
            )

        UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
        try:
            result = yaml.load(content, Loader=UniqueLoader)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    else:
        raise ValueError("Configuration must be a .json, .yaml, or .yml file")
    if not isinstance(result, dict) or any(not isinstance(k, str) for k in result):
        raise ValueError("Configuration must be an object with string keys")
    return result


def _check_keys(values: Mapping[str, Any]) -> None:
    unknown = set(values) - _KEYS
    if unknown:
        raise ValueError(
            f"Unknown configuration field(s): {', '.join(sorted(unknown))}."
        )


def _paths(values: Mapping[str, Any], base: Path) -> dict[str, Any]:
    result = dict(values)
    for name in _PATH_KEYS:
        if name in result and result[name] is not None:
            if not isinstance(result[name], (str, Path)) or not str(result[name]).strip():
                raise ValueError(f"{name} must be a nonempty path")
            path = Path(result[name]).expanduser()
            result[name] = (base / path).resolve()
    if result.get("model_path") is not None:
        value = result["model_path"]
        if not isinstance(value, str) or not value.strip():
            raise ValueError("model_path must be a nonempty path or model repository ID")
        if value.startswith((".", "~", "/")) or (base / value).exists():
            result["model_path"] = str((base / Path(value).expanduser()).resolve())
    return result


def resolve_config(
    config_path: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> TrainingConfig:
    explicit = dict(overrides or {})
    raw = read_config(config_path) if config_path is not None else {}
    _check_keys(raw)
    _check_keys(explicit)
    config_base = Path(config_path).expanduser().resolve().parent if config_path else Path.cwd()
    raw = _paths(raw, config_base)
    explicit = _paths(explicit, Path.cwd())
    combined = {**raw, **explicit}
    recipe_name = combined.get("recipe")
    if recipe_name is not None and (not isinstance(recipe_name, str) or recipe_name not in RECIPES):
        raise ValueError(f"Unknown recipe {recipe_name!r}; choose: {', '.join(RECIPES)}")
    recipe = dict(RECIPES.get(recipe_name, {}))
    requested_model = combined.get("model", recipe.get("model"))
    if requested_model is None:
        raise ValueError("Missing model; provide --model or model in configuration")
    model = get_model(requested_model)
    if recipe and recipe["model"] != model.id:
        raise ValueError(f"Recipe {recipe_name} requires model {recipe['model']}")
    defaults: dict[str, Any] = {
        item.name: item.default
        for item in fields(TrainingConfig)
        if item.name not in {"model", "data", "output", "steps", "tokens", "lr", "origins"}
    }
    defaults.update(model=model.id, tokens=model.tokens, schedule=model.schedule)
    if model.revision is not None:
        defaults["revision"] = model.revision
    values = {**defaults, **recipe, **raw, **explicit}
    origins = {key: "default" for key in defaults}
    origins["schedule"] = "model-default"
    if model.revision is not None:
        origins["revision"] = "model-default"
    origins.update({key: f"recipe:{recipe_name}" for key in recipe})
    origins.update({key: f"config:{Path(config_path).resolve()}" for key in raw})
    origins.update({key: "flag" for key in explicit})
    values["model"] = model.id
    if "lr" not in values:
        values["lr"] = 1.0 if values["optimizer"] == "prodigy" else model.lr
        origins["lr"] = "optimizer-default" if values["optimizer"] == "prodigy" else "model-default"
    if values["optimizer"] == "prodigy" and "lr" not in raw and "lr" not in explicit:
        values["lr"] = 1.0
        origins["lr"] = "optimizer-default"
    for key in ("data", "output", "steps"):
        if key not in values or values[key] is None:
            raise ValueError(f"Missing {key}; supply --{key} or set it in configuration")
    if values["lr"] is None:
        raise ValueError(f"{model.id} has no learning-rate default; provide --lr explicitly")
    for key in ("steps", "tokens", "resolution", "batch_size", "accumulation", "save_every"):
        value = values[key]
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("warmup_steps", "preview_every", "seed"):
        value = values[key]
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if type(values["schema_version"]) is not int or values["schema_version"] != 1:
        raise ValueError("Only schema_version: 1 is supported")
    for key in ("lr", "lr_end_ratio", "weight_decay", "max_grad_norm"):
        value = values[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
    if values["lr"] <= 0 or values["max_grad_norm"] <= 0 or values["weight_decay"] < 0:
        raise ValueError("lr and max_grad_norm must be positive; weight_decay must be nonnegative")
    if not 0 <= values["lr_end_ratio"] <= 1:
        raise ValueError("lr_end_ratio must be between 0 and 1")
    for key, choices in {
        "optimizer": ("adamw", "adamw8bit", "prodigy"),
        "schedule": ("constant", "linear", "cosine", "one-cycle"),
        "memory": model.memory_modes,
        "precision": ("bfloat16", "float16", "float32"),
        "caption_mode": ("paired", "templates", "none"),
    }.items():
        if values[key] not in choices:
            raise ValueError(f"Unsupported {key} {values[key]!r}; choose {', '.join(choices)}")
    if not isinstance(values["device"], str) or not values["device"].strip():
        raise ValueError("device must be a nonempty device identifier")
    if type(values["allow_empty_captions"]) is not bool:
        raise ValueError("allow_empty_captions must be true or false")
    if type(values["offline"]) is not bool:
        raise ValueError("offline must be true or false")
    if values["revision"] is not None and (
        not isinstance(values["revision"], str) or not values["revision"].strip()
    ):
        raise ValueError("revision must be a nonempty string")
    if values["warmup_steps"] >= values["steps"]:
        raise ValueError("warmup_steps must be smaller than steps")
    if values["schedule"] in {"linear", "cosine"} and values["warmup_steps"] and (
        values["steps"] - values["warmup_steps"] < 2
    ):
        raise ValueError("Decay schedules require at least two updates after warmup")
    if values["schedule"] == "one-cycle" and (
        values["optimizer"] == "prodigy" or values["warmup_steps"] != 0
    ):
        raise ValueError("one-cycle requires AdamW/AdamW8bit and uses its own warmup phase")
    if model.family == "z-image" and (values["batch_size"] != 1 or values["accumulation"] != 1):
        raise ValueError("Z Image currently requires batch_size=1 and accumulation=1")
    if values["resolution"] % 16:
        raise ValueError("resolution must be divisible by 16; adapters may apply stricter limits")
    if values["data"] == values["output"]:
        raise ValueError("data and output must be different paths")
    if values["caption_mode"] == "none":
        values["allow_empty_captions"] = True
    return TrainingConfig(**values, origins=origins)
