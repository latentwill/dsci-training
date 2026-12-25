"""Lazy optimizer construction shared by every model adapter."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import math
from typing import Any, Iterable

from .schedules import _get


class OptimizerUnavailableError(RuntimeError):
    """The explicitly requested optimizer cannot execute in this runtime."""


@dataclass(frozen=True)
class OptimizerInfo:
    requested: str
    effective: str
    state_precision: str
    min_8bit_size: int | None = None
    fallback_reason: str | None = None


def validate_optimizer(config: Any) -> None:
    name = _get(config, "optimizer", "adamw")
    if name not in {"adamw", "adamw8bit", "prodigy"}:
        raise ValueError(f"Unsupported optimizer: {name!r}")
    lr = _get(config, "lr")
    if lr is None or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Optimizer requires a resolved, positive finite lr; Prodigy's omitted LR is 1.0")
    decay = _get(config, "weight_decay", 0.0)
    if not math.isfinite(decay) or decay < 0:
        raise ValueError("weight_decay must be nonnegative and finite")
    betas = _get(config, "betas", (0.9, 0.999))
    if len(betas) != 2 or any(not math.isfinite(b) or not 0 <= b < 1 for b in betas):
        raise ValueError("betas must contain two finite values in [0, 1)")
    eps = _get(config, "eps", 1e-8)
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be positive and finite")
    if name == "prodigy" and _get(config, "schedule", "constant") == "one-cycle":
        raise ValueError("Prodigy does not support one-cycle momentum cycling")


def validate_bank(parameters: Iterable[Any]) -> list[Any]:
    torch = importlib.import_module("torch")
    params = list(parameters)
    if not params or len({id(p) for p in params}) != len(params):
        raise ValueError("The concept bank must contain nonempty, distinct parameters")
    for param in params:
        if not isinstance(param, torch.Tensor) or not param.is_leaf or not param.requires_grad:
            raise ValueError("Every trainable bank tensor must be a leaf requiring gradients")
        if param.dtype != torch.float32 or not param.is_contiguous():
            raise ValueError("Trainable bank storage must be contiguous FP32; cast only its differentiable model view")
        if param.numel() == 0 or not torch.isfinite(param).all().item():
            raise ValueError("Bank tensors must be nonempty and finite")
    if len({p.device for p in params}) != 1:
        raise ValueError("All trainable bank tensors must use the same device")
    return params


def create_optimizer(parameters: Iterable[Any], config: Any, *, fallback_to_adamw: bool = False) -> Any:
    validate_optimizer(config)
    params = validate_bank(parameters)
    torch = importlib.import_module("torch")
    name = _get(config, "optimizer", "adamw")
    kwargs = dict(
        lr=float(_get(config, "lr")),
        betas=tuple(_get(config, "betas", (0.9, 0.999))),
        eps=float(_get(config, "eps", 1e-8)),
        weight_decay=float(_get(config, "weight_decay", 0.0)),
    )
    reason = None
    effective = name
    if name == "adamw8bit":
        try:
            if any(p.device.type != "cuda" for p in params) or not torch.cuda.is_available():
                raise OptimizerUnavailableError("AdamW8bit requires a CUDA device")
            bnb = importlib.import_module("bitsandbytes")
            optimizer = bnb.optim.AdamW8bit(params, min_8bit_size=4096, **kwargs)
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            reason = str(exc)
            if not fallback_to_adamw:
                raise OptimizerUnavailableError(
                    f"AdamW8bit is unavailable: {exc}. Install bitsandbytes with CUDA "
                    "or use the default --optimizer adamw."
                ) from exc
            effective = "adamw"
            optimizer = torch.optim.AdamW(params, **kwargs)
    elif name == "adamw":
        optimizer = torch.optim.AdamW(params, **kwargs)
    else:
        try:
            prodigy = importlib.import_module("prodigyopt")
        except (ImportError, OSError) as exc:
            raise OptimizerUnavailableError("Prodigy requires prodigyopt in the selected runtime") from exc
        optimizer = prodigy.Prodigy(params, safeguard_warmup=True, use_bias_correction=True, **kwargs)
    if effective == "adamw8bit":
        sizes = [p.numel() >= 4096 for p in params]
        precision = "mixed uint8/float32" if any(sizes) and not all(sizes) else "uint8" if all(sizes) else "float32 (small tensors)"
    else:
        precision = "float32"
    optimizer.dsci_info = OptimizerInfo(name, effective, precision, 4096 if effective == "adamw8bit" else None, reason)
    optimizer.kef_info = optimizer.dsci_info
    actual = [p for group in optimizer.param_groups for p in group["params"]]
    if len(actual) != len(params) or {id(p) for p in actual} != {id(p) for p in params}:
        raise RuntimeError("Optimizer parameter IDs differ from the intended concept bank")
    return optimizer


def optimizer_metrics(optimizer: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for index, group in enumerate(optimizer.param_groups):
        prefix = "" if index == 0 else f"group_{index}/"
        result[prefix + "base_lr"] = float(group["lr"])
        if "d" in group:
            result[prefix + "d"] = float(group["d"])
            result[prefix + "effective_step_scale"] = float(group["d"] * group["lr"])
    dtypes = {
        str(value.dtype)
        for state in optimizer.state.values()
        for key, value in state.items()
        if key in {"state1", "state2", "exp_avg", "exp_avg_sq"} and hasattr(value, "dtype")
    }
    if dtypes:
        result["optimizer_state_dtypes"] = sorted(dtypes)
    return result
