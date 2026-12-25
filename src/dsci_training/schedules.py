"""Deterministic learning rates for the *upcoming* optimizer update.

This module intentionally has no torch dependency. The two-phase one-cycle
recipe preserves Qwen's native PyTorch OneCycleLR settings and beta1 cycling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping


def _get(config: Any, name: str, default: Any = None) -> Any:
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


@dataclass(frozen=True)
class ScheduleSpec:
    name: str
    base_lr: float
    total_updates: int
    warmup_steps: int = 0
    end_ratio: float = 0.0
    pct_start: float = 0.3
    div_factor: float = 10.0
    final_div_factor: float = 100.0
    cycle_momentum: bool = True
    base_momentum: float = 0.85
    max_momentum: float = 0.95

    def __post_init__(self) -> None:
        if self.name not in {"constant", "linear", "cosine", "one-cycle"}:
            raise ValueError(f"Unknown LR schedule: {self.name!r}")
        if not math.isfinite(self.base_lr) or self.base_lr <= 0:
            raise ValueError("Learning rate must be positive and finite")
        if isinstance(self.total_updates, bool) or not isinstance(self.total_updates, int) or self.total_updates < 1:
            raise ValueError("total_updates must be a positive integer")
        if isinstance(self.warmup_steps, bool) or not isinstance(self.warmup_steps, int) or not 0 <= self.warmup_steps < self.total_updates:
            raise ValueError("warmup_steps must be an integer in [0, total_updates)")
        if not math.isfinite(self.end_ratio) or not 0 <= self.end_ratio <= 1:
            raise ValueError("end_ratio must be finite and between zero and one")
        if self.name in {"linear", "cosine"} and self.warmup_steps and self.total_updates - self.warmup_steps < 2:
            raise ValueError("Decay schedules require at least two post-warmup updates")
        if self.name == "one-cycle":
            if self.warmup_steps:
                raise ValueError("one-cycle owns its warmup phase; warmup_steps must be zero")
            if not math.isfinite(self.pct_start) or not 0 < self.pct_start < 1:
                raise ValueError("one-cycle pct_start must be between zero and one")
            if any(not math.isfinite(x) or x <= 0 for x in (self.div_factor, self.final_div_factor)):
                raise ValueError("one-cycle division factors must be positive and finite")
            if not 0 <= self.base_momentum <= self.max_momentum < 1:
                raise ValueError("one-cycle momenta must satisfy 0 <= base <= max < 1")
            if self.total_updates > 1 and self.pct_start * self.total_updates == 1:
                raise ValueError("one-cycle warmup phase has zero duration; change pct_start or steps")

    @classmethod
    def from_config(cls, config: Any) -> ScheduleSpec:
        raw_lr = _get(config, "lr")
        if raw_lr is None:
            raise ValueError("Resolve the optimizer-specific learning rate before building its schedule")
        spec = cls(
            name=_get(config, "schedule", "constant"),
            base_lr=float(raw_lr),
            total_updates=_get(config, "steps"),
            warmup_steps=_get(config, "warmup_steps", 0),
            end_ratio=float(_get(config, "lr_end_ratio", 0.0) or 0.0),
            pct_start=float(_get(config, "one_cycle_pct_start", 0.3)),
            div_factor=float(_get(config, "one_cycle_div_factor", 10.0)),
            final_div_factor=float(_get(config, "one_cycle_final_div_factor", 100.0)),
            cycle_momentum=bool(_get(config, "one_cycle_cycle_momentum", True)),
            base_momentum=float(_get(config, "one_cycle_base_momentum", 0.85)),
            max_momentum=float(_get(config, "one_cycle_max_momentum", 0.95)),
        )
        if _get(config, "optimizer", "adamw8bit") == "prodigy" and spec.name == "one-cycle":
            raise ValueError("Prodigy supports constant, linear, and cosine schedules; one-cycle is unsupported")
        return spec

    def _cycle_progress(self, update: int) -> tuple[bool, float]:
        boundary = self.pct_start * self.total_updates - 1
        if update <= boundary:
            return True, update / boundary
        return False, (update - boundary) / (self.total_updates - 1 - boundary)

    def lr_at(self, update: int) -> float:
        if isinstance(update, bool) or not isinstance(update, int) or not 0 <= update < self.total_updates:
            raise ValueError(f"Update must be in [0, {self.total_updates}); got {update!r}")
        if self.total_updates == 1:
            return self.base_lr
        if self.name == "one-cycle":
            rising, progress = self._cycle_progress(update)
            initial = self.base_lr / self.div_factor
            start, end = (initial, self.base_lr) if rising else (self.base_lr, initial / self.final_div_factor)
            return end + (start - end) * (1 + math.cos(math.pi * progress)) / 2
        if update < self.warmup_steps:
            return self.base_lr * (update + 1) / self.warmup_steps
        if self.name == "constant":
            return self.base_lr
        remaining = self.total_updates - self.warmup_steps
        progress = (update - self.warmup_steps) / (remaining - 1) if remaining > 1 else 0
        decay = 1 - progress if self.name == "linear" else (1 + math.cos(math.pi * progress)) / 2
        return self.base_lr * (self.end_ratio + (1 - self.end_ratio) * decay)

    def momentum_at(self, update: int) -> float | None:
        self.lr_at(update)  # Validate the index through the same contract.
        if self.name != "one-cycle" or not self.cycle_momentum:
            return None
        if self.total_updates == 1:
            return self.max_momentum
        rising, progress = self._cycle_progress(update)
        start, end = (self.max_momentum, self.base_momentum) if rising else (self.base_momentum, self.max_momentum)
        return end + (start - end) * (1 + math.cos(math.pi * progress)) / 2


class UpdateSchedule:
    """Serializable cursor; apply before step(), then advance after success."""

    def __init__(self, spec: ScheduleSpec, optimizer: Any = None) -> None:
        self.spec = spec
        self.optimizer = optimizer
        self.next_update = 0

    def apply(self, optimizer: Any = None) -> float:
        optimizer = self.optimizer if optimizer is None else optimizer
        lr = self.spec.lr_at(self.next_update)
        if optimizer is not None:
            momentum = self.spec.momentum_at(self.next_update)
            for group in optimizer.param_groups:
                group["lr"] = lr
                if momentum is not None:
                    if "betas" in group:
                        group["betas"] = (momentum, group["betas"][1])
                    elif "momentum" in group:
                        group["momentum"] = momentum
                    else:
                        raise ValueError("one-cycle momentum requires optimizer betas or momentum")
        return lr

    def advance(self) -> None:
        if self.next_update >= self.spec.total_updates:
            raise ValueError("Schedule is already complete")
        self.next_update += 1

    def state_dict(self) -> dict[str, Any]:
        return {"schema_version": 1, "spec": asdict(self.spec), "next_update": self.next_update}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("schema_version") != 1 or state.get("spec") != asdict(self.spec):
            raise ValueError("Resume schedule differs from the original run, including its fixed total horizon")
        update = state.get("next_update")
        if isinstance(update, bool) or not isinstance(update, int) or not 0 <= update <= self.spec.total_updates:
            raise ValueError("Invalid checkpoint schedule cursor")
        self.next_update = update


def create_schedule(config: Any, optimizer: Any = None) -> UpdateSchedule:
    return UpdateSchedule(ScheduleSpec.from_config(config), optimizer)


create_scheduler = create_schedule
