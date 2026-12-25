"""One optimizer-update loop shared by every backend lifecycle.

Backends own data sampling and model-specific loss construction. The loop owns
all mutable optimizer mechanics and keeps a backend context open through
``backward`` so temporary route patches/offload state remain valid.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Callable


def run_optimizer_loop(
    *,
    steps: range,
    accumulation: int,
    optimizer: Any,
    parameters: list[Any],
    frozen_parameters: list[Any],
    next_batch: Callable[[], Any],
    loss: Callable[[Any, Any], Any],
    context: Callable[[Any], Any] | None = None,
    generator: Any = None,
    max_grad_norm: float = 1.0,
    on_update: Callable[[int, float, float, Any], Any] | None = None,
    should_checkpoint: Callable[[int], bool] | None = None,
    checkpoint: Callable[[int], Any] | None = None,
    require_nonzero_grad: bool = False,
    scaler: Any = None,
    before_update: Callable[[int], Any] | None = None,
    after_backward: Callable[[Any], Any] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> None:
    """Run updates and invoke backend hooks at committed boundaries.

    ``context(batch)`` returns a context manager for the model-specific forward.
    It remains entered until after the scaled loss backward call. ``loss`` must
    return a differentiable scalar tensor.
    """
    if type(accumulation) is not int or accumulation < 1:
        raise ValueError("accumulation must be a positive integer")
    if not parameters:
        raise ValueError("optimizer loop requires trainable parameters")
    import torch

    for step in steps:
        if cancelled is not None and cancelled():
            break
        if before_update is not None:
            before_update(step)
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(accumulation):
            batch = next_batch()
            manager = context(batch) if context is not None else nullcontext()
            with manager:
                value = loss(batch, generator)
                if not isinstance(value, torch.Tensor) or value.numel() != 1 or not value.requires_grad:
                    raise ValueError("Backend loss must be a differentiable scalar tensor")
                if not torch.isfinite(value).all().item():
                    raise FloatingPointError(f"Nonfinite loss before optimizer update {step}")
                total_loss += float(value.detach().item()) / accumulation
                scaled_loss = value / accumulation
                (scaler.scale(scaled_loss) if scaler is not None else scaled_loss).backward()
            if after_backward is not None:
                after_backward(batch)
        if scaler is not None:
            scaler.unscale_(optimizer)
        for parameter in parameters:
            if parameter.grad is None:
                raise RuntimeError("No gradient reaches a trainable backend parameter")
            if not torch.isfinite(parameter.grad).all().item():
                raise FloatingPointError(f"Nonfinite gradient at optimizer update {step}")
        if require_nonzero_grad and parameters[0].grad.norm().item() <= 0:
            raise RuntimeError("Missing, zero or nonfinite concept gradient")
        if any(parameter.grad is not None or parameter.requires_grad for parameter in frozen_parameters):
            raise RuntimeError("Frozen model invariant violated")
        gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
            scaler.update()
        if any(parameter.dtype != torch.float32 or not torch.isfinite(parameter).all().item() for parameter in parameters):
            raise FloatingPointError("Optimizer produced a nonfinite or non-FP32 trainable bank")
        if on_update is not None:
            on_update(step, total_loss, float(gradient_norm.item()), generator)
        if should_checkpoint is not None and should_checkpoint(step):
            if checkpoint is None:
                raise ValueError("A checkpoint hook is required when should_checkpoint selects an update")
            checkpoint(step)
