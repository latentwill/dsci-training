from __future__ import annotations

import math

import pytest

from dsci_training.schedules import ScheduleSpec, UpdateSchedule


def test_linear_and_cosine_endpoints_follow_update_contract() -> None:
    linear = ScheduleSpec("linear", 1.0, 5, end_ratio=0.2)
    assert [linear.lr_at(update) for update in range(5)] == pytest.approx([1.0, 0.8, 0.6, 0.4, 0.2])
    cosine = ScheduleSpec("cosine", 1.0, 3)
    assert cosine.lr_at(0) == 1.0
    assert cosine.lr_at(2) == 0.0


def test_warmup_is_applied_to_upcoming_updates() -> None:
    schedule = ScheduleSpec("linear", 1.0, 5, warmup_steps=2)
    assert [schedule.lr_at(update) for update in range(5)] == [0.5, 1.0, 1.0, 0.5, 0.0]


def test_qwen_one_cycle_preserves_native_boundaries_and_momentum() -> None:
    schedule = ScheduleSpec("one-cycle", 0.1, 10)
    assert math.isclose(schedule.lr_at(0), 0.01)
    assert math.isclose(schedule.lr_at(9), 0.0001)
    assert math.isclose(schedule.momentum_at(0), 0.95)
    assert math.isclose(schedule.momentum_at(9), 0.95)


def test_cursor_resume_rejects_a_changed_horizon() -> None:
    original = UpdateSchedule(ScheduleSpec("cosine", 0.01, 5))
    original.apply()
    original.advance()
    restored = UpdateSchedule(ScheduleSpec("cosine", 0.01, 5))
    restored.load_state_dict(original.state_dict())
    assert restored.next_update == 1
    with pytest.raises(ValueError, match="original run"):
        UpdateSchedule(ScheduleSpec("cosine", 0.01, 6)).load_state_dict(original.state_dict())


@pytest.mark.parametrize("name", ["linear", "cosine"])
def test_decay_with_warmup_needs_two_decay_updates(name: str) -> None:
    with pytest.raises(ValueError, match="two post-warmup"):
        ScheduleSpec(name, 0.1, 2, warmup_steps=1)
