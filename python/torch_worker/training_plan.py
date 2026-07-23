from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TrainingCadence:
    progress_every_steps: int = 0
    eval_every_steps: int = 0
    checkpoint_every_steps: int = 0
    export_every_steps: int = 0

    def positive_intervals(self) -> list[int]:
        return [
            interval
            for interval in (
                self.progress_every_steps,
                self.eval_every_steps,
                self.checkpoint_every_steps,
                self.export_every_steps,
            )
            if interval > 0
        ]


def steps_per_epoch(sample_count: int, micro_batch_size: int) -> int:
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")
    return math.ceil(sample_count / micro_batch_size)


def target_steps(
    *,
    sample_count: int,
    micro_batch_size: int,
    epochs: int,
    max_optimizer_steps: int | None,
    additional_optimizer_steps: int | None,
    start_optimizer_step: int,
) -> int:
    if max_optimizer_steps is not None and additional_optimizer_steps is not None:
        raise ValueError(
            "max_optimizer_steps and additional_optimizer_steps are mutually exclusive"
        )
    if start_optimizer_step < 0:
        raise ValueError("start_optimizer_step must not be negative")
    if additional_optimizer_steps is not None:
        if additional_optimizer_steps < 1:
            raise ValueError("additional_optimizer_steps must be positive")
        return start_optimizer_step + additional_optimizer_steps
    if max_optimizer_steps is not None:
        if max_optimizer_steps < 1:
            raise ValueError("max_optimizer_steps must be positive")
        if max_optimizer_steps <= start_optimizer_step:
            raise ValueError(
                "max_optimizer_steps must be greater than start_optimizer_step"
            )
        return max_optimizer_steps
    if epochs < 1:
        raise ValueError("epochs must be positive")
    return start_optimizer_step + epochs * steps_per_epoch(sample_count, micro_batch_size)


def should_snapshot(step: int, interval: int, target_optimizer_steps: int) -> bool:
    if step == target_optimizer_steps:
        return False
    return interval > 0 and step % interval == 0


def should_snapshot_update(update_index: int, interval: int | None, total_updates: int) -> bool:
    if update_index == total_updates:
        return True
    return interval is not None and interval > 0 and update_index % interval == 0


def should_checkpoint_update(update_index: int, interval: int, total_updates: int) -> bool:
    if update_index == total_updates:
        return True
    return interval > 0 and update_index % interval == 0


def next_training_window_steps(
    current_step: int, target_optimizer_steps: int, *, intervals: list[int]
) -> int:
    return next_training_window_steps_for_cadence(
        current_step,
        target_optimizer_steps,
        cadence=TrainingCadence(
            progress_every_steps=intervals[0] if len(intervals) > 0 else 0,
            eval_every_steps=intervals[1] if len(intervals) > 1 else 0,
            checkpoint_every_steps=intervals[2] if len(intervals) > 2 else 0,
            export_every_steps=intervals[3] if len(intervals) > 3 else 0,
        ),
    )


def next_training_window_steps_for_cadence(
    current_step: int, target_optimizer_steps: int, *, cadence: TrainingCadence
) -> int:
    if current_step < 0:
        raise ValueError("current_step must not be negative")
    if target_optimizer_steps <= current_step:
        raise ValueError("target_optimizer_steps must be greater than current_step")
    next_step = target_optimizer_steps
    for interval in cadence.positive_intervals():
        candidate = ((current_step // interval) + 1) * interval
        if current_step < candidate < next_step:
            next_step = candidate
    return max(1, next_step - current_step)
