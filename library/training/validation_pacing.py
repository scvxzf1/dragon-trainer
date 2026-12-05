"""Validation trigger guards and a warning for one-update epochs."""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def step_validation_due(args, global_step: int) -> bool:
    """Return whether step validation is due; non-positive intervals disable it."""
    every = getattr(args, "validate_every_n_steps", None)
    if every is None:
        return False
    every = int(every)
    return every > 0 and int(global_step) % every == 0


def epoch_validation_due(args, epoch: int) -> bool:
    """Return whether epoch validation is due; unset/non-positive means each epoch."""
    every = getattr(args, "validate_every_n_epochs", None)
    if every is None or int(every) <= 0:
        return True
    return (int(epoch) + 1) % int(every) == 0


def normalize_validation_pacing_args(args) -> list[str]:
    """Normalize non-positive validation intervals to None and log the behavior."""
    messages = []
    values = (
        ("validate_every_n_steps", "step-based validation will be disabled"),
        ("validate_every_n_epochs", "validation will run every epoch"),
    )
    for name, behavior in values:
        value = getattr(args, name, None)
        if value is not None and int(value) <= 0:
            message = f"{name} is less than or equal to 0, so {behavior}"
            logger.warning(message)
            messages.append(message)
            setattr(args, name, None)
    return messages


def single_sample_epoch_warning(
    *,
    updates_per_epoch: int,
    validation_enabled: bool,
    sampling_every_epoch: bool,
    train_images: int | None = None,
) -> str:
    """Describe epoch-level work that will run after each optimizer update."""
    try:
        updates = int(updates_per_epoch or 0)
    except (TypeError, ValueError):
        return ""
    if updates != 1 or not (validation_enabled or sampling_every_epoch):
        return ""
    work = " and ".join(
        label
        for active, label in (
            (validation_enabled, "validation"),
            (sampling_every_epoch, "sample generation"),
        )
        if active
    )
    images = f" ({int(train_images)} image(s) x num_repeats)" if train_images else ""
    return (
        f"steps per epoch is {updates}{images}, so every optimizer step ends an epoch "
        f"and epoch-level {work} runs on every step. Increase num_repeats or add images, "
        "or increase the corresponding epoch interval. Training continues unchanged; "
        "your configuration is not modified."
    )
