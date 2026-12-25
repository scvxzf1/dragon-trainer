"""Optimizer and loader setup steps used by TrainingBootstrap.

The caller supplies inspect, cpu_count and ceil at call time so replacements
on library.training.bootstrap remain visible without a reverse import.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("library.training.bootstrap")

__all__ = [
    "resolve_optimizer_params",
    "build_dataloader_kwargs",
    "prepare_initial_stage",
    "finalize_dataloaders",
]


def resolve_optimizer_params(args, network, *, inspect) -> tuple:
    """Dispatch the network's LR API once and normalize its return value."""
    support_multiple_lrs = hasattr(
        network, "prepare_optimizer_params_with_multiple_te_lrs"
    )
    if support_multiple_lrs:
        text_encoder_lr = args.text_encoder_lr
    else:
        if (
            args.text_encoder_lr is None
            or isinstance(args.text_encoder_lr, float)
            or isinstance(args.text_encoder_lr, int)
        ):
            text_encoder_lr = args.text_encoder_lr
        else:
            text_encoder_lr = (
                None if len(args.text_encoder_lr) == 0 else args.text_encoder_lr[0]
            )
    if support_multiple_lrs:
        results = network.prepare_optimizer_params_with_multiple_te_lrs(
            text_encoder_lr, args.unet_lr, args.learning_rate
        )
    else:
        prepare_optimizer_params = network.prepare_optimizer_params
        signature = inspect.signature(prepare_optimizer_params)
        positional = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        accepts_varargs = any(
            parameter.kind is inspect.Parameter.VAR_POSITIONAL
            for parameter in signature.parameters.values()
        )
        if not accepts_varargs and len(positional) <= 2:
            # A few legacy network modules still expose the two-LR API.
            results = prepare_optimizer_params(text_encoder_lr, args.unet_lr)
        else:
            # Do not catch TypeError here: an implementation bug inside
            # the method must reach the caller instead of being retried
            # through a different API shape.
            results = prepare_optimizer_params(
                text_encoder_lr, args.unet_lr, args.learning_rate
            )
    if isinstance(results, tuple):
        trainable_params = results[0]
        lr_descriptions = results[1]
    else:
        trainable_params = results
        lr_descriptions = None
    return trainable_params, text_encoder_lr, lr_descriptions


def build_dataloader_kwargs(args, train_dataset_group, collator, *, cpu_count) -> dict:
    """Resolve shared train/validation loader options and record the batch plan."""
    n_workers = min(args.max_data_loader_n_workers, cpu_count())
    persistent_workers = args.persistent_data_loader_workers and n_workers > 0

    # The per-device batch size is a *config* value (dataset blueprint
    # ``batch_size`` / ``--train_batch_size``); the loader wrapper stays 1
    # because one dataset item already is one batch. Both numbers are resolved
    # and validated here instead of being implied by a literal (t3 F-T3-7).
    from library.training.dataloader_batch import resolve_loader_batch

    batch_plan = resolve_loader_batch(args, train_dataset_group)
    args._dataloader_batch_plan = batch_plan.as_dict()
    dataloader_kwargs = {
        "batch_size": batch_plan.loader_batch_size,
        "collate_fn": collator,
        "num_workers": n_workers,
        "persistent_workers": persistent_workers,
        "pin_memory": args.dataloader_pin_memory,
    }
    if n_workers > 0:
        dataloader_kwargs["prefetch_factor"] = args.dataloader_prefetch_factor
    return dataloader_kwargs


def prepare_initial_stage(args, accelerator, train_dataset_group) -> int:
    # Curriculum: retain the full dataset's epoch budget, then pin the
    # first stage before constructing the loader that training consumes.
    from library.training.stage_schedule import (
        active_subset_indices_for_step,
        apply_active_subsets_to_dataset,
        full_dataset_updates_per_epoch,
        parse_stage_specs,
        snapshot_full_image_data,
        stage_schedule_enabled,
        stage_target_count,
        validate_stage_specs,
    )

    stage_updates_per_epoch = 0
    if stage_schedule_enabled(args):
        stages = parse_stage_specs(getattr(args, "stage_schedule", None))
        subset_count = stage_target_count(args, train_dataset_group)
        problems = validate_stage_specs(stages, subset_count=subset_count)
        if problems:
            raise ValueError(
                "stage_schedule invalid: " + "; ".join(problems)
            )
        # Snapshot the full multi-subset map BEFORE the first stage filter.
        # Filtering first would freeze stage-0 as the only recoverable set.
        snapshot_full_image_data(train_dataset_group, force=True)
        stage_updates_per_epoch = full_dataset_updates_per_epoch(
            len(train_dataset_group),
            num_processes=accelerator.num_processes,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
        )
        args._stage_num_update_steps_per_epoch = stage_updates_per_epoch
        active0 = active_subset_indices_for_step(args, 0)
        if not apply_active_subsets_to_dataset(train_dataset_group, active0):
            raise ValueError(
                f"stage_schedule stage 0 produced an empty dataset "
                f"(subset_index={sorted(active0 or [])})"
            )
    return stage_updates_per_epoch


def finalize_dataloaders(
    args,
    accelerator,
    train_dataset_group,
    train_dataloader,
    dataloader_kwargs,
    *,
    stage_updates_per_epoch,
    ceil,
) -> None:
    """Set the step budget and retain loader state for resume and stage switches."""
    if args.max_train_epochs is not None:
        updates_per_epoch = stage_updates_per_epoch or ceil(
            len(train_dataloader)
            / accelerator.num_processes
            / args.gradient_accumulation_steps
        )
        args.max_train_steps = args.max_train_epochs * updates_per_epoch
        accelerator.print(
            f"override steps. steps for {args.max_train_epochs} epochs is"
        )
        if stage_updates_per_epoch:
            accelerator.print(
                "[stage] full staged dataset budget: "
                f"{stage_updates_per_epoch} updates/epoch, "
                f"{args.max_train_steps} total updates"
            )

    train_dataset_group.set_max_train_steps(args.max_train_steps)
    if getattr(args, "adaptive_oom_retry_resume", False):
        from library.training.adaptive_runtime.resume_identity import attach_data_identity
        attach_data_identity(train_dataloader, config=getattr(args, "_adaptive_data_config", {}))
    # Stash for loop-time stage switches (DataLoader rebuild).
    args._stage_dataloader_kwargs = {
        k: v for k, v in dataloader_kwargs.items() if k != "persistent_workers"
    }
    args._stage_train_dataset_group = train_dataset_group
