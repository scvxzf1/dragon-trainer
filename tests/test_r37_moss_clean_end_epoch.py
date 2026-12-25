"""CPU-only checks for the standalone MOSS Clean-end schedule."""

from dataclasses import FrozenInstanceError, replace

import pytest

from library.models.moss_image.sigma_schedule import (
    CleanEndScheduleConfig,
    CleanEndScheduleState,
    clean_end_sigma_bias,
    resolve_clean_end_phase,
)

CONFIG = CleanEndScheduleConfig()
SCHEDULE = {"total_steps": 630, "steps_per_epoch": 100, "config": CONFIG}


@pytest.mark.parametrize(("step", "phase"), [
    (0, "structure"), (19, "structure"), (20, "ramp"), (49, "ramp"),
    (50, "detail"), (159, "detail"), (160, "cool"), (199, "cool"), (200, "structure"),
])
def test_cycle_boundaries(step, phase):
    assert CONFIG.cycle_epochs == 2
    assert resolve_clean_end_phase(step, **SCHEDULE).phase == phase


def test_cosine_and_periodicity_including_partial_last_cycle():
    assert clean_end_sigma_bias(20, **SCHEDULE) == 0.12
    assert clean_end_sigma_bias(30, **SCHEDULE) == pytest.approx(0.185)
    assert clean_end_sigma_bias(50, **SCHEDULE) == 0.38
    assert clean_end_sigma_bias(160, **SCHEDULE) == 0.38
    assert clean_end_sigma_bias(180, **SCHEDULE) == pytest.approx(0.25)
    assert clean_end_sigma_bias(200, **SCHEDULE) == 0.12
    values = [clean_end_sigma_bias(i, **SCHEDULE, adaptive_bias=-0.03) for i in range(630)]
    assert values[:200] == values[200:400] == values[400:600]
    assert values[:30] == values[600:]
    phase = resolve_clean_end_phase(629, **SCHEDULE)
    assert (phase.cycle_step, phase.cycle_steps) == (29, 200)
    assert phase.cycle_progress == 29 / 200
    assert phase.global_progress == 629 / 630


@pytest.mark.parametrize(("total", "ramp", "detail", "cool"), [(100, 15, 35, 90), (200, 60, 110, 180)])
def test_zero_epochs_preserves_short_and_regular_single_curve(total, ramp, detail, cool):
    schedule = {"total_steps": total, "steps_per_epoch": 10, "config": replace(CONFIG, cycle_epochs=0)}
    for step, name in [
        (ramp - 1, "structure"), (ramp, "ramp"), (detail - 1, "ramp"),
        (detail, "detail"), (cool - 1, "detail"), (cool, "cool"), (total, "cool"),
    ]:
        phase = resolve_clean_end_phase(step, **schedule)
        assert phase.phase == name
        assert phase.cycle_progress == phase.global_progress == step / total
    assert clean_end_sigma_bias((ramp + detail) // 2, **schedule) == pytest.approx(0.25)
    assert clean_end_sigma_bias(total, **schedule) == pytest.approx(0.28)
    if total == 200:
        assert clean_end_sigma_bias(132, **schedule) == 0.15


def test_breathe_window_uses_cycle_steps_and_resets_each_cycle():
    # Detail starts at 50. Last 8 steps of each 30-step period breathe.
    active = [i for i in range(400) if resolve_clean_end_phase(i, **SCHEDULE).breathe_active]
    assert active == [i for start in (72, 102, 132, 272, 302, 332) for i in range(start, start + 8)]
    assert clean_end_sigma_bias(72, **SCHEDULE) == 0.15
    disabled = dict(SCHEDULE, config=replace(CONFIG, breathe_enabled=False))
    assert clean_end_sigma_bias(72, **disabled) == 0.38
    bounded = dict(SCHEDULE, config=replace(CONFIG, clean_end_min=0.20))
    assert clean_end_sigma_bias(72, **bounded, adaptive_bias=0.05) == 0.25


def test_odd_cycle_breathe_uses_truncated_detail_offset():
    config = CleanEndScheduleConfig(cycle_epochs=3, clean_end_min=0.11, clean_end_max=0.48)
    schedule = {"total_steps": 400, "steps_per_epoch": 67, "config": config}
    # Cycle 2 starts at 201. Detail starts at local step 51, but its offset uses floor(201 / 4).
    active = [i for i in range(271, 283) if resolve_clean_end_phase(i, **schedule).breathe_active]
    assert active == list(range(273, 281))


@pytest.mark.parametrize(("total", "batch", "active"), [
    (149, 1, False), (150, 1, True), (100, 11, False), (100, 12, True),
])
def test_breathe_gate_uses_global_steps_or_exposures(total, batch, active):
    schedule = {"total_steps": total, "steps_per_epoch": 50, "config": replace(CONFIG, effective_batch=batch)}
    assert not resolve_clean_end_phase(40, **schedule).breathe_active
    assert resolve_clean_end_phase(41, **schedule).breathe_active is active
    assert not resolve_clean_end_phase(45, **schedule).breathe_active


@pytest.mark.parametrize(("step", "bias", "target"), [
    (19, 0.05, 0.12), (20, 0.05, 0.17), (35, 1.0, 0.33), (35, -1.0, 0.17),
    (50, 0.05, 0.38), (72, -0.08, 0.12), (159, -0.05, 0.33),
    (160, -0.05, 0.38), (180, 0.05, 0.25), (220, 0.05, 0.17),
])
def test_adaptive_bias_only_affects_ramp_and_detail(step, bias, target):
    assert clean_end_sigma_bias(step, **SCHEDULE, adaptive_bias=bias) == pytest.approx(target)


def test_resume_mid_breathe_matches_every_remaining_step():
    original = CleanEndScheduleState(**SCHEDULE, adaptive_bias=-0.03)
    for _ in range(75):
        original.next_bias()
    snapshot = original.state_dict()
    expected = [original.next_bias() for _ in range(630 - 75)]
    resumed = CleanEndScheduleState(**SCHEDULE)
    resumed.load_state_dict(snapshot)
    assert resumed.step == 75
    assert resumed.state_dict() == snapshot
    assert [resumed.next_bias() for _ in expected] == expected
    assert resumed.state_dict() == original.state_dict()
    with pytest.raises(StopIteration, match="exhausted"):
        resumed.next_bias()


@pytest.mark.parametrize(("change", "reason"), [
    ({"total_steps": 631}, "mismatch"), ({"steps_per_epoch": 50}, "mismatch"),
    ({"step": 631}, "step must"), ({"step": True}, "step must"),
    ({"adaptive_bias": float("nan")}, "adaptive_bias"),
    ({"unknown": 0}, "state fields"), ({"config": {}}, "config fields"),
])
def test_reject_invalid_or_incompatible_checkpoint_without_mutation(change, reason):
    state = CleanEndScheduleState(**SCHEDULE, step=80, adaptive_bias=0.03)
    before = state.state_dict()
    with pytest.raises(ValueError, match=reason):
        state.load_state_dict({**before, "step": 3, **change})
    assert state.state_dict() == before


def test_snapshot_is_detached_and_changed_config_is_rejected():
    state = CleanEndScheduleState(**SCHEDULE)
    snapshot = state.state_dict()
    snapshot["config"]["cycle_epochs"] = 1
    assert state.config.cycle_epochs == 2
    with pytest.raises(ValueError, match="mismatch"):
        state.load_state_dict(snapshot)
    with pytest.raises(FrozenInstanceError, match="cycle_epochs"):
        state.config.cycle_epochs = 1


def test_tensor_cursor_is_rejected_before_exhaustion_check():
    import torch

    state = CleanEndScheduleState(total_steps=1, steps_per_epoch=1)
    state.step = torch.tensor(1, dtype=torch.int64, device="cpu")
    with pytest.raises(ValueError, match="step must"):
        state.next_bias()


def test_clamp_share_rejects_nan_instead_of_returning_the_floor():
    with pytest.raises(ValueError, match="share must be a finite number"):
        CONFIG.clamp_share(float("nan"))


@pytest.mark.parametrize("change", [
    {"cycle_epochs": -1}, {"cycle_epochs": 101}, {"cycle_epochs": True}, {"cycle_epochs": 1.5},
    {"clean_end_min": 0.10}, {"clean_end_max": 0.49}, {"clean_end_min": 0.45, "clean_end_max": 0.4},
    {"clean_end_min": float("nan")}, {"clean_end_max": float("inf")}, {"clean_end_max": "0.5"},
    {"effective_batch": 0}, {"effective_batch": float("inf")}, {"breathe_enabled": 1},
])
def test_invalid_config(change):
    with pytest.raises(ValueError, match=next(iter(change))):
        CleanEndScheduleConfig(**change)


@pytest.mark.parametrize("change", [
    {"step": -1}, {"step": 631}, {"step": 0.5}, {"total_steps": 0}, {"steps_per_epoch": -1},
    {"steps_per_epoch": False}, {"config": None}, {"adaptive_bias": float("nan")}, {"adaptive_bias": float("inf")},
])
def test_invalid_step_arguments_even_outside_adaptive_phases(change):
    with pytest.raises(TypeError if "config" in change else ValueError, match=next(iter(change))):
        clean_end_sigma_bias(**{**SCHEDULE, "step": 0, **change})
