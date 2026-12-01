"""Web-layer contract coverage for the explicit PP seed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from library.training.pp.errors import PipelineParallelError
from library.training.pp.trainer_admission import require_explicit_pipeline_seed
from web.services.training import resume_pipeline_gate as gate
from web.services.training.distributed_inputs import apply_diagnosis_overrides


@pytest.fixture
def resume_prerequisites(monkeypatch) -> None:
    monkeypatch.setattr(gate, "normalize_gpu_whitelist", lambda value: [1, 2])
    monkeypatch.setattr(gate, "ensure_gpu_whitelist_authorized", lambda selection: None)
    monkeypatch.setattr(
        gate, "resolve_training_world_size_for_gpu_selection", lambda selection: 2,
    )
    monkeypatch.setattr(
        gate,
        "check_training_compat",
        lambda config, world_size=None: SimpleNamespace(errors=[]),
    )


def _write_pp_config(tmp_path, extra_lines: list[str] | None = None):
    path = tmp_path / "pp-resume.toml"
    lines = ['model_family = "anima"', "pipeline_parallel = true"]
    path.write_text("\n".join([*lines, *(extra_lines or [])]) + "\n", encoding="utf-8")
    return path


def test_resume_gate_rejects_a_missing_seed(tmp_path, resume_prerequisites) -> None:
    path = _write_pp_config(tmp_path)
    with pytest.raises(ValueError, match="必须显式提供.*整数 seed"):
        gate.ensure_resume_pipeline_compatible(str(path), gpu_whitelist=[1, 2])


def test_resume_gate_rejects_a_none_seed(
    tmp_path, resume_prerequisites, monkeypatch,
) -> None:
    path = _write_pp_config(tmp_path)
    monkeypatch.setattr(
        gate.toml,
        "loads",
        lambda text: {"model_family": "anima", "pipeline_parallel": True, "seed": None},
    )
    with pytest.raises(ValueError, match="必须显式提供.*整数 seed"):
        gate.ensure_resume_pipeline_compatible(str(path), gpu_whitelist=[1, 2])


@pytest.mark.parametrize(
    "seed_line",
    ["seed = true", 'seed = "42"', "seed = -1", "seed = 4294967296"],
)
def test_resume_gate_rejects_non_integer_seeds(
    tmp_path, resume_prerequisites, seed_line,
) -> None:
    path = _write_pp_config(tmp_path, [seed_line])
    with pytest.raises(ValueError, match="必须显式提供.*整数 seed"):
        gate.ensure_resume_pipeline_compatible(str(path), gpu_whitelist=[1, 2])


def test_resume_gate_accepts_an_integer_seed_including_zero(
    tmp_path, resume_prerequisites,
) -> None:
    path = _write_pp_config(tmp_path, ["seed = 0"])
    gate.ensure_resume_pipeline_compatible(str(path), gpu_whitelist=[1, 2])


def test_diagnosis_overrides_accept_seed_and_still_reject_unknown_keys() -> None:
    merged = apply_diagnosis_overrides({"seed": 1}, {"seed": 42})
    assert merged["seed"] == 42

    with pytest.raises(ValueError, match="Unsupported diagnosis overrides"):
        apply_diagnosis_overrides({}, {"seed_typo": 42})


@pytest.mark.parametrize("seed", [None, True, "42", 1.0, -1, 2**32])
def test_trainer_admission_rejects_a_non_explicit_seed(seed) -> None:
    with pytest.raises(PipelineParallelError) as excinfo:
        require_explicit_pipeline_seed({"seed": seed})
    assert excinfo.value.code == "pp_config_invalid"


@pytest.mark.parametrize("seed", [0, 42, 2**32 - 1])
def test_trainer_admission_accepts_an_explicit_seed_in_range(seed) -> None:
    require_explicit_pipeline_seed({"seed": seed})
