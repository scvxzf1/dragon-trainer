"""CPU-only checks for PP checkpoint format selection and snapshot binding."""

from types import SimpleNamespace

import pytest

from library.training.pp.checkpoint_state import (
    capture_stage_snapshot,
    checkpoint_format_for_family,
)


def _runtime(family):
    return SimpleNamespace(
        topology=lambda: {"family": family},
        stage_module=SimpleNamespace(adapter_modules=(), trainable_parameters=tuple),
        optimizer=SimpleNamespace(state_dict=dict),
    )


@pytest.mark.parametrize(
    ("family", "expected"),
    [
        ("anima", "anima-pp-stage-checkpoint"),
        ("krea2_raw", "krea2-pp-stage-checkpoint"),
        ("moss_image", "moss-image-pp-stage-checkpoint"),
        (None, "anima-pp-stage-checkpoint"),
    ],
)
def test_snapshot_format_matches_family(family, expected):
    assert checkpoint_format_for_family(family) == expected
    snapshot = capture_stage_snapshot(_runtime(family), step=1)
    assert snapshot.format_name == expected
    assert snapshot.as_payload()["format"] == expected


def test_unknown_family_rejected_by_lookup_and_snapshot():
    message = "Unsupported PP checkpoint family: 'unknown'"
    with pytest.raises(ValueError, match=message):
        checkpoint_format_for_family("unknown")
    with pytest.raises(ValueError, match=message):
        capture_stage_snapshot(_runtime("unknown"), step=1)
