"""Guard against drift between MODEL_FAMILY_REGISTRY and frontend snapshot."""

from __future__ import annotations

from scripts import generate_model_family_snapshot as gen


def test_frontend_model_family_snapshot_is_fresh() -> None:
    assert gen.OUTPUT_PATH.is_file(), (
        "Run: .venv/bin/python scripts/generate_model_family_snapshot.py"
    )
    assert gen.OUTPUT_PATH.read_text(encoding="utf-8") == gen.render_snapshot()
