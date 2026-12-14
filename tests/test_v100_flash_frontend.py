from pathlib import Path
import tomllib

import pytest


DOMAIN_DIR = (
    Path(__file__).resolve().parents[1]
    / "web"
    / "frontend-next"
    / "src"
    / "features"
    / "training-config"
    / "domain"
)


def _read_domain(relative: str) -> str:
    return (DOMAIN_DIR / relative).read_text(encoding="utf-8")


def test_v100_flash_fields_are_exposed_in_frontend_catalog() -> None:
    labels_options = _read_domain("labels-options.js")
    field_catalog = _read_domain("config-field-catalog.js")
    help_resources = _read_domain("help/resources.js")
    help_summary = _read_domain("field-help-summary.js")

    assert "v100_flash_stability: 'V100 Flash 诊断模式'" in labels_options
    assert "debug_finite_checks: '有限值快速失败'" in labels_options
    assert "v100_flash_stability: ['off', 'hybrid', 'safe']" in labels_options
    assert "'attn_mode'," in field_catalog
    assert "'v100_flash_stability'," in field_catalog
    assert "'compile_dynamic_seq'," in field_catalog
    assert "'compile_seq_bands'," in field_catalog
    assert "'debug_finite_checks'," in field_catalog
    assert "v100_flash_stability: {" in help_resources
    assert "debug_finite_checks: {" in help_resources
    assert '"v100_flash_stability":' in help_summary
    assert '"debug_finite_checks":' in help_summary


@pytest.mark.parametrize("relative", [
    "configs/base.toml",
    "configs/methods/krea2_lora.toml",
    "configs/methods/z_image_lora.toml",
])
def test_production_attention_defaults_match_frontend_help(relative: str) -> None:
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / relative).read_text(encoding="utf-8"))
    assert config["attn_mode"] == "flash"
    help_resources = _read_domain("help/resources.js")
    attention_help = help_resources.split("  attn_mode: {", 1)[1].split(
        "  v100_flash_stability: {", 1
    )[0]
    assert "flash" in attention_help
    assert "torch" in attention_help
    assert "V100" in attention_help
