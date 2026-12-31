"""CPU contracts for Jetfire dX options and pre-Ampere backward selection."""

import os
import tomllib

import pytest
import tomlkit
from torch import nn

from library.config import schema
from library.config.io import _render_merged_toml, load_method_preset, read_config_from_file
from library.quantization.jetfire_adaptive_policy import DeviceProfile, GemmRequest, decide_dispatch
from library.quantization.training import qtip_training_errors
from library.training.bootstrap import TrainingBootstrap
from library.training.cli_args import setup_parser
from library.training.cli_entry import build_network_extras
from library.training.compat_matrix import check_training_compat
from library.training.metadata import finalize_metadata, update_anima_metadata
from library.training.vram_planner import plan_vram_profiles

FLAG = "jetfire_dx_transpose_cache"
LIMIT = "jetfire_dx_transpose_cache_max_mib"
TOGGLE = "JETFIRE_DX_TRANSPOSE_CACHE"
BUDGET = "JETFIRE_DX_TRANSPOSE_CACHE_MAX_BYTES"
DENSE = "forward_int8_backward_bf16"


@pytest.fixture(scope="module")
def parser():
    return setup_parser()


@pytest.fixture
def config_parser(parser, monkeypatch):
    monkeypatch.setattr(schema, "CONFIG_SCHEMA", {})
    monkeypatch.setattr(schema, "ALIAS_MAP", {})
    schema.populate_schema(parser, extras=build_network_extras())
    return parser


def _load(parser, tmp_path, text, *overrides):
    path = tmp_path / "jetfire.toml"
    path.write_text('base_compute = "jetfire"\n' + text, encoding="utf-8")
    argv = ["--config_file", str(path), "--config-strict", "--no-config-snapshot", *overrides]
    return read_config_from_file(parser.parse_args(argv), parser, argv=argv)


def test_defaults_match_strict_method_config_and_schema(config_parser):
    args = config_parser.parse_args([])
    merged, sources = load_method_preset("lora", strict=True, return_provenance=True)
    for key, expected, kind in ((FLAG, True, "bool"), (LIMIT, 384, "int")):
        spec = schema.get_schema()[key]
        assert spec.type == kind
        assert spec.default == getattr(args, key) == merged[key] == expected
        assert sources[key].endswith("base.toml")


def test_strict_toml_cli_precedence_and_snapshot(config_parser, tmp_path):
    text = f"{FLAG} = false\n{LIMIT} = 0\n"
    args = _load(config_parser, tmp_path, text)
    assert args.jetfire_dx_transpose_cache is False
    assert args.jetfire_dx_transpose_cache_max_mib == 0
    snapshot = tomllib.loads(_render_merged_toml(args, config_parser, {}))
    assert snapshot[FLAG] is False and snapshot[LIMIT] == 0
    args = _load(config_parser, tmp_path, text, f"--{FLAG}", f"--{LIMIT}", "4096")
    assert args.jetfire_dx_transpose_cache is True
    assert args.jetfire_dx_transpose_cache_max_mib == 4096


@pytest.mark.parametrize("mib", [0, 384, 4096])
def test_tomlkit_integer_cache_limit(config_parser, mib):
    value = tomlkit.parse(f"{LIMIT} = {mib}")[LIMIT]
    assert isinstance(value, tomlkit.items.Integer)
    key, normalized = schema.validate_entry(LIMIT, value, strict=True)
    assert key == LIMIT and type(normalized) is int and normalized == mib
    assert check_training_compat({"base_compute": "jetfire", LIMIT: value}).ok


@pytest.mark.parametrize("value", ["-1", "4097", "true", "1.0"])
def test_invalid_cli_limit(parser, value):
    with pytest.raises(SystemExit) as exc:
        parser.parse_args([f"--{LIMIT}", value])
    assert exc.value.code == 2


@pytest.mark.parametrize("key, literal", [
    (LIMIT, "-1"), (LIMIT, "4097"), (LIMIT, "true"), (LIMIT, "false"),
    (LIMIT, "1.0"), (LIMIT, '"384"'), (FLAG, "1"), (FLAG, '"false"'),
])
def test_invalid_toml_and_preflight_are_hard_errors(config_parser, tmp_path, key, literal):
    text = f"{key} = {literal}\n"
    with pytest.raises(schema.ConfigSchemaError, match=key):
        _load(config_parser, tmp_path, text)
    config = {"base_compute": "jetfire", **tomllib.loads(text)}
    for policy in ("strict", "warn", "allow"):
        result = check_training_compat(config, unverified_policy=policy)
        assert [(err.code, err.key) for err in result.errors] == [(f"invalid_{key}", key)]
        assert not result.relaxed


@pytest.mark.parametrize("overrides, enabled, mib", [
    ([], True, 384),
    ([f"--no-{FLAG}", f"--{LIMIT}", "31"], False, 31),
    ([f"--{LIMIT}", "0"], True, 0),
    ([f"--{LIMIT}", "4096"], True, 4096),
])
def test_bootstrap_cpu_packing_and_metadata(config_parser, tmp_path, monkeypatch, overrides, enabled, mib):
    monkeypatch.setenv(TOGGLE, "0" if enabled else "1")
    monkeypatch.setenv(BUDGET, "123")
    monkeypatch.delenv("DRAGON_JETFIRE_K128_BLOCKS", raising=False)
    args = _load(config_parser, tmp_path, 'model_family = "anima"\n', *overrides)
    assert check_training_compat(args).ok
    assert os.environ[BUDGET] == "123"
    model = nn.ModuleDict({"blocks": nn.ModuleList([nn.Linear(32, 32)])})
    assert TrainingBootstrap.maybe_apply_jetfire_base(args, nn.Module(), unet=model)
    assert model.blocks[0].packed_weight.codes.device.type == "cpu"
    assert os.environ[TOGGLE] == str(int(enabled))
    assert os.environ[BUDGET] == str(mib * 1024 * 1024)
    metadata = {}
    update_anima_metadata(metadata, args)
    saved, _ = finalize_metadata(metadata)
    assert saved[f"ss_{FLAG}"] == str(enabled).lower()
    assert saved[f"ss_{LIMIT}"] == str(mib)


@pytest.mark.parametrize("overrides, enabled, mib", [
    ([], True, 384),
    ([f"--no-{FLAG}", f"--{LIMIT}", "31"], False, 31),
])
def test_qtip_jetfire_configures_cache_without_repacking(parser, monkeypatch, overrides, enabled, mib):
    monkeypatch.setenv(TOGGLE, "0" if enabled else "1")
    monkeypatch.setenv(BUDGET, "123")
    args = parser.parse_args([
        "--model_family", "krea2_raw", "--base_compute", "bf16", "--mixed_precision", "bf16",
        "--gradient_checkpointing", "--qtip_jetfire", "--qtip_jetfire_cache_mib", "64", *overrides,
    ])
    assert not qtip_training_errors(args.model_family, args)
    assert TrainingBootstrap.maybe_apply_jetfire_base(args, nn.Module()) is False
    assert os.environ[TOGGLE] == str(int(enabled))
    assert os.environ[BUDGET] == str(mib * 1024 * 1024)
    metadata = {}
    update_anima_metadata(metadata, args)
    assert metadata[f"ss_{FLAG}"] == str(enabled).lower()
    assert metadata[f"ss_{LIMIT}"] == str(mib)


def test_non_jetfire_and_invalid_config_do_not_change_environment(parser, monkeypatch):
    monkeypatch.setenv(TOGGLE, "0")
    monkeypatch.setenv(BUDGET, "123")
    args = parser.parse_args([])
    assert not TrainingBootstrap.maybe_apply_jetfire_base(args, nn.Module())
    metadata = {}
    update_anima_metadata(metadata, args)
    assert f"ss_{FLAG}" not in metadata and f"ss_{LIMIT}" not in metadata
    args.base_compute = "w8a8_jetfire"
    args.jetfire_dx_transpose_cache_max_mib = True
    with pytest.raises(ValueError, match=LIMIT):
        TrainingBootstrap.maybe_apply_jetfire_base(args, nn.Module(), unet=nn.Module())
    assert (os.environ[TOGGLE], os.environ[BUDGET]) == ("0", "123")


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_sm75_matches_adaptive_policy(precision):
    profile = DeviceProfile((7, 5), native_loaded=True)
    config = {"base_compute": "w8a8_jetfire", "mixed_precision": precision, "jetfire_mode": "bidirectional_int8"}
    assert check_training_compat(config, device_capability=profile.cap).ok
    request = GemmRequest(128, 128, 64, out_dtype=precision, ptr_aligned16=True)
    decision = decide_dispatch(profile, request)
    assert decision.tier == "native_sm75_champion"
    assert ("promote_output_bf16_to_fp32" in decision.warnings) == (precision == "bf16")
    dense = GemmRequest(128, 128, 64, mode=DENSE, out_dtype=precision)
    assert decide_dispatch(profile, dense).reason == "bf16_backward_requires_sm80"
    config["jetfire_mode"] = DENSE
    assert check_training_compat(config, device_capability=(8, 0)).ok
    assert check_training_compat(config, device_capability=profile.cap, selected_device_capabilities=((8, 6),)).ok
    for policy in ("strict", "warn", "allow"):
        result = check_training_compat(config, device_capability=profile.cap, unverified_policy=policy)
        error, = result.errors
        assert error.code == "jetfire_bf16_backward_requires_sm80"
        assert error.key == "jetfire_mode" and not result.relaxed
        assert "SM75" in error.message and DENSE in error.message and "SM80+" in error.message
        assert "--jetfire_mode bidirectional_int8" in error.message and "--mixed_precision fp16" in error.message
        mixed = check_training_compat(
            config, device_capability=(8, 6), selected_device_capabilities=((8, 6), profile.cap),
            unverified_policy=policy,
        )
        assert mixed.errors == result.errors and not mixed.relaxed


@pytest.mark.parametrize("policy", ["strict", "warn", "allow"])
def test_dense_backward_preflight_explains_sm75_without_probing_cuda(policy):
    config = {"base_compute": "jetfire", "jetfire_mode": DENSE, "mixed_precision": "fp16"}
    result = check_training_compat(config, unverified_policy=policy)
    assert result.ok and not result.relaxed
    info, = [item for item in result.infos if item.key == "jetfire_mode"]
    assert "SM80+" in info.message and "--jetfire_mode bidirectional_int8" in info.message
    assert not check_training_compat(dict(config, base_compute="bf16")).infos


@pytest.mark.parametrize("family", ["anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image"])
def test_sm75_planner_only_recommends_native_fp16_jetfire(family):
    plan = plan_vram_profiles(
        model_family=family, sm="sm75", vram_gib=16, top_k=8, unverified_policy="allow",
    )
    assert plan["hardware"]["supports_bf16"] is False
    recs = plan["recommendations"]
    assert recs and all(rec["prequantized_format"] is None for rec in recs)
    jetfire = [rec for rec in recs if rec["quant_mode"] == "w8a8_jetfire"]
    if family not in {"anima", "krea2_raw"}:
        assert not jetfire
        return
    candidate, = jetfire
    patch = candidate["config_patch"]
    assert patch["mixed_precision"] == "fp16" and patch["attn_mode"] == "torch"
    assert patch["base_compute"] == "w8a8_jetfire" and patch["jetfire_mode"] == "bidirectional_int8"
    assert any("FP16" in note for note in candidate["notes"])
    assert check_training_compat(patch, device_capability=(7, 5), unverified_policy="strict").ok
