from __future__ import annotations

from types import SimpleNamespace

import pytest

from library.models.krea2_raw.inference_runner import (
    require_krea2_checkpoint_family,
    validate_krea2_inference_args,
)


def _args(**overrides):
    values = {
        "sampler": "euler",
        "flow_shift": 3.0,
        "smc_cfg": False,
        "smc_cfg_lambda": 5.0,
        "smc_cfg_alpha": 0.2,
        "cns": None,
        "cns_strength": 1.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("flow_shift", [None, 3.0])
def test_krea2_accepts_single_prompt_official_euler_defaults(flow_shift) -> None:
    validate_krea2_inference_args(_args(flow_shift=flow_shift), mode="single")


@pytest.mark.parametrize("mode", ["single", "batch"])
def test_krea2_accepts_single_and_batch_inference_modes(mode: str) -> None:
    validate_krea2_inference_args(_args(), mode=mode)


def test_krea2_rejects_unsupported_interactive_mode() -> None:
    with pytest.raises(SystemExit, match="single and batch modes"):
        validate_krea2_inference_args(_args(), mode="interactive")


@pytest.mark.parametrize("sampler", ["er_sde", "lcm"])
def test_krea2_rejects_unsupported_samplers(sampler: str) -> None:
    with pytest.raises(SystemExit, match="only euler"):
        validate_krea2_inference_args(_args(sampler=sampler))


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("flow_shift", 1.0, "flow_shift"),
        ("soft_tokens_weight", "soft.safetensors", "soft_tokens_weight"),
        ("smc_cfg", True, "smc_cfg"),
        ("smc_cfg_lambda", 4.0, "smc_cfg_lambda"),
        ("smc_cfg_alpha", 0.0, "smc_cfg_alpha"),
        ("cns", "auto", "--cns"),
        ("cns_strength", 0.0, "cns_strength"),
    ],
)
def test_krea2_rejects_unconsumed_options(key: str, value, message: str) -> None:
    with pytest.raises(SystemExit, match=message):
        validate_krea2_inference_args(_args(**{key: value}))


def test_krea2_rejects_existing_anima_only_extras() -> None:
    with pytest.raises(SystemExit, match="IP-Adapter"):
        validate_krea2_inference_args(_args(ip_adapter_weight="ip.safetensors"))


@pytest.mark.parametrize("family", [None, "anima", "unknown"])
def test_krea2_rejects_checkpoint_without_matching_family(family) -> None:
    network = SimpleNamespace(cfg=SimpleNamespace(model_family=family))
    with pytest.raises(ValueError, match="ss_model_family=krea2_raw"):
        require_krea2_checkpoint_family(network)


def test_krea2_accepts_checkpoint_with_matching_family() -> None:
    network = SimpleNamespace(cfg=SimpleNamespace(model_family="krea2_raw"))
    require_krea2_checkpoint_family(network)


def test_inference_main_rejects_krea_interactive_and_dispatches_batch_before_anima_strategy(
    monkeypatch, tmp_path
) -> None:
    import inference

    args = _args(
        model_family="krea2_raw",
        latent_path=None,
        device="cpu",
        from_file=None,
        interactive=True,
    )
    monkeypatch.setattr(inference, "parse_args", lambda: args)
    monkeypatch.setattr(
        "library.inference.anima_legacy_runner.AnimaLegacyInferenceRunner.prepare",
        lambda *args, **kwargs: pytest.fail("Anima strategy must not be installed"),
    )

    with pytest.raises(SystemExit, match="does not support 'interactive' mode"):
        inference.main()

    prompt_file = tmp_path / "prompts.txt"
    prompt_file.write_text("first prompt --s 12 --d 1\n", encoding="utf-8")
    dispatched = []
    batch_args = _args(
        model_family="krea2_raw",
        latent_path=None,
        device="cpu",
        from_file=str(prompt_file),
        interactive=False,
        mode="batch",
        prompt="",
        negative_prompt="",
        image_size=[512, 512],
        infer_steps=12,
        guidance_scale=1.0,
        seed=None,
        output_type="images",
        save_path=str(tmp_path),
    )
    monkeypatch.setattr(inference, "parse_args", lambda: batch_args)
    monkeypatch.setattr(
        inference,
        "process_batch_prompts",
        lambda prompts_data, parsed_args, runner=None: dispatched.append((len(prompts_data), runner.family)),
    )
    inference.main()
    assert dispatched == [(1, "krea2_raw")]
