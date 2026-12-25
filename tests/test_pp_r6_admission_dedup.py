"""CPU-only regression tests for PP trainer admission and refusal order."""

import pytest

from library.training.pp import trainer_admission as admission
from library.training.pp.errors import PipelineParallelError


_FAMILIES = ("moss_image", "anima", "krea2_raw")


def _config(family, **overrides):
    return {
        "model_family": family,
        "pipeline_parallel": True,
        "pipeline_parallel_microbatches": 2,
        "train_batch_size": 4,
        "mixed_precision": "fp16",
        "network_train_unet_only": True,
        "seed": 0,
        **overrides,
    }


@pytest.mark.parametrize("family", _FAMILIES)
def test_admission_returns_the_single_validated_runtime(monkeypatch, family):
    validate = admission.require_pipeline_runtime
    runtimes = []

    def record(config, *, world_size=None):
        assert world_size == 2
        runtime = validate(config, world_size=world_size)
        runtimes.append(runtime)
        return runtime

    monkeypatch.setattr(admission, "require_pipeline_runtime", record)
    result = admission.require_family_trainer_admission(_config(family), world_size=2)
    assert len(runtimes) == 1
    assert result is runtimes[0]


def _assert_refusal(config, detail, code="pp_config_invalid"):
    with pytest.raises(PipelineParallelError) as exc:
        admission.require_family_trainer_admission(config, world_size=2, where="unit-test")
    assert exc.value.code == code
    assert exc.value.detail == detail


def _assert_knob(config, key, reason):
    _assert_refusal(
        config,
        f"pipeline_parallel trainer path requires {key}: {reason} "
        "(refused at entry instead of silently ignoring the setting)",
    )


@pytest.mark.parametrize("family,display", [
    ("moss_image", "MOSS-Image"), ("anima", "Anima"), ("krea2_raw", "Krea-2"),
])
def test_runtime_and_wiring_precede_trainer_checks(family, display):
    _assert_refusal(
        _config(family, torch_compile=True, network_train_unet_only=False, seed=None),
        f"{display} pipeline_parallel currently cannot be combined with: "
        "torch_compile, network_train_unet_only=false",
    )
    _assert_refusal(
        _config(family, pipeline_parallel=False, seed=None),
        f"unit-test: model_family={family!r} has no wired trainer-level PP path "
        "(runtime_backend='torch_pipelining_1f1b', wired backend='torch_pipelining_1f1b'). "
        "The accelerate data-parallel trainer cannot serve pipeline_parallel; "
        "Refusing to fall back to DDP.",
        "pp_trainer_path_unavailable",
    )


_EPOCH_SAVE = (
    "the PP trainer path saves PP resume bundles by step and one final LoRA; "
    "epoch-based save schedules are not wired"
)


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("overrides,key,reason", [
    # All families must reject accumulation before any family-specific checks.
    ({"gradient_accumulation_steps": 2, "router_source": "fei", "train_batch_size": 3,
      "use_ip_adapter": True, "seed": None}, "gradient_accumulation_steps=1",
     "the PP schedule owns the microbatch split and the 1/n factor; extra "
     "accumulation on top is not wired in the first release"),
    ({"sample_prompts": "prompt.txt"}, "no training preview",
     "sample-prompt preview decodes through the whole model on one rank"),
    ({"use_vae_cache": False}, "cache_latents=true",
     "the PP stages consume cached latents (the session refuses incomplete "
     "caches); live VAE encoding is not wired"),
    ({"use_text_cache": False}, "cache_text_encoder_outputs=true",
     "the PP first stage consumes cached text-encoder outputs; live TE encoding is not wired"),
    ({"loss_type": "huber"}, "loss_type=l2",
     "the PP last-stage loss is the standard flow-matching MSE"),
    ({"weighting_scheme": "uniform"}, "weighting_scheme=none",
     "timestep weighting is not wired into the PP loss"),
    ({"mixed_precision": "bf16"}, "mixed_precision=fp16",
     "PP v0 is plain fp16 + GradScaler only (bf16 has no scaler, fp32 is "
     "not a supported PP configuration)"),
    ({"stage_schedule_enabled": True}, "no stage_schedule",
     "mid-run stage switches rebuild the dataloader outside the PP session"),
    ({"adaptive_oom_retry": True}, "adaptive_oom_retry off",
     "the adaptive OOM supervisor re-enters the DDP session"),
    ({"save_n_epoch_ratio": 1}, "save_n_epoch_ratio unset", _EPOCH_SAVE),
    ({"save_every_n_epochs": 1}, "save_every_n_epochs unset", _EPOCH_SAVE),
    ({"persistent_data_loader_workers": True, "max_data_loader_n_workers": 1},
     "persistent_data_loader_workers off",
     "the PP loader rebuilds its per-epoch generator; persistent workers with "
     "active data-loader workers would pin a different shuffle contract than the ordinary path"),
    # The runtime parses this as false, while the trainer checks string truthiness.
    ({"torch_compile": "false"}, "torch_compile disabled",
     "torch_compile is not wired into the PP trainer path"),
    ({"seed": None}, "seed=<integer 0..2**32-1>",
     "pipeline-parallel run identity and per-rank sample order require an "
     "explicit integer seed between 0 and 2**32-1; refusing to generate one implicitly"),
])
def test_common_refusals(family, overrides, key, reason):
    _assert_knob(_config(family, **overrides), key, reason)


@pytest.mark.parametrize("family,cache", [("anima", "crossattn"), ("krea2_raw", "text")])
def test_shared_refusals_in_priority_order(family, cache):
    # Add violations from lowest to highest priority, keeping earlier ones active.
    config = _config(family, seed=None)
    del config["network_train_unet_only"]
    _assert_knob(config, "network_train_unet_only=true",
                 "the text encoder is not a PP stage; PP v0 trains only the DiT LoRA")
    config["ip_noise_gamma"] = 0.1
    _assert_knob(config, "ip_noise_gamma off",
                 "input-perturbation noise changes the noising arithmetic the last "
                 "stage reconstructs from the broadcast payload")
    config["caption_dropout_rate"] = 0.1
    _assert_knob(config, "caption_dropout_rate=0",
                 f"conditional/unconditional mixing needs the uncond {cache} cache "
                 "and a per-stage dropout contract not wired under PP")
    for key in ("use_byg", "use_easycontrol", "use_ip_adapter"):
        config[key] = True
        _assert_knob(config, f"{key} off",
                     "method adapters attach through on_network_built setup that the PP "
                     "dispatch (after the fork point) does not cover")


@pytest.mark.parametrize("flag", ["compile_seq_bands", "compile_dynamic_seq"])
def test_anima_checks_precede_shared_refusals(flag):
    config = _config("anima", use_moe_style=True, use_ip_adapter=True)
    _assert_knob(config, "use_moe_style=False",
                 "MoE-style routing weights are not wired across PP stage boundaries")
    config["router_source"] = "fei"
    _assert_knob(config, "router_source='none'",
                 "FEI/sigma/crossattn routing state is per-step trainer state "
                 "the PP stages do not share")
    config[flag] = True
    _assert_knob(config, "compile_seq_bands / compile_dynamic_seq disabled",
                 "per-band compile is not wired inside a PP stage "
                 "(PP v0 compiles nothing on the pipeline path)")


def test_krea2_batch_check_precedes_shared_refusals():
    config = _config("krea2_raw", train_batch_size=3, use_ip_adapter=True)
    _assert_refusal(
        config,
        "train batch size 3 is not divisible by pipeline_parallel_microbatches=2; "
        "PP v0 freezes the wire buffers so every microbatch must be the same size. "
        "Set --pipeline_parallel_microbatches=3; it divides batch 3 and is "
        ">= pipeline_parallel_stages=2.",
        "pp_krea2_batch_not_divisible",
    )


def test_family_specific_refusals_do_not_leak():
    anima_only = dict(
        compile_seq_bands=True, compile_dynamic_seq=True, router_source="fei", use_moe_style=True,
    )
    admission.require_family_trainer_admission(_config("krea2_raw", **anima_only), world_size=2)
    moss = _config("moss_image", **anima_only, train_batch_size=3, use_ip_adapter=True,
                   use_easycontrol=True, use_byg=True, caption_dropout_rate=0.1, ip_noise_gamma=0.1)
    del moss["network_train_unet_only"]
    admission.require_family_trainer_admission(moss, world_size=2)
