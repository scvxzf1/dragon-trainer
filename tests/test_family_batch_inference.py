from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import inference
from library.inference import batch_runner
from library.inference.family_batch import run_family_batch_prompts
from library.inference.family_runtime import build_inference_runner
from library.models.qwen_image_2_1 import inference_runner as qwen_inference_runner
from library.models.qwen_image_2_1 import sampling as qwen_sampling


def _base_args(**overrides):
    defaults = dict(
        prompt="",
        negative_prompt="",
        image_size=[512, 512],
        infer_steps=16,
        guidance_scale=2.0,
        flow_shift=3.0,
        sampler="euler",
        seed=None,
        infer_batch_size=1,
        output_type="images",
        save_path="out",
        runtime_dtype="bf16",
        text_encoder_dtype="bf16",
        text_encoder_cpu=False,
        device="cpu",
        dit="dit.safetensors",
        vae="vae.safetensors",
        text_encoder="te.safetensors",
        lora_weight=None,
        attn_mode="torch",
        moss_te_quantization="bf16",
        qwen_image_2_1_task=None,
        vae_chunk_size=0,
        vae_disable_cache=False,
        compile=False,
        compile_blocks=False,
        smc_cfg=False,
        smc_cfg_lambda=5.0,
        smc_cfg_alpha=0.2,
        cns=None,
        cns_strength=1.0,
        from_file="prompts.txt",
        interactive=False,
        mode=None,
        latent_path=None,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_resolve_inference_mode_matrix():
    assert inference._resolve_inference_mode(_base_args(from_file=None, interactive=False), latents_mode=False) == "single"
    assert inference._resolve_inference_mode(_base_args(from_file="p.txt", interactive=False), latents_mode=False) == "batch"
    assert inference._resolve_inference_mode(_base_args(from_file=None, interactive=True), latents_mode=False) == "interactive"
    assert inference._resolve_inference_mode(_base_args(mode="batch", from_file="p.txt"), latents_mode=False) == "batch"
    assert inference._resolve_inference_mode(_base_args(mode="single", from_file=None), latents_mode=False) == "single"
    assert inference._resolve_inference_mode(_base_args(mode="interactive", from_file=None), latents_mode=False) == "interactive"

    for bad_args, latents_mode in [
        (_base_args(mode="batch", from_file=None), False),
        (_base_args(mode="batch", from_file="p.txt", interactive=True), False),
        (_base_args(mode="interactive", from_file="p.txt"), False),
        (_base_args(mode="single", from_file="p.txt"), False),
        (_base_args(from_file="p.txt", interactive=True), False),
        (_base_args(mode="batch", from_file="p.txt"), True),
    ]:
        with pytest.raises(SystemExit):
            inference._resolve_inference_mode(bad_args, latents_mode=latents_mode)


@pytest.mark.parametrize(
    ("family", "flow_shift", "latent_shape"),
    [
        ("z_image", 6.0, (1, 16, 64, 64)),
        ("moss_image", 5.0, (1, 128, 32, 32)),
        ("krea2_raw", 3.0, (1, 16, 1, 64, 64)),
        ("qwen_image_2_1", None, (1, 64, 32, 32)),
    ],
)
def test_four_families_staged_batch_execution_and_dedup(monkeypatch, tmp_path, family, flow_shift, latent_shape):
    args = _base_args(
        model_family=family,
        flow_shift=flow_shift,
        save_path=str(tmp_path),
    )
    runner = build_inference_runner(args, family)
    prompts_data = [
        {"prompt": "cat on sofa", "seed": 101},
        {"prompt": "dog in park", "negative_prompt": "blur", "seed": 102},
        {"prompt": "cat on sofa", "seed": 103},
    ]

    events: list[str] = []
    active_stages: set[str] = set()
    te_loads = dit_loads = vae_loads = encodes = samples = vae_decodes = latent_saves = 0

    def _enter(stage: str):
        assert not active_stages, f"overlap detected: {active_stages} vs {stage}"
        active_stages.add(stage)
        events.append(f"load:{stage}")

    class _StageHandle:
        def __init__(self, stage: str):
            self._stage = stage

        def to(self, *_a, **_kw):
            return self

        def release(self):
            active_stages.discard(self._stage)
            events.append(f"release:{self._stage}")

    # Intercept FamilyInferenceRunner.release to track cleanup boundary cleanly.
    from library.inference.family_runner import FamilyInferenceRunner

    orig_release = FamilyInferenceRunner.release

    def _tracked_release(self, resource=None, *, error=None, clear=True):
        if isinstance(resource, _StageHandle):
            resource.release()
        return orig_release(self, resource, error=error, clear=clear)

    monkeypatch.setattr(FamilyInferenceRunner, "release", _tracked_release)
    monkeypatch.setattr("library.inference.family_runner.clean_memory_on_device", lambda _d: None)

    def _load_text(_a, _g):
        nonlocal te_loads
        te_loads += 1
        _enter("text")
        return _StageHandle("text")

    def _encode(_enc, p_args, _g):
        nonlocal encodes
        encodes += 1
        return (torch.ones(1, 4, dtype=torch.bfloat16), p_args.prompt)

    def _load_dit(_a, _g):
        nonlocal dit_loads
        dit_loads += 1
        _enter("dit")
        return _StageHandle("dit")

    def _sample(_loaded, p_args, cond, _g):
        nonlocal samples
        samples += 1
        assert cond[0].device.type == "cpu"
        return torch.full(latent_shape, float(p_args.seed), dtype=torch.bfloat16)

    def _load_vae(_a, _g):
        nonlocal vae_loads
        vae_loads += 1
        _enter("vae")
        return _StageHandle("vae")

    decoded_seeds: list[int] = []

    def _decode(_vae, d_args, latent, _g):
        nonlocal vae_decodes
        vae_decodes += 1
        decoded_seeds.append(int(d_args.seed))
        assert int(latent.flatten()[0].item()) == int(d_args.seed)

    monkeypatch.setattr(runner, "load_batch_text", _load_text)
    monkeypatch.setattr(runner, "encode_batch_condition", _encode)
    monkeypatch.setattr(runner, "load_batch_dit", _load_dit)
    monkeypatch.setattr(runner, "sample_batch_latent", _sample)
    monkeypatch.setattr(runner, "load_batch_vae", _load_vae)
    monkeypatch.setattr(runner, "decode_batch_item", _decode)
    monkeypatch.setattr(
        "library.inference.family_batch.output.save_latent",
        lambda *_a, **_kw: None,
    )

    gen_settings_fn = lambda a: SimpleNamespace(device=torch.device("cpu"), runtime_dtype=torch.bfloat16)
    run_family_batch_prompts(
        runner,
        prompts_data,
        args,
        apply_overrides=inference.apply_overrides,
        get_generation_settings=gen_settings_fn,
        resolve_seed=lambda a: int(a.seed),
    )

    assert (te_loads, dit_loads, vae_loads) == (1, 1, 1)
    assert encodes == 2  # deduplicated identical prompt/negative/cfg key
    assert samples == 3
    assert vae_decodes == 3
    assert decoded_seeds == [101, 102, 103]
    assert events == ["load:text", "release:text", "load:dit", "release:dit", "load:vae", "release:vae"]

    # output_type="latent" skips VAE stage entirely.
    vae_loads = 0
    saved_latents: list[int] = []
    monkeypatch.setattr(
        "library.inference.family_batch.output.save_latent",
        lambda lat, p_args, *_a, **_kw: saved_latents.append(int(p_args.seed)),
    )
    run_family_batch_prompts(
        runner,
        [{"prompt": "only latent", "seed": 201, "output_type": "latent"}],
        _base_args(model_family=family, flow_shift=flow_shift, output_type="latent", save_path=str(tmp_path)),
        apply_overrides=inference.apply_overrides,
        get_generation_settings=gen_settings_fn,
        resolve_seed=lambda a: int(a.seed),
    )
    assert vae_loads == 0
    assert saved_latents == [201]

    # Non-Anima families reject interactive and infer_batch_size > 1.
    with pytest.raises(SystemExit):
        runner.validate(args, mode="interactive")
    with pytest.raises(SystemExit, match="infer_batch_size 1"):
        run_family_batch_prompts(
            runner,
            prompts_data,
            _base_args(model_family=family, flow_shift=flow_shift, infer_batch_size=2),
            apply_overrides=inference.apply_overrides,
            get_generation_settings=gen_settings_fn,
            resolve_seed=lambda a: int(a.seed),
        )


def test_qwen_batch_uses_automatic_token_count_flow_shift(monkeypatch):
    args = _base_args(
        model_family="qwen_image_2_1",
        flow_shift=None,
        image_size=[512, 512],
        infer_steps=1,
        guidance_scale=1.0,
        seed=17,
    )
    runner = build_inference_runner(args, "qwen_image_2_1")
    runner.validate(args, mode="batch")

    observed = {}
    scheduler_type = qwen_sampling.FlowMatchEulerDiscreteScheduler

    class RecordingScheduler(scheduler_type):
        def set_timesteps(self, *scheduler_args, **scheduler_kwargs):
            observed["mu"] = scheduler_kwargs["mu"]
            return super().set_timesteps(*scheduler_args, **scheduler_kwargs)

    monkeypatch.setattr(qwen_sampling, "FlowMatchEulerDiscreteScheduler", RecordingScheduler)

    def fake_forward(_dit, latent, _text, _mask, _sigma, **_kwargs):
        return torch.zeros_like(latent)

    def generate_preview(dit, prompt, positive, negative, reference, **kwargs):
        return qwen_sampling.generate_preview(
            dit,
            prompt,
            positive,
            negative,
            reference,
            forward=fake_forward,
            **kwargs,
        )

    monkeypatch.setattr(qwen_inference_runner, "generate_preview", generate_preview)
    positive = (torch.zeros(1, 2, 3), torch.ones(1, 2, dtype=torch.bool))
    negative = (torch.zeros(1, 2, 3), torch.ones(1, 2, dtype=torch.bool))
    latent = runner.sample_batch_latent(
        (object(), None),
        args,
        (positive, negative),
        SimpleNamespace(device=torch.device("cpu"), runtime_dtype=torch.float32),
    )

    assert latent.shape == (1, 64, 32, 32)
    assert observed["mu"] == pytest.approx(0.5 + (1024 - 256) * (1.15 - 0.5) / (4096 - 256))


def test_qwen_batch_edit_requires_reference():
    edit_args = _base_args(
        qwen_image_2_1_task="edit", reference_image="ref.png", flow_shift=None,
        lora_weight=["a.safetensors", "b.safetensors"],
    )
    runner = build_inference_runner(edit_args, "qwen_image_2_1")
    runner.validate(edit_args, mode="batch")
    edit_args.reference_image = None
    with pytest.raises(SystemExit, match="requires --reference_image"):
        runner.validate(edit_args, mode="batch")


def test_anima_batch_grouping_key_splits_sampling_parameter_differences(monkeypatch):
    grouped_calls: list[list[int]] = []

    def _fake_denoise_group(_anima, group_args, _ctx, _gen, _pending):
        grouped_calls.append([id(a) for a in group_args])

    monkeypatch.setattr(batch_runner, "_denoise_group", _fake_denoise_group)

    def _item(**kw):
        base = dict(
            prompt="same prompt",
            negative_prompt="neg",
            image_size=[512, 512],
            infer_steps=20,
            guidance_scale=4.0,
            flow_shift=3.0,
            sampler="euler",
        )
        base.update(kw)
        return SimpleNamespace(**base)

    items = [
        _item(),  # g1
        _item(),  # g1 (matches all fields)
        _item(negative_prompt="other neg"),  # g2
        _item(infer_steps=30),  # g3
        _item(guidance_scale=7.0),  # g4
        _item(flow_shift=5.0),  # g5
    ]
    keys = [("same prompt", "neg"), ("same prompt", "neg"), ("same prompt", "other neg"), ("same prompt", "neg"), ("same prompt", "neg"), ("same prompt", "neg")]
    contexts = {"same prompt": "c1", "neg": "c2", "other neg": "c3"}
    gen = SimpleNamespace(device=torch.device("cpu"))
    batch_runner._denoise_batch(None, items, keys, contexts, gen, batch_size=4)
    assert [len(group) for group in grouped_calls] == [2, 1, 1, 1, 1]
