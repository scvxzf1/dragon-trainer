from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from library.inference.family_batch import run_family_batch_prompts
from library.inference.family_runner import FamilyInferenceRunner
from library.models.qwen_image_2_1 import inference_runner as qwen_runner


def _args(**updates):
    values = dict(
        prompt="",
        negative_prompt="",
        image_size=[512, 512],
        infer_batch_size=1,
        output_type="images",
        runtime_dtype="bf16",
        text_encoder_dtype="bf16",
        text_encoder_cpu=False,
        qwen_image_2_1_task=None,
        reference_image=None,
        reference_images=None,
        seed=1,
    )
    values.update(updates)
    return SimpleNamespace(**values)


def test_qwen_edit_key_and_sampling_forward_reference(monkeypatch):
    runner = qwen_runner.QwenImage21InferenceRunner()
    args = _args(
        prompt="edit",
        qwen_image_2_1_task="edit",
        reference_images=["a.png", "b.png"],
        image_size=[512, 768],
        flow_shift=None,
    )
    key = runner.batch_condition_key(args)
    assert key[0] == "edit"
    assert key[-2] == ("a.png", "b.png")
    assert key[-1] == (512, 768)

    seen = {}

    def fake_generate(*_args, **kwargs):
        seen["reference"] = kwargs["reference"]
        return torch.zeros(1, 64, 16, 24)

    monkeypatch.setattr(qwen_runner, "generate_qwen_image_2_1", fake_generate)
    references = (torch.ones(1, 64, 16, 24),)
    latent = runner.sample_batch_latent(
        (object(), None), args,
        (
            (torch.zeros(1, 2, 3), torch.ones(1, 2, dtype=torch.bool)),
            (torch.zeros(1, 2, 3), torch.ones(1, 2, dtype=torch.bool)),
            references,
        ),
        SimpleNamespace(device=torch.device("cpu"), runtime_dtype=torch.bfloat16),
    )
    assert latent.shape == (1, 64, 16, 24)
    assert seen["reference"] == references


@pytest.mark.parametrize("include_t2i", (False, True))
def test_edit_mixed_batch_deduplicates_refs_and_preserves_stages(monkeypatch, include_t2i):
    runner, active, events = SimpleNamespace(family="qwen_image_2_1"), set(), []

    class Stage:
        def __init__(self, name):
            self.name = name

        def to(self, *_args, **_kwargs):
            return self

    original_release = FamilyInferenceRunner.release

    def release(self, resource=None, **kwargs):
        if isinstance(resource, Stage):
            active.remove(resource.name)
            events.append("release:" + resource.name)
        return original_release(self, resource, **kwargs)

    monkeypatch.setattr(FamilyInferenceRunner, "release", release)
    monkeypatch.setattr("library.inference.family_batch.clean_memory_on_device", lambda _d: None)

    def enter(name):
        assert not active, f"simultaneous stages: {active} and {name}"
        active.add(name)
        events.append("load:" + name)
        return Stage(name)

    def validate(_args, *, mode):
        assert mode == "batch"

    def key(args):
        return (
            args.qwen_image_2_1_task or "t2i", args.prompt,
            tuple(args.reference_images or ()), tuple(args.image_size),
        )

    def encode(_encoder, args, _settings):
        return (torch.ones(1, 2), args.prompt)

    ref_calls = []

    def encode_refs(items, conditions, _settings):
        assert not active
        result = {}
        cache = {}
        for item_key, item_args in items:
            cache_key = (tuple(item_args.reference_images or ()), tuple(item_args.image_size))
            if cache_key not in cache:
                ref_calls.append(cache_key)
                cache[cache_key] = (torch.full((1, 64, 4, 4), len(ref_calls)),)
            result[item_key] = cache[cache_key]
        return result

    def sample(_loaded, args, condition, _settings):
        assert condition[0].device.type == "cpu"
        if args.qwen_image_2_1_task == "edit":
            assert len(condition) == 3
            assert condition[2][0].device.type == "cpu"
        else:
            assert len(condition) == 2
        return torch.full((1, 64, 4, 4), args.seed, dtype=torch.bfloat16)

    def decode(_vae, _args, _latent, _settings):
        events.append("decode")

    runner.validate = validate
    runner.batch_condition_key = key
    runner.load_batch_text = lambda _a, _s: enter("text")
    runner.encode_batch_condition = encode
    runner.encode_batch_references = encode_refs
    runner.load_batch_dit = lambda _a, _s: enter("dit")
    runner.sample_batch_latent = sample
    runner.load_batch_vae = lambda _a, _s: enter("vae")
    runner.decode_batch_item = decode

    settings = lambda _a: SimpleNamespace(device=torch.device("cpu"), runtime_dtype=torch.bfloat16)
    apply = lambda base, data: SimpleNamespace(**{**vars(base), **data})
    base = _args(save_path="out")
    prompts = [
        {"prompt": "one", "seed": 1, "qwen_image_2_1_task": "edit",
         "reference_images": ["a.png"], "image_size": [512, 512]},
        {"prompt": "two", "seed": 2},
        {"prompt": "three", "seed": 3, "qwen_image_2_1_task": "edit",
         "reference_images": ["a.png"], "image_size": [512, 512]},
        {"prompt": "four", "seed": 4, "qwen_image_2_1_task": "edit",
         "reference_images": ["a.png"], "image_size": [512, 768]},
    ]
    if not include_t2i:
        prompts = [item for item in prompts if item.get("qwen_image_2_1_task") == "edit"]
    run_family_batch_prompts(
        runner, prompts, base, apply_overrides=apply,
        get_generation_settings=settings, resolve_seed=lambda a: a.seed,
    )
    assert len(ref_calls) == 2
    assert [event for event in events if event.startswith(("load:", "release:"))] == [
        "load:text", "release:text", "load:dit", "release:dit",
        "load:vae", "release:vae",
    ]
    assert events.count("decode") == len(prompts)


def test_edit_reference_slots_fail_closed():
    positive = (
        torch.zeros(1, 3, 2),
        torch.ones(1, 3, dtype=torch.bool),
        torch.zeros(1, 3, dtype=torch.bool),
    )
    with pytest.raises(ValueError, match="slots disagree"):
        from library.models.qwen_image_2_1.inference_conditions import _validate_slots
        _validate_slots(positive, positive, (torch.zeros(1, 64, 2, 2),))
