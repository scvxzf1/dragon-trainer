"""CPU contract tests for staged Anima batch inference."""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

import inference
from library.inference import batch_runner, generation, models, output, text
from library.inference.corrections import mod_guidance
from library.models import qwen_vae


class _TrackedModule(torch.nn.Module):
    device = torch.device("cpu")

    def __init__(self, state, name, device):
        super().__init__()
        self.state = state
        self.name = name
        self.state.events.append(("load", name))
        self._track_placement(device)

    def _track_placement(self, device):
        if torch.device(device).type == "cuda":
            self.state.cuda_resident.add(self.name)
        else:
            self.state.cuda_resident.discard(self.name)
        self.state.max_concurrent_on_cuda = max(
            self.state.max_concurrent_on_cuda, len(self.state.cuda_resident)
        )

    def to(self, device, *, dtype=None):
        self._track_placement(device)
        if dtype is None:
            assert torch.device(device).type == "cpu"
            self.state.events.append(("release", self.name))
        elif self.state.fail_stage == self.name:
            raise RuntimeError(f"{self.name} stage failed")
        return self

    def _preprocess_text_embeds(self, *, source_hidden_states, **kwargs):
        if self.state.fail_stage == "dit":
            raise RuntimeError("dit stage failed")
        self.state.conditioned.append(source_hidden_states[0, 0, 0].item())
        return source_hidden_states.clone(), None

    def reset_mod_guidance(self):
        self.state.reset_mod_guidance += 1


@pytest.fixture
def batch(monkeypatch, tmp_path):
    args = inference.parse_args([
        "--from_file", "unused",
        "--text_encoder", "unused",
        "--save_path", str(tmp_path),
        "--image_size", "16", "32",
        "--device", "cuda",
        "--infer_batch_size", "2",
    ])
    state = SimpleNamespace(
        args=args, events=[], cuda_resident=set(), max_concurrent_on_cuda=0,
        encoded=[], conditioned=[], generated=[], decoded=[], noise_seeds=[],
        reset_mod_guidance=0, fail_stage=None, fail_denoise=None, fail_decode=None,
    )

    def load_te(load_args, *, dtype, device):
        assert load_args is args
        expected_device = "cpu" if args.text_encoder_cpu else args.device
        assert device == torch.device(expected_device)
        return _TrackedModule(state, "te", device)

    def load_dit(first_args, device, dtype):
        assert not state.cuda_resident
        assert first_args is not args
        model = _TrackedModule(state, "dit", device)
        model.adapter_cycle = [model]
        state.dit_ref = weakref.ref(model)
        return model

    def load_vae(path, *, device, disable_mmap, spatial_chunk_size, disable_cache):
        assert not state.cuda_resident
        assert state.dit_ref() is None
        assert (path, device, disable_mmap) == (args.vae, "cpu", True)
        assert (spatial_chunk_size, disable_cache) == (args.vae_chunk_size, args.vae_disable_cache)
        return _TrackedModule(state, "vae", device)

    def cleanup(device):
        assert not state.cuda_resident
        state.events.append(("cleanup", device.type))
        gc.collect()

    def encode(prompt, encoder):
        assert encoder.name == "te" and not encoder.training
        if state.fail_stage == "te":
            raise RuntimeError("te stage failed")
        state.encoded.append(prompt)
        return (
            torch.full((1, 2, 4), float(len(state.encoded))),
            torch.ones(1, 2, dtype=torch.bool),
            torch.zeros(1, 2, dtype=torch.long),
            torch.tensor([[True, False]]),
        )

    def noise(shape, *, generator, device, dtype):
        assert device == torch.device(args.device)
        state.noise_seeds.append(generator.initial_seed())
        return torch.randn(shape, generator=generator, dtype=dtype)

    def denoise(first_args, model, positive, negative, device, seeds, *, latents):
        assert not torch.is_grad_enabled()
        assert model.name == "dit"
        assert state.cuda_resident == ({"dit"} if device.type == "cuda" else set())
        assert first_args.seed == seeds[0]
        assert latents.ndim == 5 and latents.shape[0] == len(seeds)
        for context in (positive, negative):
            assert all(tensor.device.type == "cpu" for tensor in context["embed"])
            assert context["embed"][0].shape == (1, text.MAX_CROSSATTN_TOKENS, 4)
            assert torch.count_nonzero(context["embed"][0][:, 1:]) == 0
            assert context["embed"][3].tolist() == [[True, False]]
        state.generated.append((first_args.prompt, tuple(seeds)))
        if first_args.prompt == state.fail_denoise:
            raise RuntimeError("denoising failed")
        return latents

    def decode(decode_args, vae, latent, device):
        assert vae.name == "vae" and not vae.training
        assert state.cuda_resident == ({"vae"} if device.type == "cuda" else set())
        assert latent.device.type == "cpu" and latent.shape[0] == 1 and not latent.requires_grad
        assert decode_args.output_type == "images"
        if decode_args.seed == state.fail_decode:
            raise RuntimeError("decoding failed")
        state.decoded.append(decode_args.seed)

    monkeypatch.setattr(models, "load_text_encoder", load_te)
    monkeypatch.setattr(models, "load_dit_model", load_dit)
    monkeypatch.setattr(qwen_vae, "load_vae", load_vae)
    monkeypatch.setattr(batch_runner, "clean_memory_on_device", cleanup)
    monkeypatch.setattr(batch_runner, "Generator", lambda *, device: torch.Generator(device="cpu"))
    monkeypatch.setattr(batch_runner, "randn_tensor", noise)
    monkeypatch.setattr(text, "ensure_text_strategies", lambda path: None)
    monkeypatch.setattr(text, "encode_anima_prompt", encode)
    monkeypatch.setattr(generation, "generate_body", denoise)
    monkeypatch.setattr(output, "save_output", decode)
    return state


def _run(batch, *prompts):
    inference.process_batch_prompts(list(prompts), batch.args)


def test_batch_models_reside_in_strict_stage_order(batch):
    _run(
        batch,
        {"prompt": "scene", "seed": 5},
        {"prompt": "scene", "seed": 7},
        {"prompt": "scene", "seed": 9},
    )

    assert batch.max_concurrent_on_cuda == 1
    assert batch.events == [
        ("load", "te"), ("release", "te"), ("cleanup", "cuda"),
        ("load", "dit"), ("release", "dit"), ("cleanup", "cuda"), ("cleanup", "cuda"),
        ("load", "vae"), ("release", "vae"), ("cleanup", "cuda"),
    ]
    assert batch.generated == [("scene", (5, 7)), ("scene", (9,))]
    assert batch.noise_seeds == batch.decoded == [5, 7, 9]
    assert batch.reset_mod_guidance == 1


def test_latent_only_batch_never_loads_vae(batch, tmp_path):
    batch.args.output_type = "latent"
    batch.args.text_encoder_cpu = True
    _run(batch, {"prompt": "scene", "seed": 42})

    assert not batch.decoded
    assert ("load", "vae") not in batch.events
    assert batch.events[:3] == [("load", "te"), ("release", "te"), ("cleanup", "cpu")]
    saved, = tmp_path.glob("*_42_latent.safetensors")
    with safe_open(saved, framework="pt") as artifact:
        assert artifact.get_tensor("latent").shape == (1, 16, 1, 2, 4)
        assert artifact.metadata()["seeds"] == "42"


def test_latent_images_saves_latent_once_before_decode(batch, tmp_path):
    batch.args.output_type = "latent_images"
    _run(batch, {"prompt": "scene", "seed": 42})

    assert batch.decoded == [42]
    assert len(list(tmp_path.glob("*_42_latent.safetensors"))) == 1
    assert batch.args.output_type == "latent_images"


def test_mod_guidance_uses_the_text_stage_cache(batch, monkeypatch):
    batch.args.device = "cpu"
    batch.args.pooled_text_proj = "unused"
    batch.args.mod_pos_prompt = r"good\nquality"
    batch.args.mod_neg_prompt = r"bad\nquality"
    pair_values = []

    def setup(args, anima, device, *, crossattn_pair):
        assert anima.name == "dit"
        assert all(context.device == device for context in crossattn_pair)
        pair_values.extend(context[0, 0, 0].item() for context in crossattn_pair)

    monkeypatch.setattr(mod_guidance, "setup_mod_guidance", setup)
    monkeypatch.setattr(mod_guidance, "load_text_encoder", lambda *args, **kwargs: pytest.fail("second TE load"))
    _run(batch, {"prompt": "scene", "negative_prompt": "good\nquality", "seed": 42})

    assert batch.encoded == ["scene", "good\nquality", "bad\nquality"]
    assert batch.events.count(("load", "te")) == 1
    assert pair_values == [2.0, 3.0]
    assert batch.reset_mod_guidance == 0


@pytest.mark.parametrize("stage", ["te", "dit", "vae"])
def test_stage_failure_releases_model_and_cleans_device(batch, stage):
    batch.fail_stage = stage
    with pytest.raises(RuntimeError, match=f"{stage} stage failed"):
        _run(batch, {"prompt": "scene", "seed": 42})

    load_order = ("te", "dit", "vae")
    assert [name for event, name in batch.events if event == "load"] == list(
        load_order[: load_order.index(stage) + 1]
    )
    assert batch.events[-2:] == [("release", stage), ("cleanup", "cuda")]
    assert not batch.cuda_resident


def test_failed_group_and_failed_decode_do_not_stop_batch(batch, caplog):
    batch.fail_denoise = "broken"
    batch.fail_decode = 2
    with pytest.raises(RuntimeError, match=r"Anima batch inference failed for 2 prompt operation\(s\)"):
        _run(
            batch,
            {"prompt": "broken", "seed": 1},
            {"prompt": "good", "seed": 2},
            {"prompt": "good", "seed": 3},
        )

    assert batch.generated == [("broken", (1,)), ("good", (2, 3))]
    assert batch.decoded == [3]
    assert "Error generating batch for prompt: broken" in caplog.text
    assert "Error decoding 16x32 batch output for seed 2" in caplog.text
    assert batch.events[-2:] == [("release", "vae"), ("cleanup", "cuda")]


def test_batch_deduplicates_escaped_prompts_and_contexts(batch):
    _run(
        batch,
        {"prompt": r"same\ntext", "negative_prompt": "shared", "seed": 1},
        {"prompt": "same\ntext", "negative_prompt": "shared", "seed": 2},
        {"prompt": "shared", "negative_prompt": r"same\ntext", "seed": 3},
    )

    assert batch.encoded == ["same\ntext", "shared"]
    assert batch.conditioned == [1.0, 2.0]
    assert [seeds for _, seeds in batch.generated] == [(1,), (2,), (3,)]


def test_batch_checks_all_inputs_before_model_load(batch, caplog):
    _run(batch)
    assert "No valid prompts found" in caplog.text
    with pytest.raises(ValueError, match="divisible by 16"):
        _run(batch, {"prompt": "valid"}, {"prompt": "invalid", "image_size_height": 17})
    assert not batch.events
