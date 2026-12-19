"""Fail-loud contracts for single-file text encoder checkpoint loaders."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


class _TinyTextModel(torch.nn.Module):
    def __init__(self, keys: tuple[str, ...]):
        super().__init__()
        self.config = SimpleNamespace(use_cache=True)
        for key in keys:
            parts = key.split(".")
            parent = self
            for index, part in enumerate(parts[:-1]):
                if part.isdigit():
                    while len(parent) <= int(part):
                        parent.append(torch.nn.Module())
                    parent = parent[int(part)]
                    continue
                if not hasattr(parent, part):
                    setattr(parent, part, torch.nn.ModuleList() if parts[index + 1].isdigit() else torch.nn.Module())
                parent = getattr(parent, part)
            if key.endswith("inv_freq"):
                parent.register_buffer(parts[-1], torch.ones(2), persistent=True)
            else:
                parent.register_parameter(parts[-1], torch.nn.Parameter(torch.ones(2, 2)))


ANIMA_KEYS = ("embed_tokens.weight", "layers.0.weight", "lm_head.weight", "rotary_emb.inv_freq")
MOSS_KEYS = ("embed_tokens.weight", "layers.0.weight", "lm_head.weight", "rotary_emb.inv_freq")


def _state(keys: tuple[str, ...], *, prefix: str = "") -> dict[str, torch.Tensor]:
    return {f"{prefix}{key}": torch.ones(2, 2) if not key.endswith("inv_freq") else torch.ones(2) for key in keys}


def _patch_anima(monkeypatch, tmp_path: Path):
    import sys

    from library.anima import weights

    class _Config:
        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

    class _CausalLM:
        def __init__(self, _config):
            self.model = _TinyTextModel(ANIMA_KEYS)

    monkeypatch.setattr(weights, "_get_qwen_config_dir", lambda _path: str(tmp_path))
    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *_a, **_k: SimpleNamespace(pad_token="p", eos_token="e")),
        Qwen3Config=_Config,
        Qwen3ForCausalLM=_CausalLM,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    return weights.load_qwen3_text_encoder


def _save_pt(path: Path, state: dict[str, torch.Tensor]) -> str:
    torch.save(state, path)
    return str(path)


@pytest.mark.parametrize(
    ("state", "match"),
    [
        ({"layers.0.weight": torch.ones(2, 2)}, "missing required keys"),
        ({**_state(ANIMA_KEYS), "layers.0.weight": torch.ones(3, 2)}, "shape mismatch"),
        ({**_state(ANIMA_KEYS), "mystery.weight": torch.ones(2, 2)}, "unknown unexpected keys"),
    ],
)
def test_anima_single_file_rejects_invalid_state(monkeypatch, tmp_path, state, match):
    load = _patch_anima(monkeypatch, tmp_path)
    path = _save_pt(tmp_path / "qwen.pt", state)
    with pytest.raises(ValueError, match=match):
        load(path)


def test_anima_single_file_allows_tied_rotary_and_quant_aux(monkeypatch, tmp_path):
    load = _patch_anima(monkeypatch, tmp_path)
    state = {
        "embed_tokens.weight": torch.ones(2, 2),
        "layers.0.weight": torch.ones(2, 2),
        "extra_quant_scale": torch.ones(1),
    }
    model, _ = load(_save_pt(tmp_path / "qwen.pt", state))
    assert model.layers[0].weight.shape == (2, 2)


def _patch_krea(monkeypatch):
    import sys

    from library.models.krea2_raw import strategy

    keys = ("language_model.layers.0.weight", "language_model.embed_tokens.weight", "visual.weight")

    class _Config:
        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

    class _ConditionalGeneration(torch.nn.Module):
        def __init__(self, _config):
            super().__init__()
            self.config = SimpleNamespace(use_cache=True)
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False)])
            self.model.language_model.embed_tokens = torch.nn.Embedding(2, 2)
            self.model.visual = torch.nn.Linear(2, 2, bias=False)

    fake_transformers = SimpleNamespace(
        Qwen3VLConfig=_Config,
        Qwen3VLForConditionalGeneration=_ConditionalGeneration,
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *_a, **_k: SimpleNamespace(pad_token="p", eos_token="e")),
        AutoModel=object,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    return strategy.load_krea2_text_encoder, keys


def test_krea2_single_file_pt_loads_and_missing_key_fails(monkeypatch, tmp_path):
    load, keys = _patch_krea(monkeypatch)
    path = _save_pt(tmp_path / "krea.pt", _state(keys))
    model, _ = load(path)
    assert model.model.language_model.layers[0].weight.shape == (2, 2)

    missing = dict(_state(keys))
    del missing["language_model.embed_tokens.weight"]
    with pytest.raises(ValueError, match="missing required keys"):
        load(_save_pt(tmp_path / "krea-missing.pt", missing))


def _patch_moss(monkeypatch, tmp_path: Path):
    from library.models.moss_image import text_encoder_runtime as runtime

    class _Config:
        pass

    class _Model(_TinyTextModel):
        config_class = _Config

        def __init__(self, config):
            super().__init__(MOSS_KEYS)
            self.config = config

    class _Transformers:
        Qwen3_5TextConfig = _Config
        Qwen3_5Config = _Config

    monkeypatch.setattr(runtime, "read_hf_config", lambda _path: {"model_type": "qwen3_5_text"})
    monkeypatch.setattr(runtime.MossTextEncoderRuntime, "_resolve_model_cls", lambda self, _cfg: _Model)
    monkeypatch.setitem(__import__("sys").modules, "transformers", _Transformers)
    return runtime.MossTextEncoderRuntime


@pytest.mark.parametrize(
    ("state", "match"),
    [
        ({"layers.0.weight": torch.ones(2, 2)}, "missing required keys"),
        ({**_state(MOSS_KEYS), "layers.0.weight": torch.ones(4, 2)}, "shape mismatch"),
        ({**_state(MOSS_KEYS), "mystery.weight": torch.ones(2, 2)}, "unknown unexpected keys"),
    ],
)
def test_moss_single_file_rejects_invalid_state(monkeypatch, tmp_path, state, match):
    runtime = _patch_moss(monkeypatch, tmp_path)
    path = _save_pt(tmp_path / "moss.pt", state)
    encoder = runtime(path, dtype=torch.bfloat16, device="cpu", quantization="bf16")
    with pytest.raises(ValueError, match=match):
        encoder._load_single_file()


def test_moss_single_file_allows_visual_quant_aux_tied_head_and_rotary(monkeypatch, tmp_path):
    runtime = _patch_moss(monkeypatch, tmp_path)
    state = {
        "embed_tokens.weight": torch.ones(2, 2),
        "layers.0.weight": torch.ones(2, 2),
        "visual.proj.weight": torch.ones(2, 2),
        "extra_quant_scale": torch.ones(1),
    }
    encoder = runtime(_save_pt(tmp_path / "moss.pt", state), dtype=torch.bfloat16, device="cpu", quantization="bf16")
    loaded = encoder._load_single_file()
    assert loaded.layers[0].weight.shape == (2, 2)


@pytest.mark.parametrize(
    ("key", "match"),
    [
        ("model.language_model.layers.0.mlp.up_proj.comfy_quant", "Unsupported MOSS ComfyUI text encoder"),
        ("model.language_model.layers.0.mlp.up_proj.qweight", "AutoGPTQ"),
    ],
)
def test_moss_single_file_fast_rejects_unsupported_quant_headers(monkeypatch, tmp_path, key, match):
    from safetensors.torch import save_file

    from library.models.moss_image import text_encoder_runtime as runtime

    def _boom(*_args, **_kwargs):
        raise AssertionError("model_cls must not be instantiated for unsupported quant headers")

    monkeypatch.setattr(runtime.MossTextEncoderRuntime, "_resolve_model_cls", _boom)
    path = tmp_path / "unsupported_quant.safetensors"
    save_file({key: torch.ones(1, dtype=torch.uint8)}, str(path))
    with pytest.raises(ValueError, match=match):
        encoder = runtime.MossTextEncoderRuntime(str(path), dtype=torch.bfloat16, device="cpu", quantization="auto")
        encoder._load_single_file()
