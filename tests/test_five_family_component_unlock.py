"""CPU contracts proving DiT, text encoder, and VAE unlocks across all five families."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from library.anima.checkpoint import resolve_checkpoint_files
from library.datasets.cache_governance import classify_sidecar_filename
from library.io.cache_names import text_cache_suffix
from library.models.component_loader_utils import (
    hf_pretrained_load_kwargs,
    is_prequantized_hf_dir,
    load_state_dict_from_path,
    place_loaded_module,
    resolve_hf_component_dir,
)
from library.models.moss_image.cache_policy import (
    resolve_text_encoder_path,
    resolve_tokenizer_path as resolve_moss_tokenizer_path,
    validate_quantization,
)
from library.models.moss_image.inference_runner import MossImageInferenceRunner
from library.models.moss_image.text_encoder_runtime import MossTextEncoderRuntime
from library.models.qwen_image_2_1.strategy import resolve_tokenizer_path as resolve_qwen21_tokenizer
from library.training.compat_matrix import check_training_compat
from tests.web_config_test_support import _write_selected_checkpoint_preflight_config
from web.services import config_service, image_test_service


def _write_hf_dir(
    root: Path,
    *,
    config: dict,
    weights: dict[str, torch.Tensor] | None = None,
    tokenizer: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(weights or {"dummy.weight": torch.ones(1)}, str(root / "model.safetensors"))
    if tokenizer:
        (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    return root


class _FakeHFModel(torch.nn.Module):
    def __init__(self, *, quantized: bool = False, device_map: dict | None = None, hidden_size: int = 4096):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
        self.is_quantized = quantized
        self.hf_device_map = device_map
        self.config = SimpleNamespace(use_cache=True, hidden_size=hidden_size)
        self.to_calls: list[tuple[tuple, dict]] = []

    def to(self, *args, **kwargs):
        self.to_calls.append((args, kwargs))
        if "dtype" in kwargs and kwargs["dtype"] is not None and self.is_quantized:
            raise ValueError("must not cast quantized weights")
        return self


def test_component_loader_utils_prequant_and_sharded(tmp_path: Path) -> None:
    top = _write_hf_dir(
        tmp_path / "top",
        config={"model_type": "qwen3_5_text", "quantization_config": {"quant_method": "compressed-tensors"}},
    )
    nested = _write_hf_dir(
        tmp_path / "nested" / "text_encoder",
        config={"model_type": "qwen3_5", "text_config": {"quantization_config": {"quant_method": "w4a8"}}},
    )
    plain = _write_hf_dir(tmp_path / "plain", config={"model_type": "qwen3"})

    assert resolve_hf_component_dir(tmp_path / "nested", "text_encoder") == nested
    assert is_prequantized_hf_dir(top) is True
    assert is_prequantized_hf_dir(tmp_path / "nested", component="text_encoder") is True
    assert is_prequantized_hf_dir(plain) is False

    kwargs = hf_pretrained_load_kwargs(top, dtype=torch.bfloat16, device="cuda:0")
    assert kwargs["torch_dtype"] == "auto"
    assert kwargs["device_map"] == {"": "cuda:0"}

    quant_model = _FakeHFModel(quantized=True, device_map={"": "cuda:0"})
    place_loaded_module(quant_model, device="cuda:0", dtype=torch.bfloat16)
    assert quant_model.to_calls == []

    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    save_file({"a": torch.tensor([1.0])}, str(shard_dir / "part-00001.safetensors"))
    save_file({"b": torch.tensor([2.0])}, str(shard_dir / "part-00002.safetensors"))
    (shard_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "part-00001.safetensors", "b": "part-00002.safetensors"}}),
        encoding="utf-8",
    )
    loaded = load_state_dict_from_path(shard_dir)
    assert set(loaded) == {"a", "b"}


def test_moss_auto_mode_and_prequantized_te_unlock(tmp_path: Path, monkeypatch) -> None:
    import transformers

    assert validate_quantization("auto") == "auto"
    assert text_cache_suffix("moss_image", moss_te_quantization="auto") == "_moss_image_te_auto.safetensors"
    classified = classify_sidecar_filename("img_moss_image_te_auto.safetensors")
    assert classified is not None and classified["moss_quant"] == "auto"

    report = check_training_compat({
        "model_family": "moss_image",
        "moss_te_quantization": "auto",
        "mixed_precision": "bf16",
        "network_train_unet_only": True,
        "use_vae_cache": True,
        "use_text_cache": True,
    })
    assert report.ok

    norm = image_test_service._normalize_moss_image_test_options(
        {"moss_te_quantization": "auto"},
        {},
        runtime_dtype="bf16",
        text_encoder_dtype="same",
        width=64,
        height=64,
    )
    assert norm == {"moss_te_quantization": "auto"}

    qwen_w4a8 = _write_hf_dir(
        tmp_path / "qwen3.5_9b_w4a8",
        config={
            "model_type": "qwen3_5_text",
            "quantization_config": {"quant_method": "compressed-tensors"},
        },
        tokenizer=True,
    )
    assert resolve_text_encoder_path(str(qwen_w4a8)) == str(qwen_w4a8)
    assert resolve_moss_tokenizer_path(str(qwen_w4a8)) == str(qwen_w4a8)

    # Even with moss_te_quantization="nf4", prequantized checkpoint must bypass CPU CUDA lock and bnb config.
    args = SimpleNamespace(
        sampler="euler",
        image_size=[64, 64],
        lora_weight=None,
        moss_te_quantization="nf4",
        device=torch.device("cpu"),
        text_encoder_cpu=True,
        runtime_dtype="bf16",
        text_encoder_dtype="bf16",
        text_encoder=str(qwen_w4a8),
    )
    MossImageInferenceRunner.validate(args)

    captured = {}

    class _FakeQwen35TextModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            captured["path"] = path
            captured["kwargs"] = kwargs
            return _FakeHFModel(quantized=True)

    import sys

    _ = getattr(transformers, "Qwen3_5TextModel", None)
    live_transformers = sys.modules["transformers"]
    monkeypatch.setattr(live_transformers, "Qwen3_5TextModel", _FakeQwen35TextModel)
    for quant in ("nf4", "bf16", "auto"):
        captured.clear()
        rt = MossTextEncoderRuntime(str(qwen_w4a8), dtype=torch.bfloat16, device="cpu", quantization=quant)
        assert rt._resolve_model_cls({"model_type": "qwen3_5_text"}) is _FakeQwen35TextModel
        loaded = rt._load()
        assert captured["path"] == str(qwen_w4a8)
        assert captured["kwargs"]["dtype"] == "auto"
        assert "quantization_config" not in captured["kwargs"]
        assert loaded.to_calls == [((()), {"device": torch.device("cpu")})]


def test_moss_single_file_and_prequant_dit_vae_unlock(tmp_path: Path, monkeypatch) -> None:
    from library.models.moss_image.dit import MOSSImageTransformer
    from library.models.moss_image.weights import load_moss_transformer, load_moss_vae

    tiny = MOSSImageTransformer(dim=32, ffn_dim=48, num_heads=1, num_layers=1, text_dim=8, freq_dim=8)
    single_dit = tmp_path / "moss_dit.safetensors"
    sd = {f"model.diffusion_model.{k}": v for k, v in tiny.state_dict().items()}
    sd["extra_quant_scale"] = torch.ones(1)
    save_file(sd, str(single_dit))
    loaded_dit = load_moss_transformer(
        single_dit,
        dtype=torch.bfloat16,
        device="cpu",
        config={"dim": 32, "ffn_dim": 48, "num_heads": 1, "num_layers": 1, "text_dim": 8, "freq_dim": 8},
    )
    assert loaded_dit.rope.bands.dtype == torch.float32
    assert not loaded_dit.rope.bands.is_meta

    import diffusers

    class _DummyVae(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
            self.config = SimpleNamespace(latent_channels=32, patch_size=(2, 2))
            self.bn = SimpleNamespace(num_features=128)
            self.is_quantized = True
            self.hf_device_map = {"": "cpu"}

        def to(self, *args, **kwargs):
            if "dtype" in kwargs and kwargs["dtype"] is not None:
                raise AssertionError("must not cast prequantized VAE")
            return self

    prequant_vae = _write_hf_dir(
        tmp_path / "moss_vae_quant" / "vae",
        config={"quantization_config": {"quant_method": "fp8"}},
    )
    monkeypatch.setattr(
        diffusers.AutoencoderKLFlux2,
        "from_pretrained",
        classmethod(lambda cls, *_a, **_k: (_DummyVae(), {})),
    )
    loaded_vae = load_moss_vae(str(prequant_vae), dtype=torch.bfloat16, device="cpu")
    assert all(not p.requires_grad for p in loaded_vae.parameters())


def test_anima_krea_zimage_qwen21_unlock_prequant_and_dirs(tmp_path: Path, monkeypatch) -> None:
    import transformers
    from library.anima.weights import load_qwen3_text_encoder
    from library.models.krea2_raw.strategy import load_krea2_text_encoder
    from library.models.qwen_image_2_1.weights import load_qwen_image_2_1_text_encoder
    from library.models.z_image.weights import load_z_image_text_encoder

    # 1. Anima dir checkpoint resolution
    dit_dir = tmp_path / "anima_dit_dir"
    dit_dir.mkdir()
    shard = dit_dir / "model.safetensors"
    save_file({"blocks.0.self_attn.q_proj.weight": torch.ones(4, 4)}, str(shard))
    assert resolve_checkpoint_files(str(dit_dir)) == (shard.resolve(),)

    # 2. Prequantized HF TE dir across Anima, Krea-2, Z-Image, Qwen 2.1
    te_dir = _write_hf_dir(
        tmp_path / "shared_qwen_w4a8",
        config={"model_type": "qwen3", "hidden_size": 2560, "quantization_config": {"quant_method": "w4a8"}},
        tokenizer=True,
    )
    seen_calls: list[tuple[str, dict]] = []

    class _FakeLoader:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            seen_calls.append((path, kwargs))
            return _FakeHFModel(quantized=True, hidden_size=2560)

    for name in ("AutoModelForCausalLM", "Qwen3VLForConditionalGeneration", "Qwen3Model"):
        _ = getattr(transformers, name, None)
        monkeypatch.setattr(transformers, name, _FakeLoader)
    _ = getattr(transformers, "AutoTokenizer", None)
    seen_tokenizers: list[str] = []
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda path, **_kw: seen_tokenizers.append(str(path)) or SimpleNamespace(pad_token=None, eos_token="<eos>"),
    )

    anima_te, _ = load_qwen3_text_encoder(str(te_dir), dtype=torch.bfloat16, device="cpu")
    krea_te, _ = load_krea2_text_encoder(str(te_dir), dtype=torch.bfloat16, device="cpu")
    z_te = load_z_image_text_encoder(str(te_dir), dtype=torch.bfloat16, device="cpu")
    q21_te = load_qwen_image_2_1_text_encoder(str(te_dir), dtype=torch.bfloat16, device="cpu")

    assert all(call_kwargs["torch_dtype"] == "auto" for _, call_kwargs in seen_calls)
    for m in (anima_te, krea_te, z_te, q21_te):
        assert all("dtype" not in kw or kw["dtype"] is None for _, kw in m.to_calls)
    assert seen_tokenizers == [str(te_dir), str(te_dir)]
    assert resolve_qwen21_tokenizer(str(te_dir)) == str(te_dir)


@pytest.mark.parametrize("family", ["anima", "krea2_raw", "z_image", "qwen_image_2_1", "moss_image"])
def test_preflight_accepts_hf_dir_and_single_file_across_all_families(
    tmp_path: Path, monkeypatch, family: str
) -> None:
    _write_selected_checkpoint_preflight_config(tmp_path, monkeypatch, [])
    configs = tmp_path / "configs"
    dit_dir = _write_hf_dir(tmp_path / "models" / "dit_dir", config={})
    te_dir = _write_hf_dir(
        tmp_path / "models" / "te_dir",
        config={"quantization_config": {"quant_method": "w4a8"}},
        tokenizer=True,
    )
    vae_file = tmp_path / "models" / "vae.safetensors"
    vae_file.write_bytes(b"vae")

    lines = [
        f'model_family = "{family}"',
        'source_image_dir = "image_dataset/selected"',
        f'pretrained_model_name_or_path = "{dit_dir}"',
        f'qwen3 = "{te_dir}"',
        f'vae = "{vae_file}"',
        'output_name = "unlock-test"',
        'mixed_precision = "bf16"',
        'base_compute = "bf16"',
        'max_train_steps = 1',
    ]
    if family == "moss_image":
        lines.extend([
            'moss_te_quantization = "auto"',
            'network_module = "networks.lora_anima"',
            'network_train_unet_only = true',
            'use_vae_cache = true',
            'use_text_cache = true',
            'attn_mode = "torch"',
            'selective_checkpoint = "off"',
            'timestep_sampling = "uniform"',
            'weighting_scheme = "none"',
            'loss_type = "l2"',
            'sample_sampler = "euler"',
            'caption_dropout_rate = 0.0',
        ])
    elif family == "z_image":
        lines.extend([
            'discrete_flow_shift = 6.0',
            'timestep_sampling = "uniform"',
            'weighting_scheme = "none"',
        ])
    (configs / "imported" / "unlock.toml").write_text("\n".join(lines), encoding="utf-8")

    result = config_service.preflight_training_config(
        "lora", "default", "imported", config_file="configs/imported/unlock.toml"
    )
    checks = {item["key"]: item for item in result["checks"]}
    assert checks["pretrained_model_name_or_path"]["level"] == "ok"
    assert checks["qwen3"]["level"] == "ok"
    assert checks["vae"]["level"] in {"ok", "warning"}
    assert result["ok"] is True


def test_z_image_and_anima_accept_non_safetensors_pt_files(tmp_path: Path, monkeypatch) -> None:
    from library.anima.checkpoint import inspect_anima_checkpoint
    from library.anima.weights import _transform_anima_state_dict
    from library.models.z_image.weights import _single_file

    pt_file = tmp_path / "model.pt"
    torch.save(
        {
            **{f"net.blocks.{i}.self_attn.q_proj.weight": torch.ones(2048, 2048) for i in range(28)},
            **{f"net.blocks.{i}.self_attn.q_norm.weight": torch.ones(128) for i in range(28)},
        },
        str(pt_file),
    )
    assert _single_file(str(pt_file)) == pt_file
    assert resolve_checkpoint_files(str(pt_file)) == (pt_file.resolve(),)
    layout = inspect_anima_checkpoint(str(pt_file))
    assert layout.num_blocks == 28

    transformed = _transform_anima_state_dict(
        {
            "net.blocks.0.self_attn.q_proj.weight": torch.ones(2, 2),
            "net.blocks.0.self_attn.k_proj.weight": torch.ones(2, 2),
            "net.blocks.0.self_attn.v_proj.weight": torch.ones(2, 2),
        },
        dit_weight_dtype=torch.bfloat16,
        target_device="cpu",
    )
    assert transformed["blocks.0.self_attn.qkv_proj.weight"].shape == (6, 2)
    assert transformed["blocks.0.self_attn.qkv_proj.weight"].dtype == torch.bfloat16


def test_moss_and_qwen21_tokenizer_fallbacks_and_runtime_ignores_quant_cast(
    tmp_path: Path, monkeypatch
) -> None:
    import sys
    from library.models.moss_image.text import MossImageTokenizeStrategy
    from library.models.qwen_image_2_1.strategy import QwenImage21TokenizeStrategy

    te_dir = _write_hf_dir(
        tmp_path / "qwen3.5_9b_w4a8",
        config={"model_type": "qwen3_5_text", "quantization_config": {"quant_method": "compressed-tensors"}},
        tokenizer=True,
    )

    class _MinimalTokenizer:
        pad_token_id = None
        _pad_token = None
        eos_token = "<eos>"
        eos_token_id = 999
        chat_template = None

        @property
        def pad_token(self):
            return self._pad_token

        @pad_token.setter
        def pad_token(self, value):
            self._pad_token = value
            self.pad_token_id = 999 if value == "<eos>" else None

        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]

        def __call__(self, prompt, **_kwargs):
            self.last_prompt = prompt
            return {
                "input_ids": torch.tensor([[1, 2]]),
                "attention_mask": torch.tensor([[1, 1]]),
            }

    _ = getattr(sys.modules["transformers"], "AutoTokenizer", None)
    live_transformers = sys.modules["transformers"]
    tok = _MinimalTokenizer()

    def _fake_tok(_path, **_kw):
        tok.pad_token = None
        return tok

    monkeypatch.setattr(live_transformers.AutoTokenizer, "from_pretrained", _fake_tok)
    moss_tok = MossImageTokenizeStrategy(str(te_dir))
    assert moss_tok.tokenizer.pad_token == "<eos>"
    assert moss_tok.tokenizer.pad_token_id == 999
    out = moss_tok.tokenize("hello")
    assert len(out) == 2 and "<|im_start|>user\nhello<|im_end|>" in tok.last_prompt

    # Qwen 2.1 should warn rather than raise when pad_token_id != 151643.
    tok2 = _MinimalTokenizer()
    tok2.pad_token_id = 999
    monkeypatch.setattr(live_transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_k: tok2)
    q21_tok = QwenImage21TokenizeStrategy(str(te_dir))
    assert q21_tok.tokenizer.pad_token_id == 999

    # MOSS runtime ignores non-BF16 dtype casts on prequantized/auto checkpoints.
    rt = MossTextEncoderRuntime(str(te_dir), dtype=torch.float16, device="cpu", quantization="auto")
    assert rt.to(dtype=torch.float16) is rt
    rt_nf4_prequant = MossTextEncoderRuntime(str(te_dir), dtype=torch.float16, device="cpu", quantization="nf4")
    assert rt_nf4_prequant.to(dtype=torch.float16) is rt_nf4_prequant


def test_shared_vae_placement_skips_quantized_dtype_cast() -> None:
    q_vae = _FakeHFModel(quantized=True, device_map={"": "cpu"})
    placed = place_loaded_module(q_vae, device="cpu", dtype=torch.float16)
    assert placed is q_vae
    assert q_vae.to_calls == []
