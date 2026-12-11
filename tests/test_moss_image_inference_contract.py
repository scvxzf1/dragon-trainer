"""Standalone MOSS-Image text-encoder placement and quantization contracts."""

from types import SimpleNamespace

import pytest
import torch

from library.inference.family_runner import FamilyInferenceRunner
from library.models.moss_image import inference_runner as moss_runner
from library.models.moss_image.inference_runner import MossImageInferenceRunner
from library.models.moss_image.text_encoder_runtime import MossTextEncoderRuntime


def _moss_args(**overrides):
    values = {
        "sampler": "euler",
        "image_size": [64, 64],
        "lora_weight": None,
        "moss_te_quantization": "nf4",
        "device": torch.device("cuda:0"),
        "text_encoder_cpu": False,
        "runtime_dtype": "bf16",
        "text_encoder_dtype": "bf16",
        "text_encoder": "text-encoder",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_moss_nf4_rejects_cpu_text_stage_before_loading():
    with pytest.raises(SystemExit, match="--moss_te_quantization bf16"):
        MossImageInferenceRunner.validate(_moss_args(device=torch.device("cpu")))

    with pytest.raises(SystemExit, match="--moss_te_quantization bf16"):
        MossImageInferenceRunner.validate(
            _moss_args(text_encoder_cpu=True)
        )


def test_moss_bf16_allows_explicit_cpu_text_stage():
    args = _moss_args(
        device=torch.device("cpu"),
        text_encoder_cpu=True,
        moss_te_quantization="bf16",
    )

    MossImageInferenceRunner.validate(args)


def test_moss_rejects_non_bf16_text_compute_before_loading():
    with pytest.raises(SystemExit, match="--text_encoder_dtype bf16"):
        MossImageInferenceRunner.validate(
            _moss_args(runtime_dtype="fp16", text_encoder_dtype="same")
        )


@pytest.mark.parametrize(
    "quantization,text_encoder_cpu,expected_device",
    [
        ("nf4", False, torch.device("cuda:1")),
        ("bf16", True, torch.device("cpu")),
    ],
)
def test_moss_loader_receives_resolved_text_stage_device(
    monkeypatch,
    quantization,
    text_encoder_cpu,
    expected_device,
):
    seen = {}

    def fake_loader(path, *, dtype, device, quantization):
        seen.update(
            path=path,
            dtype=dtype,
            device=device,
            quantization=quantization,
        )
        return object()

    monkeypatch.setattr(moss_runner, "load_moss_text_encoder", fake_loader)
    args = _moss_args(
        device=torch.device("cuda:1"),
        moss_te_quantization=quantization,
        text_encoder_cpu=text_encoder_cpu,
    )
    text_encoder_device = MossImageInferenceRunner._resolve_text_encoder_device(
        args,
        torch.device("cuda:1"),
    )

    MossImageInferenceRunner._load_text_encoder(args, text_encoder_device)

    assert seen == {
        "path": "text-encoder",
        "dtype": torch.bfloat16,
        "device": expected_device,
        "quantization": quantization,
    }


def test_inference_cli_exposes_moss_text_quantization():
    import inference

    base = ["--text_encoder", "te", "--save_path", "out", "--prompt", "p"]
    assert inference.parse_args(base).moss_te_quantization == "nf4"
    assert (
        inference.parse_args(
            [*base, "--moss_te_quantization", "bf16"]
        ).moss_te_quantization
        == "bf16"
    )


def test_moss_sampler_uses_default_flow_shift(monkeypatch):
    from inference import parse_args

    args = parse_args([
        "--model_family", "moss_image", "--prompt", "p",
        "--dit", "dit", "--text_encoder", "te", "--save_path", "out",
        "--device", "cpu", "--moss_te_quantization", "bf16", "--seed", "7",
    ])
    latent = object()

    def sample(*_args, flow_shift, **_kwargs):
        assert flow_shift == 5.0
        return latent

    monkeypatch.setattr(moss_runner, "load_moss_text_encoder", lambda *args, **kwargs: object())
    monkeypatch.setattr(MossImageInferenceRunner, "_encode_conditions", lambda *args: (None, None))
    monkeypatch.setattr(moss_runner, "load_moss_transformer", lambda *args, **kwargs: object())
    monkeypatch.setattr(moss_runner, "generate_moss_image", sample)

    result = MossImageInferenceRunner().generate_latent(
        args,
        SimpleNamespace(device=torch.device("cpu"), runtime_dtype=torch.bfloat16),
    )

    assert result is latent
    assert args.flow_shift is None


@pytest.mark.parametrize("fail_operation", [False, True])
def test_moss_text_stage_releases_encoder_on_success_and_failure(
    tmp_path,
    fail_operation,
):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    text_encoder = MossTextEncoderRuntime(
        str(tmp_path),
        dtype=torch.bfloat16,
        device="cpu",
        quantization="bf16",
    )
    text_encoder._encoder = object()
    runtime = FamilyInferenceRunner(
        "moss_image",
        torch.device("cpu"),
        cleanup=lambda _device: None,
    )

    def operation(encoder):
        assert encoder is text_encoder
        if fail_operation:
            raise RuntimeError("encoding failed")
        return "encoded"

    if fail_operation:
        with pytest.raises(RuntimeError, match="encoding failed"):
            runtime.run_text(lambda: text_encoder, operation)
    else:
        assert runtime.run_text(lambda: text_encoder, operation) == "encoded"

    assert text_encoder._encoder is None


def test_moss_vae_loader_disables_parameter_gradients(monkeypatch, tmp_path):
    import diffusers
    from library.models.moss_image.weights import load_moss_vae

    (tmp_path / "vae").mkdir()
    (tmp_path / "vae" / "config.json").write_text("{}", encoding="utf-8")

    class _DummyVae(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
            self.config = SimpleNamespace(latent_channels=32, patch_size=(2, 2))
            self.bn = SimpleNamespace(num_features=128)

    dummy = _DummyVae()
    assert dummy.weight.requires_grad is True
    monkeypatch.setattr(
        diffusers.AutoencoderKLFlux2,
        "from_pretrained",
        classmethod(lambda cls, *_args, **_kwargs: (dummy, {})),
    )

    loaded = load_moss_vae(str(tmp_path), dtype=torch.bfloat16, device="cpu")
    assert loaded is dummy
    assert loaded.training is False
    assert all(not param.requires_grad for param in loaded.parameters())


def test_decode_moss_latent_runs_under_no_grad():
    from PIL import Image
    from library.models.moss_image.training_preview import decode_moss_latent

    seen = {}

    class _DummyDecodeVae(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
            self.config = SimpleNamespace(batch_norm_eps=1e-5)
            self.bn = SimpleNamespace(
                running_mean=torch.zeros(128, dtype=torch.float32),
                running_var=torch.ones(128, dtype=torch.float32),
            )

        @property
        def dtype(self):
            return self.scale.dtype

        def decode(self, native, return_dict=False):
            seen["grad_enabled"] = torch.is_grad_enabled()
            pixels = native[:, :3] + self.scale
            return (pixels,)

    vae = _DummyDecodeVae()
    latent = torch.zeros(1, 128, 4, 4, dtype=torch.float32, requires_grad=True)
    image = decode_moss_latent(vae, latent)

    assert seen == {"grad_enabled": False}
    assert isinstance(image, Image.Image)
    assert image.size == (8, 8)
