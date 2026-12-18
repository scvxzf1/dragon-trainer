from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from networks import lora_utils


def test_partial_split_q_lora_changes_only_q_slice(tmp_path):
    model_path = tmp_path / "base.safetensors"
    original = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    save_file({"blocks.0.self_attn.qkv_proj.weight": original}, str(model_path))
    down = torch.tensor([[1.0, 0.0]])
    up = torch.tensor([[2.0], [3.0]])
    merged = lora_utils.load_safetensors_with_lora(
        str(model_path),
        [{"lora_unet_blocks_0_self_attn_q_proj.lora_down.weight": down,
          "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight": up}],
        [1.0], torch.device("cpu"),
    )["blocks.0.self_attn.qkv_proj.weight"]
    assert torch.equal(merged[:2], original[:2] + up @ down)
    assert torch.equal(merged[2:], original[2:])


def test_unfused_projection_delta_shape_mismatch_raises():
    keys = {
        "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight",
        "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight",
    }
    with pytest.raises(ValueError, match="delta shape mismatch"):
        lora_utils._try_merge_unfused_lora(
            "blocks.0.self_attn.qkv_proj", keys,
            {"lora_unet_blocks_0_self_attn_q_proj.lora_down.weight": torch.ones(1, 2),
             "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight": torch.ones(3, 1)},
            1.0, torch.device("cpu"), torch.zeros(6, 2),
        )


def test_unused_lora_key_raises(tmp_path):
    model_path = tmp_path / "base.safetensors"
    save_file({"layer.weight": torch.zeros(2, 2)}, str(model_path))
    with pytest.raises(ValueError, match="typo.*lora_down"):
        lora_utils.load_safetensors_with_lora(
            str(model_path), [{"lora_unet_typo.lora_down.weight": torch.ones(1, 2)}],
            [1.0], torch.device("cpu"),
        )


@pytest.mark.parametrize("missing,unexpected", [(["expected"], []), ([], ["extra"])])
def test_krea2_inference_rejects_state_dict_mismatch(monkeypatch, missing, unexpected):
    from library.models.krea2_raw import inference_runner as runner
    from networks import lora_anima

    class DummyDit(torch.nn.Module):
        pass

    class DummyNetwork:
        def apply_to(self, *_args, **_kwargs): pass
        def load_state_dict(self, *_args, **_kwargs):
            return SimpleNamespace(missing_keys=missing, unexpected_keys=unexpected)

    monkeypatch.setattr(runner, "load_krea2_dit", lambda *_a, **_k: DummyDit())
    monkeypatch.setattr(runner, "prepare_krea2_attention", lambda *a, **k: "sdpa")
    monkeypatch.setattr(runner, "validate_krea2_attention_mode", lambda *a, **k: "sdpa")
    monkeypatch.setattr(runner, "prepare_krea2_attention", lambda *a, **k: "sdpa")
    import library.quantization.qtip_inference as qtip
    import library.inference.models as inference_models
    monkeypatch.setattr(qtip, "log_qtip_inference_summary", lambda *_a, **_k: None)
    monkeypatch.setattr(inference_models, "_load_lora_state_dict_for_inference", lambda *_a: {"lora_unet_x": torch.ones(1)})
    monkeypatch.setattr(inference_models, "_read_lora_metadata", lambda *_a: {})
    monkeypatch.setattr(inference_models, "_resolve_lora_multiplier_for_index", lambda *_a: 1.0)
    monkeypatch.setattr(lora_anima, "create_network_from_weights", lambda **_k: (DummyNetwork(), {}))
    monkeypatch.setattr(runner, "require_krea2_checkpoint_family", lambda _n: None)
    args = SimpleNamespace(
        dit="unused", attn_mode=None, compile=False, compile_blocks=False,
        lora_weight=["adapter.safetensors"], lora_multiplier=[1.0],
    )
    with pytest.raises(ValueError, match="adapter.safetensors.*state dict mismatch"):
        runner.load_krea2_dit_for_inference(args, torch.device("cpu"), torch.float32)


@pytest.mark.parametrize("missing,unexpected", [(["expected"], []), ([], ["extra"])])
def test_turbo_dmd_rejects_state_dict_mismatch(monkeypatch, missing, unexpected):
    from networks.methods import turbo_dmd

    class DummyNetwork:
        def apply_to(self, *_args, **_kwargs): pass
        def load_state_dict(self, *_args, **_kwargs):
            return SimpleNamespace(missing_keys=missing, unexpected_keys=unexpected)

    monkeypatch.setattr(turbo_dmd, "create_network", lambda **_kwargs: DummyNetwork())
    with pytest.raises(ValueError, match="state dict mismatch"):
        turbo_dmd.load_step_expert_student(
            object(), {}, {"ss_turbo_step_expert_K": "2", "ss_turbo_student_rank": "1"}
        )


def _dcw_artifact(path, *, omit=None, extra=False):
    from networks.dcw import FusionHead

    head = FusionHead(c_pool_dim=4, k=1, aux_dim=3)
    tensors = {
        f"head.{key}": value.detach().cpu().contiguous()
        for key, value in head.state_dict().items()
        if not key.startswith("sigma_mlp.") and key != omit
    }
    tensors.update({
        "centroid_c_pool": torch.zeros(4), "aux_mean": torch.zeros(3),
        "aux_std": torch.ones(3), "g_obs_mean": torch.zeros(1),
        "g_obs_std": torch.ones(1),
    })
    if extra:
        tensors["head.unexpected.weight"] = torch.zeros(1)
    save_file(tensors, str(path), metadata={
        "schema": "dcw_v5_lambda_scalar", "target_kind": "lambda_scalar",
        "k_warmup": "1", "n_steps": "2", "fei_obs": "off",
    })


def test_dcw_calibrator_allows_stripped_sigma_mlp(tmp_path):
    from library.inference.corrections.dcw_calibrator import OnlineDCWCalibrator

    path = tmp_path / "dcw.safetensors"
    _dcw_artifact(path)
    calibrator = OnlineDCWCalibrator.from_safetensors(path, device=torch.device("cpu"))
    assert calibrator.head is not None


@pytest.mark.parametrize("omit,extra", [("alpha_mlp.1.weight", False), (None, True)])
def test_dcw_calibrator_rejects_other_state_dict_mismatch(tmp_path, omit, extra):
    from library.inference.corrections.dcw_calibrator import OnlineDCWCalibrator

    path = tmp_path / "dcw.safetensors"
    _dcw_artifact(path, omit=omit, extra=extra)
    with pytest.raises(ValueError, match="dcw.safetensors.*state dict mismatch"):
        OnlineDCWCalibrator.from_safetensors(path, device=torch.device("cpu"))
