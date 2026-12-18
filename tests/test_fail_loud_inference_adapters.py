from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from library.inference import models
from library.inference import batch_runner


def test_header_reads_torch_checkpoint_without_metadata(tmp_path):
    path = tmp_path / "adapter.pt"
    torch.save(
        {
            "lora_unet_blocks_0_mlp.lora_down.weight": torch.ones(2, 4),
            "lora_unet_blocks_0_mlp.lora_up.weight": torch.ones(4, 2),
        },
        path,
    )

    keys, metadata = models._read_lora_header(str(path))

    assert len(keys) == 2
    assert metadata == {}
    assert models._classify_adapter_capability(str(path)).kind == "LoRA"


def test_corrupt_and_unsupported_adapter_headers_include_path(tmp_path):
    corrupt = tmp_path / "broken.safetensors"
    corrupt.write_text("not a checkpoint")
    unsupported = tmp_path / "adapter.json"
    unsupported.write_text("{}")

    for path in (corrupt, unsupported):
        with pytest.raises(ValueError, match=str(path)):
            models._read_lora_header(str(path))


def test_unknown_or_unrecognized_adapter_layout_fails_closed(tmp_path):
    unknown_spec = tmp_path / "unknown.safetensors"
    save_file(
        {"some.weight": torch.ones(1)},
        unknown_spec,
        metadata={"ss_network_spec": "future_adapter"},
    )
    unrecognized = tmp_path / "unrecognized.safetensors"
    save_file({"some.weight": torch.ones(1)}, unrecognized)

    with pytest.raises(ValueError, match="ss_network_spec"):
        models._classify_adapter_capability(str(unknown_spec))
    with pytest.raises(ValueError, match="unrecognized adapter layout"):
        models._classify_adapter_capability(str(unrecognized))


def test_header_peeks_propagate_read_errors(tmp_path):
    path = tmp_path / "broken.safetensors"
    path.write_text("broken")

    with pytest.raises(ValueError, match=str(path)):
        models._read_lora_metadata(str(path))
    with pytest.raises(ValueError, match=str(path)):
        models._has_te_keys(str(path))
    with pytest.raises(ValueError, match=str(path)):
        models._is_chimera_moe(str(path))


def test_state_dict_mismatch_reports_path_and_both_key_lists(tmp_path):
    path = tmp_path / "adapter.safetensors"
    info = SimpleNamespace(missing_keys=["required.weight"], unexpected_keys=["extra"])

    with pytest.raises(ValueError, match=str(path)) as exc_info:
        models._raise_state_dict_mismatch(str(path), info, context="P-GRAFT")

    message = str(exc_info.value)
    assert "required.weight" in message
    assert "extra" in message


def test_batch_denoise_reports_failures_after_attempting_remaining_groups(monkeypatch):
    calls = []

    def denoise_group(_model, group_args, _contexts, _settings, _pending):
        prompt = group_args[0].prompt
        calls.append(prompt)
        if prompt == "broken":
            raise RuntimeError("denoise failed")

    monkeypatch.setattr(batch_runner, "_denoise_group", denoise_group)
    args = [
        SimpleNamespace(
            prompt=prompt, negative_prompt="", image_size=[16, 16],
            infer_steps=2, guidance_scale=1.0, flow_shift=1.0, sampler="euler",
        )
        for prompt in ("broken", "good")
    ]
    keys = [("broken", ""), ("good", "")]
    contexts = {"broken": {}, "good": {}, "": {}}

    with pytest.raises(RuntimeError, match="denoise failed"):
        batch_runner._denoise_batch(
            None, args, keys, contexts, SimpleNamespace(device=torch.device("cpu")), 1
        )

    assert calls == ["broken", "good"]
