"""Unit tests for MOSS-Image NF4 text encoder FP16 compute path on SM75."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from library.models.moss_image import text_encoder_runtime as rt


@pytest.mark.parametrize(
    ("device_str", "is_rocm", "native_bf16", "cap", "expected"),
    [
        ("cuda:0", False, False, (7, 5), True),
        ("cuda:0", True, False, (7, 5), False),
        ("cuda:0", False, True, (8, 6), False),
        ("cuda:0", False, False, (7, 0), False),
        ("cuda:0", False, False, (6, 1), False),
        ("cpu", False, False, (7, 5), False),
    ],
)
def test_sm75_nf4_fp16_compute_gate(
    device_str: str, is_rocm: bool, native_bf16: bool, cap: tuple[int, int], expected: bool
) -> None:
    with (
        patch.object(rt.device_backend, "is_rocm_backend", return_value=is_rocm),
        patch.object(rt.device_backend, "device_supports_native_bf16", return_value=native_bf16),
        patch.object(rt.torch.cuda, "get_device_capability", return_value=cap),
    ):
        assert rt._sm75_nf4_fp16_compute(torch.device(device_str)) is expected


def test_require_bitsandbytes_allows_sm75_fp16_and_rejects_sm70() -> None:
    fake_bnb_cls = MagicMock()
    with (
        patch.object(rt.device_backend, "is_rocm_backend", return_value=False),
        patch.object(rt.device_backend, "device_supports_native_bf16", return_value=False),
        patch.object(rt.torch.cuda, "get_device_capability", return_value=(7, 5)),
        patch.dict(
            "sys.modules",
            {
                "bitsandbytes": MagicMock(),
                "accelerate": MagicMock(),
                "transformers": SimpleNamespace(BitsAndBytesConfig=fake_bnb_cls),
            },
        ),
    ):
        cls, compute_dtype = rt._require_bitsandbytes(torch.device("cuda", 0))
        assert cls is fake_bnb_cls
        assert compute_dtype is torch.float16

    with (
        patch.object(rt.device_backend, "is_rocm_backend", return_value=False),
        patch.object(rt.device_backend, "device_supports_native_bf16", return_value=False),
        patch.object(rt.torch.cuda, "get_device_capability", return_value=(7, 0)),
    ):
        with pytest.raises(RuntimeError, match="native BF16 compute"):
            rt._require_bitsandbytes(torch.device("cuda", 0))


def test_cast_nf4_module_to_fp16_updates_quant_state_and_bf16_tensors() -> None:
    mod = torch.nn.Module()
    lin = torch.nn.Linear(4, 4, bias=True, dtype=torch.bfloat16)
    lin.compute_dtype = torch.bfloat16
    qstate = SimpleNamespace(dtype=torch.bfloat16)
    lin.weight.quant_state = qstate
    mod.lin = lin
    mod.register_buffer("buf", torch.ones(2, dtype=torch.bfloat16))
    mod.register_buffer("idx", torch.ones(2, dtype=torch.long))

    converted = rt._cast_nf4_module_to_fp16(mod)
    assert converted == 1
    assert qstate.dtype is torch.float16
    assert lin.compute_dtype is torch.float16
    assert lin.weight.dtype is torch.float16
    assert lin.bias.dtype is torch.float16
    assert mod.buf.dtype is torch.float16
    assert mod.idx.dtype is torch.long


def test_forward_preserves_bf16_output_contract_under_sm75_fp16(tmp_path) -> None:
    (tmp_path / "config.json").write_text("{}")
    runtime = rt.MossTextEncoderRuntime(str(tmp_path), dtype=torch.bfloat16, device="cpu", quantization="nf4")
    runtime._compute_dtype = torch.float16
    fake_out = SimpleNamespace(last_hidden_state=torch.ones(1, 3, 4, dtype=torch.float16))
    fake_enc = MagicMock(return_value=fake_out)
    with patch.object(runtime, "_load", return_value=fake_enc):
        res = runtime(input_ids=torch.ones(1, 3, dtype=torch.long))
    assert res.last_hidden_state.dtype is torch.bfloat16
