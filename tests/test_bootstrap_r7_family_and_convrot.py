from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from library.runtime.convrot import apply
from library.training.adaptive_runtime import native_family
from library.training.bootstrap import TrainingBootstrap


def test_native_fp16_residual_uses_environment_family(monkeypatch):
    monkeypatch.setenv("ANIMA_MODEL_FAMILY", "krea2_raw")
    args = SimpleNamespace(mixed_precision="fp16", adaptive_precision="native_fp16")
    unet = object()
    guards = Mock()
    monkeypatch.setattr(native_family, "execution_guards", guards)

    assert TrainingBootstrap.maybe_enable_fp32_residual(
        args, unet, anima_cls=SimpleNamespace
    )
    guards.assert_called_once_with(unet, "krea2_raw")


@pytest.mark.parametrize("field", ["base_compute", "_convrot_apply_result"])
def test_convrot_propagates_write_errors(monkeypatch, field):
    class Args:
        base_compute = "w8a16_convrot"

        def __setattr__(self, name, value):
            if name == field:
                raise RuntimeError(f"cannot write {name}")
            super().__setattr__(name, value)

    monkeypatch.setenv("ANIMA_CONVROT_HADAMARD", "sylvester")
    result = apply.ConvRotApplyResult(
        patches=[], skipped=[], mode="w8a16", scope="mlp", group_size=256
    )
    monkeypatch.setattr(apply, "apply_convrot_to_lora_network", Mock(return_value=result))

    with pytest.raises(RuntimeError, match=f"cannot write {field}"):
        TrainingBootstrap.maybe_apply_convrot_base(Args(), object())
