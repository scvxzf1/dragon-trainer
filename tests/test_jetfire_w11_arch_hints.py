"""CPU-only checks for Jetfire architecture hints in preflight and worker logs."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from library.training import bootstrap_helpers
from library.training.compat.quant_checks import jetfire_arch_warning
from library.training.compat_matrix import check_training_compat
from web.services.config import preflight_compat
from web.services.config.compat_messages_zh import (
    STATIC_COMPAT_MESSAGES_ZH,
    format_compat_web_message,
)

GENERIC = "jetfire_arch_unverified_sm80_plus"
FALLBACK = "jetfire_arch_unverified_pre_sm75"
DENSE = "forward_int8_backward_bf16"
CONFIG = {"base_compute": "w8a8_jetfire", "compat_unverified_policy": "strict"}


def _hints(result):
    return [item for item in result.warnings if item.code.startswith("jetfire_arch_")]


@pytest.mark.parametrize("cap", [(7, 5), (8, 6), None])
def test_tuned_or_unknown_architecture_is_quiet(cap):
    assert jetfire_arch_warning(cap) is None
    result = check_training_compat(CONFIG, device_capability=cap)
    assert result.ok and not _hints(result)


def test_inactive_jetfire_is_quiet():
    result = check_training_compat({"base_compute": "bf16"}, selected_device_capabilities=((7, 0), (8, 9)))
    assert not _hints(result)


@pytest.mark.parametrize("cap", [(8, 0), (8, 9), (9, 0), (10, 0)])
def test_generic_kernel_hint_is_nonblocking_under_strict_policy(cap):
    result = check_training_compat(CONFIG, device_capability=cap)
    assert result.unverified_policy == "strict" and result.ok and not result.relaxed
    hint, = _hints(result)
    assert hint.code == GENERIC and hint.key == "base_compute"
    assert hint.message.startswith(f"SM{cap[0]}{cap[1]}: ")
    assert all(term in hint.message for term in ("SM75", "SM86", "SM80+", "S12", "tail-wave", "K128", "FP8"))
    assert jetfire_arch_warning(cap) == (hint.code, hint.message)


@pytest.mark.parametrize(
    ("selected", "labels"),
    [
        (((8, 6), (8, 9)), "SM89"),
        (((8, 9), (7, 5), (10, 0), (8, 0), (8, 9)), "SM80, SM89, SM100"),
    ],
)
def test_all_selected_gpus_take_precedence_over_local_device(selected, labels):
    result = check_training_compat(CONFIG, device_capability=(7, 0), selected_device_capabilities=selected)
    assert result.ok and not result.relaxed
    hint, = _hints(result)
    assert hint.code == GENERIC and hint.message.startswith(f"{labels}: ")
    assert format_compat_web_message(hint) == f"{labels}：{STATIC_COMPAT_MESSAGES_ZH[GENERIC]}"


def test_mixed_generations_get_both_hints():
    result = check_training_compat(CONFIG, selected_device_capabilities=((7, 0), (8, 6), (8, 9), (7, 0)))
    assert result.ok and not result.relaxed
    assert sorted((item.code, item.message.partition(":")[0]) for item in _hints(result)) == [
        (FALLBACK, "SM70"), (GENERIC, "SM89"),
    ]


def test_sm70_fallback_is_independent_of_dense_backward_error():
    result = check_training_compat(CONFIG, device_capability=(7, 0))
    assert result.ok and not result.relaxed
    hint, = _hints(result)
    assert hint.code == FALLBACK and hint.message.startswith("SM70: ")
    assert all(term in hint.message for term in ("cubin", "Triton", "ATen"))
    dense = check_training_compat(dict(CONFIG, jetfire_mode=DENSE), device_capability=(7, 0))
    assert _hints(dense) == [hint]
    assert [error.code for error in dense.errors] == ["jetfire_bf16_backward_requires_sm80"]


@pytest.fixture
def start_worker(monkeypatch):
    monkeypatch.setattr(bootstrap_helpers, "_configure_jetfire_dx_cache", lambda args: None)
    monkeypatch.delenv("DRAGON_JETFIRE_K128_BLOCKS", raising=False)
    monkeypatch.setattr("library.quantization._jetfire_cuda_ops.is_jetfire_cuda_loaded", lambda: False)

    def start(probe, *, mode="bidirectional_int8", device="cuda:1"):
        monkeypatch.setattr(torch.cuda, "get_device_capability", probe)
        args = SimpleNamespace(**CONFIG, model_family="anima", jetfire_mode=mode)
        accelerator = SimpleNamespace(device=torch.device(device))
        # Empty modules exercise the bootstrap without allocating CUDA tensors.
        return bootstrap_helpers.maybe_apply_jetfire_base(
            args, torch.nn.Module(), unet=torch.nn.Module(), accelerator=accelerator,
        )

    return start


@pytest.mark.parametrize("cap", [(8, 9), (8, 6), (7, 5), (7, 0)])
def test_worker_logs_only_untuned_architectures(start_worker, caplog, cap):
    probe = Mock(return_value=cap)
    with caplog.at_level("WARNING", logger=bootstrap_helpers.logger.name):
        assert start_worker(probe)
    probe.assert_called_once_with(torch.device("cuda:1"))
    messages = [r.getMessage() for r in caplog.records if r.name == bootstrap_helpers.logger.name]
    hint = jetfire_arch_warning(cap)
    assert messages == ([f"[jetfire] {hint[1]}"] if hint else [])


def test_worker_keeps_dense_backward_guard(start_worker):
    with pytest.raises(ValueError, match="SM70.*requires SM80"):
        start_worker(Mock(return_value=(7, 0)), mode=DENSE)


def test_failed_probe_is_silent_and_cpu_skips_probe(start_worker, caplog):
    probe = Mock(side_effect=RuntimeError("unavailable"))
    with caplog.at_level("WARNING", logger=bootstrap_helpers.logger.name):
        assert start_worker(probe, device="cpu")
        probe.assert_not_called()
        assert start_worker(probe)
    probe.assert_called_once_with(torch.device("cuda:1"))
    assert "[jetfire]" not in caplog.text


def test_web_hints_explain_both_dispatch_paths_in_chinese():
    generic = STATIC_COMPAT_MESSAGES_ZH[GENERIC]
    assert all(term in generic for term in ("通用", "SM80+", "尚未实测", "FP8"))
    fallback = STATIC_COMPAT_MESSAGES_ZH[FALLBACK]
    assert all(term in fallback for term in ("SM75", "回退", "Triton", "ATen"))


def _web_checks(base_compute, *, gpu_whitelist=None):
    checks = []
    preflight_compat._check_checkpointing_config(
        dict(CONFIG, base_compute=base_compute),
        lambda level, key, message: checks.append((level, key, message)),
        gpu_whitelist=gpu_whitelist,
    )
    return checks


@pytest.mark.parametrize("base_compute", ["bf16", None, "invalid"])
def test_web_skips_probe_and_preserves_invalid_base_compute_error(monkeypatch, base_compute):
    local = Mock()
    selected = Mock()
    monkeypatch.setattr(preflight_compat, "_probe_cuda_device", local)
    monkeypatch.setattr(preflight_compat, "_selected_device_capabilities", selected)
    checks = _web_checks(base_compute)
    local.assert_not_called()
    selected.assert_not_called()
    if base_compute == "invalid":
        assert checks == [("error", "base_compute", STATIC_COMPAT_MESSAGES_ZH["invalid_base_compute"])]
    else:
        assert checks == []


def test_web_blockint8_probes_all_whitelisted_gpus(monkeypatch):
    query = Mock(return_value={1: (8, 6), 3: (8, 9)})
    local = Mock()
    monkeypatch.setattr("web.services.training.gpu.query_gpu_compute_capabilities", query)
    monkeypatch.setattr(preflight_compat, "_probe_cuda_device", local)
    checks = _web_checks("blockint8", gpu_whitelist=[1, 3])
    query.assert_called_once_with([1, 3])
    local.assert_not_called()
    assert checks == [("warning", "base_compute", f"SM89：{STATIC_COMPAT_MESSAGES_ZH[GENERIC]}")]


@pytest.mark.parametrize("base_compute", ["w8a8_jetfire", "jetfire", "block_int8"])
def test_web_strict_jetfire_probes_local_gpu_and_only_warns(monkeypatch, base_compute):
    probe = Mock(return_value=preflight_compat._CudaDeviceProbe(True, (8, 9)))
    monkeypatch.setattr(preflight_compat, "_probe_cuda_device", probe)
    checks = _web_checks(base_compute)
    probe.assert_called_once_with()
    assert checks == [("warning", "base_compute", f"SM89：{STATIC_COMPAT_MESSAGES_ZH[GENERIC]}")]


@pytest.mark.parametrize("available", [False, True])
def test_web_jetfire_without_capability_is_quiet(monkeypatch, available):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    probe = Mock(side_effect=RuntimeError("unavailable"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", probe)
    assert _web_checks("w8a8_jetfire") == []
    assert probe.call_count == int(available)
