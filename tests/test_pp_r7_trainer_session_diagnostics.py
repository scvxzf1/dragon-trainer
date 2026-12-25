"""CPU-only PP release and loss diagnostics without a live process group."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from library.training.pp import trainer_session as session
from library.training.pp.krea2_runtime import Krea2StageLayout


@pytest.fixture
def dist(monkeypatch):
    group_api = Mock(ReduceOp=torch.distributed.ReduceOp)
    group_api.is_available.return_value = True
    group_api.is_initialized.return_value = True
    group_api.get_backend.return_value = "gloo"
    monkeypatch.setattr(session, "dist", group_api)
    monkeypatch.setattr(session, "_loss_warning_times", {})
    return group_api


def _warnings(caplog):
    return [
        record.getMessage() for record in caplog.records
        if record.name == session.__name__ and record.levelno == logging.WARNING
    ]


def test_loss_reduce_failure_keeps_local_value_and_retries(dist, caplog, monkeypatch):
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(session, "time", SimpleNamespace(monotonic=clock))
    dist.all_reduce.side_effect = RuntimeError("group unavailable")
    runtime = SimpleNamespace(process_group=object())
    for local in (0.75, None, 0.0):
        assert session._broadcast_step_loss(local, runtime) == local
    assert dist.all_reduce.call_count == 3
    assert dist.all_reduce.call_args.kwargs["group"] is runtime.process_group
    warning, = _warnings(caplog)
    assert "loss all-reduce" in warning and "local" in warning
    assert "RuntimeError: group unavailable" in warning

    clock.return_value = 60.0
    assert session._broadcast_step_loss(None, runtime) is None
    assert len(_warnings(caplog)) == 2
    dist.all_reduce.side_effect = None
    assert session._broadcast_step_loss(0.0, runtime) == 0.0
    assert session._broadcast_step_loss(None, runtime) is None


def test_backend_probe_failure_warns_and_still_reduces_on_cpu(dist, caplog):
    def add_remote_loss(payload, *, op, group):
        assert payload.device.type == "cpu" and payload.dtype == torch.float64
        assert op == torch.distributed.ReduceOp.SUM and group is runtime._group
        payload[0], payload[1] = 0.25, 1

    runtime = SimpleNamespace(_group=object())
    dist.get_backend.side_effect = ValueError("no backend info")
    dist.all_reduce.side_effect = add_remote_loss
    for _ in range(2):
        assert session._broadcast_step_loss(None, runtime) == 0.25
    warning, = _warnings(caplog)
    assert "backend" in warning and "CPU" in warning
    assert "ValueError: no backend info" in warning

    dist.all_reduce.side_effect = RuntimeError("reduce unavailable")
    assert session._broadcast_step_loss(None, runtime) is None
    assert len(_warnings(caplog)) == 2
    assert "RuntimeError: reduce unavailable" in _warnings(caplog)[1]


def test_uninitialized_loss_path_is_quiet(dist, caplog):
    dist.is_initialized.return_value = False
    assert session._broadcast_step_loss(0.5, None) == 0.5
    dist.get_backend.assert_not_called()
    dist.all_reduce.assert_not_called()
    assert not _warnings(caplog)


def _adapter(name):
    return SimpleNamespace(lora_name=name, org_module_ref=[object()], org_forward=object(), to=Mock())


@pytest.mark.parametrize("owns_head", [True, False])
def test_runtime_adapter_table_controls_both_offload_and_release(owns_head, caplog):
    local, foreign = _adapter("custom_head"), _adapter("custom_tail")
    network = SimpleNamespace(unet_loras=[local, foreign], to=Mock())
    model = SimpleNamespace(blocks=nn.ModuleList([nn.Identity(), nn.Identity()]))
    runtime = SimpleNamespace(
        layout=SimpleNamespace(block_range=(0, 1), block_indices=(0,)),
        stage_module=SimpleNamespace(adapter_modules=(local,) if owns_head else ()),
    )
    resolver = Mock(side_effect=AssertionError("must reuse runtime ownership"))
    session._build_family_trainer_runtime(
        SimpleNamespace(), SimpleNamespace(num_processes=2, device=torch.device("cpu")),
        network, model, latent_shape=(), dtype=None,
        runtime_builder=Mock(return_value=runtime), stage_adapters_fn=resolver,
    )
    resolver.assert_not_called()
    if owns_head:
        local.to.assert_not_called()
        assert local.org_module_ref[0] is not None and local.org_forward is not None
    else:
        local.to.assert_called_once_with("cpu")
        assert local.org_module_ref == [None] and local.org_forward is None
    foreign.to.assert_called_once_with("cpu")
    assert foreign.org_module_ref == [None] and foreign.org_forward is None
    assert len(model.blocks) == 1
    assert not _warnings(caplog)


def test_layout_only_krea2_release_respects_non_block_ownership(caplog):
    local = _adapter("lora_unet_txtfusion_layerwise_blocks_1_attn_wq")
    foreign = _adapter("lora_unet_last_linear")
    session._release_foreign_stage_weights(
        SimpleNamespace(blocks=nn.ModuleList([nn.Identity(), nn.Identity()])),
        Krea2StageLayout(0, 2, (0, 1), 2),
        network=SimpleNamespace(unet_loras=[local, foreign]), device=torch.device("cpu"),
    )
    assert local.org_module_ref[0] is not None and local.org_forward is not None
    assert foreign.org_module_ref == [None] and foreign.org_forward is None
    assert not _warnings(caplog)


@pytest.mark.parametrize(("indices", "name"), [
    ({}, "custom_projection"),
    ({"block_indices": (0,)}, "custom_projection"),
    ({"block_indices": ()}, "lora_unet_blocks_0_mlp_up"),
])
def test_unknown_adapter_ownership_warns_and_keeps_references(indices, name, caplog):
    adapter = _adapter(name)
    model = SimpleNamespace(blocks=nn.ModuleList([nn.Identity(), nn.Identity()]))
    session._release_foreign_stage_weights(
        model, SimpleNamespace(block_range=(0, 1), **indices),
        network=SimpleNamespace(unet_loras=[adapter]), device=torch.device("cpu"),
    )
    assert "adapter ownership" in _warnings(caplog)[0]
    assert adapter.org_module_ref[0] is not None and adapter.org_forward is not None
    assert len(model.blocks) == 1  # Block ownership is still known.


@pytest.mark.parametrize("missing", ["blocks", "block_range"])
def test_missing_release_metadata_warns_without_clearing_references(missing, caplog):
    model = SimpleNamespace(blocks=nn.ModuleList([nn.Identity(), nn.Identity()]))
    layout = SimpleNamespace(block_range=(0, 1))
    delattr(model if missing == "blocks" else layout, missing)
    adapter = _adapter("custom_projection")
    session._release_foreign_stage_weights(
        model, layout, network=SimpleNamespace(unet_loras=[adapter]), device=torch.device("cpu"),
    )
    assert missing in _warnings(caplog)[0]
    assert adapter.org_module_ref[0] is not None and adapter.org_forward is not None
