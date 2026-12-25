"""CPU contracts for the R33 optimizer and dataloader extraction."""

from __future__ import annotations

import inspect
import math
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from library.training import bootstrap, bootstrap_runtime as runtime


def test_runtime_exports_and_bootstrap_entry_point():
    assert set(runtime.__all__) == {
        "resolve_optimizer_params",
        "build_dataloader_kwargs",
        "prepare_initial_stage",
        "finalize_dataloaders",
    }
    assert runtime.logger is bootstrap.logger
    assert runtime.logger.name == "library.training.bootstrap"
    signature = inspect.signature(bootstrap.TrainingBootstrap.setup_optimizer_and_dataloader)
    assert tuple(signature.parameters) == (
        "self", "args", "accelerator", "network", "train_dataset_group",
        "val_dataset_group", "collator",
    )
    assert signature.return_annotation == "OptimizerBuildResult"


@pytest.mark.parametrize(
    "family, compile_enabled",
    [("", False), ("", True), ("   ", False), ("unregistered", True), (False, False)],
)
def test_explicit_family_cannot_fall_back_to_environment(monkeypatch, family, compile_enabled):
    monkeypatch.setattr("library.env.load_dotenv", lambda: {})
    monkeypatch.setenv("ANIMA_MODEL_FAMILY", "anima")
    args = SimpleNamespace(
        model_family=family, network_args=["model_family=anima"], torch_compile=compile_enabled
    )
    error = bootstrap.ModelFamilyHandlerError if compile_enabled else ValueError
    with pytest.raises(error, match=r"args\.model_family") as exc:
        bootstrap.TrainingBootstrap.build_net_kwargs(args)
    if compile_enabled:
        assert isinstance(exc.value.__cause__, ValueError)


def test_omitted_family_still_resolves_environment_alias(monkeypatch):
    monkeypatch.setattr("library.env.load_dotenv", lambda: {})
    monkeypatch.setenv("ANIMA_MODEL_FAMILY", "krea2")
    args = SimpleNamespace(model_family=None, network_args=None)
    assert bootstrap.TrainingBootstrap.build_net_kwargs(args)["model_family"] == "krea2_raw"


def test_empty_family_stops_before_base_weight_merge(monkeypatch):
    monkeypatch.setattr("library.env.load_dotenv", lambda: {})
    monkeypatch.setenv("ANIMA_MODEL_FAMILY", "anima")
    module = Mock()
    module.create_network_from_weights.side_effect = AssertionError("unexpected weight load")
    monkeypatch.setattr(bootstrap, "sys", SimpleNamespace(path=[]))
    monkeypatch.setattr(bootstrap, "importlib", SimpleNamespace(import_module=lambda name: module))
    args = SimpleNamespace(
        model_family="", network_module="adapter",
        base_weights=["base"], base_weights_multiplier=None,
    )
    with pytest.raises(ValueError, match=r"args\.model_family"):
        bootstrap.TrainingBootstrap().create_and_apply_network(
            None, args, Mock(), None, None, None, [], None
        )
    module.create_network_from_weights.assert_not_called()


@pytest.mark.parametrize(
    "prepare, lr, expected",
    [
        (lambda te, unet: [te, unet], [], ([None, 2], None, None)),
        (lambda te, unet, base: ([te, unet, base], ["group"]), [1, 4], ([1, 2, 3], 1, ["group"])),
        (lambda *rates: list(rates), 1.5, ([1.5, 2, 3], 1.5, None)),
    ],
)
def test_optimizer_parameter_dispatch(prepare, lr, expected):
    args = SimpleNamespace(text_encoder_lr=lr, unet_lr=2, learning_rate=3)
    network = SimpleNamespace(prepare_optimizer_params=prepare)
    assert runtime.resolve_optimizer_params(args, network, inspect=inspect) == expected


def test_multiple_encoder_rates_bypass_legacy_signature_dispatch():
    args = SimpleNamespace(text_encoder_lr=[1, 4], unet_lr=2, learning_rate=3)
    prepare = Mock(return_value=["params"])
    network = SimpleNamespace(prepare_optimizer_params_with_multiple_te_lrs=prepare)
    params, lr, descriptions = runtime.resolve_optimizer_params(args, network, inspect=inspect)
    prepare.assert_called_once_with(args.text_encoder_lr, 2, 3)
    assert lr is args.text_encoder_lr
    assert params == ["params"] and descriptions is None


def test_optimizer_internal_type_error_is_not_retried():
    args = SimpleNamespace(text_encoder_lr=[1], unet_lr=2, learning_rate=3)
    prepare = Mock(side_effect=TypeError("broken network"))
    with pytest.raises(TypeError, match="broken network"):
        bootstrap.TrainingBootstrap().setup_optimizer_and_dataloader(
            args, Mock(), SimpleNamespace(prepare_optimizer_params=prepare), None, None, None
        )
    prepare.assert_called_once_with(1, 2, 3)


class _Dataset(list):
    batch_size = 2
    subsets = (0, 1)

    def __init__(self):
        super().__init__(range(9))
        self.set_current_strategies = Mock()
        self.set_max_train_steps = Mock()

    def snapshot_full_image_data(self, *, force):
        assert force
        self.full_size = len(self)

    def rebuild_buckets_for_subsets(self, indices):
        assert indices == {0} and self.full_size == 9
        del self[2:]
        return True


def test_worker_count_is_capped_and_prefetch_is_forwarded():
    args = SimpleNamespace(
        max_data_loader_n_workers=8, persistent_data_loader_workers=True,
        dataloader_pin_memory=True, dataloader_prefetch_factor=3,
    )
    options = runtime.build_dataloader_kwargs(args, _Dataset(), list, cpu_count=lambda: 2)
    assert options == {
        "batch_size": 1, "collate_fn": list, "num_workers": 2, "persistent_workers": True,
        "pin_memory": True, "prefetch_factor": 3,
    }


def test_batch_mismatch_preserves_error_code_and_does_not_publish_plan():
    from library.training.dataloader_batch import CODE_BATCH_MISMATCH, DatasetBatchError

    args = SimpleNamespace(
        train_batch_size=4, max_data_loader_n_workers=0, persistent_data_loader_workers=False
    )
    with pytest.raises(DatasetBatchError, match="--train_batch_size=4") as exc:
        runtime.build_dataloader_kwargs(args, _Dataset(), list, cpu_count=lambda: 2)
    assert exc.value.code == CODE_BATCH_MISMATCH
    assert not hasattr(args, "_dataloader_batch_plan")


def test_late_stage_patch_rejects_empty_first_subset(monkeypatch):
    apply_subsets = Mock(return_value=False)
    monkeypatch.setattr(
        "library.training.stage_schedule.apply_active_subsets_to_dataset", apply_subsets
    )
    args = SimpleNamespace(
        stage_schedule_enabled=True, gradient_accumulation_steps=1,
        stage_schedule=[{"subset_index": 0, "start_pct": 0, "end_pct": 1}],
    )
    train = _Dataset()
    with pytest.raises(ValueError, match="stage 0 produced an empty dataset"):
        runtime.prepare_initial_stage(args, SimpleNamespace(num_processes=1), train)
    apply_subsets.assert_called_once_with(train, {0})
    assert train.full_size == 9


def test_resume_attaches_data_identity_after_setting_explicit_step_limit(monkeypatch):
    from library.training.adaptive_runtime import resume_identity

    config = {"datasets": []}
    args = SimpleNamespace(
        max_train_epochs=None, max_train_steps=17, adaptive_oom_retry_resume=True,
        _adaptive_data_config=config,
    )
    calls = Mock()
    monkeypatch.setattr(resume_identity, "attach_data_identity", calls.attach_data_identity)
    loader = object()
    runtime.finalize_dataloaders(
        args, None, calls, loader, {}, stage_updates_per_epoch=0, ceil=math.ceil
    )
    assert calls.mock_calls == [
        call.set_max_train_steps(17),
        call.attach_data_identity(loader, config=config),
    ]


@pytest.mark.parametrize("staged", [False, True])
def test_setup_preserves_patches_and_full_epoch_budget(monkeypatch, staged):
    monkeypatch.delenv("ANIMA_MULTIGPU_PINNED_ORDER", raising=False)
    args = SimpleNamespace(
        text_encoder_lr=[1], unet_lr=2, learning_rate=3, train_batch_size=2,
        max_data_loader_n_workers=0, persistent_data_loader_workers=True,
        dataloader_pin_memory=False, gradient_accumulation_steps=2, max_train_epochs=4,
        stage_schedule_enabled=staged,
        stage_schedule=[
            {"subset_index": 0, "start_pct": 0, "end_pct": 0.5},
            {"subset_index": 1, "start_pct": 0.5, "end_pct": 1},
        ],
    )
    train, val = _Dataset(), _Dataset()
    accelerator = SimpleNamespace(print=Mock(), num_processes=2)
    network = SimpleNamespace(prepare_optimizer_params=lambda te, unet: [te, unet])
    signature = Mock(wraps=inspect.signature)
    cpu_count = Mock(return_value=4)
    ceil = Mock(wraps=math.ceil)
    monkeypatch.setattr(
        bootstrap, "inspect", SimpleNamespace(signature=signature, Parameter=inspect.Parameter)
    )
    monkeypatch.setattr(bootstrap, "os", SimpleNamespace(cpu_count=cpu_count))
    # A staged run has a full-dataset budget and must not even look up ceil.
    patched_math = SimpleNamespace() if staged else SimpleNamespace(ceil=ceil)
    monkeypatch.setattr(bootstrap, "math", patched_math)

    calls = Mock()
    optimizer = object()
    calls.get_optimizer.return_value = ("name", {}, optimizer)
    calls.get_optimizer_train_eval_fn.return_value = (calls.train, calls.eval)
    for name in ("get_optimizer", "get_optimizer_train_eval_fn", "get_scheduler_fix"):
        monkeypatch.setattr(bootstrap, name, getattr(calls, name))
    for name in runtime.__all__:
        monkeypatch.setattr(runtime, name, Mock(wraps=getattr(runtime, name)))

    result = bootstrap.TrainingBootstrap().setup_optimizer_and_dataloader(
        args, accelerator, network, train, val, list
    )

    for name in runtime.__all__:
        getattr(runtime, name).assert_called_once()
    assert calls.mock_calls == [
        call.get_optimizer(args, [1, 2]),
        call.get_optimizer_train_eval_fn(optimizer, args),
        call.get_scheduler_fix(args, optimizer, 2),
    ]
    signature.assert_called_once_with(network.prepare_optimizer_params)
    cpu_count.assert_called_once_with()
    if staged:
        assert args._stage_num_update_steps_per_epoch == 3
    else:
        ceil.assert_called_once_with(9 / 2 / 2)
    assert isinstance(result, bootstrap.OptimizerBuildResult)
    assert result.optimizer is optimizer
    assert result.lr_scheduler is calls.get_scheduler_fix.return_value
    assert result.optimizer_train_fn is calls.train and result.optimizer_eval_fn is calls.eval
    assert result.text_encoder_lr == 1 and result.lr_descriptions is None
    assert len(result.train_dataloader) == (2 if staged else 9)
    assert result.val_dataloader.dataset is val
    train.set_current_strategies.assert_called_once_with()
    val.set_current_strategies.assert_called_once_with()
    train.set_max_train_steps.assert_called_once_with(12)
    assert args.max_train_steps == 12
    assert args._dataloader_batch_plan["per_device_batch_size"] == 2
    assert args._stage_train_dataset_group is train
    assert args._stage_dataloader_kwargs == {
        "batch_size": 1, "collate_fn": list, "num_workers": 0, "pin_memory": False,
    }
