"""CPU-only contracts for the post-apply block compiler dispatch."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from library import env
from library.models.family_registry import MODEL_FAMILY_REGISTRY, ModelFamilyHandlerError
from library.runtime.token_counts import pixel_bucket_token_counts


@pytest.fixture
def bootstrap(monkeypatch):
    # Load the real bootstrap class and registry without importing the torch training stack.
    path = Path("library/training/bootstrap.py")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tree.body = [
        node for node in tree.body
        if (isinstance(node, ast.ImportFrom) and node.module in {"contextlib", "library.models.family_registry"})
        or (isinstance(node, ast.FunctionDef) and node.name == "_compile_family_errors")
        or (isinstance(node, ast.ClassDef) and node.name == "TrainingBootstrap")
    ]

    calls = Mock()
    network = SimpleNamespace(
        apply_to=calls.apply, load_weights=calls.load, extra_seq_tokens=2,
        enable_gradient_checkpointing=calls.checkpoint,
    )
    unet = SimpleNamespace(patch_spatial=2, enable_gradient_checkpointing=Mock())
    module = SimpleNamespace(create_network=Mock(return_value=network), create_network_from_weights=Mock())
    namespace = dict(
        ROOT=Path("."), sys=SimpleNamespace(path=[]), logger=Mock(),
        importlib=SimpleNamespace(import_module=lambda name: module),
        NETWORK_KWARG_ALLOWLIST=(), EXTRA_FORWARDED_TOP_LEVEL_ARGS=(),
        NetworkBuildResult=SimpleNamespace,
    )
    exec(compile(tree, str(path), "exec"), namespace)
    monkeypatch.setattr(env, "load_dotenv", lambda: {})
    calls.install.return_value = (0, 0)
    modules = {
        "library.training.adaptive_runtime.training_precision": SimpleNamespace(validate_training_network=Mock()),
        "library.anima": SimpleNamespace(models=SimpleNamespace(Anima=object)),
        "library.models.qwen_image_2_1.training_blocks": SimpleNamespace(install_training_block_projections=calls.install),
        "library.models.qwen_image_2_1.compile": SimpleNamespace(compile_qwen_image_2_1_blocks=calls.qwen),
        "library.runtime.harness": SimpleNamespace(
            _pin_lokr_checkpoint_compile_budget=calls.pin,
            compile_blocks_for_training=calls.shared,
            pixel_bucket_token_counts=pixel_bucket_token_counts,
        ),
    }
    for name, module_stub in modules.items():
        monkeypatch.setitem(sys.modules, name, module_stub)

    # Isolate compilation from the earlier LoRA target dispatch, which also checks coverage.
    bootstrap_cls = namespace["TrainingBootstrap"]
    setup = Mock(spec=bootstrap_cls)
    setup.build_net_kwargs.return_value = {}
    setup.should_auto_enable_lora_fp32_compute.return_value = False
    setup.maybe_enable_fp32_residual.return_value = False
    trainer = Mock(memory_probe=SimpleNamespace(snapshot=calls.snapshot))
    trainer.is_train_text_encoder.return_value = False
    trainer.get_text_encoders_train_flags.return_value = []
    args = SimpleNamespace(
        network_module="test_network", network_args=None, base_weights=None, base_weights_multiplier=None,
        dim_from_weights=False,
        network_dropout=None, network_dim=4, network_alpha=4, scale_weight_norms=False,
        network_train_text_encoder_only=False, network_weights="adapter",
        gradient_checkpointing=True, cpu_offload_checkpointing=False,
        torch_compile=True, dynamo_backend="inductor", compile_inductor_mode="default",
    )

    def run(family, *, check_network_args=False):
        args.model_family = family
        if check_network_args:
            setup.build_net_kwargs = bootstrap_cls.build_net_kwargs
        bootstrap_cls.create_and_apply_network(
            setup, trainer, args, Mock(device="cpu"), None, None, unet, [], None,
        )

    return SimpleNamespace(run=run, args=args, calls=calls, unet=unet, network=network, logger=namespace["logger"])


@pytest.mark.parametrize("family", ["anima", "krea2_raw"])
def test_shared_compiler_and_probe(bootstrap, family):
    args, calls = bootstrap.args, bootstrap.calls
    args.bucket_resolutions = [(512, 512), (1024, 1024)]
    args.compile_dynamic_seq = family == "anima"
    args.compile_seq_bands = True
    bootstrap.run(family)
    assert [event[0] for event in calls.mock_calls] == [
        "apply", "load", "checkpoint", "install", "shared", "snapshot",
    ]
    dynamic = args.compile_dynamic_seq
    calls.shared.assert_called_once_with(
        bootstrap.unet, bootstrap.network, backend="inductor", mode="default",
        bucket_resolutions=args.bucket_resolutions, n_token_families=2 if dynamic else None,
        seq_range=(1024, 4098) if dynamic else None,
        seq_bands=[(1024, 1026), (4096, 4098)] if dynamic else None,
        dynamic_seq=dynamic, activation_memory_budget=1.0, partitioner_recompute_views=False,
        partitioner_aggressive_recomputation=False, compile_block_scope="resident",
        grad_ckpt=True, logger=bootstrap.logger,
    )
    calls.snapshot.assert_called_once_with(
        "dit_compiled", device="cpu", phase="setup", dynamo_backend="inductor",
        compile_inductor_mode="default", compile_dynamic_seq=dynamic, compile_seq_bands=dynamic,
    )


def test_qwen_pins_budget_after_projections_before_own_compiler(bootstrap):
    bootstrap.run("qwen_image_2_1")
    assert bootstrap.calls.mock_calls == [
        call.apply(None, bootstrap.unet, False, True),
        call.load("adapter"),
        call.checkpoint(),
        call.install(bootstrap.args, bootstrap.unet, bootstrap.network),
        call.pin(bootstrap.network, n_token_families=None, grad_ckpt=True, logger=bootstrap.logger),
        call.qwen(bootstrap.unet, backend="inductor", mode="default", dynamic_seq=True,
                  scope="all", experiment_args=bootstrap.args, network=bootstrap.network),
    ]


@pytest.mark.parametrize(("family", "name"), [("z_image", "Z-Image"), ("moss_image", "MOSS-Image")])
def test_unsupported_family_rejected(bootstrap, family, name):
    with pytest.raises(ValueError, match=f"^{name} does not support torch_compile$"):
        bootstrap.run(family)
    assert bootstrap.calls.mock_calls[-1][0] == "install"


def test_unknown_family_rejected(bootstrap):
    with pytest.raises(ModelFamilyHandlerError, match=r"torch\.compile block compilation.*sixth_family"):
        bootstrap.run("sixth_family")
    assert bootstrap.calls.mock_calls[-1][0] == "install"


@pytest.mark.parametrize("base_weights", [None, ["base"]])
@pytest.mark.parametrize(("enabled", "error"), [(True, ModelFamilyHandlerError), (False, ValueError)])
def test_unknown_family_at_first_resolution(bootstrap, base_weights, enabled, error):
    bootstrap.args.base_weights = base_weights
    bootstrap.args.torch_compile = enabled
    with pytest.raises(error, match="sixth_family"):
        bootstrap.run("sixth_family", check_network_args=True)
    assert not bootstrap.calls.mock_calls


@pytest.mark.parametrize("family", ["sixth_family", "anima"])
def test_missing_handler_blocks_entire_dispatch(monkeypatch, bootstrap, family):
    spec = replace(MODEL_FAMILY_REGISTRY["anima"], name="sixth_family", aliases=frozenset())
    monkeypatch.setitem(MODEL_FAMILY_REGISTRY, spec.name, spec)
    with pytest.raises(ModelFamilyHandlerError, match=r"torch\.compile block compilation.*missing=sixth_family"):
        bootstrap.run(family)
    assert bootstrap.calls.mock_calls[-1][0] == "install"


def test_disabled_compile_skips_dispatch(bootstrap):
    bootstrap.args.torch_compile = False
    bootstrap.run("z_image")
    assert bootstrap.calls.mock_calls[-1][0] == "install"
