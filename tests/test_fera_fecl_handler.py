"""Tests for the in-handler FECL math (plan2 task #5).

The FeRA Frequency-Energy Consistency Loss lives in the loss-registry
handler ``library.training.losses._fera_fecl_loss``. plan2 task #6
retired ``networks/methods/fera.py`` and the legacy pre-computed
``ctx.aux['fecl_loss']`` path; only the in-handler entry point survives.
"""

from __future__ import annotations

import argparse
import types

import pytest
import torch

from library.training.losses import (
    LossContext,
    _fera_fecl_loss,
    build_loss_composer,
)
from networks.core_specs import _post_init_hydra
from networks.lora_anima.config import LoRANetworkCfg


def _make_inputs(B=2, C=4, H=64, W=64, seed=0):
    torch.manual_seed(seed)
    z_base = torch.randn(B, C, H, W)
    z_fera = torch.randn(B, C, H, W)
    z_target = torch.randn(B, C, H, W)
    return z_base, z_fera, z_target


def _make_ctx(model_pred, target, network, aux):
    """LossContext factory with the FECL-irrelevant fields stubbed out."""
    return LossContext(
        args=argparse.Namespace(loss_type="l2", masked_loss=False),
        batch={},
        model_pred=model_pred,
        target=target,
        timesteps=torch.zeros(model_pred.shape[0]),
        weighting=None,
        huber_c=None,
        loss_weights=torch.ones(model_pred.shape[0]),
        network=network,
        aux=aux,
    )


def test_fera_fecl_handler_returns_zero_when_disabled():
    """Weight=0 short-circuits to a zero scalar without computing anything."""
    z_base, z_fera, z_target = _make_inputs(seed=2)
    network = types.SimpleNamespace(fecl_weight=0.0)
    ctx = _make_ctx(z_fera, z_target, network, {"fera": {"z_base": z_base}})
    out = _fera_fecl_loss(ctx)
    assert out.shape == ()
    assert out.item() == 0.0


def test_fera_fecl_handler_rejects_missing_base_prediction():
    _, z_fera, z_target = _make_inputs(seed=3)
    network = types.SimpleNamespace(fecl_weight=0.5)
    ctx = _make_ctx(z_fera, z_target, network, {})
    with pytest.raises(RuntimeError, match="fera_fecl_weight.*z_base"):
        _fera_fecl_loss(ctx)


def _fera_config(**kwargs):
    return LoRANetworkCfg.from_kwargs(
        {
            "use_moe_style": "independent_A",
            "route_per_layer": "false",
            "router_source": "fei",
            **kwargs,
        },
        network_dim=4,
        network_alpha=4.0,
        neuron_dropout=None,
        module_class=object,
    )


def test_fera_training_defaults_to_fecl_disabled():
    network = types.SimpleNamespace(cfg=_fera_config())
    _post_init_hydra(network, {"balance_loss_weight": 0.0})
    assert network.fecl_weight == 0.0
    _, pred, target = _make_inputs()
    ctx = _make_ctx(pred, target, network, {})
    composer = build_loss_composer(ctx.args, network)
    assert "fera_fecl" not in composer.active_losses
    torch.testing.assert_close(composer.compose(ctx), (pred - target).square().mean())


@pytest.mark.parametrize("bands", ["2", "3"])
def test_fera_training_rejects_positive_fecl_weight(bands):
    with pytest.raises(ValueError, match="fera_fecl_weight.*z_base"):
        _fera_config(fera_fecl_weight="0.1", fera_num_bands=bands)


def test_dim_from_weights_does_not_silently_drop_requested_fecl():
    cfg = LoRANetworkCfg.from_weights(
        modules_dim={},
        modules_alpha={},
        module_class=object,
        train_llm_adapter=False,
        has_reft=False,
        reft_dim=None,
        reft_block_indices=None,
        is_hydra_or_ortho_hydra=False,
        hydra_num_experts=3,
        sigma_feature_dim_detected=None,
        sigma_router_names=None,
        hydra_router_names=None,
        channel_scales_dict=None,
        is_stacked_experts=True,
        new_use_moe_style="independent_A",
        new_route_per_layer=False,
        new_router_source="fei",
    )
    network = types.SimpleNamespace(cfg=cfg)
    _post_init_hydra(network, {"fera_fecl_weight": "0.1"})
    args = argparse.Namespace(dim_from_weights=True, fera_fecl_weight=0.1)
    with pytest.raises(ValueError, match="fera_fecl_weight.*z_base"):
        build_loss_composer(args, network)

    args.network_args = ["fera_fecl_weight=0"]
    assert "fera_fecl" not in build_loss_composer(args, network).active_losses
    args.fera_fecl_weight = 0.0
    args.network_args = ["fera_fecl_weight=0.1"]
    with pytest.raises(ValueError, match="fera_fecl_weight.*z_base"):
        build_loss_composer(args, network)


def test_fera_fecl_handler_is_positive_on_random_inputs():
    """FECL is a sum of squared band-ratio differences — strictly positive
    whenever ``δ`` and ``r`` aren't proportional, which is the typical case
    on random inputs.
    """
    z_base, z_fera, z_target = _make_inputs(seed=1)
    cfg = types.SimpleNamespace(
        fera_fecl_weight=1.0, fera_num_bands=3, fei_sigma_low_div=16.0
    )
    network = types.SimpleNamespace(fecl_weight=1.0, cfg=cfg)
    ctx = _make_ctx(z_fera, z_target, network, {"fera": {"z_base": z_base}})
    out = _fera_fecl_loss(ctx)
    assert out.shape == ()
    assert out.item() > 0.0


def test_fera_fecl_handler_applies_weight():
    """The handler must scale the raw scalar by ``fecl_weight`` — that's
    the single scaling-knob location.
    """
    z_base, z_fera, z_target = _make_inputs(seed=4)

    cfg2 = types.SimpleNamespace(
        fera_fecl_weight=2.0, fera_num_bands=3, fei_sigma_low_div=16.0
    )
    cfg_ref = types.SimpleNamespace(
        fera_fecl_weight=1.0, fera_num_bands=3, fei_sigma_low_div=16.0
    )
    net_ref = types.SimpleNamespace(fecl_weight=1.0, cfg=cfg_ref)
    net_w2 = types.SimpleNamespace(fecl_weight=2.0, cfg=cfg2)

    def _ctx(net):
        return _make_ctx(z_fera, z_target, net, {"fera": {"z_base": z_base}})

    ref = _fera_fecl_loss(_ctx(net_ref))
    w2 = _fera_fecl_loss(_ctx(net_w2))
    assert torch.allclose(w2, 2.0 * ref, atol=1e-6)


def test_build_loss_composer_activates_fera_fecl_on_stacked_experts():
    """The composer must activate ``fera_fecl`` when the network is a
    LoRANetwork with ``cfg.use_moe_style == 'independent_A'`` and
    ``fecl_weight > 0``.
    """
    cfg = types.SimpleNamespace(
        use_moe_style="independent_A", fera_fecl_weight=0.5, fei_sigma_low_div=16.0
    )
    network = types.SimpleNamespace(
        cfg=cfg,
        fecl_weight=0.5,
        _ortho_reg_weight=0.0,
        _balance_loss_weight=0.0,
    )
    args = argparse.Namespace(
        method="lora",
        functional_loss_weight=0.0,
        multiscale_loss_weight=0.0,
    )
    composer = build_loss_composer(args, network)
    assert "fera_fecl" in composer.active_losses
    z_base, pred, target = _make_inputs()
    ctx = _make_ctx(pred, target, network, {})
    with pytest.raises(RuntimeError, match="z_base"):
        composer.compose(ctx)
    ctx.aux["fera"] = {"z_base": z_base}
    expected = (pred - target).square().mean() + _fera_fecl_loss(ctx)
    torch.testing.assert_close(composer.compose(ctx), expected)


def test_build_loss_composer_skips_fera_fecl_on_plain_lora():
    """Without ``use_moe_style='independent_A'`` the composer must skip
    ``fera_fecl`` even when ``fecl_weight > 0`` is set on the network."""
    cfg = types.SimpleNamespace(use_moe_style=False, fera_fecl_weight=0.5)
    network = types.SimpleNamespace(
        cfg=cfg,
        fecl_weight=0.5,
        _ortho_reg_weight=0.0,
        _balance_loss_weight=0.0,
    )
    args = argparse.Namespace(
        method="lora",
        functional_loss_weight=0.0,
        multiscale_loss_weight=0.0,
    )
    composer = build_loss_composer(args, network)
    assert "fera_fecl" not in composer.active_losses
