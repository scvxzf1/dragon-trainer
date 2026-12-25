"""R38 regressions for the MOSS-Image compatibility contract."""

from library.training.compat_matrix import check_training_compat


def _moss_config(**overrides):
    config = {
        "model_family": "moss_image",
        "mixed_precision": "bf16",
        "base_compute": "bf16",
        "moss_te_quantization": "nf4",
        "attn_mode": "torch",
        "selective_checkpoint": "off",
        "adaptive_precision": "off",
        "timestep_sampling": "uniform",
        "weighting_scheme": "none",
        "loss_type": "l2",
        "sampler": "default",
        "sample_sampler": "euler",
        "block_swap_transfer_dtype": "bf16",
        "network_train_unet_only": True,
        "use_vae_cache": True,
        "use_text_cache": True,
    }
    config.update(overrides)
    return config


def _error_codes(config):
    return {issue.code for issue in check_training_compat(config, cuda_available=False).errors}


def test_moss_activation_offload_is_rejected_and_disabled_values_pass():
    assert "moss_image_activation_offload" in _error_codes(
        _moss_config(activation_offload=True)
    )
    assert "moss_image_activation_offload" not in _error_codes(
        _moss_config(activation_offload=False)
    )
    assert "moss_image_activation_offload" not in _error_codes(
        _moss_config(activation_offload="false")
    )
    assert "moss_image_activation_offload" in _error_codes(
        _moss_config(activation_offload="unexpected")
    )
    assert "moss_image_activation_offload" not in _error_codes(_moss_config())


def test_moss_block_swap_requires_explicit_gradient_checkpointing():
    assert "moss_image_gradient_checkpointing" in _error_codes(
        _moss_config(blocks_to_swap=4)
    )
    assert "moss_image_gradient_checkpointing" not in _error_codes(
        _moss_config(blocks_to_swap=4, gradient_checkpointing=True)
    )
    assert "moss_image_gradient_checkpointing" in _error_codes(
        _moss_config(blocks_to_swap=4, gradient_checkpointing="false")
    )
    assert "moss_image_gradient_checkpointing" not in _error_codes(
        _moss_config(blocks_to_swap=4, gradient_checkpointing="true")
    )
    assert "moss_image_gradient_checkpointing" not in _error_codes(
        _moss_config(blocks_to_swap=0)
    )


def test_moss_block_swap_rejects_non_integer_numeric_boundary():
    assert "moss_image_blocks_to_swap" in _error_codes(
        _moss_config(blocks_to_swap=1.5, gradient_checkpointing=True)
    )
    assert "moss_image_blocks_to_swap" in _error_codes(
        _moss_config(blocks_to_swap=10**10000, gradient_checkpointing=True)
    )


def test_moss_integration_no_longer_exports_dead_pipeline_parallel_rejection():
    import library.models.moss_image.integration as integration

    assert not hasattr(integration, "reject_pipeline_parallel")
