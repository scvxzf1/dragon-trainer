from __future__ import annotations

import pytest
import torch

from library.models.krea2_raw.dit import SingleStreamDiT


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gradient_checkpointing = False

    def enable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = True

    def disable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = False


def _tiny_dit(n_blocks: int = 6) -> SingleStreamDiT:
    model = SingleStreamDiT.__new__(SingleStreamDiT)
    torch.nn.Module.__init__(model)
    model.blocks = torch.nn.ModuleList([_Block() for _ in range(n_blocks)])
    return model


def test_krea2_every_other_checkpoints_even_blocks() -> None:
    model = _tiny_dit()

    model.enable_selective_checkpointing("every_other")

    assert model.selective_checkpoint == "every_other"
    assert [block.gradient_checkpointing for block in model.blocks] == [
        True,
        False,
        True,
        False,
        True,
        False,
    ]


def test_krea2_selective_off_clears_existing_flags() -> None:
    model = _tiny_dit()
    model.enable_gradient_checkpointing()

    model.enable_selective_checkpointing("off")

    assert not any(block.gradient_checkpointing for block in model.blocks)


@pytest.mark.parametrize("mode", ["adapter_aware", "mlp_only", "peak_blocks_mlp"])
def test_krea2_rejects_selective_modes_without_matching_semantics(mode: str) -> None:
    model = _tiny_dit()

    with pytest.raises(ValueError, match="supports only"):
        model.enable_selective_checkpointing(mode, blocks="4-5")


@pytest.mark.parametrize(
    ("grad_ckpt", "selective_checkpoint", "expected_training"),
    [
        (False, "off", False),
        (False, "every_other", True),
        (False, "split_attention", True),
        (False, "mlp_only", True),
        (False, "retain_attention", True),
        (True, "off", True),
    ],
)
def test_bootstrap_keeps_unet_train_mode_for_selective_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    grad_ckpt: bool,
    selective_checkpoint: str,
    expected_training: bool,
) -> None:
    from types import SimpleNamespace
    import library.training.bootstrap as bootstrap_mod

    class _FakeNetwork(torch.nn.Module):
        def prepare_grad_etc(self, text_encoder, unet) -> None:
            del text_encoder, unet

    class _FakeAccelerator:
        device = torch.device("cpu")
        num_processes = 1

        def prepare(self, *objs):
            return objs

        def unwrap_model(self, model):
            return model

    monkeypatch.setattr(
        "library.anima.block_batch_cast.install_anima_block_batch_cast",
        lambda unet: None,
    )
    unet = torch.nn.Linear(2, 2)
    args = SimpleNamespace(
        gradient_checkpointing=grad_ckpt,
        selective_checkpoint=selective_checkpoint,
        full_fp16=False,
        full_bf16=False,
        mixed_precision="bf16",
        base_compute="bf16",
        pipeline_parallel=False,
        ddp_gradient_as_bucket_view=False,
    )
    trainer = SimpleNamespace(
        cast_unet=lambda a: False,
        cast_text_encoder=lambda a: False,
        prepare_unet_with_accelerator=lambda a, acc, u: u,
        get_text_encoders_train_flags=lambda a, tes: [],
        prepare_text_encoder_grad_ckpt_workaround=lambda i, te: None,
    )
    res = bootstrap_mod.TrainingBootstrap.prepare_with_accelerator(
        bootstrap_mod.TrainingBootstrap(),
        trainer=trainer,
        args=args,
        accelerator=_FakeAccelerator(),
        network=_FakeNetwork(),
        optimizer=object(),
        train_dataloader=object(),
        val_dataloader=object(),
        lr_scheduler=object(),
        unet=unet,
        text_encoders=[],
        text_encoder=None,
        vae=None,
        vae_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        train_unet=True,
        train_text_encoder=False,
        cache_latents=True,
    )
    assert res.unet.training is expected_training
