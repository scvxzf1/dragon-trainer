"""Krea-2 PP adapter ownership, without a process group or model weights."""

from types import SimpleNamespace

import pytest
from torch import nn

from library.models.krea2_raw.pipeline_parallel import make_krea2_pipeline_plan
from library.training.pp.errors import CODE_STAGE_CONTRACT, PipelineParallelError
from library.training.pp.krea2_runtime import (
    Krea2StageLayout,
    adapter_modules_for_stage,
    build_krea2_stage_module,
)


def _layouts(num_blocks=28):
    plan = make_krea2_pipeline_plan(stages=2, num_blocks=num_blocks)
    return [
        Krea2StageLayout(i, 2, bounds, num_blocks)
        for i, bounds in enumerate(plan.ranges)
    ]


def test_block_adapters_partition_the_whole_plan():
    first, last = _layouts()
    adapters = [
        SimpleNamespace(lora_name=f"lora_unet_blocks_{i}_attn_wq") for i in range(28)
    ]
    adapters.append(SimpleNamespace(lora_name="blocks.13.mlp.down"))
    network = SimpleNamespace(unet_loras=adapters)

    head = adapter_modules_for_stage(network, first)
    tail = adapter_modules_for_stage(network, last)
    assert head == adapters[:13]
    assert tail == adapters[13:]
    assert set(map(id, head)).isdisjoint(map(id, tail))
    assert head + tail == adapters


def test_stage_optimizer_and_checkpoint_share_exclusive_non_block_ownership():
    # On a four-block model the first stage owns only block 0. Text fusion's
    # nested block 1 is still part of the input path, not main block 1.
    names = (
        "lora_unet_first",
        "lora_unet_tmlp_0",
        "lora_unet_tproj_1",
        "lora_unet_txtfusion_fc",
        "lora_unet_txtfusion_layerwise_blocks_1_attn_wq",
        "lora_unet_txtmlp_3",
        "lora_unet_blocks_0_mlp_up",
        "lora_unet_blocks_1_mlp_down",
        "lora_unet_last_linear",
    )
    adapters = [nn.Linear(1, 1, bias=False) for _ in names]
    for adapter, name in zip(adapters, names):
        adapter.lora_name = name
    network = nn.ModuleList(adapters)
    network.unet_loras = adapters
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Identity() for _ in range(4)])
    wire = SimpleNamespace(
        max_text_tokens=5, img_tokens=4, patch=2, latent_shape=(2, 16, 1, 4, 4)
    )

    for index, expected in enumerate((adapters[:-2], adapters[-2:])):
        layout, stage = build_krea2_stage_module(
            model, stage_index=index, stages=2, wire=wire, network=network
        )
        assert adapter_modules_for_stage(network, layout) == expected
        assert stage.adapter_modules == tuple(expected)
        assert list(map(id, stage.trainable_parameters())) == [id(m.weight) for m in expected]


@pytest.mark.parametrize(
    "name",
    [
        None,
        "",
        "lora_unet_unknown_proj",
        "lora_unet_unknown_blocks_1_mlp_up",
        "lora_unet_firstly",
        "lora_unet_posemb",
        "lora_unet_blocks_bad_mlp_up",
        "lora_unet_blocks_1_",
        "lora_unet_blocks_-1_attn_wq",
        "lora_unet_blocks_4_attn_wq",
        "blocks.27.mlp.down",
    ],
)
def test_unowned_adapter_fails_on_both_stages(name):
    adapter = SimpleNamespace() if name is None else SimpleNamespace(lora_name=name)
    network = SimpleNamespace(unet_loras=[adapter])
    for layout in _layouts(num_blocks=4):
        with pytest.raises(PipelineParallelError) as exc:
            adapter_modules_for_stage(network, layout)
        assert exc.value.code == CODE_STAGE_CONTRACT
        if name:
            assert name in exc.value.detail
