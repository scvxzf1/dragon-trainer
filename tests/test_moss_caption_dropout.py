"""CPU contracts for MOSS whole-caption dropout and the empty-prompt sidecar."""

import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from library.models.moss_image.cache_policy import MOSS_HIDDEN_SIZE, effective_quantization, text_cache_metadata
from library.models.moss_image.caption_dropout import (
    MOSS_UNCOND_CACHE_PREFIX,
    apply_moss_caption_dropout,
    apply_moss_caption_dropout_inplace,
    load_moss_uncond_cache,
    moss_uncond_cache_filename,
    resolve_moss_uncond_path,
    save_moss_uncond_cache,
)
from library.models.moss_image.text import MossImageTextEncodingStrategy


def _batch():
    values = torch.arange(1, 13, dtype=torch.float32).reshape(4, 3, 1)
    mask = torch.tensor([[1, 1, 1], [1, 0, 1], [1, 1, 0], [1, 0, 0]], dtype=torch.bool)
    return values.expand(-1, -1, MOSS_HIDDEN_SIZE).clone(), mask


def _uncond(length=2):
    values = -torch.arange(1, length + 1, dtype=torch.bfloat16)
    return values[:, None].expand(-1, MOSS_HIDDEN_SIZE).clone(), torch.ones(length, dtype=torch.bool)


def test_zero_rates_keep_storage_and_rng_and_need_no_sidecar():
    hidden, mask = _batch()
    rates = torch.zeros(4)
    generator = torch.Generator().manual_seed(41)
    before = generator.get_state()
    out, out_mask = apply_moss_caption_dropout(hidden, mask, rates, *_uncond(6), generator=generator)
    assert out is hidden and out_mask is mask
    out, out_mask = apply_moss_caption_dropout(hidden, mask, rates)
    assert out is hidden and out_mask is mask
    strategy = MossImageTextEncodingStrategy()
    assert strategy.apply_caption_dropout_inplace(rates) is None
    assert strategy.apply_caption_dropout_inplace(0) is None
    out, out_mask = strategy.apply_caption_dropout_inplace(
        rates, text_encoder_outputs=(hidden, mask), generator=generator,
    )
    assert out is hidden and out_mask is mask
    assert torch.equal(generator.get_state(), before)


@pytest.mark.parametrize("rates", [0, torch.tensor(0.0), torch.zeros(4)])
def test_disabled_hook_ignores_unused_uncond_and_preserves_rng(rates):
    hidden, mask = _batch()
    empty, valid = _uncond()
    generator = torch.Generator().manual_seed(19)
    before = generator.get_state()
    for pair in (None, (empty, valid), (empty, ~valid), (empty,)):
        out, out_mask = apply_moss_caption_dropout_inplace(
            rates, text_encoder_outputs=(hidden, mask), uncond_embeds=pair, generator=generator,
        )
        assert out is hidden and out_mask is mask
    assert torch.equal(generator.get_state(), before)


def test_positive_rates_require_both_pairs_before_sampling():
    apply = MossImageTextEncodingStrategy().apply_caption_dropout_inplace
    rates = [0.0, 0.0, 0.001, 0.0]
    with pytest.raises(ValueError, match="uncond_embeds"):
        apply_moss_caption_dropout(*_batch(), rates)
    with pytest.raises(ValueError, match="uncond_embeds"):
        apply(rates, text_encoder_outputs=_batch())
    with pytest.raises(ValueError, match="uncond_embeds"):
        apply(rates)
    with pytest.raises(ValueError, match="text_encoder_outputs"):
        apply(rates, uncond_embeds=_uncond())
    with pytest.raises(ValueError, match="hiddens, mask"):
        apply(rates, text_encoder_outputs=_batch(), uncond_embeds=(_uncond()[0],))
    empty, valid = _uncond()
    with pytest.raises(ValueError, match="uncond mask"):
        apply(rates, text_encoder_outputs=_batch(), uncond_embeds=(empty, ~valid))


@pytest.mark.parametrize("length", [1, 3, 5])
def test_all_rows_replaced_without_truncation_or_input_mutation(length):
    hidden, mask = _batch()
    hidden, mask = hidden.half(), mask.long()
    original = hidden.clone(), mask.clone()
    empty, empty_mask = _uncond(length)
    out, out_mask = apply_moss_caption_dropout(hidden, mask, torch.ones(4), empty, empty_mask)
    width = max(length, 3)
    assert out.shape == (4, width, MOSS_HIDDEN_SIZE) and out_mask.shape == (4, width)
    assert out.dtype == hidden.dtype and out.device == hidden.device
    assert out_mask.dtype == mask.dtype and out_mask.device == mask.device
    assert torch.equal(out[:, :length], empty.to(hidden).expand(4, -1, -1))
    assert out_mask[:, :length].eq(1).all()
    assert not out[:, length:].any() and not out_mask[:, length:].any()
    assert torch.equal(hidden, original[0]) and torch.equal(mask, original[1])


@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.int64])
@pytest.mark.parametrize("length", [2, 5])
def test_mixed_rows_preserve_masked_values_and_gradients(mask_dtype, length):
    hidden, mask = _batch()
    hidden = hidden[1:3].clone().requires_grad_()
    mask = mask[1:3].to(mask_dtype)
    original = hidden.detach().clone(), mask.clone()
    empty, valid = _uncond(length)
    empty.requires_grad_()
    with pytest.raises(ValueError, match="floating-point vector"):
        apply_moss_caption_dropout(hidden, mask, torch.tensor([0, 1]), empty, valid)
    out, out_mask = apply_moss_caption_dropout(hidden, mask, torch.tensor([0., 1.]), empty, valid)
    assert torch.equal(out[0, :3], original[0][0])
    assert torch.equal(out_mask[0, :3], original[1][0]) and out_mask.dtype == mask_dtype
    assert not out[0, 3:].any() and not out_mask[0, 3:].any()
    assert torch.equal(out[1, :length], empty.float())
    out.sum().backward()
    assert torch.equal(hidden, original[0]) and torch.equal(mask, original[1])
    assert hidden.grad[0].eq(1).all() and hidden.grad[1].eq(0).all()
    assert empty.grad.eq(1).all()


@pytest.mark.parametrize("valid", [[1, 0, 1, 0, 0], [1, 0, 1, 1, 1]])
def test_seeded_strategy_compacts_valid_tokens_and_extends_only_when_needed(valid):
    hidden, mask = _batch()
    empty, _ = _uncond(len(valid))
    empty_mask = torch.tensor(valid, dtype=torch.bool)
    effective = empty[empty_mask].to(hidden)
    length = len(effective)
    rates = torch.full((4,), 0.5)
    selected = torch.rand(4, generator=torch.Generator().manual_seed(0)) < rates
    assert selected.any() and not selected.all()

    def run():
        return MossImageTextEncodingStrategy().apply_caption_dropout_inplace(
            rates, text_encoder_outputs=[hidden, mask], uncond_embeds=(empty, empty_mask),
            generator=torch.Generator().manual_seed(0),
        )

    out, out_mask = run()
    repeat, repeat_mask = run()
    assert torch.equal(out, repeat) and torch.equal(out_mask, repeat_mask)
    assert out.shape[1] == out_mask.shape[1] == max(3, length)
    for i in range(4):
        if selected[i]:
            assert torch.equal(out[i, :length], effective)
            assert out_mask[i, :length].all()
            end = length
        else:
            assert torch.equal(out[i, :3], hidden[i])
            assert torch.equal(out_mask[i, :3], mask[i])
            end = 3
        assert not out[i, end:].any() and not out_mask[i, end:].any()


def test_positive_rates_without_a_hit_do_not_extend_or_copy():
    hidden, mask = _batch()
    out, out_mask = apply_moss_caption_dropout(
        hidden, mask, torch.full((4,), 0.01), *_uncond(6), generator=torch.Generator().manual_seed(0),
    )
    assert out is hidden and out_mask is mask


@pytest.mark.parametrize("rates", [
    torch.ones(3), torch.zeros(4, 1), torch.ones(4, dtype=torch.long),
    *[[0.0, 0.0, 0.0, value] for value in (-0.01, 1.01, float("nan"), float("inf"))],
])
def test_invalid_rates_fail_closed(rates):
    with pytest.raises(ValueError, match="rate"):
        apply_moss_caption_dropout(*_batch(), rates, *_uncond())


@pytest.mark.parametrize(("index", "invalid"), [
    (0, torch.ones(4, 3, 8)),
    (0, torch.zeros(4, 3, MOSS_HIDDEN_SIZE, dtype=torch.long)),
    (0, torch.full((4, 3, MOSS_HIDDEN_SIZE), float("nan"))),
    (1, torch.ones(4, 2)),
    (1, torch.full((4, 3), 0.1)),
    (1, torch.zeros(4, 3, dtype=torch.bool)),
    (3, torch.ones(1, 2, MOSS_HIDDEN_SIZE)),
    (3, torch.full((2, MOSS_HIDDEN_SIZE), float("inf"))),
    (4, torch.tensor([0, 0])),
    (4, torch.tensor([1, 2])),
    (4, torch.ones(1, 2, dtype=torch.bool)),
])
def test_invalid_runtime_conditions_fail_closed(index, invalid):
    args = [*_batch(), torch.ones(4), *_uncond()]
    args[index] = invalid
    field = "hiddens" if index in (0, 3) else "mask"
    with pytest.raises(ValueError, match=field):
        apply_moss_caption_dropout(*args)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_single_nonfinite_value_rejected_even_in_masked_positions(dtype, value):
    hidden, mask = _batch()
    hidden = hidden.to(dtype)
    empty, valid = _uncond()
    empty = empty.to(dtype)
    for index in [(0, 0, 0), (1, 1, 137), (3, 2, -1)]:
        original = hidden[index].item()
        hidden[index] = value
        with pytest.raises(ValueError, match="batch hiddens must be finite"):
            apply_moss_caption_dropout(hidden, mask, torch.ones(4), empty, valid)
        hidden[index] = original
    empty[1, 31] = value
    valid[1] = False
    with pytest.raises(ValueError, match="uncond hiddens must be finite"):
        apply_moss_caption_dropout(hidden, mask, torch.ones(4), empty, valid)


def test_reject_overflow_in_batch_precision():
    hidden, mask = _batch()
    empty, empty_mask = _uncond()
    empty[0, 0] = 1e6
    with pytest.raises(ValueError, match="finite"):
        apply_moss_caption_dropout(hidden.half(), mask, torch.ones(4), empty, empty_mask)


def test_cache_paths_stay_in_base_dir(tmp_path):
    assert MOSS_UNCOND_CACHE_PREFIX == "_moss_image_uncond_te"
    assert moss_uncond_cache_filename("nf4") == "_moss_image_uncond_te_nf4.safetensors"
    assert resolve_moss_uncond_path(tmp_path, "bf16") == tmp_path / moss_uncond_cache_filename("bf16")
    with pytest.raises(ValueError, match="quantization"):
        resolve_moss_uncond_path(tmp_path, "../outside")
    with pytest.raises(ValueError, match="traverse"):
        resolve_moss_uncond_path(tmp_path / "..", "nf4")
    with pytest.raises(ValueError, match="max_token_length"):
        resolve_moss_uncond_path(tmp_path, "nf4", 4097)
    root = tmp_path / "cache"
    root.mkdir()
    path = resolve_moss_uncond_path(root, "nf4")
    path.symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="symlink"):
        resolve_moss_uncond_path(root, "nf4")


@pytest.mark.parametrize("quantization", ["nf4", "bf16", "auto", "w4a8"])
def test_cache_roundtrip_binds_metadata_and_rejects_cross_use(tmp_path, quantization):
    path = resolve_moss_uncond_path(tmp_path, quantization, 8)
    hidden, mask = _uncond(3)
    mask[1] = False
    save_moss_uncond_cache(path, hidden, mask, quantization=quantization, max_text_tokens=8)
    with safe_open(str(path), framework="pt") as handle:
        assert handle.metadata() == text_cache_metadata(quantization, 8)
    restored, restored_mask = load_moss_uncond_cache(path, quantization=quantization, max_text_tokens=8)
    torch.testing.assert_close(restored, hidden, rtol=0, atol=0)
    torch.testing.assert_close(restored_mask, mask)
    other = "bf16" if quantization == "nf4" else "nf4"
    with pytest.raises(ValueError, match="quantization"):
        load_moss_uncond_cache(path, quantization=other, max_text_tokens=8)
    with pytest.raises(ValueError, match="max_text_tokens"):
        load_moss_uncond_cache(path, quantization=quantization, max_text_tokens=7)


@pytest.mark.parametrize("kind", ["directory", "plain_file", "missing"])
def test_auto_retains_identity_for_non_w4a8_paths(tmp_path, kind):
    encoder = tmp_path / "encoder.safetensors"
    if kind == "directory":
        encoder = tmp_path
    elif kind == "plain_file":
        save_file({"weight": torch.ones(1)}, encoder)
    actual = effective_quantization(encoder, "auto")
    assert actual == "auto"
    path = resolve_moss_uncond_path(tmp_path, actual, 8)
    save_moss_uncond_cache(path, *_uncond(), quantization="auto", max_text_tokens=8, encoder_path=encoder)
    load_moss_uncond_cache(path, quantization=actual, max_text_tokens=8)


def test_encoder_path_selects_effective_quantization(tmp_path):
    encoder = tmp_path / "encoder.safetensors"
    prefix = "model.language_model.layers.0.mlp.up_proj."
    descriptor = json.dumps({"format": "asym_w4a8_int8", "convrot": True,
                             "convrot_groupsize": 256, "group_size": 16}).encode()
    save_file({prefix + "comfy_quant": torch.tensor(list(descriptor), dtype=torch.uint8),
               prefix + "weight_s_rel": torch.ones(1)}, encoder)
    actual = effective_quantization(encoder, "auto")
    assert actual == "w4a8"
    wrong = resolve_moss_uncond_path(tmp_path, "auto", 8)
    save_moss_uncond_cache(wrong, *_uncond(), quantization="auto", max_text_tokens=8)
    before = wrong.read_bytes()
    with pytest.raises(ValueError, match="filename.*w4a8"):
        save_moss_uncond_cache(wrong, *_uncond(), quantization="auto", max_text_tokens=8, encoder_path=encoder)
    assert wrong.read_bytes() == before
    path = resolve_moss_uncond_path(tmp_path, actual, 8)
    save_moss_uncond_cache(path, *_uncond(), quantization="auto", max_text_tokens=8, encoder_path=encoder)
    load_moss_uncond_cache(path, quantization=actual, max_text_tokens=8)
    with pytest.raises(ValueError, match="filename.*auto"):
        load_moss_uncond_cache(path, quantization="auto", max_text_tokens=8)
    # Previously a W4A8 payload could be published under the auto filename.
    wrong.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="quantization must be"):
        load_moss_uncond_cache(wrong, quantization="auto", max_text_tokens=8)


def test_cached_pair_drives_mixed_rates_in_text_strategy(tmp_path):
    path = resolve_moss_uncond_path(tmp_path, "nf4", 8)
    empty, empty_mask = _uncond(5)
    empty_mask[2] = False
    save_moss_uncond_cache(path, empty, empty_mask, quantization="nf4", max_text_tokens=8)
    cached = load_moss_uncond_cache(path, quantization="nf4", max_text_tokens=8)
    hidden, mask = _batch()
    out, out_mask = MossImageTextEncodingStrategy().apply_caption_dropout_inplace(
        [0.0, 1.0, 0.0, 1.0], text_encoder_outputs=(hidden, mask), uncond_embeds=cached,
    )
    assert torch.equal(out[::2, :3], hidden[::2])
    assert torch.equal(out_mask[::2, :3], mask[::2])
    assert not out[::2, 3:].any() and not out_mask[::2, 3:].any()
    assert torch.equal(out[1::2], empty[empty_mask].float().expand(2, -1, -1))
    assert out_mask[1::2].all()


@pytest.mark.parametrize(("key", "invalid"), [
    ("hiddens", torch.ones(2, MOSS_HIDDEN_SIZE)),
    ("hiddens", torch.ones(2, 32, dtype=torch.bfloat16)),
    ("hiddens", torch.full((2, MOSS_HIDDEN_SIZE), float("inf"), dtype=torch.bfloat16)),
    ("hiddens", torch.full((2, MOSS_HIDDEN_SIZE), float("nan"), dtype=torch.bfloat16)),
    ("mask", torch.ones(2, dtype=torch.int64)),
    ("mask", torch.zeros(2, dtype=torch.bool)),
    ("mask", torch.ones(3, dtype=torch.bool)),
])
def test_invalid_tensors_rejected_on_both_write_and_read(tmp_path, key, invalid):
    path = tmp_path / "uncond.safetensors"
    hidden, mask = _uncond()
    tensors = {"hiddens": hidden, "mask": mask, key: invalid}
    with pytest.raises(ValueError, match=key):
        save_moss_uncond_cache(path, **tensors, quantization="nf4", max_text_tokens=8)
    assert not path.exists()
    save_file(tensors, path, metadata=text_cache_metadata("nf4", 8))
    with pytest.raises(ValueError, match=key):
        load_moss_uncond_cache(path, quantization="nf4", max_text_tokens=8)


@pytest.mark.parametrize("length", [0, 9])
def test_invalid_lengths_cannot_replace_a_good_cache(tmp_path, length):
    path = tmp_path / "uncond.safetensors"
    save_moss_uncond_cache(path, *_uncond(), quantization="nf4", max_text_tokens=8)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="sequence length"):
        save_moss_uncond_cache(path, *_uncond(length), quantization="nf4", max_text_tokens=8)
    assert path.read_bytes() == before
    hidden, mask = _uncond(length)
    save_file({"hiddens": hidden, "mask": mask}, path, metadata=text_cache_metadata("nf4", 8))
    with pytest.raises(ValueError, match="sequence length"):
        load_moss_uncond_cache(path, quantization="nf4", max_text_tokens=8)


@pytest.mark.parametrize("broken", [
    "file", "hiddens", "mask", "metadata", "model_family", "max_text_tokens",
    "tokenizer_version", "template_version", "compute_dtype", "cache_schema", "legacy",
])
def test_corrupt_or_incomplete_sidecars_fail_closed(tmp_path, broken):
    path = tmp_path / "broken.safetensors"
    hidden, mask = _uncond()
    tensors = {"hiddens": hidden, "mask": mask}
    metadata = text_cache_metadata("nf4", 8)
    if broken == "file":
        path.write_bytes(b"invalid")
    else:
        if broken in tensors:
            del tensors[broken]
        elif broken == "metadata":
            metadata = None
        elif broken == "legacy":
            metadata["cache_schema"] = "moss_image_te_v1"
            del metadata["max_text_tokens"]
        else:
            del metadata[broken]
        save_file(tensors, path, metadata=metadata)
    expected = {"file": "Cannot read", "legacy": "cache_schema", "metadata": "cache_schema"}
    with pytest.raises(ValueError, match=expected.get(broken, broken)):
        load_moss_uncond_cache(path, quantization="nf4", max_text_tokens=8)
