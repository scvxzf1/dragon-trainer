from __future__ import annotations

import itertools
import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from library.quantization import (
    QtipConfig,
    QtipReferenceLinear,
    decode_qtip_states,
    dequantize_qtip_trellis,
    estimate_qtip_bytes,
    quantize_qtip_trellis,
)
from library.quantization._qtip_bitshift import states_from_packed
from library.quantization.hybrid_codecs import dequantize_nf4, quantize_nf4
from library.quantization.qtip_trellis import (
    _hadamard_signs,
    _rotate_blocks,
    _rotate_rows,
    pack_kbit_codes,
    unpack_kbit_codes,
    viterbi_encode_trellis,
)


@pytest.fixture(scope="module", autouse=True)
def single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _rng(seed: int = 0) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def _decode_paths(codes: torch.Tensor, config: QtipConfig) -> torch.Tensor:
    mask = (1 << config.L) - 1
    state = torch.zeros(codes.shape[0], dtype=torch.int64)
    states = []
    for transition in codes.T:
        state = ((state << config.K) | transition) & mask
        states.append(state)
    return decode_qtip_states(torch.stack(states, dim=1), config)


@pytest.mark.parametrize("two_sided", [False, True])
def test_randomized_hadamard_is_reproducible_orthonormal_and_invertible(two_sided):
    config = QtipConfig(hadamard_block_size=8, seed=17, two_sided=two_sided)
    matrix = torch.randn(24, 16, generator=_rng())
    signs = _hadamard_signs(config, matrix.device)
    assert set(signs.tolist()) == {-1, 1}
    assert torch.equal(_hadamard_signs(config, matrix.device), signs)
    rows_rotated = _rotate_rows(matrix, config) if two_sided else matrix
    rotated = _rotate_blocks(rows_rotated.reshape(-1, 8), signs)
    torch.testing.assert_close(rotated.norm(), matrix.norm())
    restored = _rotate_blocks(rotated, signs, inverse=True).reshape_as(matrix)
    if two_sided:
        restored = _rotate_rows(restored, config, inverse=True)
    torch.testing.assert_close(restored, matrix, atol=5e-7, rtol=1e-6)


@pytest.mark.parametrize("mode", ["1mad", "3inst"])
@pytest.mark.parametrize("lanes", [1, 2])
def test_decoder_is_deterministic_with_near_gaussian_moments(mode, lanes):
    config = QtipConfig(decoder_mode=mode, V=lanes)
    states = torch.arange(1 << config.L)
    values = decode_qtip_states(states, config)
    assert values.shape == (256, lanes)
    assert torch.equal(values, decode_qtip_states(states, config))
    assert torch.all(values.mean(dim=0).abs() < 0.06)
    var = values.var(dim=0, unbiased=False)
    if mode == "1mad":
        assert torch.all((var - 1).abs() < 0.16)
    else:
        assert torch.all((var > 1.1) & (var < 1.8))
    if lanes == 2:
        assert torch.corrcoef(values.T)[0, 1].abs() < 0.3


def test_decoder_numerical_reference_vectors():
    state = torch.tensor([1])
    hashed = (34038481 + 76625530).to_bytes(4, "little")
    expected_1mad = (sum(hashed) - 510) / math.sqrt((256**2 - 1) / 3)
    expected_3inst = torch.tensor([-17573], dtype=torch.int16).view(torch.float16).float()
    torch.testing.assert_close(decode_qtip_states(state, QtipConfig(decoder_mode="1mad"))[0, 0],
                               torch.tensor(expected_1mad))
    torch.testing.assert_close(decode_qtip_states(state, QtipConfig(decoder_mode="3inst"))[0], expected_3inst)


@pytest.mark.parametrize("width", [2, 3, 4, 6, 8])
def test_bit_packing_all_values_and_unaligned_tail(width):
    codes = torch.arange(1 << width, dtype=torch.int32).repeat(3).to(torch.uint8)[2:]
    packed = pack_kbit_codes(codes, width)
    assert packed.dtype == torch.uint8
    assert packed.numel() == (codes.numel() * width + 7) // 8
    assert torch.equal(unpack_kbit_codes(packed, width, codes.numel()), codes)


def test_packing_order_and_count_validation():
    packed = pack_kbit_codes(torch.tensor([5, 2, 7]), 3)
    assert packed.tolist() == [0xD5, 0x01]
    with pytest.raises(ValueError, match="Code count"):
        unpack_kbit_codes(packed, 3, 6)


def test_decode_windows_carry_state_within_sequences_and_reset_at_boundaries():
    config = QtipConfig(bits=3, L=10, seq_len=7)
    codes = torch.randint(0, 1 << config.K, (3, config.seq_len), generator=_rng(12))
    expected = _decode_paths(codes, config).flatten()
    packed = pack_kbit_codes(codes, config.K)
    for start, stop in ((0, 4), (4, 12), (12, 15), (15, 21)):
        states = states_from_packed(packed, config.K, config.L, config.seq_len, start, stop)
        torch.testing.assert_close(decode_qtip_states(states, config).flatten(), expected[start:stop])


@pytest.mark.parametrize("changes", [
    {"bits": 1}, {"V": 3}, {"L": 3}, {"L": 13}, {"V": 2, "bits": 4, "L": 7},
    {"hadamard_block_size": 7}, {"seq_len": 0}, {"decoder_mode": "lut"},
])
def test_invalid_config(changes):
    with pytest.raises(ValueError):
        QtipConfig(**changes)


@pytest.mark.parametrize(("bits", "lanes", "state_bits"), [(2, 1, 5), (3, 1, 8), (4, 1, 8), (2, 2, 6), (4, 2, 8)])
def test_viterbi_matches_exhaustive_fixed_start_paths(bits, lanes, state_bits):
    config = QtipConfig(bits=bits, V=lanes, L=state_bits)
    steps = 2 if config.K > 4 else 3
    all_paths = torch.tensor(list(itertools.product(range(1 << config.K), repeat=steps)), dtype=torch.uint8)
    target = torch.randn(4, steps, config.V, generator=_rng(7))
    reachable = _decode_paths(all_paths, config)
    expected = (target[:, None] - reachable).square().sum(dim=(-1, -2)).amin(dim=-1)
    encoded = viterbi_encode_trellis(target, config)
    actual = (target - _decode_paths(encoded, config)).square().sum(dim=(-1, -2))
    torch.testing.assert_close(actual, expected)


def test_scalar_viterbi_shorthand_preserves_batched_single_steps():
    config = QtipConfig()
    targets = torch.tensor([[-0.7], [0.1], [0.6]])
    encoded = viterbi_encode_trellis(targets, config)
    assert encoded.shape == (3, 1)
    assert torch.equal(encoded, viterbi_encode_trellis(targets.unsqueeze(-1), config))


def _greedy_codes(target: torch.Tensor, config: QtipConfig) -> torch.Tensor:
    transitions = torch.arange(1 << config.K)
    states = torch.zeros(target.shape[0], dtype=torch.long)
    codes = []
    for step in target.transpose(0, 1):
        candidates = ((states[:, None] << config.K) | transitions) & ((1 << config.L) - 1)
        distance = (decode_qtip_states(candidates, config) - step[:, None]).square().sum(-1)
        best = distance.argmin(-1)
        states = candidates[torch.arange(best.numel()), best]
        codes.append(best)
    return torch.stack(codes, dim=1)


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("mode", ["1mad", "3inst"])
def test_viterbi_strictly_beats_greedy_and_random(bits, mode):
    config = QtipConfig(bits=bits, decoder_mode=mode)
    target = torch.randn(24, 64, 1, generator=_rng(15))
    greedy = _greedy_codes(target, config)
    random = torch.randint(0, 1 << config.K, greedy.shape, generator=_rng(16))
    exact = viterbi_encode_trellis(target, config)
    exact_mse = F.mse_loss(_decode_paths(exact, config), target)
    assert exact_mse < F.mse_loss(_decode_paths(greedy, config), target)
    assert exact_mse < F.mse_loss(_decode_paths(random, config), target)


def _sqnr(weight: torch.Tensor, restored: torch.Tensor) -> float:
    return (10 * torch.log10(weight.square().mean() / (weight - restored).square().mean())).item()


@pytest.mark.parametrize("mode", ["1mad", "3inst"])
def test_gaussian_sqnr_monotonically_improves_with_rate(mode):
    weight = torch.randn(128, 512, generator=_rng())
    sqnr = []
    for bits in (2, 3, 4):
        packed = quantize_qtip_trellis(weight, QtipConfig(bits=bits, decoder_mode=mode))
        sqnr.append(_sqnr(weight, dequantize_qtip_trellis(packed)))
    assert sqnr[2] > sqnr[1] > sqnr[0]


@pytest.mark.parametrize(("mode", "state_bits"), [("1mad", 8), ("3inst", 10)])
def test_four_bit_qtip_can_beat_nf4_on_seeded_gaussian_weights(mode, state_bits):
    weight = torch.randn(128, 512, generator=_rng())
    nf4 = dequantize_nf4(quantize_nf4(weight))
    qtip = quantize_qtip_trellis(weight, QtipConfig(L=state_bits, decoder_mode=mode))
    assert _sqnr(weight, dequantize_qtip_trellis(qtip)) >= _sqnr(weight, nf4)


@pytest.mark.parametrize(("bits", "block_size", "two_sided"), [(2, 1, False), (3, 8, True), (4, 8, False)])
def test_storage_padding_zero_blocks_and_sequence_tail(bits, block_size, two_sided):
    config = QtipConfig(bits=bits, V=2, seq_len=7, hadamard_block_size=block_size, two_sided=two_sided)
    weight = torch.randn(7, 15, generator=_rng(4))
    weight[-1].zero_()
    packed = quantize_qtip_trellis(weight, config)
    restored = dequantize_qtip_trellis(packed)
    estimate = estimate_qtip_bytes(tuple(weight.shape), config)
    assert restored.shape == weight.shape
    assert F.mse_loss(restored, weight) < weight.square().mean()
    assert packed.packed_codes.dtype == torch.uint8
    assert packed.scales.dtype == torch.float32
    assert packed.packed_codes.numel() == estimate["code_bytes"]
    assert packed.scales.numel() * 4 == estimate["scale_bytes"]
    assert estimate["effective_bpw"] == 8 * estimate["total_bytes"] / weight.numel()
    if not two_sided:
        assert torch.count_nonzero(restored[-1]) == 0


def test_two_sided_rotation_widens_fp32_butterfly_intermediates():
    config = QtipConfig(hadamard_block_size=4, two_sided=True)
    signs = _hadamard_signs(config, torch.device("cpu"), row_axis=True)
    weight = signs[:, None].expand(4, 4) * 1e38
    packed = quantize_qtip_trellis(weight, config)
    assert packed.scales.isfinite().all()
    assert dequantize_qtip_trellis(packed).isfinite().all()
    with pytest.raises(ValueError, match="block RMS"):
        quantize_qtip_trellis(weight * 3, config)


def test_state_dict_rejects_an_incompatible_trellis_before_copying_buffers():
    source = nn.Linear(8, 4, bias=False)
    base = QtipReferenceLinear.from_linear(source, QtipConfig(seq_len=7, hadamard_block_size=8))
    mismatched = QtipReferenceLinear.from_linear(source, QtipConfig(seq_len=11, hadamard_block_size=8))
    original = mismatched.packed_codes.clone()
    with pytest.raises(RuntimeError, match="state dict shape or config"):
        mismatched.load_state_dict(base.state_dict())
    assert torch.equal(mismatched.packed_codes, original)
    matching = QtipReferenceLinear.from_linear(nn.Linear(8, 4, bias=False), base.config)
    matching.load_state_dict(base.state_dict())
    inputs = torch.randn(2, 8, generator=_rng())
    torch.testing.assert_close(matching(inputs), base(inputs), rtol=0, atol=0)


def test_reference_linear_matches_dense_and_keeps_base_bits_during_five_lora_steps():
    source = nn.Linear(32, 12, bias=True)
    base = QtipReferenceLinear.from_linear(source, QtipConfig(bits=3, hadamard_block_size=16, seq_len=17))
    x = torch.randn(8, 32, generator=_rng(23), requires_grad=True)
    reference = F.linear(x, dequantize_qtip_trellis(base.qweight), source.bias.detach())
    torch.testing.assert_close(base(x), reference)
    assert list(base.parameters()) == []
    before = {name: buf.view(torch.uint8).clone() for name, buf in base.named_buffers()}
    base.to(dtype=torch.bfloat16)
    assert base.scales.dtype == torch.float32
    assert torch.equal(before["scales"], base.scales.view(torch.uint8))
    before["bias"] = base.bias.view(torch.uint8).clone()
    down = nn.Parameter(torch.randn(4, 32, generator=_rng(24)) * 0.1)
    up = nn.Parameter(torch.zeros(12, 4))
    optimizer = torch.optim.SGD([down, up], lr=0.1)
    target = torch.randn(8, 12, generator=_rng(25))
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(base(x) + F.linear(F.linear(x, down), up), target)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(parameter.grad is not None and parameter.grad.isfinite().all() for parameter in (down, up, x))
        optimizer.step()
    assert up.count_nonzero() > 0
    assert source.weight.grad is None and source.bias.grad is None
    assert all(torch.equal(buf.view(torch.uint8), before[name]) for name, buf in base.named_buffers())
