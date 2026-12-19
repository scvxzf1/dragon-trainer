from __future__ import annotations

import pytest
import torch

from library.quantization.jetfire_fixed_point import certify_fixed_point_pair


def test_certificate_accepts_normal_two_exponent_pair():
    left = torch.tensor([[122, 123, 122]], dtype=torch.uint8)
    right = torch.tensor([[122, 122, 123], [123, 123, 122]], dtype=torch.uint8)
    cert = certify_fixed_point_pair(left, right, segment_k32=4, max_span=2)
    assert cert.minimum_exponent.tolist() == [[-10, -10]]
    assert cert.maximum_exponent.tolist() == [[-9, -8]]
    assert cert.span.tolist() == [[1, 2]]
    assert cert.all_valid
    assert cert.valid_fraction == 1.0


def test_certificate_rejects_reserved_scales_and_exponent_overflow():
    left = torch.tensor([[0, 122], [254, 122], [122, 122]], dtype=torch.uint8)
    right = torch.tensor([[122, 122], [1, 254]], dtype=torch.uint8)
    cert = certify_fixed_point_pair(left, right, segment_k32=256, max_span=4)
    assert cert.valid[0].tolist() == [False, False]
    assert cert.valid[1].tolist() == [False, False]
    assert cert.valid[2].tolist() == [True, False]


def test_certificate_rejects_large_span_and_shape_mismatch():
    left = torch.tensor([[120, 130]], dtype=torch.uint8)
    right = torch.tensor([[122, 122]], dtype=torch.uint8)
    cert = certify_fixed_point_pair(left, right, segment_k32=4, max_span=2)
    assert not cert.all_valid
    assert cert.span.item() == 10
    with pytest.raises(ValueError, match="same K tile count"):
        certify_fixed_point_pair(left, torch.ones((2, 3), dtype=torch.uint8))
