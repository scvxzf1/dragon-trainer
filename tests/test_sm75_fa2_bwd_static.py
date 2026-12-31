"""Offline contract checks for production SM75 FA2 backward integration."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from library.models.moss_image import sm75_fa2_bwd

REPO = Path(__file__).resolve().parent.parent
CU_SOURCE = REPO / "library/models/moss_image/csrc/sm75_fa2_bwd.cu"


def test_source_invariants():
    text = CU_SOURCE.read_text(encoding="utf-8")
    assert "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32" in text
    assert "ldmatrix.sync.aligned.m8n8.x4" in text
    assert "ex2.approx.ftz.f32" in text
    assert "atomicAdd" not in text
    assert "extern \"C\" int sm75_fa2_bwd_launch(" in text
    assert "lse_stride_h < S" in text


def test_can_use_rejects_cpu_and_kill_switch(monkeypatch):
    q = torch.zeros(1, 64, 24, 128, dtype=torch.float16)
    lse = torch.zeros(1, 24, 64, dtype=torch.float32)
    assert sm75_fa2_bwd.can_use_sm75_fa2_bwd(q, q, q, q, lse, q) is False
    monkeypatch.setenv("DRAGON_SM75_FA2_BWD", "0")
    assert sm75_fa2_bwd.can_use_sm75_fa2_bwd(q, q, q, q, lse, q) is False


@pytest.mark.skipif(sm75_fa2_bwd._find_nvcc_and_ccbin() is None, reason="nvcc unavailable")
def test_nvcc_compiles_cleanly_for_sm75():
    lib = sm75_fa2_bwd._build_or_load_lib()
    assert lib is not None
    assert hasattr(lib, "sm75_fa2_bwd_launch")
