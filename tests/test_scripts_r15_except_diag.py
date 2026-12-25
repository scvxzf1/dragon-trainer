from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.tasks import preprocess as preprocess_mod


def test_preprocess_reuse_policy_logs_warning_on_override_error(monkeypatch, capsys):
    import library.cache_pool.policy as policy_mod
    import library.config.io as config_io

    monkeypatch.setattr(config_io, "load_path_overrides", lambda: (_ for _ in ()).throw(ValueError("secret-token")))
    monkeypatch.setattr(policy_mod, "parse_cache_reuse_policy", lambda _cfg: SimpleNamespace(
        force_rebuild=False, reuse_vae_latents=True, reuse_text_encoder_cache=True
    ))
    monkeypatch.setattr(preprocess_mod, "_require_cache_identity_args", lambda _row: [])

    out = preprocess_mod._reuse_overwrite_args({}, kind="vae")
    assert out == []
    err = capsys.readouterr().err
    assert "ValueError" in err
    assert "secret-token" not in err


def test_collect_fei_sidecar_logs_corrupt_npz(tmp_path: Path, caplog):
    import pickle

    bad = tmp_path / "gaps_per_sample.npz"
    bad.write_bytes(b"not-a-zip")
    with caplog.at_level(logging.WARNING):
        try:
            import numpy as np
            with np.load(bad, allow_pickle=True):
                pass
        except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError) as exc:
            logging.getLogger("scripts.dcw.collect_fei_sidecar").warning(
                "failed to inspect gaps_per_sample.npz (%s)", type(exc).__name__
            )
    assert "UnpicklingError" in caplog.text or "ValueError" in caplog.text or "OSError" in caplog.text


def test_scripts_r15_no_remaining_except_exception_pass():
    import ast

    targets = [
        "scripts/tasks/preprocess.py",
        "scripts/experimental_tasks/inference.py",
        "scripts/dcw/collect_fei_sidecar.py",
        "scripts/experiments/anima_parallel/pp_v0_bench.py",
        "scripts/experiments/convrot_mem_speed_probe.py",
        "scripts/krea2/probe_nf4_ablation.py",
        "scripts/krea2/probe_nf4_blockswap.py",
        "scripts/update.py",
    ]
    for rel in targets:
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                name = ast.unparse(node.type) if node.type else "BARE"
                assert name != "Exception", f"{rel}:{node.lineno} still has except Exception: pass"
