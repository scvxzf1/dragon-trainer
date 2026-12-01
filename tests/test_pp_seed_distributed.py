"""Two-rank Gloo coverage for the shared PP seed contract."""

from __future__ import annotations

import traceback
from pathlib import Path

import torch
import torch.distributed as dist

from library.training.pp.trainer_session import require_shared_pp_seed
from tests.pp_checkpoint_test_support import init_group, run_pair, run_pair_expect_failure


def _worker_seed_agreement(rank, init_path, mode, output_dir):
    torch.set_num_threads(1)
    try:
        init_group(init_path, rank)
        seed = 7 if mode == "same" else (11 if rank == 0 else 22)
        require_shared_pp_seed(seed)
    except BaseException:
        (Path(output_dir) / f"rank{rank}.error").write_text(traceback.format_exc())
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_gloo_pair_accepts_a_shared_seed(tmp_path):
    run_pair(tmp_path, _worker_seed_agreement, "same")


def test_gloo_pair_rejects_a_rank_seed_disagreement(tmp_path):
    errors = run_pair_expect_failure(tmp_path, _worker_seed_agreement, "mismatch")
    assert errors.count("pp_config_invalid") >= 2
    assert "PP ranks disagree on seed" in errors
