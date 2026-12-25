from types import SimpleNamespace

import pytest
import torch

from library.training.multigpu import identity


class _FakeAccelerator:
    num_processes = 2
    process_index = 0
    device = torch.device("cpu")


def test_record_or_fail_negotiates_build_failure_before_all_gather(monkeypatch, tmp_path):
    events = []

    def fail_build(*_args, **_kwargs):
        events.append("build")
        raise RuntimeError("identity payload failed")

    def must_not_gather(*_args, **_kwargs):
        events.append("gather")
        pytest.fail("all_gather must wait for build agreement")

    def agree(_accelerator, flags):
        events.append(("agree", tuple(flags)))
        return {"identity_build_failed": True}

    monkeypatch.setattr(identity, "build_runtime_identity", fail_build)
    monkeypatch.setattr(identity, "collect_rank_summaries", must_not_gather)
    monkeypatch.setattr(
        "library.training.multigpu.agreement.agree_any", agree
    )

    with pytest.raises(identity.IdentityRecordError, match="identity payload failed"):
        identity.record_or_fail(
            _FakeAccelerator(), SimpleNamespace(), str(tmp_path)
        )

    assert events == [
        "build",
        ("agree", ("identity_build_failed",)),
    ]
