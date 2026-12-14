"""Focused CPU tests for P1-3 unbiased FM-MSE validation and progress observability."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch
from aiohttp import web

from library.training.log_dispatch import dispatch_logs
from library.training.progress import ProgressSink, read_status
from library.training.train_session import is_vae_needed_for_session
from library.training.validation import (
    _run_fm_validation,
    is_cmmd_supported_family,
    run_validation,
)
from web.services import training_service as training_service_mod
from web.services.training.progress_parser import (
    metric_from_progress_jsonl_event,
    metric_seen_key,
    normalize_metric_record,
)


class _DummyRecorder:
    def __init__(self, initial: float = 0.0) -> None:
        self._values: list[float] = [initial] if initial else []

    def add(self, *, epoch: int, step: int, loss: float) -> None:
        self._values.append(float(loss))

    @property
    def moving_average(self) -> float:
        if not self._values:
            return 0.0
        return sum(self._values) / len(self._values)


class _DummyAccelerator:
    def __init__(self, *, is_main_process: bool = True) -> None:
        self.device = torch.device("cpu")
        self.is_local_main_process = is_main_process
        self.is_main_process = is_main_process
        self.trackers = []

    def unwrap_model(self, model):
        return model


class _DummyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(4, 4, bias=False)


class _FakeTrainer:
    def __init__(self, *, progress_sink=None) -> None:
        self.progress_sink = progress_sink
        self.switched_seeds: list[int] = []
        self.restored_count = 0

    def _switch_rng_state(self, seed: int):
        saved = torch.random.get_rng_state()
        torch.manual_seed(int(seed))
        self.switched_seeds.append(int(seed))
        return saved

    def _restore_rng_state(self, saved) -> None:
        torch.random.set_rng_state(saved)
        self.restored_count += 1

    def on_step_start(self, ctx, batch, *, is_train: bool) -> None:
        return None

    def on_validation_step_end(self, ctx, batch) -> None:
        return None

    def process_batch(self, ctx, batch, *, is_train: bool) -> torch.Tensor:
        assert is_train is False
        sigma = float(ctx.args.t_min)
        noise = torch.randn(batch["x"].shape)
        return ((noise * 0.1 + sigma + batch["x"].mean()) ** 2).mean()


def _make_ctx_and_val(
    *,
    model_family: str,
    use_cmmd: bool = True,
    is_tracking: bool = False,
    seed: int = 42,
    validation_seed: int | None = 123,
    sigmas: tuple[float, ...] = (0.25, 0.75),
    steps: int = 2,
):
    args = SimpleNamespace(
        model_family=model_family,
        use_cmmd=use_cmmd,
        seed=seed,
        validation_seed=validation_seed,
        t_min=0.0,
        t_max=1.0,
        validation_baselines=False,
        disable_block_swap_for_eval=False,
    )
    ctx = SimpleNamespace(
        args=args,
        accelerator=_DummyAccelerator(),
        network=_DummyModel(),
        unet=_DummyModel(),
        vae=None,
        is_tracking=is_tracking,
        optimizer_eval_fn=lambda: None,
        optimizer_train_fn=lambda: None,
    )
    dataloader = [{"x": torch.full((2, 4), float(i + 1) * 0.1)} for i in range(steps)]
    val = SimpleNamespace(
        dataset_group=SimpleNamespace(datasets=[]),
        dataloader=dataloader,
        sigmas=list(sigmas),
        steps=steps,
        total_steps=steps * len(sigmas),
        train_loss_recorder=_DummyRecorder(0.05),
        original_t_min=0.0,
        original_t_max=1.0,
    )
    return ctx, val


@pytest.mark.parametrize(
    "family",
    ["krea2_raw", "z_image", "qwen_image_2_1", "moss_image"],
)
def test_non_anima_families_skip_cmmd_and_run_fm_mse(tmp_path, monkeypatch, family):
    from library.training import validation as val_mod

    monkeypatch.setattr(
        val_mod,
        "load_pe_encoder",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("PE must not load")),
    )
    monkeypatch.setattr(
        val_mod,
        "resolve_pe_sidecar",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("PE sidecar must not resolve")),
    )
    sink = ProgressSink(
        str(tmp_path / "progress.jsonl"),
        run="demo",
        method="lora",
        preset="default",
        t0=0.0,
    )
    sink.run_start(total_steps=100, total_epochs=1, pid=1)
    trainer = _FakeTrainer(progress_sink=sink)
    ctx, val = _make_ctx_and_val(model_family=family, use_cmmd=True, is_tracking=False)
    recorder = _DummyRecorder()

    run_validation(
        trainer,
        ctx,
        val,
        val_loss_recorder=recorder,
        epoch=0,
        global_step=10,
        progress_bar=None,
        progress_desc="val",
        postfix_label="val_avg",
        log_avg_key="loss/validation/step_average",
        log_div_key="loss/validation/step_divergence",
        logging_fn=lambda *_a, **_kw: None,
    )
    sink.run_end(status="ok", final_step=10)

    status = read_status(str(tmp_path / "progress.jsonl"))
    assert status["val"] is not None
    assert status["val"]["val_mode"] == "fm_mse"
    assert status["val"]["val_loss"] > 0.0
    assert set(status["val"]["sigma_losses"]) == {"0.25", "0.75"}
    assert trainer.restored_count == 1


def test_fm_validation_is_deterministic_and_isolates_training_rng():
    ctx_a, val_a = _make_ctx_and_val(model_family="krea2_raw", is_tracking=True)
    ctx_b, val_b = _make_ctx_and_val(model_family="krea2_raw", is_tracking=True)
    logged_a: list[dict] = []
    logged_b: list[dict] = []

    torch.manual_seed(777)
    trainer_a = _FakeTrainer()
    recorder_a = _DummyRecorder()
    run_validation(
        trainer_a,
        ctx_a,
        val_a,
        val_loss_recorder=recorder_a,
        epoch=0,
        global_step=20,
        progress_bar=None,
        progress_desc="val",
        postfix_label="val_avg",
        log_avg_key="loss/validation/step_average",
        log_div_key="loss/validation/step_divergence",
        logging_fn=lambda _acc, logs, _gs, _ep: logged_a.append(dict(logs)),
    )
    after_a = torch.randn(3)

    # Corrupt outer RNG differently before running second validation pass
    torch.manual_seed(99999)
    _ = torch.randn(17)
    torch.manual_seed(777)
    saved_probe = torch.random.get_rng_state()
    # Match outer state only to check restoration equivalence after validation
    torch.random.set_rng_state(saved_probe)
    trainer_b = _FakeTrainer()
    recorder_b = _DummyRecorder()
    run_validation(
        trainer_b,
        ctx_b,
        val_b,
        val_loss_recorder=recorder_b,
        epoch=0,
        global_step=20,
        progress_bar=None,
        progress_desc="val",
        postfix_label="val_avg",
        log_avg_key="loss/validation/step_average",
        log_div_key="loss/validation/step_divergence",
        logging_fn=lambda _acc, logs, _gs, _ep: logged_b.append(dict(logs)),
    )
    after_b = torch.randn(3)

    assert len(logged_a) == 1 and len(logged_b) == 1
    assert logged_a[0] == logged_b[0]
    assert torch.equal(after_a, after_b)
    # 1 outer switch + 4 per-(val_step, sigma) switches
    assert len(trainer_a.switched_seeds) == 5
    # All values in tracking logs must be numeric scalars (TensorBoard add_scalar safety)
    assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in logged_a[0].values())


def test_tracking_fm_validation_emits_single_val_event_to_progress_sink(tmp_path):
    path = tmp_path / "track.progress.jsonl"
    sink = ProgressSink(str(path), run="demo", method="lora", preset="default", t0=0.0)
    sink.run_start(total_steps=50, total_epochs=1, pid=1)
    trainer = _FakeTrainer(progress_sink=sink)
    ctx, val = _make_ctx_and_val(model_family="moss_image", use_cmmd=False, is_tracking=True)
    captured: list[dict] = []

    def logging_fn(accelerator, logs, global_step, epoch):
        captured.append(dict(logs))
        dispatch_logs(
            accelerator,
            logs,
            global_step,
            global_step,
            epoch,
            progress_sink=trainer.progress_sink,
        )

    _run_fm_validation(
        trainer,
        ctx=ctx,
        val=val,
        val_loss_recorder=_DummyRecorder(),
        epoch=0,
        global_step=5,
        progress_desc="val",
        postfix_label="val_avg",
        log_avg_key="loss/validation/step_average",
        log_div_key="loss/validation/step_divergence",
        logging_fn=logging_fn,
    )
    sink.run_end(status="ok", final_step=5)

    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    val_events = [ev for ev in events if ev["ev"] == "val"]
    assert len(captured) == 1
    assert len(val_events) == 1
    assert val_events[0]["val_mode"] == "fm_mse"
    assert val_events[0]["val_loss"] == pytest.approx(captured[0]["loss/validation/unbiased_fm_mse"])
    assert val_events[0]["val_divergence"] == pytest.approx(captured[0]["loss/validation/unbiased_fm_gap"])


def test_progress_parser_and_training_service_support_fm_mse_val_events(tmp_path, monkeypatch):
    fm_event = {
        "ev": "val",
        "ts": 2.5,
        "global_step": 10,
        "epoch": 1,
        "val_mode": "fm_mse",
        "val_loss": 0.145,
        "val_divergence": 0.025,
        "sigma_losses": {"0.25": 0.11, "0.75": 0.18},
    }
    parsed = metric_from_progress_jsonl_event(fm_event, 1002.5)
    assert parsed is not None
    assert parsed["kind"] == "val"
    assert parsed["val_mode"] == "fm_mse"
    assert parsed["val_loss"] == pytest.approx(0.145)
    assert parsed["loss"] == pytest.approx(0.145)
    assert parsed["val_divergence"] == pytest.approx(0.025)

    normalized = normalize_metric_record(parsed)
    assert normalized is not None
    assert normalized["val_mode"] == "fm_mse"
    assert normalized["val_loss"] == pytest.approx(0.145)
    assert metric_seen_key(parsed) != metric_seen_key({"step": 10, "loss": 0.145, "kind": "step"})

    cmmd_parsed = metric_from_progress_jsonl_event(
        {"ev": "val", "ts": 3.0, "global_step": 10, "epoch": 1, "cmmd": 0.031, "val_mode": "cmmd"},
        1003.0,
    )
    assert cmmd_parsed is not None
    assert cmmd_parsed["cmmd"] == pytest.approx(0.031)
    assert cmmd_parsed["loss"] == pytest.approx(0.031)

    history_dir = tmp_path / "history"
    monkeypatch.setattr(training_service_mod, "HISTORY_DIR", history_dir)
    task_dir = history_dir / "task"
    task_dir.mkdir(parents=True)
    (task_dir / "meta.json").write_text(json.dumps({"id": "task", "started_at": 1000.0}), encoding="utf-8")
    progress_path = task_dir / "progress.jsonl"
    progress_path.write_text(
        "\n".join(
            json.dumps(ev)
            for ev in (
                {"ev": "run_start", "ts": 0.0, "total_steps": 10, "total_epochs": 1, "pid": 1},
                {"ev": "step", "ts": 1.0, "global_step": 10, "epoch": 1, "loss": 0.12, "lr": 1e-4},
                fm_event,
                {"ev": "run_end", "ts": 4.0, "status": "ok", "final_step": 10},
            )
        )
        + "\n",
        encoding="utf-8",
    )

    svc = training_service_mod.TrainingService(web.Application())
    svc.current_task_dir = task_dir
    svc.current_task_id = "task"
    svc._progress_jsonl_path = progress_path

    async def ingest():
        svc._progress_jsonl_lock = asyncio.Lock()
        await svc._ingest_progress_jsonl(final=True)

    asyncio.run(ingest())
    metrics = [
        json.loads(line)
        for line in (task_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(metrics) == 2
    assert metrics[1]["kind"] == "val"
    assert metrics[1]["val_mode"] == "fm_mse"
    assert metrics[1]["val_loss"] == pytest.approx(0.145)


def test_cmmd_family_guard_skips_vae_load_for_non_anima():
    assert is_cmmd_supported_family(SimpleNamespace()) is True
    assert is_cmmd_supported_family(SimpleNamespace(model_family="anima")) is True
    dummy_val = object()
    assert is_vae_needed_for_session(
        SimpleNamespace(model_family="anima", use_cmmd=True),
        cache_latents=True,
        sampling_enabled=False,
        val_dataset_group=dummy_val,
    ) is True

    for family in ("krea2_raw", "z_image", "qwen_image_2_1", "moss_image"):
        args = SimpleNamespace(model_family=family, use_cmmd=True)
        assert is_cmmd_supported_family(args) is False
        assert is_vae_needed_for_session(
            args,
            cache_latents=True,
            sampling_enabled=False,
            val_dataset_group=dummy_val,
        ) is False
