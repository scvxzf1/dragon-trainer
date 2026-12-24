"""CPU-only audit of train.py progress, optimizer transactions and plain LoRA files."""

import json
import math
from pathlib import Path
import re
from statistics import median
import tomllib

from safetensors import SafetensorError, safe_open

from bench._common import write_result
from bench.jetfire_acceptance.suites import (
    ANIMA, COMPILE, JET, QUALITY, QWEN, SAVE_INTERVAL, Z_PARITY, Case, cases, dataset,
)


def _read(path):
    return json.loads(path.read_text())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def progress_metrics(path, case):
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    _require(events and events[0]["ev"] == "run_start" and events[0]["total_steps"] == case.steps,
             "missing or inconsistent run_start")
    end = events[-1]
    _require(end["ev"] == "run_end" and end["status"] == "ok" and end["final_step"] == case.steps,
             "missing or unsuccessful run_end")
    times, losses, peaks = [], [], []
    for row in events[1:-1]:
        _require(row["ev"] in ("step", "ckpt", "val"), "unexpected progress event")
        if row["ev"] != "step":
            continue
        step = row["global_step"]
        for key in ("loss/current", "loss/average", "loss", "avr_loss", "loss/epoch_average"):
            if key in row:
                _require(_finite(row[key]), f"non-finite {key} at step {step}")
        if "loss/epoch_average" in row and "loss/current" not in row:
            continue  # epoch logging also emits ev=step, with the same global_step
        _require(step == len(times) + 1, f"duplicate or missing step near {step}")
        _require(not any(row.get(k) for k in ("update_skipped", "skipped_steps", "nonfinite_grad_skips")),
                 f"skipped update or non-finite gradient at {step}")
        loss = row.get("loss/current", row.get("loss", row.get("avr_loss")))
        _require(_finite(loss), f"missing loss at step {step}")
        peak = row["cuda/max_memory_allocated_gb"]
        _require(_finite(peak) and peak > 0, f"invalid allocated peak at {step}")
        ts = row["ts"]
        _require(_finite(ts) and (not times or ts > times[-1]), f"invalid timestamp at {step}")
        times.append(ts)
        losses.append(loss)
        peaks.append(peak * 1024)  # train.py divides by 1024**3 despite the _gb label
    _require(len(times) == case.steps, f"expected {case.steps} updates, got {len(times)}")
    seconds = [times[i] - times[i - 1] for i in range(case.warmup, case.steps)
               if case.suite != QUALITY or (i + 1) % SAVE_INTERVAL]
    return dict(steps=len(losses), last_loss=losses[-1], mean_loss=sum(losses) / len(losses),
                step_s=seconds, median_s=median(seconds), peak_mib=max(peaks))


def transaction_metrics(report, case):
    _require(report["status"] == "completed", "incomplete precision_report")
    _require(report["precision"]["mixed_precision"] == "bf16", "unexpected runtime precision")
    contract = report["contract"]
    expected = dict(model_family=case.family, base_compute=case.base_compute,
                    torch_compile=case.suite == COMPILE, blocks_to_swap=case.swap)
    for key, value in expected.items():
        _require(contract[key] == value, f"runtime contract mismatch: {key}")
    updates = report["updates"]
    windows = updates["windows"]
    causes = updates["attribution"]["L1_originating_causes"]
    bad_grads = causes.get("guard_drop_nonfinite_grad", 0)
    _require(not bad_grads, f"non-finite gradients: {bad_grads}")
    _require(not report["nonfinite_observations"]["sites"], "non-finite cache or batch")
    _require(all(updates[k] == 0 for k in ("skipped", "dropped_by_scaler_or_guard", "skipped_by_scaler"))
             and windows["replayed"] == windows["discarded"] == 0, "skipped, replayed or discarded update")
    _require(updates["step_attempts"] == updates["effective"] == updates["total_global_step"]
             == windows["committed"] == case.steps, "incorrect effective updates")
    return dict(effective=updates["effective"], skipped=updates["dropped_by_scaler_or_guard"],
                nonfinite_grad_skips=bad_grads)


def check_log(log, case):
    _require(log.strip(), "empty train.log")
    error = re.search(r"non[- ]?finite (?:grad|loss)|\b(?:nan|inf)\b|"
                      r"(?:skipped_steps|updates_skipped|nonfinite_grad_skips)\s*[=:]\s*[1-9]|"
                      r"torch\.compile skipped|out of memory", log, re.I)
    _require(not error, f"training log failure: {error and error.group()}")
    if case.suite == COMPILE:
        marker = "Qwen Image 2.1 compiled 32/32" if case.family == QWEN else "compile signature:"
        _require(marker in log, "missing compile evidence")
    wiring = re.search(r"\[jetfire\] mode=.*", log)
    if case.base_compute != JET:
        _require(wiring is None, "unexpected Jetfire wiring on BF16")
        return None
    _require(wiring, "missing Jetfire wiring")
    fields = dict(re.findall(r"(\w+)=(\S+)", wiring.group()))
    expected = dict(mode="bidirectional_int8", scope="main_blocks", backward_scale_format="fp32",
                    stochastic_rounding=str(case.sr), fused_nonlinear=str(case.fused))
    for key, value in expected.items():
        _require(fields[key] == value, f"Jetfire mismatch: {key}")
    _require(int(fields["lora_patched"]) > 0 and fields["backend"] in ("cuda", "triton"), "inactive Jetfire")
    if case.fused:
        _require(int(fields["fused_producers"]) > 0, "no fused producers")
    return fields["backend"]


def checkpoint_schema(path, case, step, backend):
    import torch

    schema = {}
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        metadata = weights.metadata() or {}
        _require(metadata.get("ss_steps") == str(step), f"bad ss_steps: {path.name}")
        _require(metadata.get("ss_model_family", "anima") == case.family, "wrong checkpoint family")
        _require(metadata.get("ss_base_compute") == case.base_compute, "wrong ss_base_compute")
        _require(metadata.get("ss_jetfire_backend") == backend, "wrong Jetfire backend")
        keys = set(weights.keys())
        groups = {k.removesuffix(".lora_up.weight") for k in keys if k.endswith(".lora_up.weight")}
        expected = {f"{g}.{suffix}" for g in groups for suffix in ("alpha", "lora_down.weight", "lora_up.weight")}
        _require(groups and keys == expected and all(g.startswith("lora_unet_") for g in groups),
                 f"incomplete or unexpected LoRA keys: {path.name}")
        for key in sorted(keys):
            tensor = weights.get_tensor(key)
            _require(tensor.numel() and torch.isfinite(tensor).all().item(), f"non-finite or empty {key}")
            if key.endswith(".lora_up.weight"):
                _require(tensor.count_nonzero().item(), f"zero LoRA up: {key}")
            schema[key] = (tuple(tensor.shape), str(tensor.dtype))
        for group in groups:
            up, down = (schema[f"{group}.lora_{side}.weight"][0] for side in ("up", "down"))
            _require(len(up) == len(down) == 2 and up[1] == down[0] == 16, f"bad LoRA rank: {group}")
    return schema


def audit_case(directory, case: Case):
    _require(_read(directory / "exit.json")["returncode"] == 0, "training process failed")
    backend = check_log((directory / "train.log").read_text(), case)
    metrics = progress_metrics(directory / "progress.jsonl", case)
    model = directory / "model"
    metrics.update(transaction_metrics(_read(model / "precision_report.json"), case))
    schema = checkpoint_schema(model / "probe.safetensors", case, case.steps, backend)
    checkpoints = 1
    if case.suite == QUALITY:
        for step in range(SAVE_INTERVAL, case.steps + 1, SAVE_INTERVAL):
            saved = checkpoint_schema(model / f"probe-step{step:08d}.safetensors", case, step, backend)
            _require(saved == schema, f"checkpoint key/shape/dtype drift at {step}")
            checkpoints += 1
    metrics.update(backend=backend, checkpoints=checkpoints, keys=len(schema), nonzero_up=len(schema) // 3)
    return metrics, schema


def abba(rows, min_gain, max_extra_mib):
    _require([row["arm"] for row in rows] == ["A1", "B1", "B2", "A2"], "incomplete ABBA")
    a, b = (rows[0], rows[3]), (rows[1], rows[2])
    a_s, b_s = (median(row["median_s"] for row in pair) for pair in (a, b))
    gain = 1 - b_s / a_s
    delta = max(row["peak_mib"] for row in b) - max(row["peak_mib"] for row in a)
    gain_ok = gain >= min_gain or math.isclose(gain, min_gain, abs_tol=1e-12)
    return dict(a_s=a_s, b_s=b_s, gain=gain, extra_mib=delta, min_gain=min_gain,
                max_extra_mib=max_extra_mib, passed=gain_ok and delta <= max_extra_mib)


def _bf16_deltas(schedule, rows):
    groups = {}
    for case, row in zip(schedule, rows, strict=True):
        if case.suite not in (QUALITY, Z_PARITY) or "error" in row:
            continue
        group = (case.suite, case.family, case.swap)
        if case.base_compute == "bf16":
            groups[group] = row
        elif group in groups:
            ref = groups[group]
            row["vs_bf16"] = dict(reference=ref["name"], gain=1 - row["median_s"] / ref["median_s"],
                                  extra_mib=row["peak_mib"] - ref["peak_mib"],
                                  mean_loss_delta=row["mean_loss"] - ref["mean_loss"])


def _summary(metrics):
    lines = ["# Jetfire " + ("PASS" if metrics["passed"] else "FAIL"), "",
             "| Case | Effective | Median s | Peak MiB | Last loss | Nonzero up | vs BF16 (gain / Δ MiB) | Status |",
             "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    for row in metrics["cases"]:
        if "error" in row:
            lines.append(f"| {row['name']} | — | — | — | — | — | — | FAIL {row['error']} |")
        else:
            delta = row.get("vs_bf16")
            comparison = f"{delta['gain']:.2%} / {delta['extra_mib']:+.2f}" if delta else "—"
            lines.append(f"| {row['name']} | {row['effective']} | {row['median_s']:.4f} | "
                         f"{row['peak_mib']:.2f} | {row['last_loss']:.6g} | {row['nonzero_up']} | {comparison} | PASS |")
    if result := metrics.get("abba"):
        lines.extend(["", f"ABBA A {result['a_s']:.4f} s, B {result['b_s']:.4f} s, "
                      f"1 − B/A = {result['gain']:.2%} (≥ {result['min_gain']:.2%}), "
                      f"Δ peak = {result['extra_mib']:+.2f} MiB (≤ {result['max_extra_mib']:.2f} MiB)."])
    return "\n".join(lines) + "\n"


def audit_run(root: Path):
    plan = _read(root / "plan.json")
    schedule = cases(**plan["options"])
    _require([case.name for case in schedule] == [item["name"] for item in plan["cases"]],
             "missing or reordered plan entries")
    rows, schemas, backends = [], {}, {}
    for case, entry in zip(schedule, plan["cases"], strict=True):
        directory = root / case.name
        row = dict(name=case.name, arm=case.arm)
        try:
            if plan.get("gpu_uuid"):
                _require(_read(directory / "gpu.json")["uuid"] == plan["gpu_uuid"], "GPU UUID mismatch")
            inputs = plan["inputs"][case.family]
            original = Path(entry["argv"][3]).parent
            _require(entry["argv"][2:] == case.train_args(original), "unexpected training flags")
            _require(tomllib.loads((directory / "case.toml").read_text()) == case.config(original, inputs),
                     "case.toml drift")
            _require(tomllib.loads((directory / "dataset.toml").read_text()) == dataset(inputs), "dataset drift")
            values, schema = audit_case(directory, case)
            group = (case.suite, case.family)
            _require(schemas.setdefault(group, schema) == schema, "cross-arm key/shape/dtype mismatch")
            if case.base_compute == JET:
                _require(backends.setdefault(group, values["backend"]) == values["backend"], "backend drift")
            row.update(values)
        except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, SafetensorError) as error:
            row["error"] = str(error)
        rows.append(row)
    _bf16_deltas(schedule, rows)
    metrics = dict(cases=rows, passed=all("error" not in row for row in rows))
    paired = [row for case, row in zip(schedule, rows) if case.suite == ANIMA and case.arm != "C"]
    if paired and all("error" not in row for row in paired):
        metrics["abba"] = abba(paired, plan["min_gain"], plan["max_extra_mib"])
        metrics["passed"] &= metrics["abba"]["passed"]
    (root / "summary.md").write_text(_summary(metrics))
    print(write_result(root, script=__file__, args=plan["options"], device="cpu", metrics=metrics,
                       artifacts=["plan.json", "preflight.json", "summary.md"]))
    return metrics["passed"]
