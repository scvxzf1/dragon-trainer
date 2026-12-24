"""Plan by default. Only explicitly gated execution may launch train.py."""

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from uuid import uuid4

import toml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bench._common import REPO_ROOT, make_run_dir
from bench.jetfire_acceptance import preflight
from bench.jetfire_acceptance.suites import SUITES, cases, dataset


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--audit", type=Path)
    parser.add_argument("--suite", choices=(*SUITES, "all"), default="all")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--inputs", type=Path, default=os.environ.get("JETFIRE_INPUTS"))
    parser.add_argument("--check-compat", action="store_true")
    parser.add_argument("--include-bf16", action="store_true", help="append Anima C")
    parser.add_argument("--no-swap3", action="store_true")
    parser.add_argument("--min-gain", type=float, default=0.0)
    parser.add_argument("--max-extra-mib", type=float, default=0.0)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--min-free-mib", type=int, default=16000)
    args = parser.parse_args(argv)
    if args.execute and not args.gpu_uuid:
        parser.error("--execute requires --gpu-uuid")
    if args.execute and not args.inputs:
        parser.error("--execute requires --inputs or JETFIRE_INPUTS")
    if not (0 <= args.min_gain < 1 and math.isfinite(args.max_extra_mib) and args.max_extra_mib >= 0):
        parser.error("require 0 <= --min-gain < 1 and finite --max-extra-mib >= 0")
    return args


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def prepare(args):
    options = dict(suite=args.suite, include_bf16=args.include_bf16, swap3=not args.no_swap3)
    schedule = cases(**options)
    inputs, counts = preflight.load_inputs(schedule, args.inputs)
    root = args.out_dir or make_run_dir("jetfire_acceptance", label=f"{args.suite}-{uuid4().hex[:8]}")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError(f"refusing to reuse nonempty directory: {root}")
    parser = preflight.training_parser() if args.check_compat or args.execute else None
    report = {"inputs": "validated" if counts else "placeholders", "images": counts, "compat": {}}
    plan = dict(options=options, min_gain=args.min_gain, max_extra_mib=args.max_extra_mib,
                cwd=str(REPO_ROOT), gpu_uuid=args.gpu_uuid, min_free_mib=args.min_free_mib,
                inputs=inputs, cases=[])
    for case in schedule:
        directory = root / case.name
        directory.mkdir(parents=True)
        paths = inputs[case.family]
        flags = case.train_args(directory)
        argv = [sys.executable, "train.py", *flags]
        command = f"{shlex.join(argv)} > {shlex.quote(str(directory / 'train.log'))} 2>&1"
        plan["cases"].append(dict(name=case.name, size=case.size, steps=case.steps, warmup=case.warmup,
                                  argv=argv, command=command))
        config = case.config(directory, paths)
        (directory / "case.toml").write_text(f"# {shlex.join(flags[3:])}\n" + toml.dumps(config))
        (directory / "dataset.toml").write_text(toml.dumps(dataset(paths)))
        if parser:
            report["compat"][case.name] = preflight.check_compat(parser, flags)
    report["compat_checked"] = parser is not None
    _write_json(root / "plan.json", plan)
    _write_json(root / "preflight.json", report)
    print(f"{root} ({len(schedule)} cases)")
    failures = {name: r["errors"] or r["mutations"] for name, r in report["compat"].items()
                if r["errors"] or r["mutations"]}
    if failures:
        raise ValueError(f"compatibility errors: {failures}")
    return root, plan


def _execute(root, plan, env):
    from bench.jetfire_acceptance.audit import audit_run

    for index, entry in enumerate(plan["cases"]):
        directory = root / entry["name"]
        gpu = preflight.gpu_snapshot(plan["gpu_uuid"], plan["min_free_mib"], after_training=index > 0)
        _write_json(directory / "gpu.json", gpu)
        with (directory / "train.log").open("x") as stream:
            proc = subprocess.run(entry["argv"], cwd=REPO_ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        _write_json(directory / "exit.json", {"returncode": proc.returncode})
        if proc.returncode:
            break
    return audit_run(root)


def main(argv=None):
    args = parse_args(argv)
    env = os.environ.copy()
    try:
        if args.execute:
            preflight.check_environment(args.gpu_uuid, args.min_free_mib)
        # Keep the parent CPU-only even while a gated child uses its assigned GPU.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if args.audit:
            from bench.jetfire_acceptance.audit import audit_run

            return 0 if audit_run(args.audit.resolve()) else 1
        root, plan = prepare(args)
        if args.execute and not _execute(root, plan, env):
            return 1
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        if "CUDA_VISIBLE_DEVICES" in env:
            os.environ["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"]
        else:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)


if __name__ == "__main__":
    sys.exit(main())
