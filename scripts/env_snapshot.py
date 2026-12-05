"""Capture one read-only experiment environment sample."""

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
# nvidia-smi CSV column order, JSON key and value type. nounits uses MiB for memory.
GPU_FIELDS = (
    ("index", "index", int),
    ("name", "name", str),
    ("uuid", "uuid", str),
    ("pci.bus_id", "pci_bus_id", str),
    ("driver_version", "driver_version", str),
    ("pcie.link.gen.current", "pcie_gen_current", int),
    ("pcie.link.gen.max", "pcie_gen_max", int),
    ("pcie.link.width.current", "pcie_width_current", int),
    ("pcie.link.width.max", "pcie_width_max", int),
    ("power.limit", "power_limit_w", float),
    ("clocks.sm", "clocks_sm_mhz", int),
    ("temperature.gpu", "temperature_c", int),
    ("memory.used", "memory_used_mib", int),
    ("memory.total", "memory_total_mib", int),
)
APP_FIELDS = (
    ("gpu_uuid", "gpu_uuid", str),
    ("pid", "pid", int),
    ("process_name", "process_name", str),
    ("used_gpu_memory", "used_gpu_memory_mib", int),
)


def _query(args, cwd=None):
    try:
        return subprocess.run(
            args,
            cwd=cwd,
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def collect_git_info(repo_root):
    def git(*args):
        return _query(["git", "--no-optional-locks", *args], repo_root)

    commit = (git("rev-parse", "--verify", "HEAD") or "").strip() or None
    branch = (git("symbolic-ref", "--short", "-q", "HEAD") or "").strip() or None
    status = git("status", "--porcelain=v1", "--untracked-files=all")
    count = len(status.splitlines()) if status is not None else None
    return {
        "branch": branch,
        "commit": commit,
        "commit_short": commit[:8] if commit else None,
        "dirty": None if count is None else bool(count),
        "dirty_count": count,
    }


def collect_software_info(*, include_torch=True):
    info = {
        "python_version": platform.python_version(),
        "torch_version": None,
        "torch_cuda_version": None,
        "cuda_available": None,
    }
    if include_torch:
        try:
            import torch

            info.update(
                torch_version=torch.__version__, torch_cuda_version=torch.version.cuda
            )
            info["cuda_available"] = torch.cuda.is_available()
        except (ImportError, OSError, RuntimeError):
            pass
    return info


def _rows(text, fields):
    result = []
    for row in csv.reader(text.splitlines(), skipinitialspace=True):
        if not row:
            continue
        record = {}
        for (_, key, convert), raw in zip(fields, row, strict=True):
            value = raw.strip()
            record[key] = (
                None
                if value
                in ("", "N/A", "[N/A]", "[Not Supported]", "[Insufficient Permissions]")
                else convert(value)
            )
        result.append(record)
    return result


def parse_nvidia_smi_gpus(csv_text):
    return _rows(csv_text, GPU_FIELDS)


def parse_nvidia_smi_apps(csv_text):
    rows = _rows(csv_text, APP_FIELDS)
    for row in rows:
        if row["process_name"]:
            row["process_name"] = PureWindowsPath(row["process_name"]).name
    return rows


def collect_gpu_info(*, gpu_filter=None):
    def query(kind, fields, parse):
        columns = ",".join(field for field, _, _ in fields)
        raw = _query(
            ["nvidia-smi", f"--query-{kind}={columns}", "--format=csv,noheader,nounits"]
        )
        if raw is not None:
            try:
                return parse(raw)
            except (ValueError, csv.Error):
                pass
        return None

    gpus = query("gpu", GPU_FIELDS, parse_nvidia_smi_gpus)
    apps = query("compute-apps", APP_FIELDS, parse_nvidia_smi_apps)
    count = len(gpus) if gpus is not None else None
    if gpu_filter and gpus is not None:
        selected = []
        for token in gpu_filter:
            matches = [
                gpu
                for gpu in gpus
                if str(gpu["index"]) == token
                or (token.startswith("GPU-") and (gpu["uuid"] or "").startswith(token))
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"GPU selector {token!r} matched {len(matches)} devices"
                )
            if matches[0] not in selected:
                selected.append(matches[0])
        gpus = selected
        if apps is not None:
            apps = [
                app
                for app in apps
                if any(app["gpu_uuid"] == gpu["uuid"] for gpu in selected)
            ]
    return {"gpus": gpus, "compute_apps": apps, "physical_gpu_count": count}


def collect_env_flags(env):
    return {
        key: env.get(key)
        for key in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "NVIDIA_TF32_OVERRIDE")
    }


def collect_disk_info(repo_root):
    target = "output" if (repo_root / "output").is_dir() else "."
    try:
        usage = shutil.disk_usage(repo_root / target)
        return {
            "target": target,
            "free_gib": round(usage.free / 2**30, 2),
            "total_gib": round(usage.total / 2**30, 2),
        }
    except OSError:
        return {"target": target, "free_gib": None, "total_gib": None}


def evaluate_warnings(snapshot, *, busy_vram_threshold_mib=256):
    warnings = []

    def add(code, message, severity="warn"):
        warnings.append({"code": code, "severity": severity, "message": message})

    for key in ("gpus", "compute_apps"):
        if snapshot[key] is None:
            add("nvidia_smi_unavailable", f"nvidia-smi query unavailable: {key}")
    env = snapshot["env"]
    if env["CUDA_DEVICE_ORDER"] != "PCI_BUS_ID":
        masked = env["CUDA_VISIBLE_DEVICES"] is not None
        add(
            "cuda_device_order_unset",
            "Verify CUDA ordinal to physical UUID mapping.",
            "warn" if masked or (snapshot["physical_gpu_count"] or 0) > 1 else "info",
        )
    for gpu in snapshot["gpus"] or []:
        for attr, code, severity in [
            ("width", "pcie_width_downgraded", "warn"),
            ("gen", "pcie_gen_below_max", "info"),
        ]:
            cur, maximum = gpu[f"pcie_{attr}_current"], gpu[f"pcie_{attr}_max"]
            if cur is not None and maximum is not None and cur < maximum:
                add(
                    code,
                    f"GPU {gpu['index']}: PCIe {attr} {cur}/{maximum}. Recheck under load.",
                    severity,
                )
    for app in snapshot["compute_apps"] or []:
        used = app["used_gpu_memory_mib"]
        if used is None or used >= busy_vram_threshold_mib:
            add(
                "gpu_compute_busy",
                f"{app['gpu_uuid']}: {app['process_name']} (PID {app['pid']}), {used if used is not None else '?'} MiB.",
            )
    if snapshot["git"]["dirty"]:
        add("worktree_dirty", "Record the relevant source diff or fingerprint.")
    return warnings


def format_markdown_header(snapshot):
    git, sw, disk = snapshot["git"], snapshot["software"], snapshot["disk"]
    lines = [
        f"- Sample: {snapshot['timestamp_utc']} (local {snapshot['timestamp_local']})",
        f"- Git: {git['branch'] or '?'} @ {git['commit'] or '?'} (changed entries: {git['dirty_count']})",
        f"- Python {sw['python_version']}, PyTorch {sw['torch_version']}, CUDA build {sw['torch_cuda_version']}, CUDA available {sw['cuda_available']}",
        "- Environment: "
        + ", ".join(
            f"{k}={v if v is not None else '(unset)'}"
            for k, v in snapshot["env"].items()
        ),
        f"- Disk `{disk['target']}`: {disk['free_gib']}/{disk['total_gib']} GiB free/total",
    ]
    for gpu in snapshot["gpus"] or []:
        lines.append(
            (
                "- GPU {index}: {name} ({uuid}, {pci_bus_id}), driver {driver_version}, "
                "PCIe Gen{pcie_gen_current} ×{pcie_width_current} (max Gen{pcie_gen_max} ×{pcie_width_max}), "
                "{power_limit_w} W limit, {clocks_sm_mhz} MHz, {temperature_c} °C, "
                "{memory_used_mib}/{memory_total_mib} MiB"
            ).format_map(gpu)
        )
    apps = snapshot["compute_apps"]
    if not apps:
        lines.append(
            "- Compute processes: " + ("unknown" if apps is None else "none reported")
        )
    for app in apps or []:
        lines.append(
            "- Process: {gpu_uuid} PID {pid} {process_name} ({used_gpu_memory_mib} MiB)".format_map(
                app
            )
        )
    lines.extend(
        "- [{severity}] `{code}` {message}".format_map(w) for w in snapshot["warnings"]
    )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu", help="physical indices or unique GPU-UUID prefixes, comma separated"
    )
    parser.add_argument(
        "--format", choices=("markdown", "json", "both"), default="markdown"
    )
    parser.add_argument("--json", dest="format", action="store_const", const="json")
    parser.add_argument(
        "--out", type=Path, help="save JSON to a new file in an existing directory"
    )
    parser.add_argument(
        "--force", action="store_true", help="allow replacing the specified output file"
    )
    parser.add_argument("--no-torch", action="store_true")
    parser.add_argument("--busy-vram-mib", type=int, default=256)
    args = parser.parse_args(argv)
    if args.busy_vram_mib < 0:
        parser.error("--busy-vram-mib must be nonnegative")
    selectors = (
        [token.strip() for token in args.gpu.split(",")]
        if args.gpu is not None
        else None
    )
    if selectors and not all(selectors):
        parser.error("empty GPU selector")
    try:
        gpu_info = collect_gpu_info(gpu_filter=selectors)
    except ValueError as exc:
        parser.error(str(exc))
    now = datetime.now(UTC)
    snapshot = dict(
        timestamp_utc=now.isoformat(timespec="seconds"),
        timestamp_local=now.astimezone().isoformat(timespec="seconds"),
        git=collect_git_info(ROOT),
        software=collect_software_info(include_torch=not args.no_torch),
        env=collect_env_flags(os.environ),
        disk=collect_disk_info(ROOT),
        **gpu_info,
    )
    snapshot["warnings"] = evaluate_warnings(
        snapshot, busy_vram_threshold_mib=args.busy_vram_mib
    )
    payload = json.dumps(snapshot, indent=2, ensure_ascii=False)
    if args.out:
        try:
            with args.out.open("w" if args.force else "x", encoding="utf-8") as f:
                f.write(payload + "\n")
        except OSError as exc:
            print(f"Cannot write snapshot: {exc.strerror}", file=sys.stderr)
            return 1
    if args.format != "json":
        print(format_markdown_header(snapshot))
    if args.format != "markdown":
        print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
