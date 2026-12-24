"""Validate the actual train.py inputs on CPU and gate each future GPU launch."""

import os
import re
import subprocess
import time
import tomllib
from dataclasses import asdict
from pathlib import Path

from bench.jetfire_acceptance.suites import INPUT_KEYS, Case


def training_parser():
    from library.config import schema
    from library.training.cli_args import setup_parser
    from library.training.cli_entry import build_network_extras

    parser = setup_parser()
    schema.populate_schema(parser, extras=build_network_extras())
    return parser


def check_compat(parser, argv):
    from library.config.io import read_config_from_file
    from library.config.loader import ConfigSanitizer, load_user_config
    from library.training.compat_matrix import check_training_compat

    args = parser.parse_args(argv)
    args.config_snapshot = False  # Preflight must not write into the checkpoint directory.
    args = read_config_from_file(args, parser, argv=argv)
    dataset = load_user_config(args.dataset_config)
    ConfigSanitizer(support_dropout=True).sanitize_user_config(dataset)
    result = check_training_compat({**vars(args), **dataset}, world_size=1, unverified_policy="strict")
    return asdict(result)


def _check_dataset(case: Case, inputs: dict[str, str]):
    from PIL import Image
    from library.datasets.image_utils import glob_images
    from library.io.cache_names import family_cache_suffixes

    images = glob_images(inputs["image_dir"])
    cache = Path(inputs["cache_dir"])
    if not images or not cache.is_dir():
        raise ValueError(f"{case.family}: expected images and preprocessed cache directory")
    latent, text = family_cache_suffixes(case.family)
    width, height = case.size
    stems = set()
    for image in images:
        stem = Path(image).stem
        if stem in stems:
            raise ValueError(f"duplicate image stem: {stem}")
        stems.add(stem)
        with Image.open(image) as source:
            if source.size != case.size:
                raise ValueError(f"{image}: expected {width}x{height}")
        for suffix in (f"_{width:04d}x{height:04d}{latent}", text):
            path = cache / (stem + suffix)
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"missing or empty cache: {path}")
    return len(images)


def load_inputs(schedule, path):
    data = tomllib.loads(path.read_text()) if path else {}
    inputs, counts = {}, {}
    for case in schedule:
        family = case.family
        if family in inputs:
            continue
        if path is None:
            inputs[family] = {key: f"inputs/{family}/{key}" for key in INPUT_KEYS}
            continue
        section = data.get(family)
        if not isinstance(section, dict) or set(section) != set(INPUT_KEYS):
            raise ValueError(f"[{family}] requires exactly {INPUT_KEYS}")
        paths = {}
        for key, value in section.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"empty path: {family}.{key}")
            # Keep the configured name for cache identities and sibling tokenizers.
            target = Path(value).expanduser().absolute()
            if target.is_dir():
                if not any(target.iterdir()):
                    raise ValueError(f"empty directory: {target}")
            elif not target.is_file() or not target.stat().st_size:
                raise ValueError(f"invalid file: {target}")
            if key in ("pretrained_model_name_or_path", "qwen3", "vae"):
                files = target.rglob("*.safetensors") if target.is_dir() else [target]
                if not any(f.is_file() and f.suffix == ".safetensors" and f.stat().st_size for f in files):
                    raise ValueError(f"no safetensors weights for {family}.{key}: {target}")
            paths[key] = str(target)
        counts[family] = _check_dataset(case, paths)
        inputs[family] = paths
    return inputs, counts


def check_environment(uuid, min_free_mib):
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid):
        raise ValueError("expected full --gpu-uuid")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ValueError("require CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=<exact --gpu-uuid>")
    if min_free_mib <= 0 or os.environ.get("WORLD_SIZE", "1") != "1":
        raise ValueError("require positive --min-free-mib and single process")
    for key in ("DRAGON_JETFIRE_K128_BLOCKS", "DRAGON_DIT_TRITON_FUSION", "MOSS_TRITON_FUSION",
                "TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE", "ACCELERATE_USE_CPU"):
        if os.environ.get(key):
            raise ValueError(f"unset {key} before execution")


GPU_FIELDS = "uuid,pci.bus_id,name,driver_version,compute_cap,memory.total,memory.free,utilization.gpu"
BACKGROUND_PROCESS_LIMIT_MIB = 500


class _HighUtilization(ValueError):
    """Only utilization is high, possibly from the previous trainer."""


def _has_blocking_process(processes):
    for line in processes.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"\s*\d+,\s*(\d+)\s*", line)
        if not match or int(match[1]) > BACKGROUND_PROCESS_LIMIT_MIB:
            return True
    return False


def validate_gpu(uuid, min_free_mib, values, processes):
    if len(values.splitlines()) != 1:
        raise ValueError("expected exactly one GPU")
    gpu = dict(zip(GPU_FIELDS.split(","), map(str.strip, values.split(",")), strict=True))
    if gpu["uuid"] != uuid or not re.fullmatch(r"\d+\.\d+", gpu["compute_cap"]) or float(gpu["compute_cap"]) < 8:
        raise ValueError(f"unexpected device or pre-Ampere GPU: {gpu}")
    if not min_free_mib <= int(gpu["memory.free"]) <= int(gpu["memory.total"]):
        raise ValueError(f"insufficient or invalid free MiB: {gpu}")
    utilization = int(gpu["utilization.gpu"])
    if not 0 <= utilization <= 100 or _has_blocking_process(processes):
        raise ValueError(f"busy GPU: {gpu}")
    if utilization > 5:
        raise _HighUtilization(f"busy GPU: {gpu}")
    return gpu


def gpu_snapshot(uuid, min_free_mib, *, after_training=False):
    def query(kind, fields):
        return subprocess.check_output(
            ["nvidia-smi", "-i", uuid, f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        ).strip()

    def sample():
        return validate_gpu(
            uuid, min_free_mib, query("gpu", GPU_FIELDS), query("compute-apps", "pid,used_memory")
        )

    try:
        return sample()
    except _HighUtilization as exc:
        if not after_training:
            raise
        print(f"{exc}. Rechecking after 2 seconds.", flush=True)
        time.sleep(2)
        return sample()
