"""Convert a local BF16 transformer checkpoint into a canonical QTIP 1MAD x AQLoRA v2 safetensors artifact."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from library.quantization.aqlora import AQLORA_BUDGET_MODES, AQLORA_METRICS, AQLORA_SCOPES
from library.quantization.qtip_format import QTIP_RUNTIME_FAMILIES
from library.quantization.qtip_hessian import QTIP_ENCODER_MODES

SUPPORTED_FAMILIES = tuple(sorted(QTIP_RUNTIME_FAMILIES))
_DIR_ALLOWED_FAMILIES = frozenset({"z_image", "moss_image"})
_SINGLE_FILE_FAMILIES = frozenset({"krea2_raw", "z_image", "qwen_image_2_1"})
_MAX_INDEX_BYTES = 64 * 1024 * 1024


def _resolve_diffusers_component_files(source: Path) -> tuple[Path, list[Path]]:
    comp_dir = source / "transformer" if (source / "transformer" / "config.json").is_file() else source
    config_file = comp_dir / "config.json"
    if not config_file.is_file():
        raise ValueError(f"Diffusers transformer directory missing config.json: {comp_dir}")
    indexes = sorted(comp_dir.glob("*.safetensors.index.json"))
    if indexes:
        if len(indexes) != 1:
            raise ValueError(f"Multiple safetensors index files in {comp_dir}; specify transformer/ directly")
        index_path = indexes[0]
        if index_path.stat().st_size > _MAX_INDEX_BYTES:
            raise ValueError(f"Oversized safetensors index: {index_path}")
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Safetensors index missing weight_map: {index_path}")
        comp_root = comp_dir.resolve()
        shards: list[Path] = []
        for name in sorted({str(v) for v in weight_map.values()}):
            rel = Path(name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Illegal shard path in index: {name!r}")
            shard = (comp_root / rel).resolve()
            if not shard.is_relative_to(comp_root) or shard.suffix != ".safetensors" or not shard.is_file():
                raise ValueError(f"Missing or invalid shard file: {name!r}")
            shards.append(shard)
        return comp_dir, shards
    shards = sorted(comp_dir.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"No .safetensors files found in Diffusers transformer directory: {comp_dir}")
    return comp_dir, shards


def _source_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_dir():
        comp_dir, shards = _resolve_diffusers_component_files(path)
        digest.update(b"config.json\0")
        digest.update((comp_dir / "config.json").read_bytes())
        comp_root = comp_dir.resolve()
        for shard in shards:
            rel_name = shard.resolve().relative_to(comp_root).as_posix()
            digest.update(rel_name.encode("utf-8") + b"\0")
            with shard.open("rb") as stream:
                for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
                    digest.update(chunk)
        return digest.hexdigest()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_L(bits: int) -> int:
    return 10 if bits == 4 else 8


def _load_source_model(family: str, source: Path, dtype):
    if family == "krea2_raw":
        from library.models.krea2_raw.weights import load_krea2_dit

        return load_krea2_dit(source, dtype=dtype, device="cpu", eval=False)
    if family == "z_image":
        from library.models.z_image.weights import load_z_image_transformer

        return load_z_image_transformer(str(source), dtype=dtype, device="cpu")
    if family == "qwen_image_2_1":
        from library.models.qwen_image_2_1.weights import load_qwen_image_2_1_transformer

        return load_qwen_image_2_1_transformer(str(source), dtype=dtype, device="cpu")
    if family == "moss_image":
        from library.models.moss_image.weights import load_moss_transformer

        return load_moss_transformer(source, dtype=dtype, device="cpu")
    raise ValueError(f"Unsupported QTIP family: {family!r}")


def _validate_source_path(family: str, source: Path) -> list[Path]:
    if family not in SUPPORTED_FAMILIES:
        raise ValueError(f"Unsupported QTIP runtime family: {family!r}")
    if source.is_dir():
        if family not in _DIR_ALLOWED_FAMILIES:
            raise ValueError(f"Family {family!r} requires a single BF16 .safetensors file, not a directory")
        return _resolve_diffusers_component_files(source)[1]
    if not source.is_file() or source.suffix != ".safetensors" or family not in _SINGLE_FILE_FAMILIES:
        if family not in _SINGLE_FILE_FAMILIES and source.exists():
            raise ValueError(f"Family {family!r} requires a local Diffusers directory as source")
        raise ValueError("Source must be a local single BF16 .safetensors file or supported Diffusers directory")
    return [source]


def _validate_conversion_args(
    *,
    family: str,
    source: Path,
    output: Path | None,
    plan_only: bool,
    bits: int,
    L: int,
    seq_len: int,
) -> list[Path]:
    if family not in SUPPORTED_FAMILIES:
        raise ValueError(f"Unsupported QTIP runtime family: {family!r}")
    if bits not in (2, 3, 4) or not (bits <= L <= 12) or seq_len < 1:
        raise ValueError(f"Invalid QTIP 1MAD parameters: bits={bits}, L={L}, seq_len={seq_len}")
    if not plan_only and output is None:
        raise ValueError("output is required unless plan_only=True")
    if output is not None and output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    return _validate_source_path(family, source)


def _validate_ordinary_safetensors(files: list[Path]) -> None:
    from safetensors import safe_open
    from library.quantization.format import inspect_mixed_nf4
    from library.quantization.qtip_format import inspect_qtip_checkpoint

    for file_path in files:
        if inspect_mixed_nf4(file_path) is not None or inspect_qtip_checkpoint(file_path) is not None:
            raise ValueError("Source must be an ordinary BF16/FP32 checkpoint, not already quantized")
        with safe_open(str(file_path), framework="pt", device="cpu") as handle:
            metadata = dict(handle.metadata() or {})
            if (
                any("nf4" in key.lower() or "qtip" in key.lower() for key in metadata)
                or any(handle.get_slice(key).get_dtype() not in ("BF16", "F32") for key in handle.keys())
            ):
                raise ValueError("Source must contain ordinary BF16/FP32 tensors, without quantization")


def _build_aqlora_metadata(plan) -> dict:
    retained = set(plan.kept_bf16_modules)
    protected = sorted(retained & set(plan.candidate_modules))
    return {
        "scope": plan.scope,
        "metric": plan.metric,
        "budget_mode": plan.budget_mode,
        "keep_bf16_ratio": float(plan.keep_bf16_ratio),
        "alpha_attn": float(plan.alpha_attn),
        "score_quant_format": plan.quant_format,
        "candidate_count": len(plan.candidate_modules),
        "kept_bf16_count": len(protected),
        "quantized_count": len(plan.quantized_modules),
        "kept_bf16_modules": protected,
    }


def convert(
    *,
    family: str,
    source: str | Path,
    output: str | Path | None = None,
    bits: int = 4,
    L: int | None = None,
    seq_len: int = 256,
    seed: int = 0,
    aqlora_scope: str = "main-blocks",
    aqlora_metric: str = "rel_l2",
    aqlora_budget_mode: str = "param_ratio",
    keep_bf16_ratio: float = 0.103,
    alpha_attn: float = 2.0,
    score_quant_format: str = "nf4",
    score_device: str = "cpu",
    quantize_device: str = "cpu",
    cache_dir: str | Path | None = None,
    report_json: str | Path | None = None,
    plan_only: bool = False,
    model=None,
    progress_every: int = 10,
    encoder_mode: str = "base",
    scale_refit_iters: int = 2,
    hessian_damp: float = 0.01,
    hessian_dir: str | Path | None = None,
    threads: int | None = None,
    interop_threads: int | None = None,
) -> dict:
    import torch

    from library.quantization.base_export import apply_cpu_thread_config
    from library.quantization.hybrid_scorer import plan_hybrid_quantization
    from library.quantization.policy import qtip_candidate_paths
    from library.quantization.qtip_checkpoint import save_qtip_checkpoint
    from library.quantization.qtip_trellis import QtipConfig

    if encoder_mode not in QTIP_ENCODER_MODES:
        raise ValueError(f"Unsupported QTIP encoder_mode: {encoder_mode!r}")
    if int(scale_refit_iters) < 1:
        raise ValueError("scale_refit_iters must be >= 1")
    if float(hessian_damp) <= 0.0:
        raise ValueError("hessian_damp must be > 0")
    if not plan_only and encoder_mode in ("diag_h", "block_ldlq") and hessian_dir is None:
        raise ValueError(f"--hessian-dir is required for encoder_mode={encoder_mode!r}")

    resolved_L = _default_L(bits) if L is None else int(L)
    source_path = Path(source).expanduser()
    output_path = Path(output).expanduser() if output is not None else None
    source_files = _validate_conversion_args(
        family=family,
        source=source_path,
        output=output_path,
        plan_only=plan_only,
        bits=bits,
        L=resolved_L,
        seq_len=seq_len,
    )
    _validate_ordinary_safetensors(source_files)

    apply_cpu_thread_config(threads, interop_threads)
    source_sha = _source_sha256(source_path)
    loaded_model = model if model is not None else _load_source_model(family, source_path, torch.bfloat16)
    candidates = qtip_candidate_paths(loaded_model, family, scope=aqlora_scope)
    weights = {
        f"{name}.weight": module.weight
        for name, module in loaded_model.named_modules()
        if name and type(module) is torch.nn.Linear
    }
    plan = plan_hybrid_quantization(
        weights,
        family=family,
        quant_format=score_quant_format,
        scope=aqlora_scope,
        metric=aqlora_metric,
        budget_mode=aqlora_budget_mode,
        keep_bf16_ratio=keep_bf16_ratio,
        alpha_attn=alpha_attn,
        score_device=score_device,
        candidate_modules=candidates,
    )
    if report_json is not None:
        report_path = Path(report_json).expanduser()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(plan.to_report_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    if plan_only:
        return plan.to_report_dict()

    qcfg = QtipConfig(bits=bits, L=resolved_L, seq_len=seq_len, seed=seed)
    aqlora_meta = _build_aqlora_metadata(plan)
    assert output_path is not None
    return save_qtip_checkpoint(
        loaded_model,
        output_path,
        family=family,
        source_sha256=source_sha,
        qtip_config=qcfg,
        kept_bf16_modules=aqlora_meta["kept_bf16_modules"],
        quantized_modules=plan.quantized_modules,
        aqlora_metadata=aqlora_meta,
        quantize_device=quantize_device,
        cache_dir=cache_dir,
        progress_every=progress_every,
        encoder_mode=encoder_mode,
        scale_refit_iters=scale_refit_iters,
        hessian_damp=hessian_damp,
        hessian_dir=hessian_dir,
    )


def verify(*, family: str, output: str | Path, source: str | Path | None = None) -> dict:
    from library.quantization.qtip_format import inspect_qtip_checkpoint, validate_qtip_payload

    output_path = Path(output).expanduser()
    if not output_path.is_file():
        raise FileNotFoundError(f"QTIP checkpoint does not exist: {output_path}")
    manifest = inspect_qtip_checkpoint(output_path, family=family)
    if manifest is None:
        raise ValueError(f"Not a canonical QTIP 1MAD artifact for {family}: {output_path}")
    validate_qtip_payload(output_path, family=family, manifest=manifest)
    if source is not None:
        expected_sha = _source_sha256(Path(source).expanduser())
        if manifest["source_sha256"] != expected_sha:
            raise ValueError(
                f"source_sha256 mismatch: manifest={manifest['source_sha256']} source={expected_sha}"
            )
    return {
        "output": str(output_path),
        "family": manifest["family"],
        "policy": manifest["policy"],
        "quantized_weights": len(manifest["modules"]),
        "kept_bf16_weights": manifest["aqlora"]["kept_bf16_count"],
        "source_sha256": manifest["source_sha256"],
        "qtip_config": manifest["qtip_config"],
        "aqlora": manifest["aqlora"],
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", default="krea2_raw", choices=SUPPORTED_FAMILIES)
    parser.add_argument("--source")
    parser.add_argument("--output")
    parser.add_argument("--bits", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--L", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--aqlora-scope", choices=AQLORA_SCOPES, default="main-blocks")
    parser.add_argument("--aqlora-metric", choices=AQLORA_METRICS, default="rel_l2")
    parser.add_argument("--aqlora-budget-mode", choices=AQLORA_BUDGET_MODES, default="param_ratio")
    parser.add_argument("--keep-bf16-ratio", type=float, default=0.103)
    parser.add_argument("--alpha-attn", type=float, default=2.0)
    parser.add_argument("--score-quant-format", choices=("nf4", "higgs_2d4b"), default="nf4")
    parser.add_argument("--score-device", default="cpu")
    parser.add_argument("--quantize-device", default="cpu")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--encoder-mode", choices=QTIP_ENCODER_MODES, default="base")
    parser.add_argument("--scale-refit-iters", type=int, default=2)
    parser.add_argument("--hessian-damp", type=float, default=0.01)
    parser.add_argument("--hessian-dir", default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--interop-threads", type=int, default=None)
    parser.add_argument("--report-json", default=None)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    if args.verify_only:
        if not args.output:
            parser.error("--output is required with --verify-only")
        result = verify(family=args.family, output=args.output, source=args.source)
    else:
        if not args.source:
            parser.error("--source is required unless --verify-only is used")
        if not args.plan_only and not args.output:
            parser.error("--output is required unless --plan-only is used")
        result = convert(
            family=args.family,
            source=args.source,
            output=args.output,
            bits=args.bits,
            L=args.L,
            seq_len=args.seq_len,
            seed=args.seed,
            aqlora_scope=args.aqlora_scope,
            aqlora_metric=args.aqlora_metric,
            aqlora_budget_mode=args.aqlora_budget_mode,
            keep_bf16_ratio=args.keep_bf16_ratio,
            alpha_attn=args.alpha_attn,
            score_quant_format=args.score_quant_format,
            score_device=args.score_device,
            quantize_device=args.quantize_device,
            cache_dir=args.cache_dir,
            report_json=args.report_json,
            plan_only=args.plan_only,
            encoder_mode=args.encoder_mode,
            scale_refit_iters=args.scale_refit_iters,
            hessian_damp=args.hessian_damp,
            hessian_dir=args.hessian_dir,
            threads=args.threads,
            interop_threads=args.interop_threads,
        )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
