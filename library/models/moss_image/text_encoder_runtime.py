"""Lazy, frozen Qwen3.5 runtime for local HF and ComfyUI text encoders."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import torch

from library.models.component_loader_utils import (
    is_quant_aux_key,
    is_prequantized_hf_dir,
    is_quantized_hf_model,
    load_state_dict_from_path,
    place_loaded_module,
    read_hf_config,
    read_hf_quantization_config,
    validate_loaded_state_dict,
)
from library.runtime import device_backend
from library.runtime.device import clean_memory_on_device
from .cache_policy import COMFY_W4A8, effective_quantization, resolve_text_encoder_path

logger = logging.getLogger(__name__)


def _uses_bitsandbytes(config: dict) -> bool:
    method = str(config.get("quant_method", "")).lower()
    return (
        method in {"bitsandbytes", "bnb", "nf4", "fp4"}
        or any(config.get(key) for key in ("load_in_4bit", "load_in_8bit", "_load_in_4bit", "_load_in_8bit"))
        or any(key.startswith("bnb_") for key in config)
    )


def _sm75_nf4_fp16_compute(device: torch.device) -> bool:
    """Return True only on non-ROCm Turing (SM75) CUDA GPUs lacking native BF16."""
    if device.type != "cuda" or device_backend.is_rocm_backend():
        return False
    if device_backend.device_supports_native_bf16(device):
        return False
    try:
        return torch.cuda.get_device_capability(device) == (7, 5)
    except (AssertionError, RuntimeError, ValueError):
        return False


def _cast_nf4_module_to_fp16(model: torch.nn.Module) -> int:
    """Switch loaded bitsandbytes NF4 Linear4bit layers and non-quantized BF16 tensors to FP16."""
    converted = 0
    for module in model.modules():
        weight = getattr(module, "weight", None)
        quant_state = getattr(weight, "quant_state", None) if weight is not None else None
        if quant_state is not None:
            quant_state.dtype = torch.float16
            converted += 1
        if hasattr(module, "compute_dtype"):
            module.compute_dtype = torch.float16
    for param in model.parameters():
        if param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float16)
    for buf in model.buffers():
        if buf.dtype == torch.bfloat16:
            buf.data = buf.data.to(torch.float16)
    return converted


def _require_bitsandbytes(device: torch.device, *, requested: str = "nf4"):
    if device_backend.is_rocm_backend():
        raise RuntimeError(
            f"MOSS TE moss_te_quantization={requested}: NF4/bitsandbytes requires CUDA "
            "and is unsupported on HIP/ROCm/DTK. "
            "Use an unquantized text encoder with --moss_te_quantization bf16."
        )
    if device.type != "cuda":
        raise RuntimeError("MOSS NF4 text encoding requires CUDA placement; use quantization='bf16' explicitly for CPU")
    use_sm75_fp16 = _sm75_nf4_fp16_compute(device)
    if not device_backend.device_supports_native_bf16(device) and not use_sm75_fp16:
        raise RuntimeError("MOSS NF4 requires a CUDA device supporting native BF16 compute")
    try:
        import bitsandbytes  # noqa: F401
        import accelerate  # noqa: F401
        from transformers import BitsAndBytesConfig
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(
            "MOSS NF4 requires working bitsandbytes and accelerate. "
            "No precision fallback is applied. Use --moss_te_quantization bf16 with unquantized weights."
        ) from exc
    return BitsAndBytesConfig, (torch.float16 if use_sm75_fp16 else torch.bfloat16)


class MossTextEncoderRuntime(torch.nn.Module):
    """Keep a tiny parameter for generic cache callers; load only on forward.

    ``to('cpu')`` releases the loaded encoder, including packed NF4 weights.
    Subsequent forwards reload from the same local checkpoint. Dtype changes
    never reach quantized parameters.
    """

    def __init__(self, path: str, *, dtype: torch.dtype, device, quantization: str):
        super().__init__()
        self.path = resolve_text_encoder_path(path)
        self.quantization = effective_quantization(self.path, quantization)
        self._prequantized = self.quantization == COMFY_W4A8 or (
            not Path(self.path).is_file() and is_prequantized_hf_dir(self.path)
        )
        if dtype != torch.bfloat16:
            if self._prequantized or self.quantization == "auto":
                logger.warning(
                    "Ignoring requested dtype=%s for MOSS prequantized/auto text encoder; keeping native weights",
                    dtype,
                )
                dtype = torch.bfloat16
            else:
                raise ValueError("MOSS text encoding requires BF16 compute, including NF4")
        self.register_parameter("_anchor", torch.nn.Parameter(torch.empty(0, dtype=dtype), requires_grad=False))
        self._encoder = None
        self.config = SimpleNamespace(use_cache=False, hidden_size=4096)
        self.to(device)
        self.eval()

    @property
    def device(self):
        return self._anchor.device

    @property
    def dtype(self):
        return self._anchor.dtype

    def train(self, mode: bool = True):
        return super().train(False)

    def requires_grad_(self, requires_grad: bool = True):
        if requires_grad:
            raise ValueError("MOSS text encoder is frozen; text-encoder training is unsupported")
        return super().requires_grad_(False)

    def release(self) -> None:
        if self._encoder is None:
            return
        device = self.device
        self._encoder = None
        # None still runs GC, without touching the accelerator allocator.
        clean_memory_on_device(device if device.type == "cuda" and torch.cuda.is_available() else None)

    def to(self, *args, **kwargs):
        device, dtype, non_blocking, _memory_format = torch._C._nn._parse_to(*args, **kwargs)
        if dtype is not None and dtype != torch.bfloat16:
            if (
                getattr(self, "_prequantized", False)
                or self.quantization == "auto"
                or (self._encoder is not None and is_quantized_hf_model(self._encoder))
            ):
                logger.warning("Ignoring dtype=%s cast on MOSS quantized/auto text encoder", dtype)
            else:
                raise ValueError("MOSS text encoder supports only BF16 compute; packed NF4 weights cannot be cast")
        device = self.device if device is None else torch.device(device)
        if device.type not in {"cpu", "cuda"}:
            raise ValueError(f"MOSS text encoder device must be cpu or cuda, got {device}")
        if device != self.device or device.type == "cpu":
            self.release()
        self._anchor = torch.nn.Parameter(
            self._anchor.to(device=device, dtype=torch.bfloat16, non_blocking=non_blocking),
            requires_grad=False,
        )
        return self

    def cpu(self):
        return self.to("cpu")

    def cuda(self, device=None):
        return self.to(torch.device("cuda", device) if device is not None else "cuda")

    def _resolve_model_cls(self, cfg: dict):
        import transformers

        model_type = cfg.get("model_type")
        if model_type == "qwen3_5_text":
            cls = getattr(transformers, "Qwen3_5TextModel", None)
            if cls is not None:
                return cls
            return transformers.AutoModel
        if model_type in (None, "qwen3_5"):
            cls = getattr(transformers, "Qwen3_5Model", None)
            if cls is None:
                raise RuntimeError("MOSS requires Transformers with Qwen3_5Model support (model config uses 5.12.1)")
            return cls
        return transformers.AutoModel

    def _load_single_file(self):
        import transformers

        file_path = Path(self.path)
        if file_path.suffix.lower() == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(file_path), framework="pt", device="cpu") as handle:
                header_keys = handle.keys()
                if any(k.endswith((".qweight", ".qzeros")) for k in header_keys):
                    raise ValueError(
                        f"Unsupported AutoGPTQ single-file MOSS text encoder: {file_path}"
                    )
                if any(k.endswith((".comfy_quant", ".weight_s_rel")) for k in header_keys):
                    raise ValueError(
                        f"Unsupported ComfyUI comfy_quant layout in MOSS text encoder: {file_path}"
                    )
        cfg = read_hf_config(file_path.parent) or {}
        model_cls = self._resolve_model_cls(cfg)
        if (file_path.parent / "config.json").is_file():
            config = model_cls.config_class.from_pretrained(str(file_path.parent), local_files_only=True)
        else:
            config = transformers.Qwen3_5TextConfig() if cfg.get("model_type") == "qwen3_5_text" else transformers.Qwen3_5Config()
        model = model_cls(config)
        state_dict = load_state_dict_from_path(file_path, device="cpu")
        if not (set(model.state_dict()) & set(state_dict)):
            stripped = {
                k[len("model."):] if k.startswith("model.") else k: v
                for k, v in state_dict.items()
            }
            if set(model.state_dict()) & set(stripped):
                state_dict = stripped
        if not (set(model.state_dict()) & set(state_dict)):
            raise ValueError(f"MOSS text encoder checkpoint matched 0 parameters: {file_path}")
        allowed_missing = lambda key: key == "lm_head.weight" or key.endswith((
            "rotary_emb.inv_freq", "original_inv_freq", "inv_freq",
        ))
        allowed_unexpected = lambda key: key.startswith(("visual.", "model.visual.")) or is_quant_aux_key(key)
        validate_loaded_state_dict(
            model, state_dict, None, component="MOSS text encoder", path=file_path,
            allowed_missing_fn=allowed_missing,
            allowed_unexpected_fn=allowed_unexpected,
        )
        info = model.load_state_dict(state_dict, strict=False, assign=True)
        validate_loaded_state_dict(
            model, state_dict, info, component="MOSS text encoder", path=file_path,
            allowed_missing_fn=allowed_missing,
            allowed_unexpected_fn=allowed_unexpected,
        )
        model.config.use_cache = False
        self._encoder = place_loaded_module(model, device=self.device, dtype=torch.bfloat16).eval().requires_grad_(False)
        return self._encoder

    def _load(self):
        if self._encoder is not None:
            return self._encoder
        if self.quantization == COMFY_W4A8:
            from .comfy_w4a8 import load_comfy_w4a8

            logger.info("Loading ComfyUI Qwen3.5 9B W4A8 text tower from %s", self.path)
            self._encoder = load_comfy_w4a8(self.path, self.device)
            return self._encoder
        path = Path(self.path)
        single_file = path.is_file()
        quant_config = read_hf_quantization_config(path.parent if single_file else path, strict=True) or {}
        native_bnb = _uses_bitsandbytes(quant_config)
        backend = device_backend.get_device_backend(self.device)
        context = f"MOSS TE moss_te_quantization={self.quantization} backend={backend} device={self.device}"
        if native_bnb and (self.quantization == "bf16" or single_file):
            raise RuntimeError(
                f"{context}: incompatible bitsandbytes checkpoint. "
                "Use unquantized weights with --moss_te_quantization bf16."
            )
        if single_file and self.quantization == "nf4":
            raise RuntimeError(
                f"{context}: online NF4 requires a Transformers directory. "
                "Use --moss_te_quantization bf16 for an unquantized single file."
            )
        online_nf4 = self.quantization == "nf4" and not quant_config
        compute_dtype = torch.bfloat16
        if online_nf4 or native_bnb:
            BitsAndBytesConfig, compute_dtype = _require_bitsandbytes(self.device, requested=self.quantization)
        if quant_config:
            if compute_dtype == torch.float16:
                logger.info(
                    "%s: SM75 lacks native BF16; using FP16 compute for prequantized %s from %s",
                    context, quant_config.get("quant_method", "unknown"), self.path,
                )
            else:
                logger.info("%s: using native quantization_config (%s) from %s",
                            context, quant_config.get("quant_method", "unknown"), self.path)
        elif online_nf4:
            logger.info("%s: loading NF4 via bitsandbytes with %s compute",
                        context, "FP16 (SM75)" if compute_dtype == torch.float16 else "BF16")
        else:
            # Keep the established 'auto' cache identity separate from explicit BF16.
            logger.info("%s: loading BF16 without bitsandbytes", context)
        if single_file:
            return self._load_single_file()
        cfg = read_hf_config(self.path) or {}
        model_cls = self._resolve_model_cls(cfg)
        if quant_config:
            kwargs = {"local_files_only": True, "dtype": torch.float16 if compute_dtype == torch.float16 else "auto"}
            if self.device.type == "cuda":
                kwargs["device_map"] = {"": str(self.device)}
            model = model_cls.from_pretrained(self.path, **kwargs)
            model = place_loaded_module(model, device=self.device, dtype=None)
            if compute_dtype == torch.float16:
                converted = _cast_nf4_module_to_fp16(model)
                logger.info("%s: converted %d NF4 layers and BF16 weights to FP16 on SM75", context, converted)
        else:
            kwargs = {"local_files_only": True, "dtype": compute_dtype}
            if online_nf4:
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_use_double_quant=True,
                )
                kwargs["device_map"] = {"": str(self.device)}
            model = model_cls.from_pretrained(self.path, **kwargs)
            if self.quantization in {"bf16", "auto"}:
                model.to(device=self.device, dtype=torch.bfloat16)
        self._compute_dtype = compute_dtype
        model.config.use_cache = False
        self._encoder = model.eval().requires_grad_(False)
        return self._encoder

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        from networks.attention_dispatch import sdpa_backend_context

        # DTK/ROCm reports flash/cudnn SDPA enabled while lacking both kernels;
        # scope the call so transformers' Qwen3.5 SDPA does not crash loading
        # flash_attn_2_cuda*.so (no-op nullcontext on NVIDIA CUDA).
        with sdpa_backend_context("torch"):
            out = self._load()(*args, **kwargs)
        # Preserve BF16 output contract when SM75 executes NF4 in FP16.
        if getattr(self, "_compute_dtype", torch.bfloat16) == torch.float16:
            hidden = getattr(out, "last_hidden_state", None)
            if isinstance(hidden, torch.Tensor) and hidden.dtype == torch.float16:
                out.last_hidden_state = hidden.to(torch.bfloat16)
            elif isinstance(out, torch.Tensor) and out.dtype == torch.float16:
                out = out.to(torch.bfloat16)
        return out


def load_moss_text_encoder(path, *, dtype, device="cpu", quantization="nf4"):
    """Return a frozen lazy module; never download or load another checkpoint."""
    return MossTextEncoderRuntime(path, dtype=dtype, device=device, quantization=quantization)
