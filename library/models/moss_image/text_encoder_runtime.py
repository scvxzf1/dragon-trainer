"""Lazy, frozen Qwen3.5 runtime for local HF and ComfyUI text encoders."""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from types import SimpleNamespace

import torch

from library.models.component_loader_utils import (
    is_quant_aux_key,
    is_prequantized_hf_dir,
    load_state_dict_from_path,
    place_loaded_module,
    read_hf_config,
    validate_loaded_state_dict,
)
from .cache_policy import COMFY_W4A8, effective_quantization, resolve_text_encoder_path
from library.models.component_loader_utils import is_quantized_hf_model

logger = logging.getLogger(__name__)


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
        self._encoder = None
        gc.collect()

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
        if Path(self.path).is_file():
            return self._load_single_file()
        prequantized = is_prequantized_hf_dir(self.path)
        if self.quantization == "nf4" and not prequantized and self.device.type != "cuda":
            raise RuntimeError("MOSS NF4 text encoding requires CUDA placement; use quantization='bf16' explicitly for CPU")
        cfg = read_hf_config(self.path) or {}
        model_cls = self._resolve_model_cls(cfg)
        if prequantized:
            if self.quantization == "nf4":
                logger.info("Detected prequantized MOSS text encoder at %s; using native quantization_config instead of online NF4", self.path)
            kwargs = {"local_files_only": True, "dtype": "auto"}
            if self.device.type == "cuda":
                kwargs["device_map"] = {"": str(self.device)}
            model = model_cls.from_pretrained(self.path, **kwargs)
            model = place_loaded_module(model, device=self.device, dtype=None)
        else:
            kwargs = {"local_files_only": True, "dtype": torch.bfloat16}
            if self.quantization == "nf4":
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError("MOSS NF4 requires a CUDA device supporting BF16 compute")
                try:
                    import bitsandbytes  # noqa: F401
                    from transformers import BitsAndBytesConfig
                    import accelerate  # noqa: F401
                except ImportError as exc:
                    raise RuntimeError("MOSS NF4 requires bitsandbytes and accelerate; no precision fallback is applied") from exc
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
                )
                kwargs["device_map"] = {"": str(self.device)}
            model = model_cls.from_pretrained(self.path, **kwargs)
            if self.quantization in {"bf16", "auto"}:
                model.to(device=self.device, dtype=torch.bfloat16)
        model.config.use_cache = False
        self._encoder = model.eval().requires_grad_(False)
        return self._encoder

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        return self._load()(*args, **kwargs)


def load_moss_text_encoder(path, *, dtype, device="cpu", quantization="nf4"):
    """Return a frozen lazy module; never download or load another checkpoint."""
    return MossTextEncoderRuntime(path, dtype=dtype, device=device, quantization=quantization)
