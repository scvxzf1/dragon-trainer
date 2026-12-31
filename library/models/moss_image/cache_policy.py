"""MOSS text-cache identity and local component resolution."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# v2 adds the token cap to the cache identity: MOSS stores real-length states,
# so a cache built at one max_token_length must not be read by another. v1
# caches carry no cap. Retain legacy reads only for the default length outside
# explicit BF16, where the v2 stamp is required even for short captions.
MOSS_TEXT_CACHE_SCHEMA = "moss_image_te_v2"
MOSS_LEGACY_TEXT_CACHE_SCHEMAS = ("moss_image_te_v1",)
MOSS_TEXT_TOKEN_CAP_KEY = "max_text_tokens"
MOSS_TOKENIZER_VERSION = "qwen3_5_qwen2_v1"
MOSS_TEMPLATE_VERSION = "user_generation_thinking_v1"
MOSS_MAX_LENGTH = 4096
MOSS_HIDDEN_SIZE = 4096
MOSS_TE_QUANTIZATIONS = ("nf4", "bf16", "auto")
COMFY_W4A8 = "w4a8"
MOSS_CACHE_QUANTIZATIONS = (*MOSS_TE_QUANTIZATIONS, COMFY_W4A8)
COMFY_PREFIX = "model.language_model."
COMFY_GROUP = 16
COMFY_ROTATION = 256


def check_comfy_descriptor(handle, key: str) -> None:
    spec = handle.get_slice(key)
    shape = spec.get_shape()
    if spec.get_dtype() != "U8" or len(shape) != 1 or not 0 < shape[0] <= 4096:
        raise ValueError(f"Invalid ComfyUI quantization descriptor: {key}")
    descriptor = json.loads(bytes(handle.get_tensor(key).tolist()))
    expected = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": COMFY_ROTATION}
    if key != COMFY_PREFIX + "embed_tokens.comfy_quant":
        expected.update(format="asym_w4a8_int8", group_size=COMFY_GROUP)
    if descriptor != expected:
        raise ValueError(f"Unsupported ComfyUI W4A8 descriptor at {key}: {descriptor!r}")


def is_comfy_w4a8(path) -> bool:
    from safetensors import SafetensorError, safe_open

    source = Path(path or "").expanduser()
    if source.suffix.lower() != ".safetensors" or not source.is_file():
        return False
    try:
        with safe_open(str(source), framework="np") as handle:
            keys = set(handle.keys())
            if any(key.endswith((".qweight", ".qzeros")) for key in keys):
                raise ValueError("MOSS requires ComfyUI W4A8, not an AutoGPTQ checkpoint")
            if not any(key.endswith((".comfy_quant", ".weight_s_rel")) for key in keys):
                return False
            prefix = COMFY_PREFIX + "layers.0.mlp.up_proj."
            if not {prefix + "weight_s_rel", prefix + "comfy_quant"} <= keys:
                raise ValueError("Unsupported MOSS ComfyUI text encoder. Expected Qwen3.5 9B W4A8")
            check_comfy_descriptor(handle, prefix + "comfy_quant")
            return True
    except SafetensorError as exc:
        if "w4a8" in source.name.lower():
            raise ValueError(f"Invalid MOSS W4A8 safetensors file: {source}") from exc
        # Web preflight relies on the non-W4A8 fallback for ordinary single files.
        logger.warning("Invalid MOSS safetensors file: %s (%s)", source, exc)
        return False


def effective_quantization(path, requested: str) -> str:
    validate_quantization(requested)
    return COMFY_W4A8 if is_comfy_w4a8(path) else requested


def validate_quantization(quantization: str) -> str:
    if quantization not in MOSS_TE_QUANTIZATIONS:
        raise ValueError("moss_te_quantization must be 'nf4', 'bf16', or 'auto'")
    return quantization


def resolve_text_token_cap(value) -> int:
    """Token cap that participates in the MOSS text cache identity."""
    if value is None or value == "":
        value = MOSS_MAX_LENGTH
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"MOSS max_token_length must be an integer, got {value!r}")
    try:
        cap = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MOSS max_token_length must be an integer, got {value!r}") from exc
    if not 0 < cap <= MOSS_MAX_LENGTH:
        raise ValueError(f"MOSS max_token_length must be between 1 and {MOSS_MAX_LENGTH}")
    return cap


def text_cache_metadata(quantization: str,
                        max_text_tokens=MOSS_MAX_LENGTH) -> dict[str, str]:
    return {
        "model_family": "moss_image",
        "cache_schema": MOSS_TEXT_CACHE_SCHEMA,
        "quantization": COMFY_W4A8 if quantization == COMFY_W4A8 else validate_quantization(quantization),
        "compute_dtype": "bfloat16",
        "tokenizer_version": MOSS_TOKENIZER_VERSION,
        "template_version": MOSS_TEMPLATE_VERSION,
        MOSS_TEXT_TOKEN_CAP_KEY: str(resolve_text_token_cap(max_text_tokens)),
    }


def _expected_metadata(metadata, quantization: str, max_text_tokens) -> dict[str, str]:
    schema = (metadata or {}).get("cache_schema")
    expected = text_cache_metadata(quantization, max_text_tokens)
    if (schema in MOSS_LEGACY_TEXT_CACHE_SCHEMAS and quantization != "bf16"
            and expected[MOSS_TEXT_TOKEN_CAP_KEY] == str(MOSS_MAX_LENGTH)):
        expected["cache_schema"] = schema
        if MOSS_TEXT_TOKEN_CAP_KEY not in metadata:
            expected.pop(MOSS_TEXT_TOKEN_CAP_KEY)
    return expected


def validate_cache_metadata(metadata, quantization: str, path: str,
                            max_text_tokens=MOSS_MAX_LENGTH) -> None:
    required = _expected_metadata(metadata, quantization, max_text_tokens)
    if "max_token_length" in (metadata or {}):
        required["max_token_length"] = str(resolve_text_token_cap(max_text_tokens))
    for key, expected in required.items():
        if (metadata or {}).get(key) != expected:
            raise ValueError(f"Incompatible MOSS text cache {path}: {key} must be {expected!r}")
    # Generic paths are allowed, but a named sidecar must agree with its stamp.
    name = Path(path).name
    for mode in MOSS_CACHE_QUANTIZATIONS:
        if name.endswith(f"_moss_image_te_{mode}.safetensors") and mode != quantization:
            raise ValueError(f"Incompatible MOSS text cache {path}: filename quantization must be {quantization!r}")


def resolve_text_encoder_path(path: str) -> str:
    root = Path(path).expanduser()
    if root.is_file():
        return str(root)
    component = root / "text_encoder" if (root / "text_encoder/config.json").is_file() else root
    if not (component / "config.json").is_file():
        raise FileNotFoundError(f"MOSS requires a local Transformers text_encoder directory or checkpoint: {path}")
    return str(component)


def resolve_tokenizer_path(path: str) -> str:
    root = Path(path).expanduser()
    if root.is_file():
        candidates = (
            root.parent / "tokenizer",
            root.parent,
            root.parent.parent / "tokenizer",
        )
    else:
        candidates = (root / "tokenizer", root, root.parent / "tokenizer")
    for candidate in candidates:
        if (candidate / "tokenizer_config.json").is_file():
            return str(candidate)
    for ancestor in (root if root.is_dir() else root.parent, *(root if root.is_dir() else root.parent).parents):
        candidate = ancestor / "comfy" / "text_encoders" / "qwen35_tokenizer"
        if (candidate / "tokenizer_config.json").is_file():
            return str(candidate)
    raise FileNotFoundError(f"No local MOSS tokenizer at {root} or its adjacent tokenizer directory")
