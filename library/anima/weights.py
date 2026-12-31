# Anima model loading/saving utilities

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Union
import torch
from safetensors.torch import load_file, save_file
from safetensors import safe_open
from accelerate import init_empty_weights

from networks.lora_utils import load_safetensors_with_lora
from library.anima import models as anima_models
from library.anima.checkpoint import AnimaCheckpointLayout, inspect_anima_checkpoint
from library.env import resolve_under_home
from library.io.cache import atomic_save_safetensors
from library.io.safetensors_io import WeightTransformHooks
from library.log import setup_logging
from library.models.component_loader_utils import (
    hf_pretrained_load_kwargs,
    load_state_dict_from_path,
    place_loaded_module,
    is_quant_aux_key,
    validate_loaded_state_dict,
    resolve_hf_component_dir,
    resolve_weight_files_in_dir,
)

setup_logging()
import logging  # noqa: E402

logger = logging.getLogger(__name__)


# Official Anima releases ship the same DiT under two state-dict prefixes:
# base-v1.0 uses ``net.``; aesthetic/turbo/preview releases use ComfyUI's
# ``model.diffusion_model.``. Key sets are otherwise identical, so prefix
# stripping is all that stands between those checkpoints and training —
# load_anima_model raises on unexpected keys, so a missed prefix is a hard
# load failure (685 missing + 685 unexpected), not a silent degradation.
_DIT_PREFIXES = ("net.", "model.diffusion_model.")


def _strip_net_prefix(key: str) -> str:
    for prefix in _DIT_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


# Regex patterns for fused projection key remapping (compiled once)
# Only match DiT blocks (blocks.N.), not LLM adapter blocks (llm_adapter.blocks.N.)
_SELF_ATTN_QKV_RE = re.compile(
    r"(blocks\.\d+\.self_attn)\.(q_proj|k_proj|v_proj)(\.weight)"
)
_CROSS_ATTN_KV_RE = re.compile(r"(blocks\.\d+\.cross_attn)\.(k_proj|v_proj)(\.weight)")
_ADALN_DOWN_RE = re.compile(
    r"(blocks\.\d+)\.adaln_modulation_(self_attn|cross_attn|mlp)\.1(\.weight)"
)
_ADALN_UP_RE = re.compile(
    r"(blocks\.\d+)\.adaln_modulation_(self_attn|cross_attn|mlp)\.2\."
)

_SELF_ATTN_QKV_ORDER = ("q_proj", "k_proj", "v_proj")
_CROSS_ATTN_KV_ORDER = ("k_proj", "v_proj")
_ADALN_BRANCH_ORDER = ("self_attn", "cross_attn", "mlp")


def _dit_rename_hook(key: str) -> str:
    """1:1 key renames: strip net. prefix and remap AdaLN up-projection keys."""
    k = _strip_net_prefix(key)
    # blocks.N.adaln_modulation_{branch}.2.weight -> blocks.N.adaln_up_{branch}.weight
    k = _ADALN_UP_RE.sub(lambda m: f"{m.group(1)}.adaln_up_{m.group(2)}.", k)
    return k


def _dit_concat_hook(
    key: str, tensors: "dict[str, torch.Tensor] | None"
) -> "tuple[str | None, torch.Tensor | None]":
    """Many-to-one key fusions for fused projections.

    Phase 1 (tensors=None): return the fused target key.
    Phase 2 (tensors=dict): concatenate tensors in correct order and return.
    """
    clean = _strip_net_prefix(key)

    # Self-attention QKV: q_proj + k_proj + v_proj -> qkv_proj
    m = _SELF_ATTN_QKV_RE.match(clean)
    if m:
        fused_key = f"{m.group(1)}.qkv_proj{m.group(3)}"
        if tensors is None:
            return fused_key, None
        prefix = m.group(1)
        ordered = []
        for proj in _SELF_ATTN_QKV_ORDER:
            for orig_key, t in tensors.items():
                if _strip_net_prefix(orig_key) == f"{prefix}.{proj}{m.group(3)}":
                    ordered.append(t)
                    break
        return fused_key, torch.cat(ordered, dim=0)

    # Cross-attention KV: k_proj + v_proj -> kv_proj
    m = _CROSS_ATTN_KV_RE.match(clean)
    if m:
        fused_key = f"{m.group(1)}.kv_proj{m.group(3)}"
        if tensors is None:
            return fused_key, None
        prefix = m.group(1)
        ordered = []
        for proj in _CROSS_ATTN_KV_ORDER:
            for orig_key, t in tensors.items():
                if _strip_net_prefix(orig_key) == f"{prefix}.{proj}{m.group(3)}":
                    ordered.append(t)
                    break
        return fused_key, torch.cat(ordered, dim=0)

    # AdaLN fused down: 3 separate down-projections -> one fused
    m = _ADALN_DOWN_RE.match(clean)
    if m:
        fused_key = f"{m.group(1)}.adaln_fused_down.1{m.group(3)}"
        if tensors is None:
            return fused_key, None
        block_prefix = m.group(1)
        ordered = []
        for branch in _ADALN_BRANCH_ORDER:
            for orig_key, t in tensors.items():
                if (
                    _strip_net_prefix(orig_key)
                    == f"{block_prefix}.adaln_modulation_{branch}.1{m.group(3)}"
                ):
                    ordered.append(t)
                    break
        return fused_key, torch.cat(ordered, dim=0)

    return None, None


def _transform_anima_state_dict(
    raw_sd: dict[str, torch.Tensor],
    *,
    dit_weight_dtype: Optional[torch.dtype],
    target_device: Union[str, torch.device],
) -> dict[str, torch.Tensor]:
    """Apply Anima key rename and projection fusion hooks to an in-memory state_dict."""
    out: dict[str, torch.Tensor] = {}
    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for orig_key, tensor in raw_sd.items():
        fused_key, _ = _dit_concat_hook(orig_key, None)
        if fused_key is not None:
            grouped.setdefault(fused_key, {})[orig_key] = tensor
            continue
        out[_dit_rename_hook(orig_key)] = tensor
    for fused_key, group in grouped.items():
        _, merged = _dit_concat_hook(next(iter(group)), group)
        if merged is not None:
            out[fused_key] = merged
    for key, tensor in list(out.items()):
        if dit_weight_dtype is not None and tensor.is_floating_point():
            tensor = tensor.to(dtype=dit_weight_dtype)
        out[key] = tensor.to(device=target_device)
    return out


def load_anima_model(
    device: Union[str, torch.device],
    dit_path: str,
    attn_mode: str,
    loading_device: Union[str, torch.device],
    dit_weight_dtype: Optional[torch.dtype],
    lora_weights_list: Optional[List[Dict[str, torch.Tensor]]] = None,
    lora_multipliers: Optional[list[float]] = None,
    attn_softmax_scale: Optional[float] = None,
    v100_flash_stability: str = "off",
    debug_finite_checks: bool = False,
    # DC-Gen: optional latent-space geometry overrides. Defaults preserve the
    # original Anima f8/c16/p2 checkpoint byte-for-byte.
    in_channels: int = 16,
    out_channels: int = 16,
    patch_spatial: int = 2,
    patch_temporal: int = 1,
    vae_spatial_compression: int = 8,
    checkpoint_layout: Optional[AnimaCheckpointLayout] = None,
    anima_base_sha256: Optional[str] = None,
) -> anima_models.Anima:
    """
    Load Anima model from the specified checkpoint.

    This is the explicit-argument primitive. For the inference CLI path, see
    ``library.inference.models.load_dit_model`` — a thin Namespace adapter that
    reads these arguments off an argparse ``args`` and additionally handles
    LoRA attach / merge, P-GRAFT hooks, and torch.compile.

    Args:
        device (Union[str, torch.device]): Device for optimization or merging
        dit_path (str): Path to the DiT model checkpoint.
        attn_mode (str): Attention mode to use, e.g., "torch", "flash", etc.
        loading_device (Union[str, torch.device]): Device to load the model weights on.
        dit_weight_dtype (Optional[torch.dtype]): Data type of the DiT weights.
            If None, weights are loaded as-is from the state_dict; otherwise they are cast to this dtype.
        lora_weights_list (Optional[List[Dict[str, torch.Tensor]]]): LoRA weights to apply, if any.
        lora_multipliers (Optional[List[float]]): LoRA multipliers for the weights, if any.
    """
    if dit_weight_dtype is None:
        dit_weight_dtype = torch.bfloat16

    dit_path = str(resolve_under_home(dit_path))
    device = torch.device(device)
    loading_device = torch.device(loading_device)
    from library.anima.mixed_nf4 import inspect_mixed_nf4, load_mixed_state

    mixed_nf4 = inspect_mixed_nf4(dit_path) if os.path.isfile(dit_path) else None
    if mixed_nf4 and dit_weight_dtype != torch.bfloat16:
        raise ValueError("Anima mixed NF4 requires BF16 compute")
    if mixed_nf4 and lora_weights_list:
        raise ValueError("Load-time LoRA merge is unsupported for Anima mixed NF4")
    checkpoint_layout = checkpoint_layout or inspect_anima_checkpoint(dit_path)

    # We currently support fixed DiT config for Anima models
    dit_config = {
        "max_img_h": 512,
        "max_img_w": 512,
        "max_frames": 128,
        "in_channels": in_channels,
        "out_channels": out_channels,
        "patch_spatial": patch_spatial,
        "patch_temporal": patch_temporal,
        "vae_spatial_compression": vae_spatial_compression,
        "attn_mode": attn_mode,
        "attn_softmax_scale": attn_softmax_scale,
        "v100_flash_stability": v100_flash_stability,
        "debug_finite_checks": debug_finite_checks,
        "num_blocks": checkpoint_layout.num_blocks,
    }
    with init_empty_weights():
        model = anima_models.Anima(**dit_config)
        if dit_weight_dtype is not None:
            model.to(dit_weight_dtype)
    model._anima_checkpoint_layout = checkpoint_layout
    model._anima_base_sha256 = anima_base_sha256

    # load model weights with LoRA merging if needed
    logger.info(f"Loading DiT model from {dit_path}, device={loading_device}")
    rename_hooks = WeightTransformHooks(
        rename_hook=_dit_rename_hook,
        concat_hook=_dit_concat_hook,
    )
    if mixed_nf4:
        missing, unexpected = load_mixed_state(
            model, dit_path, dtype=dit_weight_dtype,
            lora_weights_list=lora_weights_list, rename_hook=_dit_rename_hook,
            concat_hook=_dit_concat_hook, device=loading_device,
        )
    else:
        model_files: Union[str, List[str]] = dit_path
        if os.path.isdir(dit_path):
            resolved_files = resolve_weight_files_in_dir(dit_path, component="transformer")
            if not resolved_files:
                raise FileNotFoundError(f"No Anima DiT weight files found in {dit_path}")
            model_files = [str(p) for p in resolved_files]
        file_list = [model_files] if isinstance(model_files, str) else model_files
        # On CUDA and HIP, an unindexed "cuda" follows the current logical device.
        # Avoid initializing the runtime for CPU offload or fully specified pairs.
        if device.type == loading_device.type == "cuda" and device != loading_device:
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            elif loading_device.index is None:
                loading_device = torch.device("cuda", torch.cuda.current_device())
        load_on_device = loading_device == device
        if all(Path(p).suffix.lower() == ".safetensors" for p in file_list):
            sd = load_safetensors_with_lora(
                model_files=model_files,
                lora_weights_list=lora_weights_list,
                lora_multipliers=lora_multipliers,
                calc_device=device,
                move_to_device=load_on_device,
                dit_weight_dtype=dit_weight_dtype,
                weight_transform_hooks=rename_hooks,
            )
        else:
            if lora_weights_list:
                raise ValueError("Load-time LoRA merge requires safetensors checkpoints")
            raw_sd = load_state_dict_from_path(dit_path, component="transformer", device="cpu")
            sd = _transform_anima_state_dict(
                raw_sd,
                dit_weight_dtype=dit_weight_dtype,
                target_device=loading_device if load_on_device else torch.device("cpu"),
            )
        validate_loaded_state_dict(model, sd, None, component="Anima DiT", path=dit_path)
        info = model.load_state_dict(sd, strict=False, assign=True)
        validate_loaded_state_dict(
            model, sd, info, component="Anima DiT", path=dit_path,
            allowed_missing_fn=lambda key: (
                key.startswith("pooled_text_proj.")
                or key.endswith((
                    "seq", "dim_spatial_range", "dim_temporal_range",
                    "inv_freq",
                ))
            ),
            allowed_unexpected_fn=lambda key: (
                is_quant_aux_key(key)
                or key.startswith(("llm_adapter.", "text_encoder.", "vae.", "conditioner."))
            ),
        )
        if isinstance(info, (tuple, list)):
            missing, unexpected = info
        else:
            missing, unexpected = info.missing_keys, info.unexpected_keys
    if mixed_nf4:
        # The mixed-NF4 loader validates its packed manifest internally.
        missing, unexpected = missing or [], unexpected or []
    logger.info(
        f"Loaded DiT model from {dit_path}, unexpected missing keys: {len(missing)}, unexpected keys: {len(unexpected)}"
    )

    # Move non-checkpoint modules (RoPE embeddings, pooled_text_proj) to the correct device.
    # These are created on CPU during __init__ and not present in the checkpoint,
    # so load_state_dict(assign=True) doesn't move them — they remain as meta tensors.
    # Use to_empty() + init to materialize meta tensors, then move to loading_device.
    if hasattr(model, "pos_embedder"):
        model.pos_embedder.to(loading_device)
    if hasattr(model, "pooled_text_proj"):
        model.pooled_text_proj.to_empty(device=loading_device)
        # Re-init all layers: to_empty() leaves uninitialized memory (may contain NaN).
        for m in model.pooled_text_proj:
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.kaiming_uniform_(m.weight)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
        # Zero-init output layer so the module is a no-op at init (same as init_weights)
        torch.nn.init.zeros_(model.pooled_text_proj[-1].weight)
        torch.nn.init.zeros_(model.pooled_text_proj[-1].bias)

    # Runtime-only guidance buffers are not present in the checkpoint.  With
    # ``init_empty_weights`` they can remain on CPU while checkpoint tensors
    # are assigned directly to CUDA, so move/materialize them explicitly.
    for buffer_name in (
        "_mod_guidance_delta",
        "_mod_guidance_schedule",
        "_mod_guidance_final_w",
    ):
        buffer = getattr(model, buffer_name, None)
        if buffer is None:
            continue
        if buffer.is_meta:
            buffer = torch.zeros_like(buffer, device=loading_device)
            setattr(model, buffer_name, buffer)
        else:
            setattr(model, buffer_name, buffer.to(loading_device))

    return model


def load_pooled_text_proj(
    model: anima_models.Anima,
    path: str,
    device: Union[str, torch.device] = "cpu",
) -> None:
    """Load trained pooled_text_proj weights into the model."""
    from safetensors.torch import load_file

    state = load_file(path, device=str(device))
    model.pooled_text_proj.load_state_dict(state, assign=True)
    # Trained weights are now live — arm the per-forward modulation path.
    model.enable_pooled_text_modulation = True
    logger.info(f"Loaded pooled_text_proj from {path}")


def load_llm_adapter(
    dit_path: Optional[str],
    llm_adapter_path: Optional[str] = None,
    dtype: torch.dtype = torch.bfloat16,
    device: Union[str, torch.device] = "cpu",
) -> anima_models.LLMAdapter:
    """Load only the LLM adapter weights.

    This is useful for caching adapter outputs without loading the full DiT model.

    Args:
        dit_path: Path to the DiT safetensors file (used when llm_adapter_path is None).
        llm_adapter_path: Optional path to a separate adapter safetensors file.
        dtype: Target dtype.
        device: Target device.
    """
    weight_path = llm_adapter_path or dit_path
    if weight_path is None:
        raise ValueError("Either dit_path or llm_adapter_path must be provided")
    # Detect prefix style
    raw_state = load_state_dict_from_path(weight_path, device="cpu")
    keys = list(raw_state)

    if any(k.startswith("llm_adapter.") for k in keys):
        prefix = "llm_adapter."
    else:
        prefix = next(
            (
                c
                for c in (p + "llm_adapter." for p in _DIT_PREFIXES)
                if any(k.startswith(c) for k in keys)
            ),
            None,  # adapter-only weights file (no prefix)
        )

    adapter = anima_models.LLMAdapter(
        source_dim=1024,
        target_dim=1024,
        model_dim=1024,
        num_layers=6,
        self_attn=True,
    )
    adapter_keys = adapter.state_dict().keys()
    state_dict: Dict[str, torch.Tensor] = {}
    unexpected = []
    for key in keys:
        if prefix is not None and not key.startswith(prefix):
            continue
        stripped = key[len(prefix) :] if prefix is not None else key
        if stripped in adapter_keys:
            state_dict[stripped] = raw_state[key]
        else:
            unexpected.append(stripped)

    if not state_dict:
        raise ValueError(f"No LLM adapter parameters matched in {weight_path}")

    validate_loaded_state_dict(adapter, state_dict, None, component="Anima LLM adapter", path=weight_path)
    info = adapter.load_state_dict(state_dict, strict=False)
    validate_loaded_state_dict(
        adapter, state_dict, info, component="Anima LLM adapter", path=weight_path,
        allowed_unexpected_fn=lambda _key: False,
    )
    if unexpected:
        raise ValueError(f"Unexpected keys in LLM adapter weights: {unexpected[:10]}")

    adapter.to(device=device, dtype=dtype)
    adapter.eval()
    return adapter


def _is_qwen3_5(path: str) -> bool:
    """Detect whether a path refers to a Qwen3.5 model (vs Qwen3)."""
    basename = os.path.basename(path).lower()
    return "qwen_3_5" in basename or "qwen3_5" in basename or "qwen3.5" in basename


def _get_qwen_config_dir(qwen3_path: str) -> str:
    """Return the appropriate bundled config directory for the given model path."""
    configs_root = os.path.join(os.path.dirname(__file__), "configs")
    if _is_qwen3_5(qwen3_path):
        config_dir = os.path.join(configs_root, "qwen3_5_08b")
        model_name = "Qwen3.5-0.8B"
    else:
        config_dir = os.path.join(configs_root, "qwen3_06b")
        model_name = "Qwen3-0.6B"

    if not os.path.exists(config_dir):
        raise FileNotFoundError(
            f"{model_name} config directory not found at {config_dir}. "
            f"Expected config.json, tokenizer.json, etc. "
            f"You can download these from the {model_name} HuggingFace repository."
        )
    return config_dir


def load_qwen3_tokenizer(qwen3_path: str):
    """Load Qwen3/Qwen3.5 tokenizer only (without the text encoder model).

    Args:
        qwen3_path: Path to either a directory with model files or a safetensors file.
                     If a directory, loads tokenizer from it directly.
                     If a file, auto-detects Qwen3 vs Qwen3.5 from filename and uses
                     the appropriate bundled config directory.
    Returns:
        tokenizer
    """
    from transformers import AutoTokenizer

    qwen3_path = str(resolve_under_home(qwen3_path))
    if os.path.isdir(qwen3_path):
        root = Path(qwen3_path)
        tokenizer_dir = next(
            (
                str(candidate)
                for candidate in (root, root / "tokenizer", root.parent / "tokenizer")
                if (candidate / "tokenizer_config.json").is_file()
            ),
            qwen3_path,
        )
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    else:
        config_dir = _get_qwen_config_dir(qwen3_path)
        tokenizer = AutoTokenizer.from_pretrained(config_dir, local_files_only=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def load_qwen3_text_encoder(
    qwen3_path: str,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
    lora_weights: Optional[List[Dict[str, torch.Tensor]]] = None,
    lora_multipliers: Optional[List[float]] = None,
):
    """Load Qwen3 or Qwen3.5 text encoder.

    Auto-detects Qwen3.5 from filename (looks for 'qwen_3_5', 'qwen3_5', or 'qwen3.5').

    Args:
        qwen3_path: Path to either a directory with model files or a safetensors file
        dtype: Model dtype
        device: Device to load to

    Returns:
        (text_encoder_model, tokenizer)
    """
    import transformers
    from transformers import AutoTokenizer

    qwen3_path = str(resolve_under_home(qwen3_path))
    is_qwen35 = _is_qwen3_5(qwen3_path)
    model_label = "Qwen3.5" if is_qwen35 else "Qwen3"
    logger.info(f"Loading {model_label} text encoder from {qwen3_path}")

    if os.path.isdir(qwen3_path):
        component_dir = resolve_hf_component_dir(qwen3_path, "text_encoder") or Path(qwen3_path)
        root = Path(qwen3_path)
        tokenizer_dir = next(
            (
                str(candidate)
                for candidate in (component_dir, root, root / "tokenizer", root.parent / "tokenizer")
                if (candidate / "tokenizer_config.json").is_file()
            ),
            str(component_dir),
        )
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
        load_kwargs = hf_pretrained_load_kwargs(
            component_dir,
            dtype=dtype,
            device=device,
            component="text_encoder",
            dtype_kwarg="torch_dtype",
            low_cpu_mem_usage=True,
        )
        try:
            loaded = transformers.AutoModelForCausalLM.from_pretrained(
                str(component_dir), **load_kwargs
            )
            model = getattr(loaded, "model", loaded)
        except (ValueError, KeyError):
            model = transformers.AutoModel.from_pretrained(
                str(component_dir), **load_kwargs
            )
    else:
        # Single safetensors file - use bundled config
        config_dir = _get_qwen_config_dir(qwen3_path)

        tokenizer = AutoTokenizer.from_pretrained(config_dir, local_files_only=True)

        if is_qwen35:
            qwen_config = transformers.Qwen3_5TextConfig.from_pretrained(
                config_dir, local_files_only=True
            )
            model = transformers.Qwen3_5ForCausalLM(qwen_config).model
        else:
            qwen_config = transformers.Qwen3Config.from_pretrained(
                config_dir, local_files_only=True
            )
            model = transformers.Qwen3ForCausalLM(qwen_config).model

        # Load weights
        if lora_weights is not None:
            if not qwen3_path.endswith(".safetensors"):
                raise ValueError("LoRA weights merging is only supported for safetensors checkpoints")
            else:
                state_dict = load_safetensors_with_lora(
                    model_files=qwen3_path,
                    lora_weights_list=lora_weights,
                    lora_multipliers=lora_multipliers,
                    calc_device=device,
                    move_to_device=True,
                    dit_weight_dtype=None,
                )
        else:
            state_dict = load_state_dict_from_path(qwen3_path, device="cpu")

        # Remove 'model.' prefix if present
        new_sd = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_sd[k[len("model.") :]] = v
            else:
                new_sd[k] = v

        allowed_missing = lambda key: key == "lm_head.weight" or key.endswith((
            "rotary_emb.inv_freq", "original_inv_freq", "inv_freq",
        ))
        validate_loaded_state_dict(
            model, new_sd, None, component=f"{model_label} text encoder", path=qwen3_path,
            allowed_missing_fn=allowed_missing,
            allowed_unexpected_fn=is_quant_aux_key,
        )
        info = model.load_state_dict(new_sd, strict=False)
        validate_loaded_state_dict(
            model, new_sd, info, component=f"{model_label} text encoder", path=qwen3_path,
            allowed_missing_fn=allowed_missing,
            allowed_unexpected_fn=is_quant_aux_key,
        )
        logger.info(f"Loaded {model_label} state dict: {info}")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.config.use_cache = False
    model = place_loaded_module(model.requires_grad_(False), device=device, dtype=dtype)

    logger.info(
        f"Loaded Qwen3 text encoder. Parameters: {sum(p.numel() for p in model.parameters()):,}"
    )
    return model, tokenizer


def load_t5_tokenizer(t5_tokenizer_path: Optional[str] = None):
    """Load T5 tokenizer for LLM Adapter target tokens.

    Args:
        t5_tokenizer_path: Optional path to T5 tokenizer directory. If None, uses default configs.
    """
    from transformers import T5TokenizerFast

    if t5_tokenizer_path is not None:
        return T5TokenizerFast.from_pretrained(t5_tokenizer_path, local_files_only=True)

    # Use bundled config
    config_dir = os.path.join(os.path.dirname(__file__), "configs", "t5_old")
    if os.path.exists(config_dir):
        return T5TokenizerFast(
            vocab_file=os.path.join(config_dir, "spiece.model"),
            tokenizer_file=os.path.join(config_dir, "tokenizer.json"),
        )

    raise FileNotFoundError(
        f"T5 tokenizer config directory not found at {config_dir}. "
        "Expected library/anima/configs/t5_old/ with spiece.model and tokenizer.json. "
        "You can download these from the google/t5-v1_1-xxl HuggingFace repository."
    )


def save_anima_model(
    save_path: str,
    dit_state_dict: Dict[str, torch.Tensor],
    metadata: Dict[str, any],
    dtype: Optional[torch.dtype] = None,
):
    """Save Anima DiT model with 'net.' prefix for ComfyUI compatibility.

    Args:
        save_path: Output path (.safetensors)
        dit_state_dict: State dict from dit.state_dict()
        metadata: Metadata dict to include in the safetensors file
        dtype: Optional dtype to cast to before saving
    """
    prefixed_sd = {}
    for k, v in dit_state_dict.items():
        if dtype is not None:
            # v = v.to(dtype)
            v = (
                v.detach().clone().to("cpu").to(dtype)
            )  # Reduce GPU memory usage during save
        prefixed_sd["net." + k] = v.contiguous()

    if metadata is None:
        metadata = {}
    metadata["format"] = "pt"  # For compatibility with the official .safetensors file

    atomic_save_safetensors(prefixed_sd, save_path, metadata=metadata, save_fn=save_file)
    logger.info(f"Saved Anima model to {save_path}")
