"""Declarative per-family model-component preflight specifications and checks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from library.models.family_registry import dispatch_model_family

logger = logging.getLogger("web.services.config.preflight")

AddCheck = Callable[..., None]
ResolvePath = Callable[[str], Path]
DirHasWeights = Callable[[Path], bool]

_DIT_SUFFIXES = (".safetensors", ".pt", ".pth", ".ckpt")
_TEXT_ENCODER_SUFFIXES = (".safetensors", ".pt", ".pth", ".bin")
_VAE_SUFFIXES = (".safetensors", ".pt", ".pth", ".ckpt")


@dataclass(frozen=True)
class ComponentSlotSpec:
    """One required model component slot in a training config."""

    key: str
    label: str
    component: str
    suffixes: tuple[str, ...] = (".safetensors", ".pt", ".pth", ".bin", ".ckpt")


@dataclass(frozen=True)
class ModelComponentPreflightSpec:
    """Declarative component validation contract for a registered family."""

    components: tuple[ComponentSlotSpec, ...]
    validator_kind: Literal["generic", "z_image", "moss_image"] = "generic"


_STANDARD_COMPONENTS: tuple[ComponentSlotSpec, ...] = (
    ComponentSlotSpec(
        "pretrained_model_name_or_path",
        "基础 DiT 模型",
        "transformer",
        _DIT_SUFFIXES,
    ),
    ComponentSlotSpec(
        "qwen3",
        "Qwen3 文本编码器",
        "text_encoder",
        _TEXT_ENCODER_SUFFIXES,
    ),
    ComponentSlotSpec(
        "vae",
        "VAE 模型",
        "vae",
        _VAE_SUFFIXES,
    ),
)

MODEL_COMPONENT_PREFLIGHT_SPECS: dict[str, ModelComponentPreflightSpec] = {
    "anima": ModelComponentPreflightSpec(_STANDARD_COMPONENTS, "generic"),
    "krea2_raw": ModelComponentPreflightSpec(_STANDARD_COMPONENTS, "generic"),
    "z_image": ModelComponentPreflightSpec(_STANDARD_COMPONENTS, "z_image"),
    "qwen_image_2_1": ModelComponentPreflightSpec(_STANDARD_COMPONENTS, "generic"),
    "moss_image": ModelComponentPreflightSpec(_STANDARD_COMPONENTS, "moss_image"),
}


def _tokenizer_files_present(tokenizer: Path) -> bool:
    has_config = (tokenizer / "tokenizer_config.json").is_file()
    has_vocab = (tokenizer / "tokenizer.json").is_file() or (
        (tokenizer / "vocab.json").is_file() and (tokenizer / "merges.txt").is_file()
    )
    return has_config and has_vocab


def _try_qtip_transformer_header(
    *,
    family: str,
    display_tag: str,
    log_tag: str | None = None,
    root: Path,
    key: str,
    label: str,
    component: str,
    add: AddCheck,
) -> bool:
    """Return True when the file was handled (valid QTIP or explicit QTIP ValueError)."""
    if component != "transformer":
        return False
    from safetensors import SafetensorError
    from library.quantization.qtip_format import inspect_qtip_checkpoint

    try:
        if inspect_qtip_checkpoint(root, family=family) is not None:
            add("ok", key, f"{label} {display_tag} QTIP 1MAD 预量化权重存在且格式匹配", root)
            return True
    except ValueError as exc:
        if "QTIP" in str(exc):
            return True
    except (OSError, SafetensorError) as exc:
        logger.warning(
            "Failed to read %s %s header for QTIP detection (%s)",
            log_tag or display_tag,
            component,
            type(exc).__name__,
        )
    return False


def _check_generic_slot(
    cfg: dict,
    slot: ComponentSlotSpec,
    *,
    add: AddCheck,
    resolve_path: ResolvePath,
    dir_has_weights: DirHasWeights,
) -> None:
    raw = cfg.get(slot.key)
    if not raw:
        add("error", slot.key, f"{slot.label} 未填写")
        return
    root = resolve_path(str(raw))
    if not root.exists():
        add("error", slot.key, f"{slot.label} 不存在", root)
        return
    if root.is_file():
        if slot.suffixes and root.suffix.lower() not in slot.suffixes:
            add(
                "warning",
                slot.key,
                f"{slot.label} 后缀不是常见格式 {', '.join(slot.suffixes)}",
                root,
            )
            return
        add("ok", slot.key, f"{slot.label} 存在", root)
        return
    if not root.is_dir():
        add("error", slot.key, f"{slot.label} 既不是文件也不是目录", root)
        return
    path = root / slot.component if (root / slot.component).is_dir() else root
    if (path / "config.json").is_file() or dir_has_weights(path):
        add("ok", slot.key, f"{slot.label} 组件目录存在", path)
        return
    add("error", slot.key, f"{slot.label} 目录缺少 config.json 或权重文件", root)


def _check_z_image_slot(
    cfg: dict,
    slot: ComponentSlotSpec,
    *,
    add: AddCheck,
    resolve_path: ResolvePath,
    dir_has_weights: DirHasWeights,
) -> None:
    raw = cfg.get(slot.key)
    if not raw:
        add("error", slot.key, f"{slot.label} 未填写")
        return
    root = resolve_path(str(raw))
    if not root.exists():
        add("error", slot.key, f"{slot.label} 不存在", root)
        return
    if root.is_dir():
        _check_generic_slot(
            cfg,
            slot,
            add=add,
            resolve_path=resolve_path,
            dir_has_weights=dir_has_weights,
        )
    elif root.is_file():
        if _try_qtip_transformer_header(
            family="z_image",
            display_tag="Z-Image",
            root=root,
            key=slot.key,
            label=slot.label,
            component=slot.component,
            add=add,
        ):
            return
        from library.models.z_image.weights import (
            ZImageCheckpointError,
            validate_z_image_single_file,
        )

        try:
            validate_z_image_single_file(str(root), slot.component)
            add("ok", slot.key, f"{slot.label} Z-Image 单文件存在且格式匹配", root)
        except ZImageCheckpointError as exc:
            add(
                "warning",
                slot.key,
                f"{slot.label} 单文件非标准格式，将按通用权重尝试加载: {exc}",
                root,
            )
    else:
        add("error", slot.key, f"{slot.label} 既不是文件也不是目录", root)
        return

    if slot.component == "text_encoder":
        from library.models.z_image.weights import resolve_z_image_tokenizer_path

        # Keep the user-facing path here. Resolving a ComfyUI ``models``
        # symlink first loses the sibling ``comfy/text_encoders`` tree.
        tokenizer = Path(resolve_z_image_tokenizer_path(str(raw)))
        if not _tokenizer_files_present(tokenizer):
            add("error", "z_image_tokenizer", "Z-Image Qwen3 缺少 tokenizer 资源", tokenizer)
        else:
            add("ok", "z_image_tokenizer", "Z-Image tokenizer 资源存在", tokenizer)

    if slot.component == "transformer" and "turbo" in root.name.casefold():
        add(
            "warning",
            "z_image_variant",
            "检测到 Z-Image Turbo 蒸馏模型；可以加载训练，但标准 LoRA 训练会改变其少步蒸馏特性，基础版更适合作为通用训练底模",
            root,
        )


def _check_moss_image_slot(
    cfg: dict,
    slot: ComponentSlotSpec,
    *,
    add: AddCheck,
    resolve_path: ResolvePath,
    dir_has_weights: DirHasWeights,
) -> None:
    """Validate one MOSS component across Diffusers/HF directories and single files."""
    raw = cfg.get(slot.key)
    if not raw:
        add("error", slot.key, f"{slot.label} 未填写")
        return
    root = resolve_path(str(raw))
    if not root.exists():
        add("error", slot.key, f"{slot.label} 不存在", root)
        return
    label = slot.label
    if root.is_file():
        if _try_qtip_transformer_header(
            family="moss_image",
            display_tag="MOSS",
            log_tag="MOSS-Image",
            root=root,
            key=slot.key,
            label=label,
            component=slot.component,
            add=add,
        ):
            return
        if slot.component == "text_encoder":
            from library.models.moss_image.cache_policy import is_comfy_w4a8

            try:
                if is_comfy_w4a8(root):
                    label = f"{label} ComfyUI Qwen3.5 W4A8"
            except (OSError, ValueError) as exc:
                add("error", slot.key, str(exc), root)
                return
        add("ok", slot.key, f"{label} 单文件存在", root)
    elif root.is_dir():
        component_dir = root / slot.component
        path = component_dir if component_dir.is_dir() else root
        if not (path / "config.json").is_file() and not dir_has_weights(path):
            add("error", slot.key, f"{label} 目录缺少 config.json 或权重文件", root)
            return
        add("ok", slot.key, f"{label} MOSS 组件存在", path)
    else:
        add("error", slot.key, f"{label} 既不是文件也不是目录", root)
        return

    if slot.component != "text_encoder":
        return
    from library.models.moss_image.cache_policy import resolve_tokenizer_path

    try:
        tokenizer = Path(resolve_tokenizer_path(str(root)))
    except FileNotFoundError:
        tokenizer = (root.parent if root.is_file() else root) / "tokenizer"
    if not _tokenizer_files_present(tokenizer):
        add(
            "error",
            "moss_image_tokenizer",
            "MOSS Qwen3.5 缺少分词器，请检查相邻 tokenizer 目录或 ComfyUI/comfy/text_encoders/qwen35_tokenizer",
            tokenizer,
        )
    else:
        add("ok", "moss_image_tokenizer", "MOSS tokenizer 资源存在", tokenizer)


_SLOT_VALIDATORS = {
    "generic": _check_generic_slot,
    "z_image": _check_z_image_slot,
    "moss_image": _check_moss_image_slot,
}


def run_model_component_preflight(
    family: str,
    cfg: dict,
    *,
    add: AddCheck,
    resolve_path: ResolvePath,
    dir_has_weights: DirHasWeights,
) -> None:
    """Exhaustively dispatch declarative component preflight checks for ``family``."""
    spec = dispatch_model_family(
        family,
        operation="model component preflight",
        handlers=MODEL_COMPONENT_PREFLIGHT_SPECS,
    )
    validator = _SLOT_VALIDATORS[spec.validator_kind]
    for slot in spec.components:
        validator(
            cfg,
            slot,
            add=add,
            resolve_path=resolve_path,
            dir_has_weights=dir_has_weights,
        )
