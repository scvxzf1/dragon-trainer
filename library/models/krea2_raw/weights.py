# Krea-2-Raw 权重加载
#
# 路径 B（裸移植 mmdit.py）：本地权重是 mmdit.py 原生命名
# （blocks.N.attn.wq 等），非 diffusers 命名。load_state_dict(strict=True,
# assign=True) 直接吃，无需 key 重映射、无需 qkv/kv/adaln fuse。
#
# 详见 docs/findings/krea2_raw_migration_stage0_findings.md §R4/R8。

from __future__ import annotations

import logging
import os
from typing import Optional, Union

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import load_file

from library.env import resolve_under_home
from library.log import setup_logging
from library.models.krea2_raw.dit import SingleMMDiTConfig, SingleStreamDiT
from library.models.krea2_raw.native_precision import _reject_hip_fp8
from library.models.component_loader_utils import (
    is_quant_aux_key,
    validate_loaded_state_dict,
)

setup_logging()
logger = logging.getLogger(__name__)


def load_krea2_dit(
    dit_path: Union[str, os.PathLike],
    device: Union[str, torch.device] = "cpu",
    dtype: Optional[torch.dtype] = None,
    config: Optional[SingleMMDiTConfig] = None,
    eval: bool = True,
    nf4: bool = False,
    nf4_path: Optional[Union[str, os.PathLike]] = None,
    composable_int8_fast_load: Optional[object] = None,
) -> SingleStreamDiT:
    """加载 Krea-2-Raw BF16、NF4 overlay 或自包含 NF4 v2 权重。

    Args:
        dit_path: BF16 底模或自包含 NF4 v2 路径。
        device: 最终放置设备。权重在 CPU 上 strict 加载后再 to(device)。
        dtype: 目标 dtype；None 表示保持文件原 dtype。NF4 路径强制 bf16。
        config: 可选 config 覆盖；默认用 SingleMMDiTConfig.krea2_raw()。
        eval: 是否调用 model.eval()。
        nf4: 是否把所有 nn.Linear 在线量化为 bnb Linear4bit(nf4)。开启后
            13B DiT 权重显存 25.6GB->6.6GB (4x 压缩), 适配 24GB 4090 训练.
            量化在 strict 加载后、.to(device) 时由 Params4bit.to() 触发.
            三层验证见 library/models/krea2_raw/quantize.py 模块头注.
        nf4_path: 预量化 NF4 权重路径。v1 是 BF16 overlay；v2 自包含并
            忽略 ``dit_path`` 的 BF16 payload。``dit_path`` 自身指向 v2 时也会自动识别。

    Returns:
        SingleStreamDiT 模型（权重已加载，可选 NF4 量化）。
    """
    _reject_hip_fp8(dtype, source="DiT target dtype")
    if config is None:
        config = SingleMMDiTConfig.krea2_raw()

    from library.models.krea2_raw.quantize import (
        NF4_FORMAT_VERSION,
        _require_bitsandbytes,
        inspect_nf4_checkpoint,
    )

    dit_path = str(resolve_under_home(dit_path))
    resolved_nf4_path = (
        str(resolve_under_home(nf4_path)) if nf4_path is not None else None
    )
    if resolved_nf4_path and not os.path.exists(resolved_nf4_path):
        raise FileNotFoundError(f"NF4 权重不存在: {resolved_nf4_path}")

    from library.quantization.format import inspect_mixed_nf4
    from library.quantization.qtip_format import inspect_qtip_checkpoint

    is_st_file = os.path.isfile(dit_path) and os.path.splitext(dit_path)[1].lower() not in {".pt", ".pth", ".bin", ".ckpt"}
    if is_st_file and inspect_mixed_nf4(dit_path, family="krea2_raw") is not None:
        if nf4 or resolved_nf4_path:
            raise ValueError("Mixed NF4 cannot be combined with online NF4 or nf4_path")
        mixed_dtype = torch.bfloat16 if dtype is None else dtype
        if mixed_dtype != torch.bfloat16:
            raise ValueError("Mixed NF4 requires BF16 compute")
        _require_bitsandbytes()
        from library.quantization.mixed_nf4 import load_mixed_nf4_into

        with torch.device("meta"):
            model = SingleStreamDiT(config)
        load_mixed_nf4_into(model, dit_path, family="krea2_raw",
                            dtype=mixed_dtype, device=device)
        if eval:
            model.eval()
        return model

    if is_st_file and inspect_qtip_checkpoint(dit_path, family="krea2_raw") is not None:
        from library.quantization.qtip_checkpoint import load_qtip_into

        if nf4 or resolved_nf4_path:
            raise ValueError("QTIP 1MAD checkpoint cannot be combined with online NF4 or nf4_path")
        qtip_dtype = torch.bfloat16 if dtype is None else dtype
        if qtip_dtype != torch.bfloat16:
            raise ValueError("QTIP 1MAD checkpoint requires BF16 compute")
        with torch.device("meta"):
            model = SingleStreamDiT(config)
        load_qtip_into(model, dit_path, family="krea2_raw", dtype=qtip_dtype, device=device)
        if eval:
            model.eval()
        return model

    nf4_info = (
        inspect_nf4_checkpoint(resolved_nf4_path) if resolved_nf4_path else None
    )
    if nf4_info is not None and not nf4_info.is_nf4:
        raise ValueError(f"nf4_path 不是 Krea-2 NF4 checkpoint: {resolved_nf4_path}")

    dit_info = None
    if is_st_file:
        dit_info = inspect_nf4_checkpoint(dit_path)
    elif not os.path.exists(dit_path) and not (nf4_info and nf4_info.self_contained):
        raise FileNotFoundError(f"Krea-2 DiT 权重不存在: {dit_path}")

    self_contained_path = None
    if nf4_info and nf4_info.self_contained:
        self_contained_path = resolved_nf4_path
    elif dit_info and dit_info.self_contained:
        self_contained_path = dit_path

    if (
        not self_contained_path
        and dit_info
        and dit_info.is_nf4
        and not dit_info.self_contained
    ):
        raise ValueError(
            f"{dit_path} 是 NF4 v1 overlay，不能单独作为底模；"
            "请通过 nf4_path 配合 BF16 底模，或升级为自包含 NF4 v2"
        )

    # NF4 量化要求 bf16 输入权重 (Params4bit 喂 bf16). 与 ConvRot 不同, NF4
    # 不接受 fp16 compute_dtype 训练路径, 这里强制对齐.
    if nf4 or self_contained_path or resolved_nf4_path:
        if dtype is not None and dtype != torch.bfloat16:
            raise ValueError(
                f"NF4 量化要求 dtype=bfloat16, got dtype={dtype}. "
                f"NF4 compute_dtype 固定 bf16 (见 quantize.py COMPUTE_DTYPE)."
            )
        _require_bitsandbytes()

    # init_empty_weights 避免 __init__ 期间实例化全部权重，节省加载峰值内存。
    # 与 anima load_anima_model 同构（见 library/anima/weights.py:177）。
    with init_empty_weights():
        model = SingleStreamDiT(config)
        if dtype is not None:
            model = model.to(dtype)

    if self_contained_path:
        from library.models.krea2_raw.quantize import load_nf4_dit_into

        logger.info(
            "Loading self-contained Krea-2 NF4 v%d from %s, dtype=%s",
            NF4_FORMAT_VERSION,
            self_contained_path,
            dtype,
        )
        load_nf4_dit_into(
            model,
            self_contained_path,
            torch.device("cpu"),
            require_self_contained=True,
        )
        if dtype is not None:
            model = model.to(dtype)
        model = model.to(device)
        if eval:
            model.eval()
        return model

    # Krea-2 权重支持单文件或 HF/Diffusers 目录加载，容忍多余元数据/量化辅助键。
    fast_plan = composable_int8_fast_load if (not nf4 and not resolved_nf4_path) else None
    fast_loaded = False
    if fast_plan is not None:
        from library.quantization.composable_int8._fast_load import (
            load_non_cached_state_dict,
            mark_fast_loaded_linears,
        )

        non_cached = load_non_cached_state_dict(
            fast_plan,
            prefixes=("model.diffusion_model.", "transformer."),
        )
        if non_cached is not None:
            for k, v in non_cached.items():
                _reject_hip_fp8(getattr(v, "dtype", None), source=f"DiT tensor {k!r}")
            if not (set(model.state_dict()) & set(non_cached)):
                raise ValueError(f"Krea-2 DiT checkpoint matched 0 parameters: {dit_path}")
            validate_loaded_state_dict(model, non_cached, None, component="Krea-2 DiT", path=dit_path)
            info = model.load_state_dict(non_cached, strict=False, assign=True)
            validate_loaded_state_dict(
                model, non_cached, info, component="Krea-2 DiT", path=dit_path,
                allowed_missing_fn=lambda key: (
                    key in fast_plan.skip_weight_keys
                    or key.endswith(("rope.bands", "inv_freq", "original_inv_freq"))
                ),
                allowed_unexpected_fn=is_quant_aux_key,
            )
            mark_fast_loaded_linears(model, fast_plan)
            fast_loaded = True
            logger.info(
                "Fast-loaded Krea-2 DiT (%d non-cached keys, skipped %d cached weights) from %s",
                len(non_cached),
                len(fast_plan.skip_weight_keys),
                dit_path,
            )

    if not fast_loaded:
        logger.info(f"Loading Krea-2 DiT from {dit_path}, dtype={dtype}, nf4={nf4}")
        from library.models.component_loader_utils import load_state_dict_from_path

        raw_sd = load_state_dict_from_path(dit_path, component="transformer", device="cpu")
        state_dict = {}
        for k, v in raw_sd.items():
            _reject_hip_fp8(getattr(v, "dtype", None), source=f"DiT tensor {k!r}")
            for prefix in ("model.diffusion_model.", "transformer."):
                if k.startswith(prefix):
                    k = k[len(prefix):]
                    break
            state_dict[k] = v

        if not (set(model.state_dict()) & set(state_dict)):
            raise ValueError(f"Krea-2 DiT checkpoint matched 0 parameters: {dit_path}")
        validate_loaded_state_dict(model, state_dict, None, component="Krea-2 DiT", path=dit_path)
        info = model.load_state_dict(state_dict, strict=False, assign=True)
        validate_loaded_state_dict(
            model, state_dict, info, component="Krea-2 DiT", path=dit_path,
            allowed_missing_fn=lambda key: key.endswith(("rope.bands", "inv_freq", "original_inv_freq")),
            allowed_unexpected_fn=is_quant_aux_key,
        )
        logger.info(
            f"Loaded Krea-2 DiT ({len(state_dict)} keys) from {dit_path}"
        )

    if dtype is not None:
        model = model.to(dtype)

    if resolved_nf4_path:
        # 磁盘 NF4: 从 save_nf4_dit 产物加载, 跳过在线量化. bf16 strict 加载
        # 后替换 Linear 为 Linear4bit (空壳) + from_prequantized 重建. 小卡
        # (3080 等) 可直接加载 6.6GB NF4, 无需在线量化要的 26GB bf16 在 GPU.
        from library.models.krea2_raw.quantize import load_nf4_dit_into

        load_nf4_dit_into(model, resolved_nf4_path, torch.device("cpu"))
        model = model.to(device)
    elif nf4:
        # NF4: strict 加载后 (bf16 在 CPU) 替换所有 nn.Linear 为 Linear4bit,
        # 再 .to(device) 触发 Params4bit 量化. 量化逻辑收口在 quantize.py
        # (反上帝守则: weights.py 保持加载器本色, 不内联量化替换).
        from library.models.krea2_raw.quantize import quantize_dit_to_nf4

        quantize_dit_to_nf4(model, torch.device(device))
    else:
        model = model.to(device)
    if eval:
        model.eval()

    return model


def load_vae(
    vae_path: Union[str, os.PathLike],
    input_channels: int = 3,
    device: Union[str, torch.device] = "cpu",
    disable_mmap: bool = False,
    spatial_chunk_size: Optional[int] = None,
    disable_cache: bool = False,
    dtype: Optional[torch.dtype] = None,
    eval: bool = True,
):
    """加载 Krea-2 VAE——直接复用 anima 的 AutoencoderKLQwenImage 加载器。

    R2 已验证：Krea-2 VAE 与 anima 是同一个 AutoencoderKLQwenImage，
    latents_mean/std 逐元素一致，encode/decode 严格互逆（PSNR 37-41 dB）。
    详见 docs/findings/krea2_raw_migration_stage0_findings.md §R2。
    """
    from library.models.qwen_vae import load_vae as _load_vae

    return _load_vae(
        vae_path=str(resolve_under_home(vae_path)),
        input_channels=input_channels,
        device=device,
        disable_mmap=disable_mmap,
        spatial_chunk_size=spatial_chunk_size,
        disable_cache=disable_cache,
        dtype=dtype,
        eval=eval,
    )


def inspect_dit_keys(dit_path: Union[str, os.PathLike]) -> dict:
    """读取 DiT 单文件的 key 清单和 shape（调试/核验用）。"""
    dit_path = str(resolve_under_home(dit_path))
    keys: list[str] = []
    shapes: dict[str, torch.Size] = {}
    with safe_open(dit_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            keys.append(k)
            shapes[k] = tuple(f.get_tensor(k).shape)
    return {"keys": sorted(keys), "shapes": shapes, "count": len(keys)}


def inspect_dit_config(
    dit_path: Union[str, os.PathLike],
) -> dict[str, int]:
    """从权重 shape 反推 Krea-2 DiT config（核验用）。

    返回的 dict 可与 SingleMMDiTConfig.krea2_raw() 对照。
    """
    info = inspect_dit_keys(dit_path)
    sh = info["shapes"]

    def _shape(k: str) -> tuple[int, ...]:
        return tuple(int(x) for x in sh[k])

    # first.weight: (features, channels*patch**2)
    fw = _shape("first.weight")
    features = fw[0]
    patch_sq_channels = fw[1]
    # tmlp.0.weight: (features, tdim)
    tdim = _shape("tmlp.0.weight")[1]
    # txtmlp.1.weight: (features, txtdim)
    txtdim = _shape("txtmlp.1.weight")[1]
    # blocks.0.attn.wq.weight: (features, features) -> heads = features/headdim
    # blocks.0.attn.wk.weight: (kvheads*headdim, features) -> kvheads
    wq = _shape("blocks.0.attn.wq.weight")
    wk = _shape("blocks.0.attn.wk.weight")
    headdim = wq[0] // (wq[1] // wq[0]) if False else None  # placeholder
    # 直接：wq 输出 = heads*headdim = features，headdim = wq[1]//heads
    # 但更稳：wq shape (features, features) 且 heads*headdim=features；
    # wk shape (kvheads*headdim, features)，所以 headdim = wk[0]//kvheads。
    # 已知 Krea-2 headdim=128，反推 heads/kvheads：
    headdim = 128
    heads = wq[0] // headdim
    kvheads = wk[0] // headdim
    # mlp.up.weight: (mlpdim, features) -> multiplier = mlpdim / (2*features/3)
    mlpdim = _shape("blocks.0.mlp.up.weight")[0]
    multiplier = round(mlpdim / (2 * features / 3))
    # blocks 层数
    block_ids = {
        int(k.split(".")[1])
        for k in info["keys"]
        if k.startswith("blocks.") and k.split(".")[1].isdigit()
    }
    layers = len(block_ids)
    # tproj.1.weight: (features*6, features)
    assert _shape("tproj.1.weight") == (features * 6, features)
    # txtfusion.projector.weight: (1, txtlayers)
    txtlayers = _shape("txtfusion.projector.weight")[1]
    # channels/patch
    # patch_sq_channels = channels * patch**2；已知 patch=2 -> channels = patch_sq_channels/4
    patch = 2
    channels = patch_sq_channels // (patch**2)
    return {
        "features": features,
        "tdim": tdim,
        "txtdim": txtdim,
        "heads": heads,
        "kvheads": kvheads,
        "headdim": headdim,
        "multiplier": multiplier,
        "layers": layers,
        "patch": patch,
        "channels": channels,
        "txtlayers": txtlayers,
    }
