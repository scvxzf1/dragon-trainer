# Krea-2-Raw 文本链路 (阶段 1)
#
# Qwen3-VL-4B-Instruct 文本编码 + 12 层 MFA + caching。
#
# 与 anima (library/anima/strategy.py) 的关键差异 (R1 定论见
# docs/findings/krea2_raw_migration_stage0_findings.md §R1):
#   - anima 用 Qwen3 纯文本 LLM + LLM Adapter 桥到 T5 space, padding 位
#     "zero 作 cross-attn sink" (strategy.py:137 [~mask]=0 + models.py:2736)。
#   - Krea-2 用 Qwen3-VL-4B 直接, hidden_dim=2560 = DiT txtdim, 无需 adapter。
#     padding 用 attention mask 屏蔽 (DiT 内部不二次置零)。
#   - anima max-pad 到 512; Krea-2 ChatML 模板 pad 到 541 (512+34-5) + cat suffix。
#
# encoder.py 核实 (krea-ai/krea-2 commit db3984f, 见阶段1 子代理核实):
#   - Qwen3VLForConditionalGeneration.from_pretrained("Qwen/Qwen3-VL-4B-Instruct")
#   - select_layers=(2,5,8,11,14,17,20,23,26,29,32,35), stack dim=2
#   - prompt_template_encode_start_idx=34 (切掉 system prompt 前 34 token)
#   - max_length=512, padding 长度 = 512+34-5 = 541 (suffix_start_idx=5)
#   - system prompt 固定 "Describe the image...", suffix "<|im_end|>\n<|im_start|>assistant\n"
#   - MFA projector (Linear(12,1)) 和 2560→6144 投影都在 DiT 的 txtfusion/txtmlp, encoder 零可训练参数
#
# 单文件 safetensors 加载 (同 anima load_qwen3_text_encoder 模式):
# bundled config 目录 library/models/krea2_raw/configs/qwen3vl_4b/ + 单 safetensors。

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, List, Optional, Union

import torch

from library.strategies import (
    TextEncodingStrategy,
    TokenizeStrategy,
)
from library.strategies.text_cache import FamilySafetensorsTextCacheStrategy
from library.io.cache import resolve_cache_path
from library.models.family_registry import (
    get_model_family_spec,
)
from library.log import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


# ---- 常量 (核实自 krea-ai/krea-2 encoder.py) ----

KREA2_TE_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
KREA2_TE_BUNDLED_CONFIG_DIR = str(
    Path(__file__).resolve().parent / "configs" / "qwen3vl_4b"
)

KREA2_SELECT_LAYERS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
KREA2_NUM_TXT_LAYERS = len(KREA2_SELECT_LAYERS)  # 12
KREA2_PREFIX_IDX = (
    34  # prompt_template_encode_start_idx: 切掉 system prompt 前 34 token
)
KREA2_SUFFIX_START_IDX = 5  # prompt_template_encode_suffix_start_idx (padding 公式用)
KREA2_MAX_LENGTH = 512  # user prompt 正文 max_length
# padding 长度 = max_length + prefix_idx - suffix_start_idx = 512+34-5 = 541
KREA2_PAD_LENGTH = KREA2_MAX_LENGTH + KREA2_PREFIX_IDX - KREA2_SUFFIX_START_IDX

KREA2_PROMPT_PREFIX = (
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:"
    "<|im_end|>\n<|im_start|>user\n"
)
KREA2_PROMPT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

KREA2_TEXT_ENCODER_OUTPUTS_CACHE_SUFFIX = get_model_family_spec(
    "krea2_raw"
).text_cache.suffix
KREA2_CACHE_DTYPE = torch.bfloat16

_IN_MEMORY_VARIANTS_KEY = "__krea2_caption_variants__"


def _observe_cache_cast(name: str, source: torch.Tensor, stored: torch.Tensor) -> None:
    """Count non-finite Krea-2 cache tensors without touching the values.

    Krea-2 stores Qwen3-VL hidden states after a cast to ``KREA2_CACHE_DTYPE``; a value
    that is finite before the cast but overflows the narrower dtype is a *cast overflow*
    and must be distinguishable from a NaN/Inf the encoder already produced. Observation
    only: the cast, the dtype and the cache bytes are unchanged.
    """
    from library.training import numerical_observation

    stored_summary = numerical_observation.summarise(stored)
    if not stored_summary["nonfinite"]:
        return
    source_summary = numerical_observation.summarise(source)
    common = {
        "elements": stored_summary["elements"],
        "before_dtype": source.dtype,
        "after_dtype": KREA2_CACHE_DTYPE,
        "shape": tuple(stored.shape),
        "identity": f"krea2_te.{name}",
    }
    site = f"krea2_raw.strategy.{name}"
    if source_summary["nan"]:
        numerical_observation.record(
            site, numerical_observation.KIND_SOURCE_NAN,
            nonfinite=source_summary["nan"], **common,
        )
    if source_summary["inf"]:
        numerical_observation.record(
            site, numerical_observation.KIND_SOURCE_INF,
            nonfinite=source_summary["inf"], **common,
        )
    introduced = stored_summary["nonfinite"] - source_summary["nonfinite"]
    if introduced > 0:
        numerical_observation.record(
            site, numerical_observation.KIND_CAST_OVERFLOW,
            nonfinite=introduced, detail="finite before the storage cast", **common,
        )


class Krea2TokenizeStrategy(TokenizeStrategy):
    """Qwen3-VL ChatML tokenize (prompt pad 到 541 + cat suffix, 不裁剪)."""

    def __init__(
        self,
        max_length: int = KREA2_MAX_LENGTH,
        tokenizer_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.max_length = max_length
        self.pad_length = max_length + KREA2_PREFIX_IDX - KREA2_SUFFIX_START_IDX
        config_dir = tokenizer_path or KREA2_TE_BUNDLED_CONFIG_DIR
        from transformers import AutoTokenizer

        logger.info(f"load Krea-2 tokenizer from {config_dir}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            config_dir, local_files_only=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def tokenize(self, text: Union[str, List[str]]) -> List[torch.Tensor]:
        if isinstance(text, str):
            text = [text]
        # ChatML: system prefix + user prompt, 一起 tokenize + pad 到 pad_length
        full = [KREA2_PROMPT_PREFIX + t for t in text]
        inputs = self.tokenizer(
            full,
            truncation=True,
            padding="max_length",
            max_length=self.pad_length,
            return_tensors="pt",
        )
        # suffix 单独 tokenize (不 pad), cat 到右侧
        suffix_inputs = self.tokenizer(
            [KREA2_PROMPT_SUFFIX] * len(text),
            add_special_tokens=False,
            return_tensors="pt",
        )
        input_ids = torch.cat([inputs["input_ids"], suffix_inputs["input_ids"]], dim=1)
        attn_mask = torch.cat(
            [inputs["attention_mask"], suffix_inputs["attention_mask"]], dim=1
        )
        return [input_ids, attn_mask]

    def tokenize_with_weights(self, text: Union[str, List[str]]) -> tuple:
        # Krea-2 首日不支持 weighted prompt (无 T5 weighted tokenize). 直走 tokenize.
        tokens = self.tokenize(text)
        weights = [torch.ones_like(tokens[0], dtype=torch.float32)]
        return tokens, weights


class Krea2TextEncodingStrategy(TextEncodingStrategy):
    """Qwen3-VL forward + 12 层 stack dim=2 + 切 prefix, 返回 (hiddens, mask)."""

    def encode_tokens(
        self,
        tokenize_strategy: TokenizeStrategy,
        models: List[Any],
        tokens: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        qwen = models[0]  # Qwen3VLForConditionalGeneration, eval + frozen
        input_ids, attn_mask = tokens[0], tokens[1]
        device = next(qwen.parameters()).device
        input_ids = input_ids.to(device)
        attn_mask = attn_mask.to(device)

        with torch.no_grad():
            states = qwen(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
            )
        # hidden_states tuple 长 37 (embedding + 36 层); 选 12 层 stack dim=2
        hiddens = torch.stack(
            [states.hidden_states[i] for i in KREA2_SELECT_LAYERS], dim=2
        )
        # 切掉 system prompt 前 34 token
        hiddens = hiddens[:, KREA2_PREFIX_IDX:]
        mask = attn_mask[:, KREA2_PREFIX_IDX:].bool()
        # 注: 不二次置零 padding (R1 定论: Krea-2 用 mask 屏蔽, 非 anima zero-sink)
        return [hiddens, mask]

    def apply_caption_dropout_inplace(
        self,
        caption_dropout_rates: torch.Tensor,
        *,
        hiddens: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        """Drop complete Krea text conditions per sample on the model device."""
        rates = caption_dropout_rates.to(hiddens.device, non_blocking=True).reshape(-1)
        if rates.numel() != hiddens.shape[0]:
            raise ValueError(
                "caption dropout rate batch does not match Krea text batch: "
                f"{rates.numel()} != {hiddens.shape[0]}"
            )
        drop_mask = torch.rand(rates.shape[0], device=hiddens.device) < rates
        hiddens[drop_mask] = 0
        mask[drop_mask] = False


class Krea2TextEncoderOutputsCachingStrategy(FamilySafetensorsTextCacheStrategy):
    """{stem}_krea2_te.safetensors caching (suffix 隔离, 不污染 _anima_te)."""

    MODEL_FAMILY = "krea2_raw"
    CACHE_LABEL = "Krea"
    EXPECTED_HIDDEN_RANK = 3

    def get_outputs_npz_path(
        self,
        image_abs_path: str,
        cache_dir: Optional[str] = None,
        image_dir: Optional[str] = None,
    ) -> str:
        return resolve_cache_path(
            image_abs_path,
            KREA2_TEXT_ENCODER_OUTPUTS_CACHE_SUFFIX,
            cache_dir=cache_dir,
            image_dir=image_dir,
        )

    def _observe_cached_hidden(self, source: torch.Tensor, stored: torch.Tensor) -> None:
        _observe_cache_cast("hiddens", source, stored)


def load_krea2_text_encoder(
    te_path: str,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
) -> tuple:
    """加载 Qwen3-VL-4B (单 safetensors 或本地 HF/预量化目录).

    返回 (model, tokenizer).
    """
    import transformers
    from transformers import AutoTokenizer

    from library.models.component_loader_utils import (
        hf_pretrained_load_kwargs,
        is_quant_aux_key,
        load_state_dict_from_path,
        place_loaded_module,
        resolve_hf_component_dir,
        validate_loaded_state_dict,
    )

    te_path = str(te_path)
    logger.info(f"Loading Krea-2 Qwen3-VL text encoder from {te_path}")

    component_dir = resolve_hf_component_dir(te_path, "text_encoder")
    if component_dir is not None:
        load_kwargs = hf_pretrained_load_kwargs(
            component_dir,
            dtype=dtype,
            device=device,
            component="text_encoder",
            dtype_kwarg="torch_dtype",
            low_cpu_mem_usage=True,
        )
        try:
            model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(
                str(component_dir), **load_kwargs
            )
        except (ValueError, KeyError):
            model = transformers.AutoModel.from_pretrained(
                str(component_dir), **load_kwargs
            )
        model.config.use_cache = False
        model = place_loaded_module(model, device=device, dtype=dtype).eval().requires_grad_(False)
        root = Path(te_path).expanduser()
        tokenizer_dir = next(
            (
                str(candidate)
                for candidate in (root / "tokenizer", component_dir, root, root.parent / "tokenizer")
                if (candidate / "tokenizer_config.json").is_file()
            ),
            KREA2_TE_BUNDLED_CONFIG_DIR,
        )
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        logger.info(
            f"Loaded Krea-2 text encoder dir {component_dir}. Parameters: {sum(p.numel() for p in model.parameters()):,}"
        )
        return model, tokenizer

    config = transformers.Qwen3VLConfig.from_pretrained(
        KREA2_TE_BUNDLED_CONFIG_DIR, local_files_only=True
    )
    from accelerate import init_empty_weights

    # Avoid materializing ~17.75 GiB of random FP32 weights on CPU before
    # overwriting them with the BF16 checkpoint.
    with init_empty_weights(include_buffers=False):
        model = transformers.Qwen3VLForConditionalGeneration(config)

    state_dict = load_state_dict_from_path(te_path, device="cpu")
    # 单文件权重 key 形如 "model.language_model.*", "model.visual.*";
    # Qwen3VLForConditionalGeneration 的 state_dict key 形如 "model.language_model.*"
    # ( transformers 会给顶层 model. 前缀 ). 去掉可能的 "model." 重复或保留.
    new_sd = {}
    for k, v in state_dict.items():
        # transformers Qwen3VLForConditionalGeneration 期望 "model." 前缀
        if k.startswith("model."):
            new_sd[k] = v
        else:
            new_sd[f"model.{k}"] = v
    if not any(
        name.startswith("model.language_model.layers.") and name in new_sd
        for name, _ in model.named_parameters()
    ):
        raise ValueError(
            f"No Qwen3-VL language backbone layer parameters matched in {te_path}; "
            "expected keys under model.language_model.layers."
        )

    validate_loaded_state_dict(model, new_sd, None, component="Krea-2 text encoder", path=te_path)
    info = model.load_state_dict(new_sd, strict=False, assign=True)
    validate_loaded_state_dict(
        model, new_sd, info, component="Krea-2 text encoder", path=te_path,
        allowed_missing_fn=lambda key: key.startswith("model.visual.") or key.endswith((
            "rotary_emb.inv_freq", "original_inv_freq", "inv_freq", "lm_head.weight",
        )),
        allowed_unexpected_fn=lambda key: (
            key.startswith("model.visual.")
            or key.endswith(("rotary_emb.inv_freq", "original_inv_freq", "inv_freq", "lm_head.weight"))
            or is_quant_aux_key(key)
        ),
    )

    if hasattr(model, "tie_weights"):
        model.tie_weights()
    for name, param in list(model.named_parameters()):
        if param.is_meta:
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(
                parent,
                attr,
                torch.nn.Parameter(
                    torch.zeros(param.shape, dtype=dtype, device=device),
                    requires_grad=False,
                ),
            )
    for name, buf in list(model.named_buffers()):
        if buf.is_meta:
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            parent.register_buffer(
                attr,
                torch.zeros(buf.shape, dtype=buf.dtype, device=device),
            )

    model.config.use_cache = False
    model = model.to(device, dtype=dtype).eval().requires_grad_(False)

    tokenizer = AutoTokenizer.from_pretrained(
        KREA2_TE_BUNDLED_CONFIG_DIR, local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info(
        f"Loaded Krea-2 Qwen3-VL. Parameters: {sum(p.numel() for p in model.parameters()):,}"
    )
    return model, tokenizer


def load_safetensors(path: str, device: str = "cpu") -> dict:
    """单文件 safetensors 加载 (CPU, 不占 GPU)."""
    from safetensors.torch import load_file

    return load_file(path, device=device)
