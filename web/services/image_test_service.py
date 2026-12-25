"""Lightweight image-test subprocess management for WebUI."""

from __future__ import annotations

from library.env import anima_home, normalize_model_family, resolve_model_family
from library.models.family_registry import ModelFamilySpec, get_model_family_spec

import asyncio
from collections import deque
from contextlib import suppress
from datetime import datetime
import math
import os
from pathlib import Path
import stat as stat_module
import time
from typing import Any
from urllib.parse import quote, unquote, urlparse

from aiohttp import web

from library.inference.precision import (
    RUNTIME_DTYPE_CHOICES,
    TEXT_ENCODER_DTYPE_CHOICES,
    normalize_runtime_dtype,
    normalize_text_encoder_dtype,
)
from library.inference.selective_lora import (
    enabled_blocks_from_anima_selective_strengths,
    normalize_anima_selective_block_strengths,
    normalize_anima_selective_blocks,
    normalize_anima_selective_preset,
)
from library.inference.request import GenerationRequest
from web.services import config_service, settings_service
from web.services import path_safety
from web.services.image_listing import select_recent_files
from web.services.image_size import probe_image_size
from web.services.preview_service import DEFAULT_INFERENCE_DIR
from web.services.data_cleanup_gate import guard_data_launch
from web.services.gpu_arbiter import get_gpu_arbiter, resolve_env_gpu_indices
from web.services.project_python import resolve_web_python_executable
from web.services.settings_service import display_path, resolve_image_test_save_root

ROOT = anima_home()
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
LORA_WEIGHT_EXTS = {".safetensors", ".pt", ".pth", ".bin", ".ckpt"}
ALLOWED_SAMPLERS = {"euler", "er_sde", "lcm"}
ALLOWED_ATTN_MODES = {"flash", "torch", "mem_efficient", "sageattn", "flex", "xformers", "sdpa"}
ALLOWED_RUNTIME_DTYPES = set(RUNTIME_DTYPE_CHOICES)
ALLOWED_TEXT_ENCODER_DTYPES = set(TEXT_ENCODER_DTYPE_CHOICES)
MAX_LOG_LINES = 80
STOP_TIMEOUT_SECONDS = 5
IMAGE_TEST_MODEL_PATH_LABELS = {
    "pretrained_model_name_or_path": "基础 DiT 模型",
    "qwen3": "Qwen3 文本编码器",
    "vae": "VAE 路径",
}


class ImageTestService:
    def __init__(self, app: web.Application):
        self.app = app
        self.process: asyncio.subprocess.Process | None = None
        self.status: str = "idle"
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.exit_code: int | None = None
        self.error: str = ""
        self.output_dir: Path = _resolve_save_dir(resolve_image_test_save_root())
        self.command: list[str] = []
        self.last_request: dict[str, Any] = {}
        self._logs: deque[str] = deque(maxlen=MAX_LOG_LINES)
        self._monitor_task: asyncio.Task | None = None
        self._launch_lock = asyncio.Lock()
        self._gpu_lease_id: str | None = None
        self._stop_requested = False

    def get_status_snapshot(self) -> dict[str, Any]:
        output_files = _list_output_images(self.output_dir)
        return {
            "ok": self.status != "error",
            "status": self.status,
            "running": self.status == "running",
            "started_at": self.started_at,
            "started_at_text": _format_ts(self.started_at),
            "finished_at": self.finished_at,
            "finished_at_text": _format_ts(self.finished_at),
            "exit_code": self.exit_code,
            "error": self.error,
            "output_dir": display_path(self.output_dir),
            "output_count": len(output_files),
            "output_files": output_files,
            "command": self.command,
            "last_request": self.last_request,
            "logs": list(self._logs),
        }

    def resolve_weight_path(self, value: str) -> dict[str, Any]:
        resolved = _resolve_image_test_weight_path(value, app=self.app)
        return {
            "ok": True,
            "weight_path": str(resolved),
            "name": resolved.name,
            "display_path": display_path(resolved),
        }

    @guard_data_launch
    async def start(self, payload: dict[str, Any]) -> dict[str, Any]:
        from web.services.data_cleanup_gate import is_data_cleanup_active

        async with self._launch_lock:
            if is_data_cleanup_active():
                raise RuntimeError("数据清理正在进行中")
            if self.status == "running" or self._gpu_lease_id is not None:
                raise RuntimeError("已有生图测试任务正在运行")
            training_svc = self.app.get("training_service")
            available_gpus = None
            if training_svc is not None:
                try:
                    available_gpus = await training_svc.list_gpus()
                except Exception as exc:
                    requested_gpu = payload.get("gpu_index")
                    if requested_gpu not in (None, "", "auto", "default"):
                        raise RuntimeError(f"无法探测 GPU，不能校验 gpu_index: {exc}") from exc
                    raise RuntimeError(f"无法探测 GPU，无法启动生图测试: {exc}") from exc

            normalized = _normalize_image_test_request(
                payload,
                app=self.app,
                available_gpus=available_gpus,
            )
            cmd = _build_generation_command(normalized)
            env = _build_generation_env(normalized)
            summary = _request_summary(normalized)
            output_dir = _resolve_save_dir(normalized["save_path"])
            output_dir.mkdir(parents=True, exist_ok=True)
            gpu_indices = (
                frozenset({int(normalized["gpu_index"])})
                if normalized.get("gpu_index") is not None
                else resolve_env_gpu_indices(env)
            )
            arbiter = get_gpu_arbiter(self.app)
            lease = await arbiter.acquire("image_test", output_dir.name or "image_test", gpu_indices)
            self._gpu_lease_id = lease.lease_id
            self.started_at = time.time()
            self.finished_at = None
            self.exit_code = None
            self.error = ""
            self.output_dir = output_dir
            self.command = cmd
            self.last_request = summary
            self._logs.clear()
            self._stop_requested = False
            spawn = None
            try:
                # A cancelled caller must still collect a child created during spawn.
                spawn = asyncio.create_task(
                    asyncio.create_subprocess_exec(
                        *cmd,
                        cwd=str(ROOT),
                        env=env,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.STDOUT,
                    )
                )
                self.process = await asyncio.shield(spawn)
                await arbiter.bind_pid(lease.lease_id, getattr(self.process, "pid", None))
                self.status = "running"
                self._logs.append("生图测试已启动")
                # Install the cleanup handler before publishing the task. Even
                # cancellation in the caller's next statement must reap the child.
                self._monitor_task = asyncio.Task(
                    self._monitor_process(), loop=asyncio.get_running_loop(), eager_start=True,
                )
            except BaseException:
                await asyncio.shield(self._fail_process("生图测试启动失败", spawn))
                raise
            return self.get_status_snapshot()

    async def stop(self) -> dict[str, Any]:
        if self.status != "running" or self.process is None:
            raise RuntimeError("当前没有运行中的生图测试任务")
        self._stop_requested = True
        self._logs.append("正在停止生图测试任务…")
        monitor = self._monitor_task
        await asyncio.shield(_terminate_process(self.process))
        if monitor is not None:
            await asyncio.shield(monitor)
        return self.get_status_snapshot()

    async def shutdown(self) -> None:
        async with self._launch_lock:
            if self.process is not None:
                self._stop_requested = True
                with suppress(ProcessLookupError):
                    self.process.kill()
                await self.process.wait()
            if self._monitor_task is not None:
                await self._monitor_task
            if self._gpu_lease_id:
                await self._release_process()

    async def _fail_process(self, message: str, spawn: asyncio.Task | None = None) -> None:
        if spawn is not None and self.process is None:
            with suppress(Exception, asyncio.CancelledError):
                self.process = await spawn
        if self.process is not None:
            self.exit_code = await _terminate_process(self.process, drain_stdout=True)
        self.status = "error"
        self.finished_at = time.time()
        self.error = message
        self._logs.append(message)
        await self._release_process()

    async def _release_process(self) -> None:
        if self._gpu_lease_id:
            await get_gpu_arbiter(self.app).release(self._gpu_lease_id)
            self._gpu_lease_id = None
        self.process = None
        self._monitor_task = None
        self._stop_requested = False

    async def _monitor_process(self) -> None:
        assert self.process is not None
        try:
            # Start reading after start() has recorded the monitor reference.
            await asyncio.sleep(0)
            stdout = self.process.stdout
            if stdout is not None:
                while True:
                    line = await stdout.readline()
                    if not line:
                        break
                    text = line.decode("utf-8", errors="replace").strip()
                    if text:
                        self._logs.append(text)
            code = await self.process.wait()
        except asyncio.CancelledError:
            await asyncio.shield(self._fail_process("生图测试监控已中断"))
            raise
        except Exception:
            await asyncio.shield(self._fail_process("生图测试监控失败"))
        else:
            self.exit_code = code
            self.finished_at = time.time()
            if self._stop_requested:
                self.status = "canceled"
                self.error = ""
            elif code == 0:
                self.status = "done"
                self.error = ""
                self._logs.append("生图测试已完成")
            else:
                self.status = "error"
                self.error = f"生图测试异常退出 (code={code})"
                self._logs.append(self.error)
            await asyncio.shield(self._release_process())


async def _terminate_process(process: asyncio.subprocess.Process, *, drain_stdout: bool = False) -> int:
    async def wait_for_exit() -> int:
        # A paused PIPE (e.g. after an overlong line) can block wait() even
        # after SIGKILL. Only drain when the normal monitor is no longer reading.
        if drain_stdout and isinstance(process.stdout, asyncio.StreamReader):
            with suppress(OSError, ValueError, RuntimeError):
                while await process.stdout.read(65536):
                    pass
        return await process.wait()

    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.terminate()
    try:
        return await asyncio.wait_for(wait_for_exit(), timeout=STOP_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        with suppress(ProcessLookupError):
            process.kill()
        return await wait_for_exit()


def _normalize_image_test_request(
    payload: dict[str, Any],
    *,
    app: web.Application | None = None,
    available_gpus: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if (
        app is not None
        and available_gpus is None
        and payload.get("gpu_index") not in (None, "", "auto", "default")
    ):
        raise RuntimeError("无法探测 GPU，不能校验 gpu_index：training_service 不可用")
    raw_cfg = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    cfg = _apply_global_model_path_defaults(dict(raw_cfg or {}))
    cfg = _resolve_image_test_model_paths(cfg)

    prompt = str(payload.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("请输入正向提示词")

    model_family = _resolve_image_test_model_family(cfg)
    family_spec = get_model_family_spec(model_family)
    if not family_spec.supported_inference_modes:
        raise ValueError(
            f"{family_spec.display_name} 当前仅接入训练，尚未接入 Web 生图测试"
        )
    sampler = _normalize_choice(payload.get("sampler") or cfg.get("sample_sampler") or "euler", ALLOWED_SAMPLERS, "采样器")
    attn_mode = _normalize_choice(payload.get("attn_mode") or cfg.get("attn_mode") or "flash", ALLOWED_ATTN_MODES, "注意力后端")
    seed = _normalize_optional_int(payload.get("seed"))
    width = _normalize_positive_int(payload.get("width"), default=1024, label="宽度")
    height = _normalize_positive_int(payload.get("height"), default=1024, label="高度")
    infer_steps = _normalize_positive_int(payload.get("infer_steps"), default=28, label="采样步数")
    guidance_scale = _normalize_float(payload.get("guidance_scale"), default=4.0, label="CFG")
    raw_flow_shift = payload.get("flow_shift")
    flow_shift = _normalize_float(
        raw_flow_shift,
        default=family_spec.image_test_flow_shift_default,
        label="Flow Shift",
    )
    lora_multiplier = _normalize_float(payload.get("lora_multiplier"), default=1.0, label="LoRA 强度")
    runtime_dtype = _normalize_runtime_dtype(payload.get("runtime_dtype"), cfg)
    text_encoder_dtype = _normalize_text_encoder_dtype(payload.get("text_encoder_dtype"))
    if sampler not in family_spec.supported_inference_samplers:
        supported = ", ".join(
            "Euler" if value == "euler" else value
            for value in sorted(family_spec.supported_inference_samplers)
        )
        raise ValueError(
            f"{family_spec.display_name} 推理不支持采样器 {sampler!r}；"
            f"当前仅支持 {supported}"
        )
    if family_spec.automatic_flow_shift and not math.isclose(
        flow_shift, family_spec.image_test_flow_shift_default, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError(
            f"{family_spec.display_name} 使用自动 mu shift；请勿设置 Anima Flow Shift"
        )
    weight_path_raw = str(payload.get("weight_path") or "").strip()
    family_options = _normalize_image_test_family_options(
        payload,
        cfg,
        family_spec,
        runtime_dtype=runtime_dtype,
        text_encoder_dtype=text_encoder_dtype,
        width=width,
        height=height,
    )
    if attn_mode not in family_spec.supported_attention_modes:
        raise ValueError(
            f"{family_spec.display_name} 注意力后端不支持 {attn_mode!r}"
        )
    if family_spec.sdpa_aliases_to_torch and attn_mode == "sdpa":
        attn_mode = "torch"
    if (
        attn_mode == "flash"
        and family_spec.flash_runtime_dtypes is not None
        and runtime_dtype not in family_spec.flash_runtime_dtypes
    ):
        dtype_order = ("fp16", "bf16")
        supported_dtypes = " 或 ".join(
            [value for value in dtype_order if value in family_spec.flash_runtime_dtypes]
            + sorted(family_spec.flash_runtime_dtypes - set(dtype_order))
        )
        raise ValueError(
            f"{family_spec.display_name} FlashAttention 仅支持 "
            f"{supported_dtypes} 推理精度"
        )
    device, gpu_index, gpu_label = _normalize_image_test_gpu_selection(
        payload.get("gpu_index"),
        available_gpus=available_gpus,
    )
    weight_path = str(_resolve_image_test_weight_path(weight_path_raw, app=app)) if weight_path_raw else ""
    anima_selective_lora = _normalize_bool(payload.get("anima_selective_lora"))
    anima_selective_preset = normalize_anima_selective_preset(
        payload.get("anima_selective_preset")
    )
    anima_selective_strength = _normalize_float(
        payload.get("anima_selective_strength"),
        default=1.0,
        label="分层倍率",
    )
    anima_selective_block_strengths = (
        normalize_anima_selective_block_strengths(
            payload.get("anima_selective_block_strengths"),
            preset=anima_selective_preset,
        )
        if anima_selective_lora
        else {}
    )
    anima_selective_blocks = (
        enabled_blocks_from_anima_selective_strengths(
            anima_selective_block_strengths,
            preset=anima_selective_preset,
        )
        if anima_selective_lora
        else []
    )
    if anima_selective_lora and not anima_selective_blocks:
        anima_selective_blocks = normalize_anima_selective_blocks(
            payload.get("anima_selective_blocks"),
            preset=anima_selective_preset,
        )
    if anima_selective_lora and not weight_path:
        raise ValueError("启用 LoRA 分层加载时，需要先选择一个 LoRA 权重")
    if anima_selective_lora and not family_spec.supports_anima_selective_lora:
        raise ValueError(
            f"{family_spec.display_name} 暂不支持 Anima LoRA 分层加载"
        )

    dit = str(cfg.get("pretrained_model_name_or_path") or "").strip()
    text_encoder = str(cfg.get("qwen3") or "").strip()
    vae = str(cfg.get("vae") or "").strip()
    if not dit:
        raise ValueError("当前配置缺少基础模型路径")
    if not text_encoder:
        raise ValueError("当前配置缺少 Qwen3 文本编码器路径")
    if not vae:
        raise ValueError("当前配置缺少 VAE 路径")

    return {
        "prompt": prompt,
        "negative_prompt": str(payload.get("negative_prompt") or ""),
        "width": width,
        "height": height,
        "infer_steps": infer_steps,
        "guidance_scale": guidance_scale,
        "flow_shift": flow_shift,
        "sampler": sampler,
        "attn_mode": attn_mode,
        "model_family": model_family,
        "runtime_dtype": runtime_dtype,
        "text_encoder_dtype": text_encoder_dtype,
        "device": device,
        "gpu_index": gpu_index,
        "gpu_label": gpu_label,
        "seed": seed,
        "weight_path": weight_path,
        "lora_multiplier": lora_multiplier,
        "anima_selective_lora": anima_selective_lora,
        "anima_selective_preset": anima_selective_preset,
        "anima_selective_strength": anima_selective_strength,
        "anima_selective_blocks": anima_selective_blocks,
        "anima_selective_block_strengths": anima_selective_block_strengths,
        "save_path": (
            str(payload.get("save_path") or "").strip()
            or resolve_image_test_save_root()
        ),
        "config": cfg,
        **family_options,
    }


def _normalize_image_test_family_options(
    payload: dict[str, Any],
    cfg: dict[str, Any],
    family_spec: ModelFamilySpec,
    *,
    runtime_dtype: str,
    text_encoder_dtype: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    if "qwen_reference" in family_spec.supported_inference_option_groups:
        return _normalize_qwen_image_test_options(
            payload, cfg, family_spec, runtime_dtype=runtime_dtype, width=width, height=height
        )
    if (
        str(payload.get("reference_image") or "").strip()
        or payload.get("reference_images")
        or str(payload.get("qwen_image_2_1_task") or "").strip().lower() == "edit"
    ):
        raise ValueError(f"{family_spec.display_name} 暂不支持参考图编辑推理")
    if family_spec.name == "moss_image":
        return _normalize_moss_image_test_options(
            payload,
            cfg,
            runtime_dtype=runtime_dtype,
            text_encoder_dtype=text_encoder_dtype,
            width=width,
            height=height,
        )
    return {}


def _parse_image_test_references(payload: dict[str, Any]) -> list[str]:
    reference = payload.get("reference_image")
    if reference is not None and not isinstance(reference, str):
        raise ValueError("reference_image 须为参考图路径字符串")
    reference = (reference or "").strip()
    references = payload.get("reference_images", [])
    if reference and references:
        raise ValueError("reference_image 与 reference_images 不能同时设置")
    if not isinstance(references, list) or any(
        not isinstance(path, str) or not path.strip() for path in references
    ):
        raise ValueError("reference_images 须为参考图路径列表，且每项为非空字符串")
    return [reference] if reference else references


def _normalize_qwen_image_test_options(
    payload: dict[str, Any],
    cfg: dict[str, Any],
    family_spec: ModelFamilySpec,
    *,
    runtime_dtype: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    task = _normalize_choice(
        payload.get("qwen_image_2_1_task") or cfg.get("qwen_image_2_1_task") or "t2i",
        {"t2i", "edit"},
        "Qwen Image 2.1 任务",
    )
    references = _parse_image_test_references(payload)
    if runtime_dtype != "bf16":
        raise ValueError("Qwen Image 2.1 生图测试仅支持 bf16 推理精度")
    if width % 32 or height % 32:
        raise ValueError("Qwen Image 2.1 分辨率必须为 32 的倍数")

    options: dict[str, Any] = {"qwen_image_2_1_task": task}
    if task == "t2i":
        if references:
            raise ValueError("Qwen Image 2.1 文生图模式不能携带参考图")
        return options
    if not references:
        raise ValueError("Qwen Image 2.1 Edit 需要 1–4 张参考图")
    if len(references) > family_spec.max_preview_references:
        raise ValueError(f"Qwen Image 2.1 Edit 最多支持 {family_spec.max_preview_references} 张参考图")

    from library.training.preview_spec import read_reference, reference_path

    resolved_references: list[str] = []
    for reference in references:
        path = reference_path(reference)
        image = read_reference(path)
        try:
            resolved_references.append(str(path))
        finally:
            image.close()
    options["reference_images"] = resolved_references
    return options


def _normalize_moss_image_test_options(
    payload: dict[str, Any],
    cfg: dict[str, Any],
    *,
    runtime_dtype: str,
    text_encoder_dtype: str,
    width: int,
    height: int,
) -> dict[str, str]:
    quantization = _normalize_choice(
        payload.get("moss_te_quantization") or cfg.get("moss_te_quantization") or "nf4",
        {"nf4", "bf16", "auto"},
        "MOSS-Image 文本编码器量化",
    )
    if runtime_dtype != "bf16":
        raise ValueError("MOSS-Image 生图测试仅支持 bf16 推理精度")
    effective_text_encoder_dtype = runtime_dtype if text_encoder_dtype == "same" else text_encoder_dtype
    if effective_text_encoder_dtype != "bf16":
        raise ValueError("MOSS-Image 文本编码器仅支持 bf16 计算精度")
    if width % 16 or height % 16:
        raise ValueError("MOSS-Image 分辨率必须为 16 的倍数")
    return {"moss_te_quantization": quantization}


def _resolve_image_test_model_family(cfg: dict[str, Any]) -> str:
    config_family = cfg.get("model_family")
    if str(config_family or "").strip():
        return normalize_model_family(
            config_family, source="image-test config.model_family"
        )
    global_family = settings_service.get_global_settings().get("model_family")
    if str(global_family or "").strip():
        return normalize_model_family(
            global_family, source="image-test global model_family"
        )
    return resolve_model_family()


def _resolve_image_test_model_paths(cfg: dict[str, Any]) -> dict[str, Any]:
    next_cfg = dict(cfg)
    global_settings = _image_test_global_model_settings()
    default_settings = (
        global_settings.get("defaults")
        if isinstance(global_settings.get("defaults"), dict)
        else {}
    )
    for key, label in IMAGE_TEST_MODEL_PATH_LABELS.items():
        resolved = _resolve_image_test_required_model_path(
            key,
            current_value=next_cfg.get(key),
            global_value=global_settings.get(key),
            default_value=default_settings.get(key),
            label=label,
        )
        next_cfg[key] = str(resolved)
    return next_cfg


def _resolve_image_test_required_model_path(
    key: str,
    *,
    current_value: Any,
    global_value: Any,
    default_value: Any,
    label: str,
) -> Path:
    current_raw = str(current_value or "").strip()
    global_raw = str(global_value or "").strip()
    default_raw = str(default_value or "").strip()
    current_path = _resolve_image_test_model_config_path(current_raw)
    global_path = _resolve_image_test_model_config_path(global_raw)
    if (
        global_path is not None
        and global_path.exists()
        and _is_image_test_default_model_path(
            current_raw=current_raw,
            default_raw=default_raw,
        )
    ):
        return global_path.resolve()
    if current_path is not None and current_path.exists():
        return current_path.resolve()
    if global_path is not None and global_path.exists():
        return global_path.resolve()
    if current_raw:
        raise ValueError(
            f"{label} 不存在: {current_raw}。请到“全局设置”或当前配置里填写真实路径。"
        )
    if global_raw:
        raise ValueError(
            f"{label} 不存在: {global_raw}。请到“全局设置”里检查该模型路径。"
        )
    raise ValueError(f"当前配置缺少{label}")


def _resolve_image_test_model_config_path(value: str) -> Path | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return config_service._resolve_project_path(raw)
    except Exception as exc:
        raise ValueError(f"模型路径无法解析: {raw}: {exc}") from exc


def _is_image_test_default_model_path(*, current_raw: str, default_raw: str) -> bool:
    if not current_raw or not default_raw:
        return False
    if current_raw.replace("\\", "/").strip() == default_raw.replace("\\", "/").strip():
        return True
    current_path = _resolve_image_test_model_config_path(current_raw)
    default_path = _resolve_image_test_model_config_path(default_raw)
    if current_path is None or default_path is None:
        return False
    return current_path.resolve() == default_path.resolve()


def _image_test_global_model_settings() -> dict[str, Any]:
    try:
        payload = settings_service.get_global_settings()
    except Exception as exc:
        raise RuntimeError(f"读取生图测试全局模型设置失败: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("生图测试全局模型设置格式无效：必须是对象")
    return payload


def _normalize_image_test_gpu_selection(
    value: Any,
    *,
    available_gpus: list[dict[str, Any]] | None = None,
) -> tuple[str | None, int | None, str]:
    raw = "" if value is None else str(value).strip().lower()
    if not raw or raw in {"auto", "default"}:
        return None, None, "自动"
    try:
        index = int(raw)
    except ValueError as exc:
        raise ValueError("GPU 选择不合法") from exc
    if index < 0:
        raise ValueError("GPU 选择不合法")
    matched = None
    if available_gpus is not None:
        matched = next(
            (
                item
                for item in available_gpus
                if int(item.get("index", -1)) == index
            ),
            None,
        )
        if matched is None:
            raise ValueError(f"当前未检测到 GPU {index}")
    label = str((matched or {}).get("label") or f"GPU {index}")
    return "cuda", index, label


def _resolve_image_test_weight_path(
    value: str,
    *,
    app: web.Application | None = None,
) -> Path:
    clean = _normalize_image_test_weight_value(value)
    if not clean:
        raise ValueError("请填写 LoRA 权重路径")
    if Path(clean).suffix.lower() not in LORA_WEIGHT_EXTS:
        raise ValueError("只支持 .safetensors、.pt、.pth、.bin 或 .ckpt 权重文件")
    if ".." in Path(clean).parts:
        raise ValueError("LoRA 权重路径不允许包含 ..")
    path = Path(clean)
    preferred_dirs = _preferred_image_test_weight_dirs(app)
    search_dirs = _search_image_test_weight_dirs(preferred_dirs)
    allowlist = _image_test_weight_allowlist(preferred_dirs=preferred_dirs, search_dirs=search_dirs)
    if _is_image_test_weight_file_name_only(path):
        resolved = _resolve_image_test_weight_by_name(
            path.name,
            search_dirs=search_dirs,
            preferred_dirs=preferred_dirs,
            enable_fallback_search=app is not None,
        )
    else:
        try:
            resolved = path_safety.resolve_allowed_file(
                clean,
                root=ROOT,
                allowed_dirs=allowlist,
                require_suffix=LORA_WEIGHT_EXTS,
            )
        except ValueError as exc:
            msg = str(exc)
            if ".." in msg:
                raise ValueError("LoRA 权重路径不允许包含 ..") from exc
            if "只支持" in msg:
                raise
            raise ValueError("LoRA 权重路径超出允许范围") from exc
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError("LoRA 权重文件不存在")
    if not os.access(resolved, os.R_OK):
        raise ValueError("LoRA 权重文件不可读取")
    return resolved


def _image_test_weight_allowlist(
    *,
    preferred_dirs: list[Path],
    search_dirs: list[Path],
) -> list[Path]:
    """Dirs that may host explicit weight paths for image_test."""
    dirs: list[Path] = []
    dirs.extend(preferred_dirs)
    dirs.extend(search_dirs)
    dirs.append(ROOT.resolve())
    # Unique preserve order
    out: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        try:
            key = str(Path(d).resolve())
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(Path(key))
    return out


def _normalize_image_test_weight_value(value: str) -> str:
    clean = str(value or "").strip().strip('"').strip("'").strip()
    if clean.startswith("file://"):
        parsed = urlparse(clean)
        clean = unquote(parsed.path or "")
        if clean.startswith("/") and len(clean) >= 4 and clean[2] == ":":
            clean = clean[1:]
    else:
        clean = unquote(clean)
    return clean.replace("\\", "/").strip()


def _is_image_test_weight_file_name_only(path: Path) -> bool:
    return not path.is_absolute() and len(path.parts) == 1


def _resolve_image_test_weight_by_name(
    name: str,
    *,
    search_dirs: list[Path],
    preferred_dirs: list[Path],
    enable_fallback_search: bool,
) -> Path:
    matches = _collect_image_test_weight_matches(name, search_dirs)
    if not matches and enable_fallback_search:
        matches = _collect_image_test_weight_matches(
            name,
            _fallback_image_test_weight_dirs(search_dirs),
        )
    if not matches:
        raise FileNotFoundError("未找到对应的 LoRA / LokR 权重文件。建议直接填写完整路径。")
    return max(matches, key=lambda path: _image_test_weight_match_sort_key(path, preferred_dirs))


def _collect_image_test_weight_matches(name: str, search_dirs: list[Path]) -> list[Path]:
    matches: list[Path] = []
    seen: set[str] = set()
    for search_dir in search_dirs:
        if not search_dir.exists() or not search_dir.is_dir():
            continue
        for candidate in search_dir.rglob(name):
            if not candidate.is_file() or candidate.suffix.lower() not in LORA_WEIGHT_EXTS:
                continue
            resolved = candidate.resolve()
            key = str(resolved)
            if key in seen:
                continue
            seen.add(key)
            matches.append(resolved)
    return matches


def _image_test_weight_match_sort_key(path: Path, preferred_dirs: list[Path]) -> tuple[int, float, int, str]:
    resolved = path.resolve()
    preferred_rank = _image_test_weight_dir_rank(resolved, preferred_dirs)
    try:
        mtime = resolved.stat().st_mtime
    except OSError:
        mtime = 0.0
    return (preferred_rank, float(mtime), -len(resolved.parts), str(resolved))


def _image_test_weight_dir_rank(path: Path, allowed_dirs: list[Path]) -> int:
    for index, allowed in enumerate(allowed_dirs):
        try:
            path.relative_to(allowed)
            return max(len(allowed_dirs) - index, 0)
        except ValueError:
            continue
    return 0


def _preferred_image_test_weight_dirs(app: web.Application | None = None) -> list[Path]:
    dirs: list[Path] = []
    training_service = app.get("training_service") if app is not None else None
    current_output_dir = str(getattr(training_service, "current_output_dir", "") or "").strip()
    if current_output_dir:
        dirs.append(_resolve_image_test_display_path(current_output_dir))
    current_sample_dir = str(getattr(training_service, "current_sample_dir", "") or "").strip()
    if current_sample_dir:
        sample_dir = _resolve_image_test_display_path(current_sample_dir)
        dirs.append(sample_dir.parent if sample_dir.name == "sample" else sample_dir)
    dirs.append(settings_service.resolve_output_root().resolve())

    unique: list[Path] = []
    seen: set[str] = set()
    for path in dirs:
        resolved = path.resolve()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        unique.append(resolved)
    return unique


def _search_image_test_weight_dirs(preferred_dirs: list[Path]) -> list[Path]:
    roots: list[Path] = []
    model_roots = _image_test_model_search_dirs()
    # Keep search bounded to preferred output dirs + configured model roots.
    # Do not walk the broader workspace tree by default.
    for path in [*preferred_dirs, *model_roots]:
        resolved = path.resolve()
        if any(_is_same_or_child_path(resolved, existing) for existing in roots):
            continue
        roots = [existing for existing in roots if not _is_same_or_child_path(existing, resolved)]
        roots.append(resolved)
    return roots


def _image_test_allow_home_search() -> bool:
    settings = _image_test_global_model_settings()
    raw = settings.get("image_test_allow_home_search", False)
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _fallback_image_test_weight_dirs(existing_roots: list[Path]) -> list[Path]:
    # Home rglob is opt-in only; default remains closed for safety/perf.
    if not _image_test_allow_home_search():
        return []
    home_dir = Path.home().resolve()
    if any(_is_same_or_child_path(home_dir, existing) for existing in existing_roots):
        return []
    return [home_dir]


def _is_same_or_child_path(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _image_test_model_search_dirs() -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()
    global_settings = _image_test_global_model_settings()
    for key in IMAGE_TEST_MODEL_PATH_LABELS:
        raw = str(global_settings.get(key) or "").strip()
        path = _resolve_image_test_model_config_path(raw)
        if path is None:
            continue
        resolved = path.resolve()
        model_root = _nearest_named_parent(resolved, "models")
        candidate = model_root or resolved.parent
        key_text = str(candidate)
        if key_text in seen:
            continue
        seen.add(key_text)
        roots.append(candidate)
    return roots


def _nearest_named_parent(path: Path, name: str) -> Path | None:
    for candidate in [path.parent, *path.parents]:
        if candidate.name == name:
            return candidate
    return None


def _resolve_image_test_display_path(value: str) -> Path:
    path = Path(str(value or "").replace("\\", "/").strip())
    if path.is_absolute():
        return path.resolve()
    return (ROOT / path).resolve()


def _build_generation_env(request: dict[str, Any]) -> dict[str, str]:
    env = os.environ.copy()
    gpu_index = request.get("gpu_index")
    if gpu_index is None:
        return env
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_index))
    return env


def _build_generation_command(request: dict[str, Any]) -> list[str]:
    cfg = request["config"]
    model_family = request["model_family"]
    extra_argv = [
        "--runtime_dtype",
        request["runtime_dtype"],
        "--text_encoder_dtype",
        request["text_encoder_dtype"],
        "--model_family",
        model_family,
        *_build_selective_lora_argv(request),
    ]
    if model_family == "qwen_image_2_1":
        task = request["qwen_image_2_1_task"]
        extra_argv.extend(["--qwen_image_2_1_task", task])
        if task == "edit":
            extra_argv.extend(["--reference_images", *request["reference_images"]])
    elif model_family == "moss_image":
        extra_argv.extend(["--moss_te_quantization", request["moss_te_quantization"]])

    generation_request = GenerationRequest(
        prompt=request["prompt"],
        negative_prompt=request["negative_prompt"],
        image_size=(request["height"], request["width"]),
        infer_steps=request["infer_steps"],
        guidance_scale=request["guidance_scale"],
        flow_shift=request["flow_shift"],
        sampler=request["sampler"],
        seed=request["seed"],
        lora_weight=[request["weight_path"]] if request["weight_path"] else None,
        lora_multiplier=request["lora_multiplier"],
        dit=str(cfg["pretrained_model_name_or_path"]),
        vae=str(cfg["vae"]),
        text_encoder=str(cfg["qwen3"]),
        device=request["device"],
        attn_mode=request["attn_mode"],
        save_path=request["save_path"],
        extra_argv=extra_argv,
    )
    return [
        resolve_web_python_executable(),
        "inference.py",
        *generation_request.to_argv(),
    ]


def _request_summary(request: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt": request["prompt"],
        "negative_prompt": request["negative_prompt"],
        "width": request["width"],
        "height": request["height"],
        "infer_steps": request["infer_steps"],
        "guidance_scale": request["guidance_scale"],
        "flow_shift": request["flow_shift"],
        "sampler": request["sampler"],
        "attn_mode": request["attn_mode"],
        "model_family": request["model_family"],
        "runtime_dtype": request["runtime_dtype"],
        "text_encoder_dtype": request["text_encoder_dtype"],
        "device": request["device"],
        "gpu_index": request["gpu_index"],
        "gpu_label": request["gpu_label"],
        "seed": request["seed"],
        "weight_path": request["weight_path"],
        "lora_multiplier": request["lora_multiplier"],
        "anima_selective_lora": request["anima_selective_lora"],
        "anima_selective_preset": request["anima_selective_preset"],
        "anima_selective_strength": request["anima_selective_strength"],
        "anima_selective_blocks": request["anima_selective_blocks"],
        "anima_selective_block_count": len(request["anima_selective_blocks"]),
        "anima_selective_block_strengths": {
            block: request["anima_selective_block_strengths"].get(block, 0.0)
            for block in request["anima_selective_blocks"]
        },
        **{
            key: request[key]
            for key in ("qwen_image_2_1_task", "reference_images", "moss_te_quantization")
            if key in request
        },
    }


def _normalize_runtime_dtype(value: Any, cfg: dict[str, Any]) -> str:
    raw = str(value or "").strip()
    if raw:
        return _normalize_choice(raw, ALLOWED_RUNTIME_DTYPES, "推理精度")
    cfg_value = str(cfg.get("precision_preference") or "").strip().lower()
    if cfg_value in ALLOWED_RUNTIME_DTYPES:
        return cfg_value
    return normalize_runtime_dtype("bf16")


def _normalize_text_encoder_dtype(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return normalize_text_encoder_dtype("same")
    return _normalize_choice(raw, ALLOWED_TEXT_ENCODER_DTYPES, "文本编码器精度")


def _normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _build_selective_lora_argv(request: dict[str, Any]) -> list[str]:
    if not request.get("anima_selective_lora"):
        return []
    argv = [
        "--anima_selective_lora",
        "--anima_selective_preset",
        str(request["anima_selective_preset"]),
    ]
    if float(request.get("anima_selective_strength", 1.0) or 1.0) != 1.0:
        argv.extend([
            "--anima_selective_strength",
            str(request["anima_selective_strength"]),
        ])
    argv.append("--anima_selective_block_strengths")
    argv.extend(
        f"{block}={request['anima_selective_block_strengths'].get(block, 0.0):.2f}"
        for block in request.get("anima_selective_block_strengths", {})
    )
    return argv


def _normalize_choice(value: Any, allowed: set[str], label: str) -> str:
    normalized = str(value or "").strip().lower()
    if normalized not in allowed:
        raise ValueError(f"{label} 不支持: {value}")
    return normalized


def _normalize_positive_int(value: Any, *, default: int, label: str) -> int:
    raw = "" if value is None else str(value).strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ValueError(f"{label} 必须是整数") from exc
    if parsed <= 0:
        raise ValueError(f"{label} 必须大于 0")
    return parsed


def _normalize_optional_int(value: Any) -> int | None:
    raw = "" if value is None else str(value).strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError("随机种子必须是整数") from exc


def _normalize_float(value: Any, *, default: float, label: str) -> float:
    raw = "" if value is None else str(value).strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{label} 必须是数字") from exc


def _resolve_save_dir(value: str) -> Path:
    clean = str(value or DEFAULT_INFERENCE_DIR).replace("\\", "/").strip().lstrip("/")
    if ".." in Path(clean).parts:
        raise ValueError("生图输出目录不能包含 ..")
    return (ROOT / clean).resolve()


def _list_output_images(directory: Path, *, limit: int = 500) -> list[dict[str, Any]]:
    bounded_limit = max(1, min(int(limit or 500), 500))
    files, _ = select_recent_files(
        directory,
        suffixes=IMAGE_EXTS,
        limit=bounded_limit,
    )
    images: list[dict[str, Any]] = []
    for path, _ in files:
        try:
            stat_result = path.lstat()
        except OSError:
            continue
        if not stat_module.S_ISREG(stat_result.st_mode):
            continue
        width, height = probe_image_size(path)
        rel_path = display_path(path)
        images.append({
            "name": path.name,
            "file": rel_path,
            "url": f"/api/preview/image?file={quote(rel_path)}",
            "mtime": stat_result.st_mtime,
            "mtime_text": _format_ts(stat_result.st_mtime),
            "size_bytes": stat_result.st_size,
            "width": width,
            "height": height,
        })
    return images


def _format_ts(value: float | None) -> str:
    if not value:
        return ""
    return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M:%S")


def _apply_global_model_path_defaults(cfg: dict[str, Any]) -> dict[str, Any]:
    from web.services.config.preflight import apply_global_model_path_defaults

    return apply_global_model_path_defaults(cfg)
