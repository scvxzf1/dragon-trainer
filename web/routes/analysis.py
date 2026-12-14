"""Static LoRA weight analysis routes."""

from __future__ import annotations

import asyncio

from aiohttp import web

from web.services.weight_analysis_service import (
    MAX_UPLOAD_WEIGHT_BYTES,
    inspect_weight,
    inspect_weight_bytes,
    list_analysis_weights,
)

_ANALYSIS_LIMIT = asyncio.Semaphore(2)


def setup_analysis_routes(app: web.Application) -> None:
    app.router.add_get("/api/analysis/weights", handle_analysis_weights)
    app.router.add_post("/api/analysis/inspect", handle_analysis_inspect)
    app.router.add_post("/api/analysis/inspect-upload", handle_analysis_inspect_upload)


async def handle_analysis_weights(request: web.Request) -> web.Response:
    try:
        task = await asyncio.to_thread(_selected_history_task, request)
        return web.json_response(await asyncio.to_thread(
            list_analysis_weights,
            task=task,
            allow_latest_fallback=not _has_task_selection(request),
            training_service=request.app.get("training_service"),
            include_archived=str(request.query.get("include_archived") or "0").lower() in {"1", "true", "yes"},
        ))
    except FileNotFoundError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except (ValueError, OSError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)


async def handle_analysis_inspect(request: web.Request) -> web.Response:
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("请求体必须为 JSON 对象")
        path = str(data.get("path") or "").strip()
        async with _ANALYSIS_LIMIT:
            task = await asyncio.to_thread(_selected_history_task, request, str(data.get("task_id") or "").strip())
            payload = await asyncio.to_thread(
                inspect_weight, path, task=task, training_service=request.app.get("training_service")
            )
        return web.json_response(payload)
    except FileNotFoundError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except (ValueError, OSError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)


async def handle_analysis_inspect_upload(request: web.Request) -> web.Response:
    try:
        reader = await request.multipart()
        part = await reader.next()
        while part is not None and part.name != "file":
            part = await reader.next()
        if part is None:
            raise ValueError("没有收到权重文件")
        filename = str(part.filename or "uploaded.safetensors")
        data = bytearray()
        while True:
            chunk = await part.read_chunk()
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > MAX_UPLOAD_WEIGHT_BYTES:
                raise ValueError(f"拖入文件过大，最大支持 {MAX_UPLOAD_WEIGHT_BYTES // (1024 * 1024)} MiB")
        if not data:
            raise ValueError("拖入文件为空")
        async with _ANALYSIS_LIMIT:
            return await asyncio.to_thread(_inspect_upload, data, filename)
    except FileNotFoundError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except (ValueError, OSError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)


def _inspect_upload(data: bytearray, filename: str) -> web.Response:
    return web.json_response(inspect_weight_bytes(bytes(data), filename=filename))


def _has_task_selection(request: web.Request) -> bool:
    return bool((request.query.get("task_id") or "").strip())


def _selected_history_task(request: web.Request, task_id: str = "") -> dict:
    task_id = task_id or (request.query.get("task_id") or "").strip()
    if not task_id:
        return {}
    svc = request.app.get("training_service")
    if not svc:
        raise ValueError("训练服务未初始化")
    if (task_id == (getattr(svc, "current_task_id", "") or "current")
            and getattr(svc, "current_output_dir", "")
            and getattr(svc, "current_job", "training") == "training"):
        return {"id": task_id, "job": "training", "output_dir": svc.current_output_dir}
    getter = getattr(svc, "get_history_task_summary", None) or svc.get_history_task
    payload = getter(task_id)
    task = payload.get("task") if isinstance(payload, dict) else {}
    if not isinstance(task, dict):
        raise ValueError("训练任务不存在")
    if task.get("job") != "training":
        raise ValueError("只能选择训练任务读取权重")
    return task
