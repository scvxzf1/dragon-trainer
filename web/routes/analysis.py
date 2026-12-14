"""Static LoRA weight analysis routes."""

from __future__ import annotations

import asyncio

from aiohttp import web

from web.services.weight_analysis_service import (
    MAX_UPLOAD_WEIGHT_BYTES,
    compare_weight_sources,
    compare_weights,
    generate_analysis_draft,
    inspect_weight,
    inspect_weight_bytes,
    list_analysis_weights,
)

_ANALYSIS_LIMIT = asyncio.Semaphore(2)


def setup_analysis_routes(app: web.Application) -> None:
    app.router.add_get("/api/analysis/weights", handle_analysis_weights)
    app.router.add_post("/api/analysis/inspect", handle_analysis_inspect)
    app.router.add_post("/api/analysis/inspect-upload", handle_analysis_inspect_upload)
    app.router.add_post("/api/analysis/compare", handle_analysis_compare)
    app.router.add_post("/api/analysis/compare-upload", handle_analysis_compare_upload)
    app.router.add_post("/api/analysis/draft", handle_analysis_draft)


async def handle_analysis_draft(request: web.Request) -> web.Response:
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("请求体必须为 JSON 对象")
        return web.json_response(await asyncio.to_thread(generate_analysis_draft, data))
    except ValueError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)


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
                inspect_weight, path, task=task, training_service=request.app.get("training_service"),
                mode=data.get("mode", "basic"),
            )
        return web.json_response(payload)
    except FileNotFoundError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except (ValueError, OSError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)


async def handle_analysis_inspect_upload(request: web.Request) -> web.Response:
    try:
        reader = await request.multipart()
        data = None
        mode = getattr(request, "query", {}).get("mode", "basic")
        while (part := await reader.next()) is not None:
            if part.name == "mode":
                mode = await _form_text(part)
            elif part.name == "file":
                if data is not None:
                    raise ValueError("只支持上传一个权重文件")
                filename = str(part.filename or "uploaded.safetensors")
                data = await _read_upload(part, MAX_UPLOAD_WEIGHT_BYTES)
        if data is None:
            raise ValueError("没有收到权重文件")
        async with _ANALYSIS_LIMIT:
            return await asyncio.to_thread(_inspect_upload, data, filename, mode)
    except FileNotFoundError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except (ValueError, OSError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)


def _inspect_upload(data: bytearray, filename: str, mode: str) -> web.Response:
    return web.json_response(inspect_weight_bytes(bytes(data), filename=filename, mode=mode))


async def _read_upload(part, remaining: int) -> bytearray:
    data = bytearray()
    while chunk := await part.read_chunk():
        if len(data) + len(chunk) > remaining:
            raise ValueError(f"拖入文件过大，最大支持 {MAX_UPLOAD_WEIGHT_BYTES // (1024 * 1024)} MiB")
        data.extend(chunk)
    if not data:
        raise ValueError("拖入文件为空")
    return data


async def _path_source(request: web.Request, source: dict | None) -> dict:
    if not isinstance(source, dict) or not isinstance(source.get("path"), str) or not source["path"].strip():
        raise ValueError("请提供 A 和 B 两侧的权重路径")
    task_id = str(source.get("task_id") or "").strip()
    task = await asyncio.to_thread(_selected_history_task, request, task_id) if task_id else None
    return {"path": source["path"].strip(), "task": task}


async def handle_analysis_compare(request: web.Request) -> web.Response:
    """Compare two paths, each relative to its own optional training task."""
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("请求体必须为 JSON 对象")
        async with _ANALYSIS_LIMIT:
            left = await _path_source(request, data.get("a"))
            right = await _path_source(request, data.get("b"))
            payload = await asyncio.to_thread(
                compare_weights, left["path"], right["path"], task_a=left["task"], task_b=right["task"],
                training_service=request.app.get("training_service"), mode=data.get("mode", "basic"),
            )
        return web.json_response(payload)
    except FileNotFoundError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except (ValueError, OSError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)


async def _form_text(part) -> str:
    if not hasattr(part, "read_chunk"):
        return (await part.text()).strip()
    data = bytearray()
    while chunk := await part.read_chunk():
        if len(data) + len(chunk) > 16 * 1024:
            raise ValueError("比较表单文本字段过长")
        data.extend(chunk)
    return data.decode("utf-8").strip()


async def _compare_form(request: web.Request) -> dict:
    if getattr(request, "content_type", "multipart/form-data") != "multipart/form-data":
        raise ValueError("请使用 multipart/form-data 上传权重")
    reader = await request.multipart()
    fields = {}
    remaining = MAX_UPLOAD_WEIGHT_BYTES
    while (part := await reader.next()) is not None:
        name = getattr(part, "name", None)
        if name in fields:
            raise ValueError(f"重复的比较字段：{name}")
        if name in {"file_a", "file_b"}:
            data = await _read_upload(part, remaining)
            remaining -= len(data)
            fields[name] = {
                "bytes": await asyncio.to_thread(bytes, data), "filename": part.filename or "uploaded.safetensors",
            }
            del data
        elif name in {"path_a", "path_b", "task_id_a", "task_id_b", "mode"}:
            fields[name] = await _form_text(part)
        else:
            raise ValueError("不支持的比较表单字段")
    return fields


async def _form_source(request: web.Request, fields: dict, side: str) -> dict:
    file = fields.get(f"file_{side}")
    path, task_id = fields.get(f"path_{side}"), fields.get(f"task_id_{side}")
    if file is not None:
        if path or task_id:
            raise ValueError("同一侧不能同时指定上传文件和训练路径或任务")
        return file
    return await _path_source(request, {"path": path, "task_id": task_id})


async def handle_analysis_compare_upload(request: web.Request) -> web.Response:
    """Compare multipart files or task paths with a shared 512 MiB upload budget."""
    try:
        async with _ANALYSIS_LIMIT:
            fields = await _compare_form(request)
            left = await _form_source(request, fields, "a")
            right = await _form_source(request, fields, "b")
            payload = await asyncio.to_thread(
                compare_weight_sources, left, right, training_service=request.app.get("training_service"),
                mode=fields.get("mode", getattr(request, "query", {}).get("mode", "basic")),
            )
        return web.json_response(payload)
    except FileNotFoundError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except (ValueError, OSError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)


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
