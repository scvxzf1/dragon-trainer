"""Training history, logs, artifacts and timeline routes."""

from __future__ import annotations

import asyncio
from urllib.parse import quote

from aiohttp import web

from web.routes.training_history_list import history_list_response


async def handle_history_list(request: web.Request) -> web.Response:
    return await history_list_response(request)


async def handle_history_batch(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    try:
        data = await request.json()
        return web.json_response(svc.batch_update_history_tasks(data))
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except RuntimeError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=409)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_history_collection_settings_get(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    return web.json_response(svc.get_history_collection_settings())


async def handle_history_collection_settings_put(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    try:
        data = await request.json()
        return web.json_response(svc.save_history_collection_settings(data))
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)
    except OSError as e:
        return web.json_response({"ok": False, "error": f"保存集合设置失败: {e}"}, status=500)


def _positive_query_int(value) -> int | None:
    try:
        number = int(str(value or "").strip())
    except ValueError:
        return None
    return number if number > 0 else None


async def handle_history_detail(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    task_id = request.match_info["task_id"]
    try:
        payload = svc.get_history_task(task_id)
        include_logs = str(request.query.get("include_logs") or "1").lower() not in {"0", "false", "no"}
        if not include_logs:
            payload["logs"] = []
            limits = payload.setdefault("limits", {})
            limits["logs_returned"] = 0
            limits["logs_truncated"] = bool(limits.get("logs_total"))
        return web.json_response(payload)
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_history_logs(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    task_id = request.match_info["task_id"]
    offset_value = request.query.get("offset")
    try:
        offset = int(offset_value) if offset_value is not None else None
        limit = _positive_query_int(request.query.get("limit"))
        if offset is not None and offset < 0:
            raise ValueError("日志偏移量不能小于 0")
        return web.json_response(await asyncio.to_thread(svc.get_history_log_page, task_id, offset=offset, limit=limit))
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_history_log_search(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    task_id = request.match_info["task_id"]
    try:
        cursor = int(request.query.get("cursor") or 0)
        return web.json_response(await asyncio.to_thread(svc.find_history_log_match,
            task_id,
            query=request.query.get("query") or "",
            cursor=cursor,
            direction=request.query.get("direction") or "forward",
        ))
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_history_log_download(request: web.Request) -> web.StreamResponse:
    svc = request.app["training_service"]
    task_id = request.match_info["task_id"]
    try:
        path = svc.get_history_log_path(task_id)
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(f'{task_id}.logs.jsonl')}",
    }
    return web.FileResponse(path, headers=headers)


async def handle_history_artifact(request: web.Request) -> web.StreamResponse:
    svc = request.app["training_service"]
    task_id = request.match_info["task_id"]
    artifact_key = request.match_info["artifact_key"]
    try:
        path = svc.get_history_artifact_path(task_id, artifact_key)
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)
    disposition = "attachment" if str(request.query.get("download") or "").lower() in {"1", "true", "yes"} else "inline"
    headers = {
        "Content-Disposition": f"{disposition}; filename*=UTF-8''{quote(path.name)}",
        "Content-Type": "text/plain; charset=utf-8",
    }
    return web.FileResponse(path, headers=headers)


async def handle_config_group_timeline(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    methods_subdir = str(request.query.get("methods_subdir") or "").strip()
    variant = str(request.query.get("variant") or "").strip()
    preset = str(request.query.get("preset") or "default").strip() or "default"
    group_key = str(request.query.get("group_key") or "").strip()
    include_archived = str(request.query.get("include_archived") or "0").lower() in {"1", "true", "yes"}
    task_ids = _timeline_task_ids_from_query(request)
    if not task_ids and not group_key and (not methods_subdir or not variant):
        return web.json_response({"ok": False, "error": "缺少 group_key 或 methods_subdir/variant"}, status=400)
    try:
        return web.json_response(svc.get_config_group_timeline(
            methods_subdir,
            variant,
            preset,
            group_key=group_key,
            include_archived=include_archived,
            task_ids=task_ids,
        ))
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


def _timeline_task_ids_from_query(request: web.Request) -> list[str]:
    values: list[str] = []
    for key in ("task_id", "task_ids"):
        values.extend(request.query.getall(key, []))
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        for part in str(value or "").split(","):
            task_id = part.strip()
            if not task_id or task_id in seen:
                continue
            out.append(task_id)
            seen.add(task_id)
    return out


async def handle_history_resume_options(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    task_id = request.match_info["task_id"]
    try:
        return web.json_response(svc.get_resume_options(task_id))
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_history_update(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    task_id = request.match_info["task_id"]
    try:
        data = await request.json()
        return web.json_response(svc.update_history_task(task_id, data))
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_history_delete(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    task_id = request.match_info["task_id"]
    try:
        return web.json_response(svc.delete_history_task(task_id))
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except RuntimeError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=409)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)
