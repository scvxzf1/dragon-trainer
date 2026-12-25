"""Training queue status, commands and optional snapshot guards."""

from __future__ import annotations

import json

from aiohttp import web

from web.services.training.queue_revision import QueueRevisionConflict


def _parse_strict_bool(data: dict, key: str, default: bool = False) -> bool:
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} 必须是布尔值")
    return value


def _parse_cancel_body(body: bytes) -> dict:
    if not body:
        return {}

    def reject_constant(value: str) -> None:
        raise ValueError(f"无效的 JSON 数值: {value}")

    try:
        data = json.loads(body, parse_constant=reject_constant)
    except (ValueError, RecursionError) as exc:
        raise ValueError("请求正文必须是有效 JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("请求正文必须是 JSON 对象")
    return data


async def queue_command_response(request: web.Request, method: str) -> web.Response:
    kwargs = {}
    if getattr(request, "can_read_body", False):
        try:
            body = await request.json()
        except (ValueError, TypeError):
            return web.json_response({"ok": False, "error": "请求正文必须是有效 JSON"}, status=400)
        revision = body.get("expected_revision") if isinstance(body, dict) else None
        if not isinstance(revision, str) or not revision.strip():
            return web.json_response({"ok": False, "error": "缺少有效的队列快照版本"}, status=400)
        kwargs["expected_revision"] = revision
    service = request.app["training_service"]
    try:
        return web.json_response(await getattr(service, method)(**kwargs))
    except QueueRevisionConflict as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=409)
    except ValueError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)


async def handle_queue_status(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    return web.json_response(svc.get_queue_snapshot())


async def handle_queue_resume(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    data = await request.json()
    task_id = str(data.get("task_id") or "").strip()
    checkpoint = str(data.get("checkpoint") or "").strip()
    duration_overrides = data.get("duration_overrides")
    gpu_whitelist = data.get("gpu_whitelist")
    if not task_id:
        return web.json_response({"ok": False, "error": "缺少 task_id"}, status=400)
    try:
        return web.json_response(await svc.enqueue_resume_from_history_task(
            task_id,
            checkpoint or None,
            duration_overrides=duration_overrides,
            gpu_whitelist=gpu_whitelist,
        ))
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_queue_move(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    data = await request.json()
    direction = str(data.get("direction") or "").strip()
    if direction not in {"up", "down", "top", "bottom"}:
        return web.json_response({"ok": False, "error": "direction 必须是 up、down、top 或 bottom"}, status=400)
    try:
        return web.json_response(await svc.move_queue_item(request.match_info["item_id"], direction))
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_queue_retry(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    try:
        return web.json_response(await svc.retry_queue_item(request.match_info["item_id"]))
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_queue_cancel_waiting(request: web.Request) -> web.Response:
    return await queue_command_response(request, "cancel_waiting_queue_items")


async def handle_queue_cancel_all(request: web.Request) -> web.Response:
    return await queue_command_response(request, "cancel_all_queue_items")


async def handle_queue_abort_after_current(request: web.Request) -> web.Response:
    return await queue_command_response(request, "abort_queue_after_current")


async def handle_queue_force_abort(request: web.Request) -> web.Response:
    return await queue_command_response(request, "force_abort_queue")


async def handle_queue_clear(request: web.Request) -> web.Response:
    return await queue_command_response(request, "clear_finished_queue_items")


async def handle_queue_clear_completed(request: web.Request) -> web.Response:
    return await queue_command_response(request, "clear_completed_queue_items")


async def handle_queue_clear_canceled(request: web.Request) -> web.Response:
    return await queue_command_response(request, "clear_canceled_queue_items")


async def handle_queue_clear_error(request: web.Request) -> web.Response:
    return await queue_command_response(request, "clear_error_queue_items")


async def handle_queue_settings(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    data = await request.json()
    paused = data.get("paused") if "paused" in data else None
    failure_policy = data.get("failure_policy") if "failure_policy" in data else None
    auto_retry = data.get("auto_retry") if "auto_retry" in data else None
    max_attempts = data.get("max_attempts") if "max_attempts" in data else None
    retry_backoff_sec = data.get("retry_backoff_sec") if "retry_backoff_sec" in data else None
    try:
        return web.json_response(await svc.set_queue_settings(
            paused=bool(paused) if paused is not None else None,
            failure_policy=str(failure_policy) if failure_policy is not None else None,
            auto_retry=bool(auto_retry) if auto_retry is not None else None,
            max_attempts=int(max_attempts) if max_attempts is not None else None,
            retry_backoff_sec=float(retry_backoff_sec) if retry_backoff_sec is not None else None,
        ))
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_queue_cancel(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    body = await request.read()
    try:
        data = _parse_cancel_body(body)
        return web.json_response(await svc.cancel_queue_item(
            request.match_info["item_id"],
            delete_runtime=_parse_strict_bool(data, "delete_runtime"),
        ))
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)
    except OSError as e:
        return web.json_response({"ok": False, "error": f"删除运行缓存失败: {e}"}, status=500)


async def handle_queue_pause(request: web.Request) -> web.Response:
    svc = request.app["training_service"]
    data = await request.json()
    paused = bool(data.get("paused", False))
    return web.json_response(await svc.set_queue_paused(paused))
