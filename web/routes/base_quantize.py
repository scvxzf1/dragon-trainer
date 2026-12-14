"""Base quantization API routes."""

from __future__ import annotations

from aiohttp import web


def setup_base_quantize_routes(app: web.Application) -> None:
    app.router.add_get("/api/base-quantize/catalog", handle_catalog)
    app.router.add_get("/api/base-quantize/status", handle_status)
    app.router.add_post("/api/base-quantize/suggest-output", handle_suggest_output)
    app.router.add_post("/api/base-quantize/suggest-hessian", handle_suggest_hessian)
    app.router.add_post("/api/base-quantize/plan", handle_plan)
    app.router.add_post("/api/base-quantize/start", handle_start)
    app.router.add_post("/api/base-quantize/collect-hessian", handle_collect_hessian)
    app.router.add_post("/api/base-quantize/verify", handle_verify)
    app.router.add_post("/api/base-quantize/stop", handle_stop)


def _service(request: web.Request):
    return request.app.get("base_quantize_service")


async def handle_catalog(request: web.Request) -> web.Response:
    svc = _service(request)
    if svc is None:
        return _missing()
    return web.json_response(svc.get_catalog())


async def handle_status(request: web.Request) -> web.Response:
    svc = _service(request)
    if svc is None:
        return _missing()
    return web.json_response(svc.get_status_snapshot())


async def handle_suggest_output(request: web.Request) -> web.Response:
    return await _invoke(request, "suggest_output")


async def handle_suggest_hessian(request: web.Request) -> web.Response:
    return await _invoke(request, "suggest_hessian_dir")


async def handle_plan(request: web.Request) -> web.Response:
    return await _invoke(request, "plan")


async def handle_start(request: web.Request) -> web.Response:
    return await _invoke(request, "start")


async def handle_collect_hessian(request: web.Request) -> web.Response:
    return await _invoke(request, "collect_hessian")


async def handle_verify(request: web.Request) -> web.Response:
    return await _invoke(request, "verify")


async def handle_stop(request: web.Request) -> web.Response:
    svc = _service(request)
    if svc is None:
        return _missing()
    try:
        return web.json_response(await svc.stop())
    except RuntimeError as exc:
        return _error(exc, 409)


async def _invoke(request: web.Request, method: str) -> web.Response:
    svc = _service(request)
    if svc is None:
        return _missing()
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("请求内容必须是 JSON object")
        result = getattr(svc, method)(data)
        if hasattr(result, "__await__"):
            result = await result
        return web.json_response(result)
    except RuntimeError as exc:
        return _error(exc, 409)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        return _error(exc, 400)


def _missing() -> web.Response:
    return web.json_response({"ok": False, "error": "基座量化服务未初始化"}, status=503)


def _error(exc: Exception, status: int) -> web.Response:
    return web.json_response({"ok": False, "error": str(exc)}, status=status)
