"""Bounded HTTP entry points for the manual dataset mask editor."""

import asyncio

from aiohttp import web
from aiohttp.payload import BufferedReaderPayload
from PIL import Image

from library.models.family_registry import normalize_registered_family
from web.services.config import mask_editor as service


def setup_mask_editor_routes(app: web.Application) -> None:
    prefix = "/api/config/dataset-masks"
    app.router.add_get(prefix, handle_list)
    app.router.add_get(prefix + "/image", handle_read)
    app.router.add_get(prefix + "/base", handle_base)
    app.router.add_get(prefix + "/raw", handle_raw)
    app.router.add_put(prefix + "/image", handle_save)
    app.router.add_post(prefix + "/apply", handle_apply)


def _args(request, *, require_family: bool):
    raw_family = (request.query.get("model_family") or "").strip()
    if raw_family:
        model_family = normalize_registered_family(
            raw_family,
            source="蒙版编辑 model_family",
            allow_aliases=True,
        )
    elif require_family:
        raise ValueError("蒙版投影需要显式 model_family")
    else:
        model_family = None
    return (
        request.query.get("file", ""),
        int(request.query.get("dataset_index", "0")),
        model_family,
    )


def _bad_request(message: str, status: int = 400):
    return web.json_response({"ok": False, "error": message}, status=status)


async def _respond(fn, *args, **kwargs):
    try:
        return web.json_response(await asyncio.to_thread(fn, *args, **kwargs), headers={"Cache-Control": "no-store"})
    except service.MaskConflict as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=409)
    except PermissionError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=403)
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)


async def _respond_media(request: web.Request, fn) -> web.StreamResponse:
    try:
        file, index, family = _args(request, require_family=True)
        image = request.query.get("image", "")
        media: service.MaskMediaResponse = await asyncio.to_thread(fn, file, index, image, family)
    except PermissionError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=403)
    except FileNotFoundError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)

    headers = {
        "Cache-Control": "private, max-age=86400",
        "ETag": media.etag,
    }
    if request.headers.get("If-None-Match") == media.etag:
        return web.Response(status=304, headers=headers)
    if media.path is not None:
        stream = await asyncio.to_thread(media.path.open, "rb")
        return web.Response(body=BufferedReaderPayload(stream, disposition=None), headers=headers)
    return web.Response(body=media.content, content_type=media.content_type, headers=headers)


async def handle_list(request):
    try:
        file, index, _model_family = _args(request, require_family=False)
        return await _respond(service.list_masks, file, index, int(request.query.get("offset", "0")))
    except ValueError as exc:
        return _bad_request(str(exc) or "Invalid dataset index or offset")


async def handle_read(request):
    try:
        file, index, model_family = _args(request, require_family=True)
        return await _respond(service.read_mask, file, index, request.query.get("image", ""), model_family,
                              binary=request.query.get("binary") == "1")
    except ValueError as exc:
        return _bad_request(str(exc) or "Invalid dataset index")


async def handle_base(request: web.Request) -> web.StreamResponse:
    return await _respond_media(request, service.read_mask_base_media)


async def handle_raw(request: web.Request) -> web.StreamResponse:
    return await _respond_media(request, service.read_mask_layer_media)


async def handle_save(request):
    if request.content_type != "image/png":
        return _bad_request("Expected image/png", 415)
    data = bytearray()
    async for chunk in request.content.iter_chunked(65536):
        data.extend(chunk)
        if len(data) > service.MAX_PNG_BYTES:
            return _bad_request("PNG exceeds size limit", 413)
    try:
        file, index, model_family = _args(request, require_family=True)
        return await _respond(
            service.save_mask, file, index, request.query.get("image", ""),
            request.headers.get("If-Match", ""), bytes(data), model_family,
        )
    except ValueError as exc:
        return _bad_request(str(exc) or "Invalid dataset index")


async def handle_apply(request):
    if not request.can_read_body:
        data = {}
    else:
        try:
            data = await request.json()
        except (ValueError, web.HTTPBadRequest):
            return _bad_request("请求体必须是有效 JSON 对象")
    if not isinstance(data, dict):
        return _bad_request("请求体必须是 JSON 对象")
    target_indices = data.get("indices")
    if target_indices is not None and (
        not isinstance(target_indices, list)
        or any(type(index) is not int for index in target_indices)
    ):
        return _bad_request("indices 必须是整数数组")
    try:
        file, index, _model_family = _args(request, require_family=False)
        return await _respond(
            service.apply_masks,
            file, index,
            request.headers.get("If-Match", ""),
            target_indices,
        )
    except ValueError as exc:
        return _bad_request(str(exc) or "Invalid dataset index")
