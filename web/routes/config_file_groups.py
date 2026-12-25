"""Configuration file listing, grouping, locks and export routes."""

from __future__ import annotations

from urllib.parse import quote

from aiohttp import web

from web.services.config_service import (
    create_config_file_group,
    delete_config_file_group,
    export_config_file_group_archive,
    list_config_file_groups,
    list_config_files,
    move_config_file_to_group,
    place_config_file_group,
    place_config_file_in_group,
    rename_config_file_group,
    reorder_config_file_group,
    reorder_config_file_in_group,
    set_user_file_lock,
    set_user_group_lock,
)


async def handle_config_lock(request: web.Request) -> web.Response:
    data = await request.json()
    file_path = data.get("file", "")
    locked = bool(data.get("locked", False))
    if not file_path:
        return web.json_response({"ok": False, "error": "缺少 file 参数"}, status=400)
    ok, msg, meta = set_user_file_lock(file_path, locked)
    if ok:
        return web.json_response({"ok": True, "file": file_path, "locked": locked, "message": msg, "meta": meta})
    return web.json_response({"ok": False, "error": msg, "meta": meta}, status=400)


async def handle_config_group_lock(request: web.Request) -> web.Response:
    data = await request.json()
    group_id = data.get("group", "")
    locked = bool(data.get("locked", False))
    if not group_id:
        return web.json_response({"ok": False, "error": "缺少 group 参数"}, status=400)
    ok, msg, group = set_user_group_lock(group_id, locked)
    if ok:
        return web.json_response({"ok": True, "group": group_id, "locked": locked, "message": msg, "meta": group})
    return web.json_response({"ok": False, "error": msg, "meta": group}, status=400)


async def handle_file_group_create(request: web.Request) -> web.Response:
    data = await request.json()
    ok, msg, group = create_config_file_group(data.get("label", ""), data.get("kind", "training"))
    if ok:
        return web.json_response({"ok": True, "message": msg, "group": group})
    return web.json_response({"ok": False, "error": msg, "group": group}, status=400)


async def handle_file_group_update(request: web.Request) -> web.Response:
    group_id = request.match_info["group_id"]
    data = await request.json()
    ok, msg, group = rename_config_file_group(group_id, data.get("label", ""))
    if ok:
        return web.json_response({"ok": True, "message": msg, "group": group})
    return web.json_response({"ok": False, "error": msg, "group": group}, status=400)


async def handle_file_group_delete(request: web.Request) -> web.Response:
    group_id = request.match_info["group_id"]
    ok, msg = delete_config_file_group(group_id)
    if ok:
        return web.json_response({"ok": True, "message": msg})
    return web.json_response({"ok": False, "error": msg}, status=400)


async def handle_file_group_move_file(request: web.Request) -> web.Response:
    data = await request.json()
    ok, msg, group = move_config_file_to_group(data.get("file", ""), data.get("group", ""))
    if ok:
        return web.json_response({"ok": True, "message": msg, "group": group})
    return web.json_response({"ok": False, "error": msg, "group": group}, status=400)


async def handle_file_group_place(request: web.Request) -> web.Response:
    data = await request.json()
    target = str(data.get("target") or "").strip().lower()
    if target == "file":
        ok, msg, group = place_config_file_in_group(
            data.get("file", ""),
            data.get("group", ""),
            data.get("index"),
            data.get("anchor"),
            data.get("position"),
            data.get("order"),
        )
    elif target == "group":
        ok, msg, group = place_config_file_group(
            data.get("group", ""),
            data.get("scope", ""),
            data.get("index"),
        )
    else:
        ok, msg, group = False, "target 必须是 file 或 group", None
    if ok:
        return web.json_response({"ok": True, "message": msg, "group": group})
    return web.json_response({"ok": False, "error": msg, "group": group}, status=400)


async def handle_file_group_reorder_file(request: web.Request) -> web.Response:
    data = await request.json()
    ok, msg, group = reorder_config_file_in_group(
        data.get("file", ""),
        data.get("group", ""),
        data.get("direction", ""),
    )
    if ok:
        return web.json_response({"ok": True, "message": msg, "group": group})
    return web.json_response({"ok": False, "error": msg, "group": group}, status=400)


async def handle_file_group_reorder_group(request: web.Request) -> web.Response:
    data = await request.json()
    ok, msg, group = reorder_config_file_group(
        data.get("group", ""),
        data.get("direction", ""),
    )
    if ok:
        return web.json_response({"ok": True, "message": msg, "group": group})
    return web.json_response({"ok": False, "error": msg, "group": group}, status=400)


async def handle_file_group_export(request: web.Request) -> web.StreamResponse:
    group_id = request.match_info["group_id"]
    kind = request.query.get("kind", "training")
    try:
        archive = export_config_file_group_archive(group_id, kind=kind)
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)

    filename = archive["filename"]
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}",
    }
    return web.Response(
        body=archive["content"],
        headers=headers,
        content_type="application/zip",
    )


async def handle_files(request: web.Request) -> web.Response:
    return web.json_response(list_config_files())


async def handle_file_groups(request: web.Request) -> web.Response:
    kind = request.query.get("kind", "training")
    try:
        return web.json_response(list_config_file_groups(kind=kind))
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)
