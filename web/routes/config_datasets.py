"""Dataset editor and preset routes."""

from __future__ import annotations

import asyncio

from aiohttp import web

from web.routes.training_queue_commands import _parse_strict_bool
from web.services.config.revisioned_text import RevisionConflictError
from web.services.config_service import (
    apply_dataset_preset_to_training_config,
    delete_dataset_preset,
    diagnose_dataset_presets,
    import_dataset_preset,
    list_dataset_presets,
    load_dataset_editor,
    load_dataset_preset,
    save_dataset_editor,
    save_dataset_preset,
    save_dataset_preset_as,
    suggest_data_dirs,
    suggest_dataset_dirs,
)


async def handle_data_dirs_suggest(request: web.Request) -> web.Response:
    source_image_dir = request.query.get("source_image_dir", "")
    inspect = str(request.query.get("inspect", "")).strip().lower() in {"1", "true", "yes", "on"}
    try:
        result = await asyncio.to_thread(suggest_data_dirs, source_image_dir, inspect=inspect)
        status = 200 if result.get("ok") else 400
        return web.json_response(result, status=status)
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_datasets_get(request: web.Request) -> web.Response:
    variant = request.query.get("variant", "lora")
    preset = request.query.get("preset", "default")
    methods_subdir = request.query.get("methods_subdir", "gui-methods")
    config_file = request.query.get("config_file")
    dataset_config = request.query.get("dataset_config")
    try:
        return web.json_response(
            load_dataset_editor(
                variant,
                preset,
                methods_subdir,
                config_file=config_file,
                dataset_config=dataset_config,
            )
        )
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_datasets_put(request: web.Request) -> web.Response:
    data = await request.json()
    variant = data.get("variant", "lora")
    preset = data.get("preset", "default")
    methods_subdir = data.get("methods_subdir", "gui-methods")
    datasets = data.get("datasets", [])
    defaults = data.get("defaults", {})
    config_values = data.get("config_values", {})
    train_file = data.get("train_file")
    train_content = data.get("train_content")
    prefer_existing_dataset_config = data.get("prefer_existing_dataset_config", True)
    if not isinstance(datasets, list):
        return web.json_response({"ok": False, "error": "datasets 必须是数组"}, status=400)
    try:
        return web.json_response(save_dataset_editor(
            variant,
            preset,
            methods_subdir,
            datasets,
            defaults=defaults if isinstance(defaults, dict) else {},
            config_values=config_values if isinstance(config_values, dict) else {},
            train_file=train_file,
            train_content=train_content,
            prefer_existing_dataset_config=bool(prefer_existing_dataset_config),
        ))
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_datasets_suggest(request: web.Request) -> web.Response:
    data = await request.json()
    source_dirs = data.get("source_dirs", [])
    if not isinstance(source_dirs, list):
        return web.json_response({"ok": False, "error": "source_dirs 必须是数组"}, status=400)
    try:
        result = suggest_dataset_dirs([str(item or "") for item in source_dirs])
        status = 200 if result.get("ok") else 400
        return web.json_response(result, status=status)
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_dataset_presets_list(request: web.Request) -> web.Response:
    try:
        return web.json_response(list_dataset_presets())
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_dataset_presets_diagnose(request: web.Request) -> web.Response:
    file = request.query.get("file", "")
    try:
        result = diagnose_dataset_presets(file)
        status = 200 if result.get("ok") else 400
        return web.json_response(result, status=status)
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_dataset_preset_read(request: web.Request) -> web.Response:
    file = request.query.get("file", "")
    try:
        return web.json_response(load_dataset_preset(file))
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_dataset_preset_put(request: web.Request) -> web.Response:
    data = await request.json()
    datasets = data.get("datasets", [])
    defaults = data.get("defaults", {})
    if not isinstance(datasets, list):
        return web.json_response({"ok": False, "error": "datasets 必须是数组"}, status=400)
    try:
        return web.json_response(save_dataset_preset(
            str(data.get("file") or ""),
            datasets,
            defaults if isinstance(defaults, dict) else {},
            overwrite=_parse_strict_bool(data, "overwrite", default=True),
            stage_schedule_enabled=data.get("stage_schedule_enabled"),
            stage_schedule=data.get("stage_schedule"),
            expected_revision=data.get("revision"),
        ))
    except RevisionConflictError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=409)
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_dataset_preset_save_as(request: web.Request) -> web.Response:
    data = await request.json()
    datasets = data.get("datasets", [])
    defaults = data.get("defaults", {})
    if not isinstance(datasets, list):
        return web.json_response({"ok": False, "error": "datasets 必须是数组"}, status=400)
    try:
        return web.json_response(save_dataset_preset_as(
            str(data.get("name") or data.get("file") or ""),
            datasets,
            defaults if isinstance(defaults, dict) else {},
            stage_schedule_enabled=data.get("stage_schedule_enabled"),
            stage_schedule=data.get("stage_schedule"),
        ))
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_dataset_preset_import(request: web.Request) -> web.Response:
    data = await request.json()
    try:
        return web.json_response(import_dataset_preset(
            str(data.get("name") or data.get("file") or ""),
            str(data.get("content") or ""),
            overwrite=_parse_strict_bool(data, "overwrite"),
        ))
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_dataset_preset_delete(request: web.Request) -> web.Response:
    file = request.query.get("file", "")
    try:
        return web.json_response(delete_dataset_preset(file))
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_dataset_preset_apply(request: web.Request) -> web.Response:
    data = await request.json()
    try:
        return web.json_response(apply_dataset_preset_to_training_config(
            str(data.get("dataset_file") or data.get("file") or ""),
            str(data.get("train_file") or ""),
            data.get("train_content"),
        ))
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)
