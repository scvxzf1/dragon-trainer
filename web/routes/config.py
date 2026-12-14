"""Config REST API routes."""

from __future__ import annotations

import asyncio
from hashlib import sha256
from urllib.parse import quote

from aiohttp import web
from web.services.config.revisioned_text import RevisionConflictError, text_revision
from web.services.config.raw_files import load_raw_file, load_raw_file_snapshot

from library.models.family_registry import model_family_capability_catalog
from web.services.config.dataset_cover import dataset_cover
from web.services.config.dataset_preview_thumbnail import (
    parse_thumbnail_size,
    render_dataset_preview_thumbnail,
)
from web.services.config_service import (
    apply_dataset_preset_to_training_config,
    create_config_file_group,
    delete_dataset_preset,
    delete_raw_file,
    delete_config_file_group,
    diagnose_dataset_presets,
    estimate_training_steps,
    export_config_file_group_archive,
    get_config_file_meta,
    get_field_help,
    get_groups,
    import_dataset_preset,
    load_dataset_editor,
    load_sample_prompts_file,
    list_config_file_groups,
    list_config_files,
    list_dataset_presets,
    list_dataset_preset_images,
    list_methods,
    list_output_runs,
    list_presets,
    list_variants,
    load_merged_config,
    _load_training_config_for_web_run,
    load_dataset_preset,
    load_output_run_config,
    patch_raw_file_values,
    preview_raw_file_patch,
    rename_raw_file,
    restore_system_presets,
    resolve_dataset_preview_image,
    save_raw_file,
    save_dataset_editor,
    save_dataset_preset,
    save_dataset_preset_as,
    save_output_run_config_as,
    save_sample_prompts_file,
    set_user_file_lock,
    set_user_group_lock,
    move_config_file_to_group,
    place_config_file_group,
    place_config_file_in_group,
    rename_config_file_group,
    reorder_config_file_group,
    reorder_config_file_in_group,
    suggest_data_dirs,
    suggest_dataset_dirs,
)


def setup_config_routes(app: web.Application) -> None:
    from web.routes.model_blocks import setup_model_block_routes
    from web.routes.sample_references import setup_sample_reference_routes

    setup_model_block_routes(app)
    setup_sample_reference_routes(app)
    app.router.add_get("/api/methods", handle_methods)
    app.router.add_get("/api/methods/{method}/variants", handle_variants)
    app.router.add_get("/api/presets", handle_presets)
    app.router.add_get("/api/config/model-families", handle_model_families)
    app.router.add_post("/api/config/vram-plan", handle_vram_plan)
    app.router.add_get("/api/config/merged", handle_merged)
    app.router.add_get("/api/config/steps", handle_steps)
    app.router.add_get("/api/config/data-dirs/suggest", handle_data_dirs_suggest)
    app.router.add_get("/api/config/datasets", handle_datasets_get)
    app.router.add_put("/api/config/datasets", handle_datasets_put)
    app.router.add_post("/api/config/datasets/suggest", handle_datasets_suggest)
    app.router.add_get("/api/config/dataset-presets", handle_dataset_presets_list)
    app.router.add_get("/api/config/dataset-presets/diagnose", handle_dataset_presets_diagnose)
    app.router.add_get("/api/config/dataset-presets/read", handle_dataset_preset_read)
    app.router.add_put("/api/config/dataset-presets", handle_dataset_preset_put)
    app.router.add_post("/api/config/dataset-presets/import", handle_dataset_preset_import)
    app.router.add_post("/api/config/dataset-presets/save-as", handle_dataset_preset_save_as)
    app.router.add_delete("/api/config/dataset-presets", handle_dataset_preset_delete)
    app.router.add_post("/api/config/dataset-presets/apply", handle_dataset_preset_apply)
    app.router.add_get("/api/config/dataset-presets/images", handle_dataset_preset_images)
    app.router.add_get("/api/config/dataset-presets/cover", handle_dataset_preset_cover)
    app.router.add_get("/api/config/dataset-presets/thumbnail", handle_dataset_preset_thumbnail)
    app.router.add_get("/api/config/dataset-presets/image", handle_dataset_preset_image)
    app.router.add_get("/api/config/output-runs", handle_output_runs_list)
    app.router.add_get("/api/config/output-runs/read", handle_output_run_read)
    app.router.add_post("/api/config/output-runs/save-as", handle_output_run_save_as)
    app.router.add_get("/api/config/raw", handle_raw_get)
    app.router.add_put("/api/config/raw", handle_raw_put)
    app.router.add_patch("/api/config/raw", handle_raw_patch)
    app.router.add_post("/api/config/raw/patch-preview", handle_raw_patch_preview)
    app.router.add_delete("/api/config/raw", handle_raw_delete)
    app.router.add_post("/api/config/raw/rename", handle_raw_rename)
    app.router.add_post("/api/config/raw/save-as", handle_raw_save_as)
    app.router.add_get("/api/config/sample-prompts", handle_sample_prompts_get)
    app.router.add_put("/api/config/sample-prompts", handle_sample_prompts_put)
    app.router.add_post("/api/config/lock", handle_config_lock)
    app.router.add_post("/api/config/group-lock", handle_config_group_lock)
    app.router.add_post("/api/config/file-groups", handle_file_group_create)
    app.router.add_patch("/api/config/file-groups/{group_id}", handle_file_group_update)
    app.router.add_delete("/api/config/file-groups/{group_id}", handle_file_group_delete)
    app.router.add_post("/api/config/file-groups/move-file", handle_file_group_move_file)
    app.router.add_post("/api/config/file-groups/place", handle_file_group_place)
    app.router.add_post("/api/config/file-groups/reorder-file", handle_file_group_reorder_file)
    app.router.add_post("/api/config/file-groups/reorder-group", handle_file_group_reorder_group)
    app.router.add_get("/api/config/file-groups/{group_id}/export", handle_file_group_export)
    app.router.add_post("/api/config/restore-system", handle_restore_system)
    app.router.add_get("/api/config/files", handle_files)
    app.router.add_get("/api/config/file-groups", handle_file_groups)
    app.router.add_get("/api/config/field-help", handle_field_help)
    app.router.add_get("/api/config/groups", handle_groups)


async def handle_methods(request: web.Request) -> web.Response:
    items = list(list_methods() or [])
    return web.json_response({"ok": True, "items": items})


async def handle_variants(request: web.Request) -> web.Response:
    method = request.match_info["method"]
    items = list(list_variants(method) or [])
    return web.json_response({"ok": True, "items": items, "method": method})


async def handle_presets(request: web.Request) -> web.Response:
    items = list(list_presets() or [])
    return web.json_response({"ok": True, "items": items})


async def handle_model_families(request: web.Request) -> web.Response:
    return web.json_response(
        {"ok": True, "items": list(model_family_capability_catalog())}
    )


async def handle_vram_plan(request: web.Request) -> web.Response:
    from library.training.vram_planner import detect_local_gpu_budget, plan_vram_profiles

    try:
        data = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "请求体必须是合法 JSON"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"ok": False, "error": "请求体必须是对象"}, status=400)

    vram_gib = data.get("vram_gib")
    if vram_gib is None:
        vram_gib = data.get("vram_gb")
    sm = data.get("sm")
    if vram_gib is None or sm is None:
        detected = detect_local_gpu_budget()
        if vram_gib is None:
            if detected is None:
                return web.json_response(
                    {"ok": False, "error": "vram_gib 未提供且当前无可用本地 GPU 探测结果"},
                    status=400,
                )
            vram_gib = detected["vram_gib"]
        if sm is None and detected is not None:
            sm = detected["sm"]

    base_config = data.get("base_config")
    if base_config is not None and not isinstance(base_config, dict):
        return web.json_response({"ok": False, "error": "base_config 必须是对象"}, status=400)

    try:
        result = await asyncio.to_thread(
            plan_vram_profiles,
            model_family=str(data.get("model_family") or "anima"),
            vram_gib=vram_gib,
            sm=sm if sm is not None else (8, 6),
            resolution=int(data.get("resolution", 1024)),
            batch_size=int(data.get("batch_size", 1)),
            lora_rank=int(data.get("lora_rank", 16)),
            task=data.get("task"),
            num_blocks=data.get("num_blocks"),
            include_prequantized=bool(data.get("include_prequantized", True)),
            include_experimental=bool(data.get("include_experimental", False)),
            top_k=int(data.get("top_k", 3)),
            base_config=base_config,
        )
        return web.json_response({"ok": True, **result})
    except (ValueError, TypeError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)


async def handle_merged(request: web.Request) -> web.Response:
    variant = request.query.get("variant", "lora")
    preset = request.query.get("preset", "default")
    methods_subdir = request.query.get("methods_subdir", "gui-methods")
    config_file = request.query.get("config_file")
    try:
        config = (
            _load_training_config_for_web_run(
                variant,
                preset,
                methods_subdir,
                config_file=config_file,
            )
            if config_file
            else load_merged_config(variant, preset, methods_subdir)
        )
        return web.json_response(config)
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_steps(request: web.Request) -> web.Response:
    variant = request.query.get("variant", "lora")
    preset = request.query.get("preset", "default")
    methods_subdir = request.query.get("methods_subdir", "gui-methods")
    config_file = request.query.get("config_file")
    dataset_config = request.query.get("dataset_config")
    options = {"include_buckets": True} if request.query.get("include_buckets") == "1" else {}
    try:
        return web.json_response(
            await asyncio.to_thread(
                estimate_training_steps,
                variant,
                preset,
                methods_subdir,
                config_file=config_file,
                dataset_config=dataset_config,
                **options,
            )
        )
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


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
    overwrite = data.get("overwrite", True)
    if not isinstance(datasets, list):
        return web.json_response({"ok": False, "error": "datasets 必须是数组"}, status=400)
    try:
        return web.json_response(save_dataset_preset(
            str(data.get("file") or ""),
            datasets,
            defaults if isinstance(defaults, dict) else {},
            overwrite=bool(overwrite),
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
            overwrite=bool(data.get("overwrite", False)),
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


async def handle_dataset_preset_cover(request: web.Request) -> web.Response:
    try:
        result = await asyncio.to_thread(dataset_cover, request.query.get("file", ""))
        response = web.json_response(result, headers={"Cache-Control": "private, max-age=60, stale-while-revalidate=300"})
        etag = '"' + sha256(response.body).hexdigest()[:24] + '"'
        response.headers["ETag"] = etag
        if request.headers.get("If-None-Match") == etag:
            return web.Response(status=304, headers={"ETag": etag, "Cache-Control": response.headers["Cache-Control"]})
        return response
    except (ValueError, OSError):
        return web.json_response({"ok": True, "image": None, "reason": "数据集配置不存在、无效或无法读取"},
                                 headers={"Cache-Control": "private, no-store"})


async def handle_dataset_preset_images(request: web.Request) -> web.Response:
    file = request.query.get("file", "")
    source = request.query.get("source", "training")
    try:
        dataset_index = int(request.query.get("dataset_index", "0") or 0)
        limit = int(request.query.get("limit", "120") or 120)
        offset = int(request.query.get("offset", "0") or 0)
        return web.json_response(await asyncio.to_thread(
            list_dataset_preset_images,
            file,
            dataset_index,
            source=source,
            limit=limit,
            offset=offset,
        ))
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_dataset_preset_image(request: web.Request) -> web.StreamResponse:
    file = request.query.get("file", "")
    image = request.query.get("image", "")
    source = request.query.get("source", "training")
    try:
        dataset_index = int(request.query.get("dataset_index", "0") or 0)
        path = await asyncio.to_thread(
            resolve_dataset_preview_image, file, dataset_index, image, source=source
        )
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=403)
    headers = {"Cache-Control": "private, max-age=86400"} if request.query.get("v") else None
    return web.FileResponse(path, headers=headers)


async def handle_dataset_preset_thumbnail(request: web.Request) -> web.StreamResponse:
    file = request.query.get("file", "")
    image = request.query.get("image", "")
    source = request.query.get("source", "training")
    raw_w = request.query.get("w")
    raw_h = request.query.get("h")
    try:
        dataset_index = int(request.query.get("dataset_index", "0") or 0)

        def _load_thumb():
            path = resolve_dataset_preview_image(file, dataset_index, image, source=source)
            if raw_w is not None or raw_h is not None:
                return render_dataset_preview_thumbnail(path, size=parse_thumbnail_size(raw_w, raw_h))
            return render_dataset_preview_thumbnail(path)

        thumbnail = await asyncio.to_thread(_load_thumb)
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=403)

    headers = {
        "Cache-Control": "private, max-age=86400",
        "ETag": thumbnail.etag,
    }
    if request.headers.get("If-None-Match") == thumbnail.etag:
        return web.Response(status=304, headers=headers)
    return web.Response(body=thumbnail.content, content_type=thumbnail.content_type, headers=headers)


async def handle_output_runs_list(request: web.Request) -> web.Response:
    try:
        limit = int(request.query.get("limit", "200") or 200)
        return web.json_response(list_output_runs(limit=limit))
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_output_run_read(request: web.Request) -> web.Response:
    run = request.query.get("run", "")
    kind = request.query.get("kind", "original")
    try:
        return web.json_response(load_output_run_config(run, kind))
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_output_run_save_as(request: web.Request) -> web.Response:
    data = await request.json()
    try:
        return web.json_response(save_output_run_config_as(
            str(data.get("run") or ""),
            str(data.get("name") or data.get("file") or ""),
            str(data.get("target_group") or data.get("group") or ""),
        ))
    except FileNotFoundError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=404)
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_raw_get(request: web.Request) -> web.Response:
    file_path = request.query.get("file", "")
    if not file_path:
        return web.json_response({"ok": False, "error": "缺少 file 参数"}, status=400)
    content, revision = load_raw_file_snapshot(file_path)
    return web.json_response({"file": file_path, "content": content, "revision": revision, "meta": get_config_file_meta(file_path)})


async def handle_raw_put(request: web.Request) -> web.Response:
    data = await request.json()
    file_path = data.get("file", "")
    content = data.get("content", "")
    if not file_path:
        return web.json_response({"ok": False, "error": "缺少 file 参数"}, status=400)
    try:
        ok, msg, warnings = save_raw_file(file_path, content, expected_revision=data.get("revision"))
    except RevisionConflictError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=409)
    if ok:
        return web.json_response({"ok": True, "message": msg, "warnings": warnings, "revision": load_raw_file_snapshot(file_path)[1]})
    return web.json_response({"ok": False, "error": msg, "warnings": warnings}, status=400)


async def handle_raw_patch(request: web.Request) -> web.Response:
    data = await request.json()
    file_path = data.get("file", "")
    values = data.get("values", {})
    content = data.get("content")
    if not file_path:
        return web.json_response({"ok": False, "error": "缺少 file 参数"}, status=400)
    try:
        ok, msg, next_content, changed, warnings = patch_raw_file_values(
            file_path, values, content=content, expected_revision=data.get("revision")
        )
    except RevisionConflictError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=409)
    if ok:
        return web.json_response({
            "ok": True,
            "file": file_path,
            "message": msg,
            "content": next_content,
            "revision": text_revision(next_content),
            "changed": changed,
            "warnings": warnings,
        })
    return web.json_response({"ok": False, "error": msg, "warnings": warnings}, status=400)


async def handle_raw_patch_preview(request: web.Request) -> web.Response:
    data = await request.json()
    file_path = data.get("file", "")
    values = data.get("values", {})
    content = data.get("content")
    if not file_path:
        return web.json_response({"ok": False, "error": "缺少 file 参数"}, status=400)
    ok, msg, next_content, changed, warnings = preview_raw_file_patch(
        file_path, values, content=content
    )
    if ok:
        return web.json_response({
            "ok": True,
            "file": file_path,
            "message": msg,
            "content": next_content,
            "changed": changed,
            "warnings": warnings,
        })
    return web.json_response({"ok": False, "error": msg, "warnings": warnings}, status=400)


async def handle_raw_delete(request: web.Request) -> web.Response:
    file_path = request.query.get("file", "")
    if not file_path:
        try:
            data = await request.json()
        except Exception:
            data = {}
        file_path = data.get("file", "")
    if not file_path:
        return web.json_response({"ok": False, "error": "缺少 file 参数"}, status=400)

    ok, msg = delete_raw_file(file_path)
    if ok:
        return web.json_response({"ok": True, "file": file_path, "message": msg})
    return web.json_response({"ok": False, "error": msg}, status=400)


async def handle_raw_rename(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except (ValueError, UnicodeError):
        return web.json_response({"ok": False, "error": "请求体必须是有效 JSON 对象"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"ok": False, "error": "请求体必须是 JSON 对象"}, status=400)
    source = data.get("source", "")
    target = data.get("target", "")
    if not isinstance(source, str) or not isinstance(target, str):
        return web.json_response({"ok": False, "error": "source 和 target 必须是字符串"}, status=400)
    if not source.strip() or not target.strip():
        return web.json_response({"ok": False, "error": "缺少 source 或 target 参数"}, status=400)
    ok, msg = rename_raw_file(source, target)
    if ok:
        return web.json_response({"ok": True, "file": target, "message": msg})
    return web.json_response({"ok": False, "error": msg}, status=400)


async def handle_raw_save_as(request: web.Request) -> web.Response:
    data = await request.json()
    file_path = data.get("file", "")
    content = data.get("content", "")
    if not file_path:
        return web.json_response({"ok": False, "error": "缺少 file 参数"}, status=400)
    ok, msg, warnings = save_raw_file(file_path, content, overwrite=False)
    if ok:
        return web.json_response({
            "ok": True,
            "file": file_path,
            "message": msg,
            "warnings": warnings,
        })
    return web.json_response({"ok": False, "error": msg}, status=400)


async def handle_sample_prompts_get(request: web.Request) -> web.Response:
    file_path = request.query.get("file", "")
    try:
        return web.json_response(load_sample_prompts_file(file_path or None))
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_sample_prompts_put(request: web.Request) -> web.Response:
    data = await request.json()
    file_path = data.get("file", "")
    train_config_file = data.get("train_config_file", "")
    content = data.get("content", "")
    try:
        return web.json_response(save_sample_prompts_file(
            content,
            file_path or None,
            train_config_file=train_config_file or None,
            expected_revision=data.get("revision"),
        ))
    except RevisionConflictError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=409)
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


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


async def handle_restore_system(request: web.Request) -> web.Response:
    data = await request.json()
    files = data.get("files")
    single_file = data.get("file")
    if isinstance(single_file, str) and single_file:
        files = [single_file]
    elif files is not None and not isinstance(files, list):
        return web.json_response({"ok": False, "error": "files 必须是数组"}, status=400)

    result = restore_system_presets(files)
    status = 200 if result.get("ok") else 400
    return web.json_response(result, status=status)


async def handle_files(request: web.Request) -> web.Response:
    return web.json_response(list_config_files())


async def handle_file_groups(request: web.Request) -> web.Response:
    kind = request.query.get("kind", "training")
    try:
        return web.json_response(list_config_file_groups(kind=kind))
    except ValueError as e:
        return web.json_response({"ok": False, "error": str(e)}, status=400)


async def handle_field_help(request: web.Request) -> web.Response:
    return web.json_response(get_field_help())


async def handle_groups(request: web.Request) -> web.Response:
    return web.json_response(get_groups())
