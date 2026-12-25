"""Tagging job inputs, item selection and public snapshot projections."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable


def validate_job_prompts(provider: str, prompt: str, system_prompt: str) -> None:
    # Local taggers do not consume prompts.  Keep the fields in the job
    # snapshot for compatibility, but do not force users to fill them.
    if provider == "openai_compatible" and not prompt:
        raise ValueError("请输入打标提示词")
    if provider == "openai_compatible" and not system_prompt:
        raise ValueError("请输入系统提示词")
    if len(system_prompt) > 10_000 or len(prompt) > 10_000:
        raise ValueError("单条提示词最多支持 10000 个字符")


def requested_items(payload: dict[str, Any], max_items: int) -> list[Any]:
    raw_items = payload.get("items")
    if raw_items is None:
        raw_items = payload.get("images")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("请至少选择一张图片")
    if len(raw_items) > max_items:
        raise ValueError(f"单次最多提交 {max_items} 张图片")
    return raw_items


def queued_item(
    item_id: str,
    item: dict[str, Any],
    resolved: dict[str, Any],
    current: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": item_id,
        "file": resolved["file"],
        "name": resolved["name"],
        "url": str(item.get("url") or resolved.get("url") or ""),
        "thumbnail_url": str(item.get("thumbnail_url") or resolved.get("thumbnail_url") or ""),
        "state": "queued",
        "caption": str(current.get("text") or ""),
        "proposed_caption": "",
        "error": "",
        "commit_error": "",
        "attempts": 0,
        "elapsed_ms": None,
        "_path": resolved["path"],
    }


def select_rerun_items(
    source_job: dict[str, Any], item_ids: list[str] | None
) -> list[dict[str, Any]]:
    source_items = list(source_job.get("items") or [])
    requested_ids = [str(item_id).strip() for item_id in (item_ids or []) if str(item_id).strip()]
    if requested_ids:
        source_by_id = {
            str(item.get("id") or ""): item
            for item in source_items
            if str(item.get("id") or "").strip()
        }
        unknown = [item_id for item_id in requested_ids if item_id not in source_by_id]
        if unknown:
            raise ValueError(f"找不到打标图片：{unknown[0]}")
        selected = []
        seen: set[str] = set()
        for item_id in requested_ids:
            if item_id in seen:
                continue
            seen.add(item_id)
            selected.append(source_by_id[item_id])
    else:
        selected = source_items
    if not selected:
        raise ValueError("没有可重新打标的图片")
    return selected


def run_items(job: dict[str, Any]) -> list[dict[str, Any]]:
    item_ids = job.get("_run_item_ids")
    if not isinstance(item_ids, list) or not item_ids:
        return list(job.get("items") or [])
    wanted = {str(item_id) for item_id in item_ids if str(item_id).strip()}
    if not wanted:
        return list(job.get("items") or [])
    return [item for item in job.get("items") or [] if str(item.get("id") or "") in wanted]


def final_state(job: dict[str, Any]) -> str:
    states = [str(item.get("state") or "") for item in job.get("items") or []]
    successful = {"ready", "committed"}
    if states and all(state in successful for state in states):
        return "completed"
    if any(state in successful for state in states):
        return "partial"
    return "failed"


def job_summary(job: dict[str, Any], format_timestamp: Callable[[Any], str]) -> dict[str, Any]:
    return {
        "id": job["id"],
        "state": job["state"],
        "created_at": job["created_at"],
        "created_at_text": format_timestamp(job["created_at"]),
        "dataset_file": job["dataset_file"],
        "dataset_index": job["dataset_index"],
        "source": job["source"],
        "profile_id": job.get("profile_id", "legacy-openai"),
        "profile_name": job.get("profile_name", "默认外部 API"),
        "total": job["total"],
        "completed": job["completed"],
        "failed": job["failed"],
        "canceled": job["canceled"],
        "model": job["settings"].get("model", ""),
    }


def public_job(job: dict[str, Any], format_timestamp: Callable[[Any], str]) -> dict[str, Any]:
    result = {key: value for key, value in job.items() if key != "items" and not key.startswith("_")}
    result["created_at_text"] = format_timestamp(job["created_at"])
    result["started_at_text"] = format_timestamp(job.get("started_at"))
    result["finished_at_text"] = format_timestamp(job.get("finished_at"))
    result["items"] = []
    for item in job["items"]:
        result["items"].append({key: value for key, value in item.items() if not key.startswith("_")})
    return result


def _public_job_settings(settings: dict[str, Any]) -> dict[str, Any]:
    result = {
        "provider": settings.get("provider", "openai_compatible"),
        "profile_id": settings.get("_profile_id", "legacy-openai"),
        "profile_name": settings.get("_profile_name", "默认外部 API"),
        "base_url": settings.get("base_url", ""),
        "model": settings.get("model", ""),
        "concurrency": settings.get("concurrency", 1),
    }
    if result["provider"] in {"wd14", "cltagger"}:
        result.update(
            {
                "asset_id": settings.get("asset_id", ""),
                "device": settings.get("device", "auto"),
                "gpu_index": settings.get("gpu_index"),
                "batch_size": settings.get("batch_size", 1),
                "general_threshold": settings.get("general_threshold", 0.35),
                "character_threshold": settings.get("character_threshold", 0.85),
                "blacklist": list(settings.get("blacklist") or []) if isinstance(settings.get("blacklist"), list) else [],
            }
        )
        if result["provider"] == "cltagger":
            result.update(
                {
                    key: bool(settings.get(key, default))
                    for key, default in {
                        "add_copyright_tag": True,
                        "add_artist_tag": False,
                        "add_meta_tag": False,
                        "add_model_tag": False,
                        "add_rating_tag": False,
                        "add_quality_tag": False,
                    }.items()
                }
            )
    return result


def _format_timestamp(value: Any) -> str:
    if value is None:
        return ""
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError, OverflowError):
        return ""
