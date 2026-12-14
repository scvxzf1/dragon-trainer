"""WebUI service wrapping five-family cache audit & safe cleanup with DataManagementService guards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from library.datasets.cache_governance import (
    apply_cache_cleanup_plan,
    audit_cache_directory,
    build_cache_cleanup_plan,
)
from web.services.data_cleanup_gate import data_cleanup_lease
from web.services.data_management_service import DataManagementError, DataManagementService


class DataManagementCacheService:
    """Thin service delegating root safety, blockers, and leases to DataManagementService."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self._base = DataManagementService(app)

    def _resolve_scope_dir(self, root_id: Any, relative_path: Any, *, cleanup: bool) -> tuple[dict[str, Any], Path, str]:
        spec = self._base._cleanup_spec(root_id) if cleanup else self._base._spec(root_id)
        self._base._validate_root(spec)
        target_dir, rel = self._base._resolve_path(spec, relative_path or "", allow_root=True)
        if not target_dir.exists() or not target_dir.is_dir():
            raise DataManagementError("目标缓存目录不存在", 404)
        if target_dir.is_symlink():
            raise DataManagementError("不允许操作符号链接目录", 403)
        return spec, target_dir, rel

    def _resolve_optional_image_dir(self, image_root_id: Any, image_relative_path: Any) -> Path | None:
        if not image_root_id:
            return None
        _, img_dir, _ = self._resolve_scope_dir(image_root_id, image_relative_path or "", cleanup=False)
        return img_dir

    def audit(
        self,
        root_id: Any,
        relative_path: Any = "",
        *,
        model_family: str,
        image_root_id: Any = None,
        image_relative_path: Any = "",
        moss_te_quantization: str = "nf4",
        moss_max_token_length: int | None = None,
    ) -> dict[str, Any]:
        _, scope_dir, rel = self._resolve_scope_dir(root_id, relative_path, cleanup=False)
        image_dir = self._resolve_optional_image_dir(image_root_id, image_relative_path)
        try:
            result = audit_cache_directory(
                scope_dir,
                active_family=model_family,
                image_dir=image_dir,
                moss_te_quantization=moss_te_quantization,
                moss_max_token_length=moss_max_token_length,
            )
        except ValueError as exc:
            raise DataManagementError(str(exc), 400) from exc
        return {"ok": True, "root_id": str(root_id), "path": rel, **result}

    def preview_cleanup(
        self,
        root_id: Any,
        relative_path: Any = "",
        *,
        model_family: str,
        categories: Any,
        image_root_id: Any = None,
        image_relative_path: Any = "",
        moss_te_quantization: str = "nf4",
        moss_max_token_length: int | None = None,
    ) -> dict[str, Any]:
        spec, scope_dir, rel = self._resolve_scope_dir(root_id, relative_path, cleanup=True)
        image_dir = self._resolve_optional_image_dir(image_root_id, image_relative_path)
        try:
            plan = build_cache_cleanup_plan(
                scope_dir,
                active_family=model_family,
                categories=categories,
                image_dir=image_dir,
                moss_te_quantization=moss_te_quantization,
                moss_max_token_length=moss_max_token_length,
            )
        except ValueError as exc:
            raise DataManagementError(str(exc), 400) from exc

        targets = [scope_dir] + [scope_dir / item["path"] for item in plan["items"]]
        blocked = self._base._active_blockers(targets, spec["id"])
        return {
            "ok": True,
            "root_id": spec["id"],
            "path": rel,
            "blocked": blocked,
            **plan,
        }

    def cleanup(
        self,
        root_id: Any,
        relative_path: Any = "",
        *,
        model_family: str,
        categories: Any,
        expected_items: Any,
        plan_revision: Any,
        confirmed: Any,
        image_root_id: Any = None,
        image_relative_path: Any = "",
        moss_te_quantization: str = "nf4",
        moss_max_token_length: int | None = None,
    ) -> dict[str, Any]:
        if confirmed is not True:
            raise DataManagementError("必须显式确认清理（confirmed=true）", 400)
        spec, scope_dir, rel = self._resolve_scope_dir(root_id, relative_path, cleanup=True)
        image_dir = self._resolve_optional_image_dir(image_root_id, image_relative_path)

        with data_cleanup_lease():
            try:
                plan = build_cache_cleanup_plan(
                    scope_dir,
                    active_family=model_family,
                    categories=categories,
                    image_dir=image_dir,
                    moss_te_quantization=moss_te_quantization,
                    moss_max_token_length=moss_max_token_length,
                )
            except ValueError as exc:
                raise DataManagementError(str(exc), 400) from exc

            targets = [scope_dir] + [scope_dir / item["path"] for item in plan["items"]]
            blocked = self._base._active_blockers(targets, spec["id"])
            if blocked:
                raise DataManagementError(
                    "存在阻止清理的活跃任务",
                    409,
                    extra={"blocked": blocked, "plan_revision": plan["plan_revision"]},
                )
            try:
                result = apply_cache_cleanup_plan(
                    scope_dir,
                    active_family=model_family,
                    categories=categories,
                    plan_revision=plan_revision,
                    expected_items=expected_items,
                    confirmed=True,
                    image_dir=image_dir,
                    moss_te_quantization=moss_te_quantization,
                    moss_max_token_length=moss_max_token_length,
                )
            except ValueError as exc:
                raise DataManagementError(
                    str(exc),
                    409,
                    extra={"plan_revision": plan["plan_revision"]},
                ) from exc
            self._base._invalidate_cache(spec["path"])
        return {"ok": True, "root_id": spec["id"], "path": rel, **result}
