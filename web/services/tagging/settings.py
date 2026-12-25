"""Configuration and secret handling for the external captioning bridge.

The tagging workbench deliberately keeps provider credentials outside the normal
WebUI settings response.  Non-secret options are stored in an ignored TOML
file, while the API key is stored in a separate ignored file (or supplied via
the environment for deployments).  Callers only receive the public projection
returned by :func:`get_public_settings`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import tomllib
from typing import Any
from urllib.parse import urlsplit

import toml

from library.env import anima_home
from web.services.atomic_io import atomic_write_text

from .memory_log import DEFAULT_LOG_RETENTION_LINES, normalize_log_retention

ROOT = anima_home()
SETTINGS_FILE = ROOT / "configs" / "captioning" / "settings.toml"
SECRETS_FILE = ROOT / ".anima-captioning-secrets.toml"

DEFAULT_SETTINGS: dict[str, Any] = {
    "provider": "openai_compatible",
    "base_url": "https://api.openai.com/v1",
    "model": "",
    "system_prompt": (
        "Describe the image for a training caption. Return one concise caption "
        "as plain text, without markdown or a leading label."
    ),
    "timeout_seconds": 120,
    "retry_count": 2,
    "retry_interval_seconds": 1.5,
    "concurrency": 2,
    "allow_private_network": False,
    "log_retention_lines": DEFAULT_LOG_RETENTION_LINES,
}

_ENV_BASE_URL = ("ANIMA_CAPTIONING_BASE_URL", "ANIMA_TAGGING_BASE_URL", "TAGGING_BASE_URL")
_ENV_MODEL = ("ANIMA_CAPTIONING_MODEL", "ANIMA_TAGGING_MODEL", "TAGGING_MODEL")
_ENV_KEY = ("ANIMA_CAPTIONING_API_KEY", "ANIMA_TAGGING_API_KEY", "TAGGING_API_KEY")


def get_public_settings() -> dict[str, Any]:
    """Return active profile settings without exposing secrets or internals."""

    settings = load_settings()
    profile_id = str(settings.get("_profile_id") or "legacy-openai")
    public_settings = {key: value for key, value in settings.items() if not key.startswith("_")}
    key = get_api_key(profile_id)
    return {
        "ok": True,
        **public_settings,
        "profile_id": profile_id,
        "profile_name": str(settings.get("_profile_name") or "默认外部 API"),
        "api_key_configured": bool(key),
        "api_key_hint": "已配置 API Key" if key else "未配置 API Key",
    }


def load_settings() -> dict[str, Any]:
    """Load the active profile, falling back to the legacy flat schema."""

    # Import lazily to keep the legacy settings module usable while the profile
    # store itself imports the normalization helpers below.
    from .profiles import get_effective_settings, profile_store_exists

    if profile_store_exists():
        return get_effective_settings()
    return _load_legacy_settings()


def _load_legacy_settings() -> dict[str, Any]:
    """Load and normalize the original single-provider settings file."""

    raw = _read_toml(SETTINGS_FILE, "打标设置文件")
    section = {}
    if raw is not None:
        section = raw.get("tagging", raw)
        if ("tagging" in raw and len(raw) != 1) or not isinstance(section, dict) or not section:
            raise ValueError("打标设置文件结构无效")
        _validate_stored_fields(section, DEFAULT_SETTINGS, "打标设置文件")
        if section.get("provider", "openai_compatible") != "openai_compatible":
            raise ValueError("打标设置文件接入类型无效")
    values = {**DEFAULT_SETTINGS, **section}
    env_base = _first_env(_ENV_BASE_URL)
    env_model = _first_env(_ENV_MODEL)
    if env_base:
        values["base_url"] = env_base
    if env_model:
        values["model"] = env_model
    return normalize_settings(values)


def save_settings(data: dict[str, Any] | None) -> dict[str, Any]:
    """Persist non-secret settings and optionally update the API key.

    An empty ``api_key`` keeps the existing key.  ``clear_api_key`` explicitly
    removes the file value; an environment-provided key remains active because
    deployment configuration cannot be mutated by the browser.
    """

    from .profiles import save_active_compat

    return save_active_compat(data)


def _save_legacy_settings(data: dict[str, Any] | None) -> dict[str, Any]:
    payload = data if isinstance(data, dict) else {}
    current = _load_legacy_settings()
    next_values = {**current}
    for key in DEFAULT_SETTINGS:
        if key in payload:
            next_values[key] = payload[key]
    normalized = normalize_settings(next_values)
    _save_with_secret(SETTINGS_FILE, {"tagging": normalized}, payload)
    return get_public_settings()


def get_api_key(profile_id: str | None = None) -> str:
    """Return the active profile key, preferring deployment configuration."""

    from .profiles import get_profile_api_key, profile_store_exists

    if profile_store_exists():
        return get_profile_api_key(profile_id)
    if profile_id and profile_id != "legacy-openai":
        return ""
    return _get_legacy_api_key()


def _get_legacy_api_key() -> str:
    """Return the original single-provider key."""

    env_key = _first_env(_ENV_KEY)
    if env_key:
        return env_key
    raw = _read_secrets()
    return raw.get("secrets", raw).get("api_key", "").strip()


def normalize_settings(values: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize user-controlled values to a small, predictable schema."""

    source = values if isinstance(values, dict) else {}
    base_url = _normalize_base_url(source.get("base_url", DEFAULT_SETTINGS["base_url"]))
    model = str(source.get("model") or "").strip()[:256]
    system_prompt = str(source.get("system_prompt") or DEFAULT_SETTINGS["system_prompt"]).strip()
    if not system_prompt:
        system_prompt = DEFAULT_SETTINGS["system_prompt"]
    return {
        "provider": "openai_compatible",
        "base_url": base_url,
        "model": model,
        "system_prompt": system_prompt[:10000],
        "timeout_seconds": _clamp_int(source.get("timeout_seconds"), 120, 5, 900),
        "retry_count": _clamp_int(source.get("retry_count"), 2, 0, 6),
        "retry_interval_seconds": _clamp_float(source.get("retry_interval_seconds"), 1.5, 0.0, 60.0),
        "concurrency": _clamp_int(source.get("concurrency"), 2, 1, 8),
        "allow_private_network": _as_bool(source.get("allow_private_network"), False),
        "log_retention_lines": normalize_log_retention(source.get("log_retention_lines")),
    }


def validate_endpoint(settings: dict[str, Any] | None = None) -> str:
    """Validate the configured endpoint and enforce the private-network gate."""

    values = normalize_settings(settings or load_settings())
    try:
        parsed = urlsplit(values["base_url"])
        parsed.port
    except ValueError as exc:
        raise ValueError("API URL 的主机或端口无效") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("API URL 必须是带主机名的 http(s) 地址")
    if parsed.username or parsed.password:
        raise ValueError("API URL 不允许嵌入用户名或密码")
    if not values["allow_private_network"] and _is_private_hostname(parsed.hostname):
        raise ValueError("API URL 指向本机或私有网络；如确认安全，请开启“允许私有网络 API”")
    return values["base_url"]


def _normalize_base_url(value: Any) -> str:
    raw = str(value or DEFAULT_SETTINGS["base_url"]).strip().rstrip("/")
    if len(raw) > 2048:
        raise ValueError("API URL 过长")
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("API URL 的主机或端口无效") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("API URL 必须是带主机名的 http(s) 地址")
    if parsed.username or parsed.password:
        raise ValueError("API URL 不允许嵌入用户名或密码")
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("API URL 端口必须在 1 到 65535 之间")
    if parsed.query or parsed.fragment:
        raise ValueError("API URL 不允许包含 query 或 fragment")
    return raw


def _is_private_hostname(hostname: str) -> bool:
    import ipaddress

    host = str(hostname or "").strip().lower().rstrip(".")
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return bool(address.is_private or address.is_loopback or address.is_link_local or address.is_reserved)


def _first_env(names: tuple[str, ...]) -> str:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def _store_exists(path: Path, label: str) -> bool:
    # is_file() alone also returns False for directories and dangling links.
    try:
        path.lstat()
        if not path.is_file():
            raise ValueError(f"{label}不是可读文件")
    except FileNotFoundError:
        return False
    except OSError:
        raise ValueError(f"无法读取{label}") from None
    return True


def _read_toml(path: Path, label: str) -> dict[str, Any] | None:
    """Only an absent store permits initialization. Never expose TOML contents."""
    if not _store_exists(path, label):
        return None
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise ValueError(f"无法读取{label}") from None
    except (ValueError, RecursionError):
        raise ValueError(f"{label} TOML 格式损坏") from None
    if not raw:
        raise ValueError(f"{label}为空或结构无效")
    return raw


def _validate_stored_fields(values: dict[str, Any], schema: dict[str, Any], label: str) -> None:
    """Reject fields that form normalization would silently discard or coerce."""
    for key, value in values.items():
        expected = schema.get(key)
        if isinstance(expected, float):
            try:
                valid = type(value) in (int, float) and math.isfinite(value)
            except OverflowError:
                valid = False
        elif isinstance(expected, list):
            valid = isinstance(value, list) and all(isinstance(item, str) for item in value)
        else:
            valid = expected is not None and type(value) is type(expected)
        if not valid:
            raise ValueError(f"{label}字段格式无效")


def _read_secrets() -> dict[str, Any]:
    raw = _read_toml(SECRETS_FILE, "打标凭据文件") or {}
    profiles = raw.get("profiles", {})
    if not isinstance(profiles, dict):
        raise ValueError("打标凭据文件 profiles 节格式无效")
    for section in (raw, raw.get("secrets", {}), *profiles.values()):
        if not isinstance(section, dict) or not isinstance(section.get("api_key", ""), str):
            raise ValueError("打标凭据文件结构无效")
    return raw


def _write_toml(path: Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    atomic_write_text(target, toml.dumps(payload))
    _restrict_file_permissions(target)


def _save_with_secret(
    path: Path,
    config: dict[str, Any],
    changes: dict[str, Any],
    *,
    profile_id: str | None = None,
) -> None:
    """Called under the profile write lock, including for legacy settings."""

    # Public projections read credentials too. Fail before committing config
    # even when the request doesn't update a key.
    _read_secrets()
    clear = _as_bool(changes.get("clear_api_key"), False)
    candidate = str(changes.get("api_key") or "").strip()
    if not clear and not candidate:
        _write_toml(path, config)
        return
    try:
        previous = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        previous = None
    _write_toml(path, config)
    try:
        _write_secret("" if clear else candidate, profile_id=profile_id)
    except Exception:
        # Do not leave a new endpoint paired with the old key after a failed save.
        if previous is None:
            path.unlink(missing_ok=True)
        else:
            atomic_write_text(path, previous)
        raise


def _write_secret(value: str, *, profile_id: str | None = None) -> None:
    """Update one key in the shared file, including pre-section legacy files."""

    from web.services.config.revisioned_text import locked_text_file

    target = Path(SECRETS_FILE)
    with locked_text_file(target):
        raw = _read_secrets()

        if profile_id is None:
            raw.pop("api_key", None)
            parent, name = raw, "secrets"
        else:
            parent, name = raw.setdefault("profiles", {}), profile_id
        if not isinstance(parent, dict) or not isinstance(parent.get(name, {}), dict):
            raise ValueError("打标凭据节格式无效")
        section = parent.setdefault(name, {})
        if value:
            section["api_key"] = value
        else:
            section.pop("api_key", None)
            if not section:
                parent.pop(name)
            if profile_id is not None and not parent:
                raw.pop("profiles")

        if raw:
            _write_toml(target, raw)
        else:
            try:
                target.unlink(missing_ok=True)
            except OSError as exc:
                raise ValueError("清除 API Key 失败") from exc


def _restrict_file_permissions(path: Path) -> None:
    try:
        path.chmod(0o600)
    except OSError:
        # Windows and some mounted filesystems do not expose POSIX modes.
        pass


def _clamp_int(value: Any, default: int, lower: int, upper: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(lower, min(upper, number))


def _clamp_float(value: Any, default: float, lower: float, upper: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    if number != number:  # NaN
        number = default
    return max(lower, min(upper, number))


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}
