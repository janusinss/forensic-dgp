"""In-place application version check, resumable staging, and self-updater."""
from __future__ import annotations

from collections.abc import Callable
from email.utils import parsedate_to_datetime
import errno
import hashlib
import hmac
import http.client
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urljoin, urlsplit
import uuid
import zipfile

from .setup_models import ROOT

logger = logging.getLogger(__name__)

APP_VERSION = "0.3.6"
DEFAULT_MANIFEST_URL = "https://forensic-dgp.pages.dev/release.json"
MAX_MANIFEST_BYTES = 64 * 1024
MAX_PACKAGE_BYTES = 2 * 1024**3
MAX_REDIRECT_HOPS = 5
MAX_ZIP_MEMBERS = 50_000
MANIFEST_CACHE_TTL_SECONDS = 300.0
MIN_STAGING_FREE_BUFFER_BYTES = 32 * 1024 * 1024
MAX_LOG_EXCERPT_BYTES = 4096
DEFAULT_DESKTOP_MUTEX_NAME = r"Local\ForensicDGP-Desktop"

BOOT_INSTANCE_ID = uuid.uuid4().hex
BOOT_MONOTONIC = time.monotonic()

_SEMVER_RE = re.compile(r"^(?:0|[1-9]\d{0,3})\.(?:0|[1-9]\d{0,3})\.(?:0|[1-9]\d{0,3})$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_STRICT_DNS_HOST_RE = re.compile(
    r"^(?=.{1,253}$)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$"
)
_PS_SINGLE_QUOTES_RE = re.compile(r"['\u2018\u2019\u201a\u201b]")
_UNSAFE_FILENAME_CHARS_RE = re.compile(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]")

TRUSTED_HTTPS_HOSTS = frozenset({
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "forensic-dgp.pages.dev",
})
TRUSTED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_DETACHED_PROCESS = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
_CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400

_RETRY_BACKOFFS = (0.5, 1.0, 2.0)
_TRANSIENT_HTTP_CODES = frozenset({429, 502, 503, 504})
_CANCELLABLE_STATES = frozenset({"checking", "preflight", "downloading", "verifying", "ready_to_install"})
_NON_CANCELLABLE_STATES = frozenset({"installing", "restarting"})

_WARNED_LEGACY_MANIFEST_ENV = False


class UpdateValidationError(ValueError):
    """Manifest, download URL, or package integrity validation failed."""

    def __init__(self, message: str, *, code: str = "validation_error") -> None:
        super().__init__(message)
        self.code = code


class UpdateDiskSpaceError(UpdateValidationError):
    """Insufficient disk space for update staging or installation."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="insufficient_disk_space")


class UpdateUnavailableError(RuntimeError):
    """Remote update manifest or package could not be retrieved."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: int | None = None,
        code: str = "update_unavailable",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.code = code


class UpdateConflictError(RuntimeError):
    """Update operation conflicts with another active update or workspace job."""

    def __init__(self, message: str, *, code: str = "update_conflict") -> None:
        super().__init__(message)
        self.code = code


class UpdateCancelledError(RuntimeError):
    """Update operation was cancelled cooperatively."""

    def __init__(self, message: str = "Update cancelled by user.") -> None:
        super().__init__(message)
        self.code = "cancelled"


def _parse_version(version: str) -> tuple[int, int, int]:
    """Validate and parse a bounded three-part semantic version string."""
    cleaned = str(version or "").strip()
    if not _SEMVER_RE.fullmatch(cleaned):
        raise UpdateValidationError(f"Invalid version format: {cleaned!r}")
    major, minor, patch = cleaned.split(".")
    return int(major), int(minor), int(patch)


def _is_reparse_point(st: os.stat_result) -> bool:
    return bool(getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


def _assert_ordinary_dir(path: Path) -> None:
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise UpdateValidationError(f"Update directory is inaccessible: {path}") from exc
    if stat.S_ISLNK(st.st_mode) or _is_reparse_point(st) or not stat.S_ISDIR(st.st_mode):
        raise UpdateValidationError(f"Unsafe update directory: {path}")


def _assert_ordinary_file(path: Path) -> None:
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise UpdateValidationError(f"Update file is inaccessible: {path}") from exc
    if stat.S_ISLNK(st.st_mode) or _is_reparse_point(st) or not stat.S_ISREG(st.st_mode):
        raise UpdateValidationError(f"Unsafe update file: {path}")


def _ensure_ordinary_dir(path: Path) -> Path:
    if path.exists() or path.is_symlink():
        _assert_ordinary_dir(path)
    else:
        path.mkdir(parents=True, exist_ok=True)
        _assert_ordinary_dir(path)
    return path


def _updater_root() -> Path:
    override = os.environ.get("DGP_UPDATE_CACHE_DIR", "").strip()
    if override:
        base = Path(override)
    elif os.name == "nt" or os.environ.get("LOCALAPPDATA", "").strip():
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            base = Path(local_app_data) / "DGP" / "updater"
        else:
            base = Path.home() / "AppData" / "Local" / "DGP" / "updater"
    else:
        base = Path.home() / ".cache" / "forensic-dgp" / "updater"

    _ensure_ordinary_dir(base)
    for sub in ("packages", "handoff", "logs"):
        _ensure_ordinary_dir(base / sub)
    return base


def _read_version_from_file(path: Path) -> str | None:
    try:
        if not path.is_file() or path.stat().st_size > MAX_MANIFEST_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            version = str(data.get("version", "")).strip()
            if _SEMVER_RE.fullmatch(version):
                return version
    except (OSError, ValueError, TypeError):
        return None
    return None


def get_current_version() -> str:
    """Resolve the active application version from environment, release metadata, or fallback."""
    env_version = os.environ.get("DGP_APP_VERSION", "").strip()
    if env_version and _SEMVER_RE.fullmatch(env_version):
        return env_version

    version_file = os.environ.get("DGP_VERSION_FILE", "").strip()
    if version_file:
        parsed = _read_version_from_file(Path(version_file))
        if parsed:
            return parsed

    install_root = os.environ.get("DGP_INSTALL_ROOT", "").strip()
    if install_root:
        parsed = _read_version_from_file(Path(install_root) / "release.json")
        if parsed:
            return parsed

    parsed = _read_version_from_file(ROOT / "release.json")
    if parsed:
        return parsed

    return APP_VERSION


def _manifest_source() -> str:
    global _WARNED_LEGACY_MANIFEST_ENV
    primary = os.environ.get("DGP_UPDATE_MANIFEST_FILE")
    if primary:
        return primary.strip()
    legacy = os.environ.get("DGP_UPDATE_MANIFEST_file")
    if legacy:
        if not _WARNED_LEGACY_MANIFEST_ENV:
            _WARNED_LEGACY_MANIFEST_ENV = True
            logger.warning("DGP_UPDATE_MANIFEST_file is deprecated; use DGP_UPDATE_MANIFEST_FILE instead.")
        return legacy.strip()
    url_env = os.environ.get("DGP_UPDATE_MANIFEST_URL")
    if url_env:
        return url_env.strip()
    return DEFAULT_MANIFEST_URL


def _extra_allowed_hosts() -> set[str]:
    raw = os.environ.get("DGP_UPDATE_ALLOWED_HOSTS", "")
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


def _is_windows_drive_path(value: str) -> bool:
    return len(value) >= 2 and value[1] == ":" and value[0].isalpha()


def _user_agent() -> str:
    return f"Forensic-DGP/{get_current_version()}"


def _parse_retry_after(headers) -> int | None:
    if headers is None:
        return None
    raw = headers.get("Retry-After")
    if not raw:
        return None
    cleaned = str(raw).strip()
    if cleaned.isdigit():
        return max(0, min(300, int(cleaned)))
    try:
        dt = parsedate_to_datetime(cleaned)
        if dt is not None:
            delta = int(round(dt.timestamp() - time.time()))
            return max(0, min(300, delta))
    except (TypeError, ValueError, OverflowError):
        return None
    return None


def _validate_download_url(download_url: str, *, allow_local: bool, manifest_host: str) -> tuple[str, Path | None]:
    cleaned = str(download_url or "").strip()
    if not cleaned:
        raise UpdateValidationError("Update manifest is missing download URL.")

    if _is_windows_drive_path(cleaned) or "://" not in cleaned:
        if not allow_local:
            raise UpdateValidationError("Untrusted local download path.")
        return "file", Path(cleaned)

    try:
        parsed = urlsplit(cleaned)
        port = parsed.port
    except ValueError as exc:
        raise UpdateValidationError("Malformed update download URL.") from exc

    if parsed.username is not None or parsed.password is not None or "\\" in parsed.netloc or "%" in parsed.netloc:
        raise UpdateValidationError("Update download URL must not contain userinfo or encoded authority.")

    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()

    if scheme == "file":
        if not allow_local:
            raise UpdateValidationError("Untrusted file:// download URL.")
        return "file", Path(urllib.request.url2pathname(parsed.path))

    if scheme == "http":
        if not allow_local or host not in TRUSTED_LOOPBACK_HOSTS:
            raise UpdateValidationError("Untrusted non-HTTPS download URL.")
        return "http", None

    if scheme == "https":
        if port not in (None, 443):
            raise UpdateValidationError("Untrusted HTTPS port in download URL.")
        if (
            (_STRICT_DNS_HOST_RE.fullmatch(host) and (
                host in TRUSTED_HTTPS_HOSTS
                or host.endswith(".githubusercontent.com")
                or (manifest_host and host == manifest_host)
            ))
            or host in _extra_allowed_hosts()
        ):
            return "https", None
        raise UpdateValidationError(f"Untrusted update download host: {host or 'unknown'}.")

    raise UpdateValidationError("Unsupported download URL scheme.")


class _ValidatedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every redirect hop against host allowlist, scheme downgrade, and hop cap."""

    max_redirections = MAX_REDIRECT_HOPS + 2
    max_repeats = MAX_REDIRECT_HOPS + 2

    def __init__(self, *, initial_scheme: str, manifest_host: str) -> None:
        super().__init__()
        self._initial_scheme = initial_scheme.lower()
        self._manifest_host = manifest_host.lower()

    def _validate_redirect_target(self, req, fp, newurl: str) -> tuple[int, str]:
        hops = getattr(req, "_dgp_redirect_hops", 0) + 1
        if hops > MAX_REDIRECT_HOPS:
            if fp is not None:
                fp.close()
            raise UpdateValidationError("Too many update redirects.")

        try:
            resolved = urljoin(req.full_url, newurl)
            parsed = urlsplit(resolved)
            _ = parsed.port
        except ValueError as exc:
            if fp is not None:
                fp.close()
            raise UpdateValidationError("Malformed update redirect URL.") from exc

        scheme = parsed.scheme.lower()
        if scheme == "file":
            if fp is not None:
                fp.close()
            raise UpdateValidationError("Untrusted file:// download URL.")
        if self._initial_scheme == "https" and scheme != "https":
            if fp is not None:
                fp.close()
            raise UpdateValidationError("Refused insecure HTTP redirect downgrade.")

        try:
            _validate_download_url(
                resolved,
                allow_local=(self._initial_scheme == "http"),
                manifest_host=self._manifest_host,
            )
        except BaseException:
            if fp is not None:
                fp.close()
            raise
        return hops, resolved

    def http_error_302(self, req, fp, code, msg, headers):
        location = headers.get("location") or headers.get("uri")
        if location:
            self._validate_redirect_target(req, fp, location)
        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        hops, resolved = self._validate_redirect_target(req, fp, newurl)
        new_req = super().redirect_request(req, fp, code, msg, headers, resolved)
        if new_req is None:
            return None
        setattr(new_req, "_dgp_redirect_hops", hops)
        for header_name in ("Range", "If-Range", "User-Agent"):
            header_val = req.get_header(header_name)
            if header_val is not None and not new_req.has_header(header_name):
                new_req.add_header(header_name, header_val)
        return new_req


def _build_opener(url: str, *, initial_scheme: str, manifest_host: str) -> urllib.request.OpenerDirector:
    handlers: list[urllib.request.BaseHandler] = [
        _ValidatedRedirectHandler(initial_scheme=initial_scheme, manifest_host=manifest_host),
    ]
    host = (urlsplit(url).hostname or "").lower()
    if host in TRUSTED_LOOPBACK_HOSTS:
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


def _read_local_bytes(path: Path, *, max_bytes: int) -> bytes:
    if not path.is_file():
        raise UpdateUnavailableError("Update manifest file was not found.")
    _assert_ordinary_file(path)
    size = path.stat().st_size
    if size > max_bytes:
        raise UpdateValidationError("Update manifest exceeds size limit.")
    return path.read_bytes()


def _normalize_manifest_payload(raw_bytes: bytes) -> dict:
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise UpdateValidationError("Update manifest is not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise UpdateValidationError("Update manifest must be a JSON object.")

    latest_version = str(payload.get("version", "")).strip()
    _parse_version(latest_version)

    download_url = str(payload.get("downloadUrl") or payload.get("download_url") or "").strip()
    sha256 = str(payload.get("sha256", "")).strip().lower()
    if sha256 and not _SHA256_RE.fullmatch(sha256):
        raise UpdateValidationError("Update manifest has an invalid SHA-256 digest.")

    size_bytes = payload.get("bytes")
    if size_bytes is not None:
        if type(size_bytes) is not int or size_bytes < 1 or size_bytes >= MAX_PACKAGE_BYTES:
            raise UpdateValidationError("Update manifest size metadata is invalid.")

    raw_filename = payload.get("filename")
    sanitized_filename: str | None = None
    if raw_filename is not None:
        if not isinstance(raw_filename, str):
            raise UpdateValidationError("Update manifest filename metadata is invalid.")
        cleaned_fn = _UNSAFE_FILENAME_CHARS_RE.sub("", raw_filename).strip()[:255]
        sanitized_filename = cleaned_fn or None

    checksum_url = str(payload.get("checksumUrl") or payload.get("checksum_url") or "").strip() or None
    notes = str(payload.get("notes") or "")[:4000]
    published_at = payload.get("publishedAt") or payload.get("published_at")
    published_at_str = str(published_at).strip() if published_at else None

    return {
        "schema": payload.get("schema", 1),
        "version": latest_version,
        "download_url": download_url,
        "sha256": sha256,
        "bytes": size_bytes,
        "filename": sanitized_filename,
        "signed": bool(payload.get("signed", False)),
        "preview": bool(payload.get("preview", False)),
        "offline": bool(payload.get("offline", False)),
        "checksum_url": checksum_url,
        "notes": notes,
        "published_at": published_at_str,
    }


def _package_suffix(download_url: str, filename: str | None = None) -> str:
    try:
        url_path = urlsplit(str(download_url or "")).path.lower()
    except ValueError:
        url_path = ""
    if url_path.endswith(".zip"):
        return ".zip"
    if url_path.endswith(".exe"):
        return ".exe"
    if filename:
        fname = str(filename).lower()
        if fname.endswith(".zip"):
            return ".zip"
        if fname.endswith(".exe"):
            return ".exe"
    return ".bin"


def detect_update_mode(package_suffix: str | None = None) -> str:
    """Resolve the truthful install mode for the active environment and package type."""
    install_root_str = os.environ.get("DGP_INSTALL_ROOT", "").strip()
    install_root = Path(install_root_str) if install_root_str else None
    inplace_mode = os.environ.get("DGP_INPLACE_UPDATE_MODE", "").strip().lower()
    desktop_exe = (install_root / "ForensicDGP.exe") if install_root else None
    extract_root = os.environ.get("DGP_UPDATE_TARGET_ROOT", "").strip()
    suffix = (package_suffix or "").lower()

    if (
        inplace_mode != "reload"
        and install_root is not None
        and desktop_exe is not None
        and desktop_exe.is_file()
        and (not suffix or suffix == ".exe")
    ):
        return "desktop_installer"

    if suffix == ".zip" and (extract_root or inplace_mode == "reload"):
        return "reload"

    if not suffix and inplace_mode == "reload":
        return "reload"

    return "standalone_installer"


def _write_json_atomic(path: Path, content: str) -> None:
    _ensure_ordinary_dir(path.parent)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _ps_single_quote(value: str) -> str:
    return "'" + _PS_SINGLE_QUOTES_RE.sub(lambda m: m.group(0) * 2, value) + "'"


def _release_metadata_payload(manifest: dict) -> str:
    record = {
        "schema": manifest.get("schema", 1),
        "version": manifest["version"],
        "filename": manifest.get("filename") or f"ForensicDGP_Setup-{manifest['version']}.exe",
        "sha256": manifest["sha256"],
        "downloadUrl": manifest["download_url"],
    }
    if manifest.get("bytes") is not None:
        record["bytes"] = manifest["bytes"]
    return json.dumps(record, indent=2) + "\n"


def _verify_file_sha256(
    path: Path,
    expected_sha256: str,
    expected_bytes: int | None = None,
    *,
    cancel_event: threading.Event | None = None,
) -> int:
    """Stream-verify an ordinary file's exact size and SHA-256 digest."""
    if not _SHA256_RE.fullmatch(expected_sha256):
        raise UpdateValidationError("Update manifest is missing a valid SHA-256 digest.")
    if not path.exists() and not path.is_symlink():
        raise UpdateValidationError("Update package file is missing.")
    _assert_ordinary_file(path)

    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise UpdateCancelledError()
            chunk = fh.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total >= MAX_PACKAGE_BYTES:
                raise UpdateValidationError("Update package exceeds maximum size limit.")
            hasher.update(chunk)

    if expected_bytes is not None and total != expected_bytes:
        raise UpdateValidationError("Downloaded update package size does not match manifest.")
    if not hmac.compare_digest(hasher.hexdigest(), expected_sha256):
        raise UpdateValidationError("Update package SHA-256 verification failed.")
    return total


def _canonical_package_path(manifest: dict) -> Path:
    packages_dir = _updater_root() / "packages"
    suffix = _package_suffix(manifest["download_url"], manifest.get("filename"))
    version = manifest["version"]
    sha_prefix = manifest["sha256"][:16]
    return packages_dir / f"ForensicDGP-{version}-{sha_prefix}{suffix}"


def _existing_ancestor(path: Path) -> Path:
    current = path
    while not current.exists():
        parent = current.parent
        if parent == current:
            break
        current = parent
    return current


def _same_volume(path_a: Path, path_b: Path) -> bool:
    resolved_a = _existing_ancestor(path_a).resolve()
    resolved_b = _existing_ancestor(path_b).resolve()
    if os.name == "nt":
        drive_a = os.path.splitdrive(str(resolved_a))[0].upper()
        drive_b = os.path.splitdrive(str(resolved_b))[0].upper()
        if drive_a and drive_b:
            return drive_a == drive_b
    try:
        return os.stat(resolved_a).st_dev == os.stat(resolved_b).st_dev
    except OSError:
        return True


def _check_disk_space(
    staging_dir: Path,
    target_dir: Path | None,
    expected_bytes: int | None,
    resumed_bytes: int,
) -> None:
    min_free_override = os.environ.get("DGP_UPDATE_MIN_FREE_BYTES", "").strip()
    buffer_bytes = MIN_STAGING_FREE_BUFFER_BYTES
    if min_free_override:
        try:
            parsed = int(min_free_override)
            if parsed >= 0:
                buffer_bytes = parsed
        except ValueError:
            pass

    size_hint = expected_bytes or 0
    remaining_dl = max(0, size_hint - max(0, resumed_bytes))
    staging_needed = remaining_dl + buffer_bytes
    target_needed = (int(size_hint * 1.25) + buffer_bytes) if target_dir is not None else 0

    staging_free = shutil.disk_usage(_existing_ancestor(staging_dir)).free
    if target_dir is not None:
        if _same_volume(staging_dir, target_dir):
            combined_needed = remaining_dl + int(size_hint * 1.25) + buffer_bytes
            if staging_free < combined_needed:
                raise UpdateDiskSpaceError("Insufficient free disk space for update staging and installation.")
            return
        if staging_free < staging_needed:
            raise UpdateDiskSpaceError("Insufficient free disk space for update staging.")
        target_free = shutil.disk_usage(_existing_ancestor(target_dir)).free
        if target_free < target_needed:
            raise UpdateDiskSpaceError("Insufficient free disk space on the installation drive.")
        return

    if staging_free < staging_needed:
        raise UpdateDiskSpaceError("Insufficient free disk space for update staging.")


def _safe_extract_zip(archive_path: Path, target_dir: Path) -> None:
    target_resolved = target_dir.resolve()
    target_resolved.mkdir(parents=True, exist_ok=True)
    _assert_ordinary_dir(target_resolved)

    total_extracted = 0
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            members = zf.infolist()
            if len(members) > MAX_ZIP_MEMBERS:
                raise UpdateValidationError("Archive exceeds maximum allowed file count.")

            for member in members:
                unix_mode = (member.external_attr >> 16) & 0o170000
                if stat.S_ISLNK(unix_mode):
                    raise UpdateValidationError("Archive contains an unsafe symlink.")

                name = member.filename.replace("\\", "/")
                if not name or name.startswith("/") or _is_windows_drive_path(name):
                    raise UpdateValidationError("Archive contains an unsafe path.")
                parts = [part for part in name.split("/") if part not in ("", ".")]
                if not parts and not member.is_dir():
                    raise UpdateValidationError("Archive contains an unsafe path.")
                if any(part == ".." or ":" in part for part in parts):
                    raise UpdateValidationError("Archive contains path traversal.")
                dest = (target_resolved / Path(*parts)).resolve() if parts else target_resolved
                if not dest.is_relative_to(target_resolved):
                    raise UpdateValidationError("Archive target escaped installation directory.")
                if member.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, dest.open("wb") as out:
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        total_extracted += len(chunk)
                        if total_extracted >= MAX_PACKAGE_BYTES:
                            raise UpdateValidationError("Extracted archive exceeds maximum size limit.")
                        out.write(chunk)
    except UpdateValidationError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError) as exc:
        raise UpdateValidationError("Update archive is invalid or corrupted.") from exc


def _apply_zip_bundle_atomic(
    archive_path: Path,
    target_dir: Path | None,
    version_file: Path | None,
    metadata_text: str,
) -> None:
    if target_dir is None:
        if version_file is not None:
            _write_json_atomic(version_file, metadata_text)
        return

    target_resolved = target_dir.resolve()
    parent = target_resolved.parent
    parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}-{secrets.token_hex(4)}"
    stage_dir = parent / f".{target_resolved.name}.stage-{token}"
    backup_dir = parent / f".{target_resolved.name}.bak-{token}"
    moved_existing = False
    swapped_new = False

    try:
        _safe_extract_zip(archive_path, stage_dir)
        if target_resolved.exists():
            os.rename(target_resolved, backup_dir)
            moved_existing = True
        os.rename(stage_dir, target_resolved)
        swapped_new = True
        if version_file is not None:
            _write_json_atomic(version_file, metadata_text)
    except BaseException:
        if swapped_new:
            shutil.rmtree(target_resolved, ignore_errors=True)
        if moved_existing and backup_dir.exists() and not target_resolved.exists():
            try:
                os.rename(backup_dir, target_resolved)
            except OSError:
                pass
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    else:
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def _read_last_install_result() -> dict | None:
    try:
        result_path = _updater_root() / "last_install_result.json"
        if not result_path.exists() or result_path.is_symlink():
            return None
        _assert_ordinary_file(result_path)
        if result_path.stat().st_size > MAX_MANIFEST_BYTES:
            return None
        data = json.loads(result_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError, UpdateValidationError):
        return None


def _write_last_install_result(payload: dict) -> None:
    try:
        result_path = _updater_root() / "last_install_result.json"
        _write_json_atomic(result_path, json.dumps(payload, indent=2) + "\n")
    except (OSError, UpdateValidationError):
        pass


def _build_handoff_script(installer_path: Path, config_path: Path) -> str:
    """Build detached PowerShell 5.1 desktop handoff script using JSON config and Win32 quoting."""
    return "\n".join([
        "$ErrorActionPreference = 'Stop'",
        f"$installer = {_ps_single_quote(str(installer_path))}",
        f"$configPath = {_ps_single_quote(str(config_path))}",
        "",
        "function Quote-Win32Arg {",
        "    param([string]$Value)",
        "    if ($null -eq $Value) { return '\"\"' }",
        "    $escaped = [System.Text.RegularExpressions.Regex]::Replace($Value, '(\\\\*)\\\"', '$1$1\\\"')",
        "    $escaped = [System.Text.RegularExpressions.Regex]::Replace($escaped, '(\\\\+)$', '$1$1')",
        "    return '\"' + $escaped + '\"'",
        "}",
        "",
        "function Test-DesktopMutexHeld {",
        "    param([string]$Name)",
        "    if ([string]::IsNullOrWhiteSpace($Name)) { return $false }",
        "    $mutex = $null",
        "    try {",
        "        $mutex = [System.Threading.Mutex]::OpenExisting($Name)",
        "        return $true",
        "    } catch {",
        "        $ex = $_.Exception",
        "        while ($null -ne $ex) {",
        "            if ($ex -is [System.Threading.WaitHandleCannotBeOpenedException]) {",
        "                return $false",
        "            }",
        "            if ($ex -is [System.UnauthorizedAccessException]) {",
        "                return $true",
        "            }",
        "            $ex = $ex.InnerException",
        "        }",
        "        return $false",
        "    } finally {",
        "        if ($null -ne $mutex) {",
        "            $mutex.Dispose()",
        "        }",
        "    }",
        "}",
        "",
        "function Read-LogExcerpt {",
        "    param([string]$LogPath, [int]$MaxBytes = 4096)",
        "    if ([string]::IsNullOrWhiteSpace($LogPath) -or -not (Test-Path -LiteralPath $LogPath)) { return '' }",
        "    try {",
        "        $bytes = [System.IO.File]::ReadAllBytes($LogPath)",
        "        if ($bytes.Length -gt $MaxBytes) {",
        "            $start = $bytes.Length - $MaxBytes",
        "            $slice = New-Object byte[] $MaxBytes",
        "            [System.Array]::Copy($bytes, $start, $slice, 0, $MaxBytes)",
        "            $bytes = $slice",
        "        }",
        "        return [System.Text.Encoding]::UTF8.GetString($bytes).Trim()",
        "    } catch {",
        "        return ''",
        "    }",
        "}",
        "",
        "function Write-InstallResult {",
        "    param([string]$ResultPath, [hashtable]$Payload)",
        "    if ([string]::IsNullOrWhiteSpace($ResultPath)) { return }",
        "    $parent = Split-Path -Parent $ResultPath",
        "    if ($parent -and -not (Test-Path -LiteralPath $parent)) {",
        "        New-Item -ItemType Directory -Path $parent -Force | Out-Null",
        "    }",
        "    $tmp = $ResultPath + '.' + $PID + '.tmp'",
        "    $json = ($Payload | ConvertTo-Json -Depth 6) + \"`n\"",
        "    [System.IO.File]::WriteAllText($tmp, $json, [System.Text.UTF8Encoding]::new($false))",
        "    Move-Item -LiteralPath $tmp -Destination $ResultPath -Force",
        "}",
        "",
        "$cfg = $null",
        "$exePath = $null",
        "$appClosed = $false",
        "$shouldRelaunch = $false",
        "$relaunchEnabled = $true",
        "try {",
        "    $cfg = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json",
        "    $installerPath = [string]$cfg.installer_path",
        "    $installRoot = [string]$cfg.install_root",
        "    $exePath = Join-Path $installRoot 'ForensicDGP.exe'",
        "    $releaseFile = Join-Path $installRoot 'release.json'",
        "    $logPath = [string]$cfg.log_path",
        "    $resultPath = [string]$cfg.result_path",
        "    $mutexName = [string]$cfg.mutex_name",
        "    $serverPid = if ($null -ne $cfg.server_pid) { [int]$cfg.server_pid } else { 0 }",
        "    $closeTimeout = if ($null -ne $cfg.close_timeout_seconds) { [double]$cfg.close_timeout_seconds } else { 20.0 }",
        "    $initialDelayMs = if ($null -ne $cfg.initial_delay_ms) { [int]$cfg.initial_delay_ms } else { 500 }",
        "    $relaunchEnabled = if ($null -ne $cfg.relaunch_desktop) { [bool]$cfg.relaunch_desktop } else { $true }",
        "",
        "    if ($initialDelayMs -gt 0) {",
        "        Start-Sleep -Milliseconds $initialDelayMs",
        "    }",
        "",
        "    if (Test-Path -LiteralPath $exePath) {",
        "        try {",
        "            $closePsi = [System.Diagnostics.ProcessStartInfo]::new()",
        "            $closePsi.FileName = $exePath",
        "            $closePsi.Arguments = '--request-close'",
        "            $closePsi.UseShellExecute = $false",
        "            $closePsi.CreateNoWindow = $true",
        "            $closeProc = [System.Diagnostics.Process]::Start($closePsi)",
        "            if ($null -ne $closeProc) {",
        "                [void]$closeProc.WaitForExit(5000)",
        "                $closeProc.Dispose()",
        "            }",
        "        } catch {",
        "        }",
        "    }",
        "",
        "    $deadline = [DateTime]::UtcNow.AddSeconds($closeTimeout)",
        "    $serverAlive = $false",
        "    $mutexHeld = $false",
        "    while ($true) {",
        "        $serverAlive = $false",
        "        if ($serverPid -gt 0 -and $serverPid -ne $PID) {",
        "            $srvProc = Get-Process -Id $serverPid -ErrorAction SilentlyContinue",
        "            if ($null -ne $srvProc) { $serverAlive = $true }",
        "        }",
        "        $mutexHeld = Test-DesktopMutexHeld -Name $mutexName",
        "        if ((-not $serverAlive) -and (-not $mutexHeld)) {",
        "            break",
        "        }",
        "        if ([DateTime]::UtcNow -ge $deadline) {",
        "            break",
        "        }",
        "        Start-Sleep -Milliseconds 200",
        "    }",
        "",
        "    if ($serverAlive -or $mutexHeld) {",
        "        Write-InstallResult -ResultPath $resultPath -Payload @{",
        "            status = 'failed'",
        "            code = 'app_close_timeout'",
        "            exit_code = $null",
        "            target_version = [string]$cfg.target_version",
        "            previous_version = [string]$cfg.previous_version",
        "            installed_version = $null",
        "            log_path = $logPath",
        "            log_excerpt = 'Timed out waiting for ForensicDGP desktop application and server to close.'",
        "            timestamp = [DateTime]::UtcNow.ToString('o')",
        "        }",
        "        exit 0",
        "    }",
        "    $appClosed = $true",
        "",
        "    $actualHash = (Get-FileHash -LiteralPath $installerPath -Algorithm SHA256).Hash.ToLowerInvariant()",
        "    if ($actualHash -ne ([string]$cfg.expected_sha256).ToLowerInvariant()) {",
        "        Remove-Item -LiteralPath $installerPath -Force -ErrorAction SilentlyContinue",
        "        Write-InstallResult -ResultPath $resultPath -Payload @{",
        "            status = 'failed'",
        "            code = 'sha256_mismatch'",
        "            exit_code = $null",
        "            target_version = [string]$cfg.target_version",
        "            previous_version = [string]$cfg.previous_version",
        "            installed_version = $null",
        "            log_path = $logPath",
        "            log_excerpt = 'Installer SHA-256 verification failed prior to execution.'",
        "            timestamp = [DateTime]::UtcNow.ToString('o')",
        "        }",
        "        $shouldRelaunch = $relaunchEnabled",
        "        exit 0",
        "    }",
        "",
        "    $installDirClean = $installRoot.TrimEnd('\\')",
        "    $innoArgs = '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CLOSEAPPLICATIONS ' + (Quote-Win32Arg ('/DIR=' + $installDirClean)) + ' ' + (Quote-Win32Arg ('/LOG=' + $logPath))",
        "    $psi = [System.Diagnostics.ProcessStartInfo]::new()",
        "    $psi.FileName = $installerPath",
        "    $psi.Arguments = $innoArgs",
        "    $psi.UseShellExecute = $false",
        "    $psi.CreateNoWindow = $true",
        "    $proc = [System.Diagnostics.Process]::Start($psi)",
        "    $proc.WaitForExit()",
        "    $exitCode = [int]$proc.ExitCode",
        "    $proc.Dispose()",
        "",
        "    $logExcerpt = Read-LogExcerpt -LogPath $logPath -MaxBytes 4096",
        "    if ($exitCode -eq 0) {",
        "        $installedVersion = $null",
        "        if (Test-Path -LiteralPath $releaseFile) {",
        "            try {",
        "                $relObj = Get-Content -LiteralPath $releaseFile -Raw -Encoding UTF8 | ConvertFrom-Json",
        "                if ($null -ne $relObj -and $relObj.version) {",
        "                    $installedVersion = [string]$relObj.version",
        "                }",
        "            } catch {",
        "            }",
        "        }",
        "        Write-InstallResult -ResultPath $resultPath -Payload @{",
        "            status = 'succeeded'",
        "            code = 'ok'",
        "            exit_code = 0",
        "            target_version = [string]$cfg.target_version",
        "            previous_version = [string]$cfg.previous_version",
        "            installed_version = $installedVersion",
        "            log_path = $logPath",
        "            log_excerpt = $logExcerpt",
        "            timestamp = [DateTime]::UtcNow.ToString('o')",
        "        }",
        "        Remove-Item -LiteralPath $installerPath -Force -ErrorAction SilentlyContinue",
        "        $shouldRelaunch = $relaunchEnabled",
        "    } else {",
        "        Write-InstallResult -ResultPath $resultPath -Payload @{",
        "            status = 'failed'",
        "            code = 'installer_failed'",
        "            exit_code = $exitCode",
        "            target_version = [string]$cfg.target_version",
        "            previous_version = [string]$cfg.previous_version",
        "            installed_version = $null",
        "            log_path = $logPath",
        "            log_excerpt = $logExcerpt",
        "            timestamp = [DateTime]::UtcNow.ToString('o')",
        "        }",
        "        $shouldRelaunch = $relaunchEnabled",
        "    }",
        "} catch {",
        "    if ($appClosed) {",
        "        $shouldRelaunch = $relaunchEnabled",
        "    }",
        "    if ($null -ne $cfg -and $cfg.result_path) {",
        "        try {",
        "            Write-InstallResult -ResultPath ([string]$cfg.result_path) -Payload @{",
        "                status = 'failed'",
        "                code = 'handoff_exception'",
        "                exit_code = $null",
        "                target_version = [string]$cfg.target_version",
        "                previous_version = [string]$cfg.previous_version",
        "                installed_version = $null",
        "                log_path = [string]$cfg.log_path",
        "                log_excerpt = $_.Exception.Message",
        "                timestamp = [DateTime]::UtcNow.ToString('o')",
        "            }",
        "        } catch {",
        "        }",
        "    }",
        "} finally {",
        "    if ($shouldRelaunch -and $exePath -and (Test-Path -LiteralPath $exePath)) {",
        "        try {",
        "            $relaunchPsi = [System.Diagnostics.ProcessStartInfo]::new()",
        "            $relaunchPsi.FileName = $exePath",
        "            $relaunchPsi.UseShellExecute = $false",
        "            [void][System.Diagnostics.Process]::Start($relaunchPsi)",
        "        } catch {",
        "        }",
        "    }",
        "    Remove-Item -LiteralPath $configPath -Force -ErrorAction SilentlyContinue",
        "    Remove-Item -LiteralPath $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue",
        "}",
        "",
    ])


def _prepare_desktop_handoff_files(
    installer_path: Path,
    install_root: Path,
    manifest: dict,
    *,
    previous_version: str,
    server_pid: int | None = None,
    mutex_name: str | None = None,
    close_timeout_seconds: float | None = None,
    initial_delay_ms: int = 500,
    relaunch_desktop: bool = True,
) -> tuple[Path, Path]:
    updater_root = _updater_root()
    handoff_dir = updater_root / "handoff"
    logs_dir = updater_root / "logs"
    token = secrets.token_hex(8)
    config_path = handoff_dir / f"handoff-{token}.json"
    script_path = handoff_dir / f"handoff-{token}.ps1"
    log_path = logs_dir / f"inno-install-{manifest['version']}.log"
    result_path = updater_root / "last_install_result.json"

    timeout_val = close_timeout_seconds
    if timeout_val is None:
        env_timeout = os.environ.get("DGP_HANDOFF_CLOSE_TIMEOUT_SECONDS", "").strip()
        if env_timeout:
            try:
                timeout_val = max(0.2, float(env_timeout))
            except ValueError:
                timeout_val = 20.0
        else:
            timeout_val = 20.0

    resolved_mutex = (
        mutex_name
        if mutex_name is not None
        else os.environ.get("DGP_DESKTOP_MUTEX_NAME", DEFAULT_DESKTOP_MUTEX_NAME)
    )

    config_payload = {
        "schema": 1,
        "installer_path": str(installer_path),
        "expected_sha256": manifest["sha256"],
        "install_root": str(install_root),
        "target_version": manifest["version"],
        "previous_version": previous_version,
        "server_pid": os.getpid() if server_pid is None else int(server_pid),
        "mutex_name": resolved_mutex,
        "close_timeout_seconds": timeout_val,
        "initial_delay_ms": int(initial_delay_ms),
        "log_path": str(log_path),
        "result_path": str(result_path),
        "relaunch_desktop": bool(relaunch_desktop),
    }

    _write_json_atomic(config_path, json.dumps(config_payload, indent=2) + "\n")
    script_body = _build_handoff_script(installer_path, config_path)
    try:
        script_path.write_text(script_body, encoding="utf-8-sig")
    except BaseException:
        config_path.unlink(missing_ok=True)
        script_path.unlink(missing_ok=True)
        raise

    return script_path, config_path


def _launch_desktop_inplace_updater(
    installer_path: Path,
    install_root: Path,
    manifest: dict,
    *,
    previous_version: str | None = None,
) -> None:
    """Spawn a detached PowerShell helper to install in-place and relaunch ForensicDGP.exe."""
    script_path, config_path = _prepare_desktop_handoff_files(
        installer_path,
        install_root,
        manifest,
        previous_version=previous_version or get_current_version(),
    )

    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-WindowStyle",
        "Hidden",
        "-File",
        str(script_path),
    ]
    spawn_kwargs = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    base_flags = _DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP
    try:
        try:
            subprocess.Popen(cmd, creationflags=base_flags | _CREATE_BREAKAWAY_FROM_JOB, **spawn_kwargs)
        except PermissionError:
            subprocess.Popen(cmd, creationflags=base_flags, **spawn_kwargs)
    except BaseException:
        config_path.unlink(missing_ok=True)
        script_path.unlink(missing_ok=True)
        raise


def schedule_process_restart(delay_seconds: float = 0.5) -> bool:
    """Schedule a clean server restart/reload after returning the HTTP response."""
    in_test_harness = "unittest" in sys.modules or "pytest" in sys.modules
    if in_test_harness and os.environ.get("DGP_ENABLE_SELF_RESTART", "") != "1":
        return True

    def _restart() -> None:
        if os.environ.get("DGP_SELF_RESTART_EXEC", "") == "1":
            os.execv(sys.executable, [sys.executable, *sys.argv])
        else:
            os.kill(os.getpid(), signal.SIGTERM)

    timer = threading.Timer(delay_seconds, _restart)
    timer.daemon = True
    timer.start()
    return True


def _empty_progress() -> dict:
    return {
        "downloaded_bytes": 0,
        "total_bytes": None,
        "percent": None,
        "speed_bps": 0.0,
        "eta_seconds": None,
        "resumed_from_bytes": 0,
        "cache_hit": False,
    }


class UpdateManager:
    """Single-flight finite state machine for checking, staging, and installing updates."""

    def __init__(self) -> None:
        self._state_lock = threading.RLock()
        self._cond = threading.Condition(self._state_lock)
        self._op_lock = threading.Lock()
        self._cancel_event = threading.Event()

        self._seq = 1
        self._state = "idle"
        self._latest_version: str | None = None
        self._update_available = False
        self._manifest: dict | None = None
        self._progress = _empty_progress()
        self._cached_installer_path: str | None = None
        self._error: dict | None = None
        self._active_thread: threading.Thread | None = None

        # Keyed by (updater_root_str, source) -> dict
        self._manifest_cache: dict[tuple[str, str], dict] = {}
        # Keyed by (resolved_path_str, mtime_ns, size) -> normalized manifest
        self._local_manifest_cache: dict[tuple[str, int, int], dict] = {}

    def reset(self) -> None:
        """Reset transient in-memory state (primarily for isolated tests)."""
        self._cancel_event.clear()
        with self._state_lock:
            self._seq += 1
            self._state = "idle"
            self._latest_version = None
            self._update_available = False
            self._manifest = None
            self._progress = _empty_progress()
            self._cached_installer_path = None
            self._error = None
            self._manifest_cache.clear()
            self._local_manifest_cache.clear()
            self._cond.notify_all()

    def _transition(
        self,
        state: str,
        *,
        latest_version: str | None | object = ...,
        update_available: bool | object = ...,
        manifest: dict | None | object = ...,
        progress: dict | object = ...,
        cached_installer_path: str | None | object = ...,
        error: dict | None | object = ...,
    ) -> int:
        with self._state_lock:
            self._state = state
            if latest_version is not ...:
                self._latest_version = latest_version  # type: ignore[assignment]
            if update_available is not ...:
                self._update_available = bool(update_available)
            if manifest is not ...:
                self._manifest = dict(manifest) if isinstance(manifest, dict) else None
            if progress is not ...:
                self._progress = dict(progress)  # type: ignore[arg-type]
            if cached_installer_path is not ...:
                self._cached_installer_path = cached_installer_path  # type: ignore[assignment]
            if error is not ...:
                self._error = dict(error) if isinstance(error, dict) else None
            self._seq += 1
            self._cond.notify_all()
            return self._seq

    def _update_progress(
        self,
        *,
        downloaded_bytes: int,
        total_bytes: int | None,
        speed_bps: float,
        eta_seconds: float | None,
        resumed_from_bytes: int,
        cache_hit: bool = False,
    ) -> None:
        percent: float | None = None
        if total_bytes and total_bytes > 0:
            percent = round(min(100.0, (downloaded_bytes / total_bytes) * 100.0), 2)
        with self._state_lock:
            self._progress = {
                "downloaded_bytes": int(downloaded_bytes),
                "total_bytes": int(total_bytes) if total_bytes is not None else None,
                "percent": percent,
                "speed_bps": round(float(speed_bps), 2),
                "eta_seconds": round(float(eta_seconds), 2) if eta_seconds is not None else None,
                "resumed_from_bytes": int(resumed_from_bytes),
                "cache_hit": bool(cache_hit),
            }
            self._seq += 1
            self._cond.notify_all()

    def get_status(self, *, busy: bool = False) -> dict:
        with self._state_lock:
            manifest_copy = dict(self._manifest) if self._manifest else None
            suffix = (
                _package_suffix(manifest_copy.get("download_url", ""), manifest_copy.get("filename"))
                if manifest_copy
                else None
            )
            snapshot = {
                "instance_id": BOOT_INSTANCE_ID,
                "seq": self._seq,
                "state": self._state,
                "mode": detect_update_mode(suffix),
                "current_version": get_current_version(),
                "latest_version": self._latest_version,
                "update_available": self._update_available,
                "manifest": manifest_copy,
                "progress": dict(self._progress),
                "busy": bool(busy),
                "op_active": self._op_lock.locked(),
                "can_cancel": self._state in _CANCELLABLE_STATES,
                "cached_installer_path": self._cached_installer_path,
                "error": dict(self._error) if self._error else None,
                "last_install_result": _read_last_install_result(),
            }
        return snapshot

    def _enter_installing_locked(self, cached_installer_path: str | None) -> int:
        with self._state_lock:
            if self._cancel_event.is_set():
                raise UpdateCancelledError()
            self._state = "installing"
            self._cached_installer_path = cached_installer_path
            self._error = None
            self._seq += 1
            self._cond.notify_all()
            return self._seq

    def wait_for_change(
        self,
        last_seq: int,
        timeout: float = 1.0,
        busy_probe: Callable[[], bool] | None = None,
    ) -> tuple[bool, dict]:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout=max(0.05, float(timeout)))
            changed = self._seq != last_seq
        busy = bool(busy_probe()) if busy_probe is not None else False
        return changed, self.get_status(busy=busy)

    def _manifest_cache_file(self) -> Path:
        return _updater_root() / "manifest_cache.json"

    def _load_persisted_manifest_entry(self, source: str) -> dict | None:
        cache_file = self._manifest_cache_file()
        try:
            if not cache_file.exists() or cache_file.is_symlink():
                return None
            _assert_ordinary_file(cache_file)
            if cache_file.stat().st_size > MAX_MANIFEST_BYTES * 2:
                return None
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("source") == source and isinstance(data.get("manifest"), dict):
                return data
        except (OSError, ValueError, TypeError, UpdateValidationError):
            return None
        return None

    def _persist_manifest_entry(self, source: str, entry: dict) -> None:
        try:
            payload = {
                "source": source,
                "etag": entry.get("etag"),
                "last_modified": entry.get("last_modified"),
                "fetched_at_wall": entry.get("fetched_at_wall"),
                "allow_local": bool(entry.get("allow_local", False)),
                "manifest_host": str(entry.get("manifest_host", "")),
                "manifest": entry.get("manifest"),
            }
            _write_json_atomic(self._manifest_cache_file(), json.dumps(payload, indent=2) + "\n")
        except (OSError, UpdateValidationError):
            pass

    def _fetch_manifest(self, *, force: bool) -> tuple[dict, bool, str, bool]:
        source = _manifest_source()
        if not source:
            raise UpdateValidationError("Update manifest source is empty.")

        # Local path or file:// URI
        local_path: Path | None = None
        if _is_windows_drive_path(source) or "://" not in source:
            local_path = Path(source)
        else:
            try:
                parsed = urlsplit(source)
                port = parsed.port
            except ValueError as exc:
                raise UpdateValidationError("Malformed manifest URL.") from exc
            scheme = parsed.scheme.lower()
            if scheme == "file":
                local_path = Path(urllib.request.url2pathname(parsed.path))
            else:
                if parsed.username is not None or parsed.password is not None or "\\" in parsed.netloc or "%" in parsed.netloc:
                    raise UpdateValidationError("Manifest URL must not contain userinfo or encoded authority.")
                if scheme == "http":
                    host = (parsed.hostname or "").lower()
                    if host not in TRUSTED_LOOPBACK_HOSTS:
                        raise UpdateValidationError("Manifest URL must use HTTPS.")
                elif scheme == "https":
                    if port not in (None, 443):
                        raise UpdateValidationError("Untrusted HTTPS port in manifest URL.")
                else:
                    raise UpdateValidationError("Unsupported manifest URL scheme.")

        if local_path is not None:
            if not local_path.is_file():
                raise UpdateUnavailableError("Update manifest file was not found.")
            _assert_ordinary_file(local_path)
            st = local_path.stat()
            cache_key = (str(local_path.resolve()), st.st_mtime_ns, st.st_size)
            if not force:
                with self._state_lock:
                    cached_local = self._local_manifest_cache.get(cache_key)
                if cached_local is not None:
                    return dict(cached_local), True, "", False
            raw_bytes = _read_local_bytes(local_path, max_bytes=MAX_MANIFEST_BYTES)
            normalized = _normalize_manifest_payload(raw_bytes)
            with self._state_lock:
                self._local_manifest_cache[cache_key] = dict(normalized)
            return normalized, True, "", False

        # HTTP / HTTPS manifest with ETag + 300s TTL cache
        parsed = urlsplit(source)
        scheme = parsed.scheme.lower()
        host = (parsed.hostname or "").lower()
        allow_local = host in TRUSTED_LOOPBACK_HOSTS
        cache_dir_key = str(_updater_root())
        mem_key = (cache_dir_key, source)
        now_mono = time.monotonic()
        now_wall = time.time()

        with self._state_lock:
            entry = self._manifest_cache.get(mem_key)
        if entry is None:
            persisted = self._load_persisted_manifest_entry(source)
            if persisted is not None:
                wall_age = max(0.0, now_wall - float(persisted.get("fetched_at_wall") or 0.0))
                entry = {
                    "source": source,
                    "etag": persisted.get("etag"),
                    "last_modified": persisted.get("last_modified"),
                    "fetched_at_monotonic": now_mono - wall_age,
                    "fetched_at_wall": persisted.get("fetched_at_wall") or 0.0,
                    "allow_local": allow_local,
                    "manifest_host": host,
                    "manifest": persisted["manifest"],
                }
                with self._state_lock:
                    self._manifest_cache[mem_key] = entry

        if not force and entry is not None:
            age = now_mono - float(entry.get("fetched_at_monotonic", 0.0))
            if age < MANIFEST_CACHE_TTL_SECONDS:
                return dict(entry["manifest"]), allow_local, host, False

        headers = {
            "User-Agent": _user_agent(),
            "Cache-Control": "no-cache",
        }
        if entry is not None and entry.get("etag"):
            headers["If-None-Match"] = str(entry["etag"])

        req = urllib.request.Request(source, headers=headers)
        opener = _build_opener(source, initial_scheme=scheme, manifest_host=host)
        try:
            with opener.open(req, timeout=10) as response:
                status = getattr(response, "status", 200)
                if status != 200:
                    raise UpdateUnavailableError(
                        f"Update server returned HTTP {status}.",
                        status_code=status,
                        retry_after=_parse_retry_after(getattr(response, "headers", None)),
                    )
                raw_bytes = response.read(MAX_MANIFEST_BYTES + 1)
                resp_etag = response.headers.get("ETag") if response.headers else None
                resp_lm = response.headers.get("Last-Modified") if response.headers else None
        except urllib.error.HTTPError as exc:
            code = exc.code
            retry_after = _parse_retry_after(exc.headers)
            exc.close()
            if code == 304 and entry is not None:
                entry["fetched_at_monotonic"] = time.monotonic()
                entry["fetched_at_wall"] = time.time()
                with self._state_lock:
                    self._manifest_cache[mem_key] = entry
                self._persist_manifest_entry(source, entry)
                return dict(entry["manifest"]), allow_local, host, False
            if not force and entry is not None:
                return dict(entry["manifest"]), allow_local, host, True
            raise UpdateUnavailableError(
                f"Update server returned HTTP {code}.",
                status_code=code,
                retry_after=retry_after,
            ) from exc
        except UpdateValidationError:
            raise
        except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError) as exc:
            if not force and entry is not None:
                return dict(entry["manifest"]), allow_local, host, True
            raise UpdateUnavailableError("Could not contact the update server.") from exc

        if len(raw_bytes) > MAX_MANIFEST_BYTES:
            raise UpdateValidationError("Update manifest exceeds size limit.")

        normalized = _normalize_manifest_payload(raw_bytes)
        new_entry = {
            "source": source,
            "etag": resp_etag,
            "last_modified": resp_lm,
            "fetched_at_monotonic": time.monotonic(),
            "fetched_at_wall": time.time(),
            "allow_local": allow_local,
            "manifest_host": host,
            "manifest": dict(normalized),
        }
        with self._state_lock:
            self._manifest_cache[mem_key] = new_entry
        self._persist_manifest_entry(source, new_entry)
        return normalized, allow_local, host, False

    def _is_cached_package_candidate(self, manifest: dict) -> Path | None:
        if not _SHA256_RE.fullmatch(manifest.get("sha256", "")):
            return None
        candidate = _canonical_package_path(manifest)
        try:
            if not candidate.exists() or candidate.is_symlink():
                return None
            _assert_ordinary_file(candidate)
            expected_bytes = manifest.get("bytes")
            if expected_bytes is not None and candidate.stat().st_size != expected_bytes:
                return None
            return candidate
        except (OSError, UpdateValidationError):
            return None

    def _find_verified_cached_package(self, manifest: dict) -> Path | None:
        candidate = _canonical_package_path(manifest)
        if not candidate.exists() and not candidate.is_symlink():
            return None
        try:
            _verify_file_sha256(candidate, manifest["sha256"], manifest.get("bytes"))
            return candidate
        except UpdateValidationError:
            if candidate.exists() or candidate.is_symlink():
                candidate.unlink(missing_ok=True)
            return None

    def _download_and_verify_package(
        self,
        manifest: dict,
        *,
        allow_local: bool,
        manifest_host: str,
        target_dir: Path | None,
    ) -> tuple[Path, bool]:
        download_url = manifest["download_url"]
        expected_sha256 = manifest["sha256"]
        expected_bytes = manifest.get("bytes")

        if not _SHA256_RE.fullmatch(expected_sha256):
            raise UpdateValidationError("Update manifest is missing a valid SHA-256 digest.")

        kind, local_path = _validate_download_url(
            download_url,
            allow_local=allow_local,
            manifest_host=manifest_host,
        )

        # Check verified cache reuse first (0 bytes over network)
        cached_hit = self._find_verified_cached_package(manifest)
        if cached_hit is not None:
            size = cached_hit.stat().st_size
            self._transition(
                "preflight",
                cached_installer_path=str(cached_hit),
                error=None,
            )
            _check_disk_space(cached_hit.parent, target_dir, expected_bytes or size, expected_bytes or size)
            self._update_progress(
                downloaded_bytes=size,
                total_bytes=expected_bytes or size,
                speed_bps=0.0,
                eta_seconds=0.0,
                resumed_from_bytes=0,
                cache_hit=True,
            )
            return cached_hit, True

        cached_path = _canonical_package_path(manifest)
        part_path = cached_path.with_name(cached_path.name + ".part")
        part_meta_path = cached_path.with_name(cached_path.name + ".part.json")

        # Inspect resumable .part file if present
        hasher = hashlib.sha256()
        current_offset = 0
        initial_resumed = 0
        etag: str | None = None

        if part_path.exists() or part_path.is_symlink():
            valid_part = False
            try:
                _assert_ordinary_file(part_path)
                if part_meta_path.is_file():
                    _assert_ordinary_file(part_meta_path)
                    meta = json.loads(part_meta_path.read_text(encoding="utf-8"))
                    if (
                        isinstance(meta, dict)
                        and meta.get("version") == manifest["version"]
                        and meta.get("sha256") == expected_sha256
                        and meta.get("expected_bytes") == expected_bytes
                    ):
                        part_size = part_path.stat().st_size
                        if expected_bytes is None or part_size <= expected_bytes:
                            with part_path.open("rb") as existing_fh:
                                while True:
                                    chunk = existing_fh.read(65536)
                                    if not chunk:
                                        break
                                    hasher.update(chunk)
                                    current_offset += len(chunk)
                            initial_resumed = current_offset
                            etag = meta.get("etag") if isinstance(meta.get("etag"), str) else None
                            valid_part = True
            except (OSError, ValueError, TypeError, UpdateValidationError):
                valid_part = False

            if not valid_part:
                part_path.unlink(missing_ok=True)
                part_meta_path.unlink(missing_ok=True)
                hasher = hashlib.sha256()
                current_offset = 0
                initial_resumed = 0
                etag = None

        self._transition("preflight", error=None)
        if self._cancel_event.is_set():
            raise UpdateCancelledError()

        _check_disk_space(cached_path.parent, target_dir, expected_bytes, current_offset)

        total_bytes = expected_bytes
        self._transition("downloading", error=None)
        self._update_progress(
            downloaded_bytes=current_offset,
            total_bytes=total_bytes,
            speed_bps=0.0,
            eta_seconds=None,
            resumed_from_bytes=initial_resumed,
            cache_hit=False,
        )

        # If .part already reached expected_bytes, jump straight to verification
        need_transfer = expected_bytes is None or current_offset < expected_bytes

        def _save_part_meta(current_etag: str | None) -> None:
            _write_json_atomic(
                part_meta_path,
                json.dumps(
                    {
                        "version": manifest["version"],
                        "sha256": expected_sha256,
                        "expected_bytes": expected_bytes,
                        "etag": current_etag,
                    },
                    indent=2,
                )
                + "\n",
            )

        if need_transfer:
            _save_part_meta(etag)
            speed_ewma = 0.0
            last_notify = 0.0
            last_tick_time = time.monotonic()
            bytes_since_tick = 0

            def _emit_telemetry(*, force_emit: bool = False) -> None:
                nonlocal speed_ewma, last_notify, last_tick_time, bytes_since_tick
                now = time.monotonic()
                dt = now - last_tick_time
                if dt >= 0.05 and bytes_since_tick > 0:
                    inst_speed = bytes_since_tick / dt
                    speed_ewma = inst_speed if speed_ewma <= 0.0 else (0.3 * inst_speed + 0.7 * speed_ewma)
                    last_tick_time = now
                    bytes_since_tick = 0
                if force_emit or (now - last_notify) >= 0.1:
                    eta: float | None = None
                    if total_bytes is not None and speed_ewma > 0.0:
                        eta = max(0.0, (total_bytes - current_offset) / speed_ewma)
                    self._update_progress(
                        downloaded_bytes=current_offset,
                        total_bytes=total_bytes,
                        speed_bps=speed_ewma,
                        eta_seconds=eta,
                        resumed_from_bytes=initial_resumed,
                        cache_hit=False,
                    )
                    last_notify = now

            if kind == "file":
                if local_path is None or not local_path.is_file():
                    raise UpdateUnavailableError("Update package file was not found.")
                _assert_ordinary_file(local_path)
                file_size = local_path.stat().st_size
                if total_bytes is None:
                    total_bytes = file_size
                mode = "ab" if current_offset > 0 else "wb"
                with local_path.open("rb") as src, part_path.open(mode) as out:
                    if current_offset > 0:
                        src.seek(current_offset)
                    while True:
                        if self._cancel_event.is_set():
                            out.flush()
                            raise UpdateCancelledError()
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        next_offset = current_offset + len(chunk)
                        if next_offset >= MAX_PACKAGE_BYTES or (
                            expected_bytes is not None and next_offset > expected_bytes
                        ):
                            out.close()
                            part_path.unlink(missing_ok=True)
                            part_meta_path.unlink(missing_ok=True)
                            raise UpdateValidationError("Update package exceeds expected size limit.")
                        try:
                            out.write(chunk)
                        except OSError as write_exc:
                            if getattr(write_exc, "errno", None) == errno.ENOSPC:
                                raise UpdateDiskSpaceError("Insufficient free disk space while staging update.") from write_exc
                            raise UpdateValidationError(
                                "Failed to write update package to staging cache.",
                                code="staging_write_error",
                            ) from write_exc
                        current_offset = next_offset
                        hasher.update(chunk)
                        bytes_since_tick += len(chunk)
                        _emit_telemetry()
                    out.flush()
                _emit_telemetry(force_emit=True)
            else:
                attempt = 0
                retried_416 = False
                max_retries = len(_RETRY_BACKOFFS)

                while True:
                    if self._cancel_event.is_set():
                        raise UpdateCancelledError()

                    req_headers = {"User-Agent": _user_agent()}
                    if current_offset > 0:
                        req_headers["Range"] = f"bytes={current_offset}-"
                        if etag:
                            req_headers["If-Range"] = etag

                    request = urllib.request.Request(download_url, headers=req_headers)
                    opener = _build_opener(download_url, initial_scheme=kind, manifest_host=manifest_host)

                    try:
                        with opener.open(request, timeout=30) as response:
                            status = getattr(response, "status", 200)
                            resp_headers = getattr(response, "headers", None)
                            resp_etag = resp_headers.get("ETag") if resp_headers else None
                            cl_raw = (resp_headers.get("Content-Length", "") if resp_headers else "").strip()
                            content_length = int(cl_raw) if cl_raw.isdigit() else None

                            if status == 206 and current_offset > 0:
                                cr = resp_headers.get("Content-Range", "") if resp_headers else ""
                                match = _CONTENT_RANGE_RE.fullmatch(cr.strip())
                                if not match:
                                    part_path.unlink(missing_ok=True)
                                    part_meta_path.unlink(missing_ok=True)
                                    raise UpdateValidationError("Server returned invalid Content-Range header.")
                                cr_start = int(match.group(1))
                                cr_end = int(match.group(2))
                                cr_total_str = match.group(3)
                                if cr_start != current_offset or cr_start > cr_end:
                                    part_path.unlink(missing_ok=True)
                                    part_meta_path.unlink(missing_ok=True)
                                    raise UpdateValidationError("Server returned mismatched Content-Range header.")
                                if cr_total_str.isdigit():
                                    cr_total = int(cr_total_str)
                                    if (
                                        cr_total <= cr_end
                                        or cr_total >= MAX_PACKAGE_BYTES
                                        or (expected_bytes is not None and cr_total != expected_bytes)
                                    ):
                                        part_path.unlink(missing_ok=True)
                                        part_meta_path.unlink(missing_ok=True)
                                        raise UpdateValidationError("Server returned invalid Content-Range total size.")
                                    if total_bytes is None:
                                        total_bytes = cr_total
                                else:
                                    if (cr_end + 1) >= MAX_PACKAGE_BYTES or (
                                        expected_bytes is not None and cr_end >= expected_bytes
                                    ):
                                        part_path.unlink(missing_ok=True)
                                        part_meta_path.unlink(missing_ok=True)
                                        raise UpdateValidationError("Server returned invalid Content-Range bounds.")
                                if content_length is not None and (
                                    current_offset + content_length >= MAX_PACKAGE_BYTES
                                    or (expected_bytes is not None and current_offset + content_length > expected_bytes)
                                ):
                                    part_path.unlink(missing_ok=True)
                                    part_meta_path.unlink(missing_ok=True)
                                    raise UpdateValidationError("Update package Content-Length exceeds expected size.")
                                open_mode = "ab"
                            elif status == 200:
                                if content_length is not None and (
                                    content_length >= MAX_PACKAGE_BYTES
                                    or (expected_bytes is not None and content_length > expected_bytes)
                                ):
                                    part_path.unlink(missing_ok=True)
                                    part_meta_path.unlink(missing_ok=True)
                                    raise UpdateValidationError("Update package Content-Length exceeds expected size.")
                                hasher = hashlib.sha256()
                                current_offset = 0
                                initial_resumed = 0
                                open_mode = "wb"
                                if total_bytes is None and content_length is not None:
                                    total_bytes = content_length
                            else:
                                raise UpdateUnavailableError(
                                    f"Download failed with HTTP {status}.",
                                    status_code=status,
                                    retry_after=_parse_retry_after(resp_headers),
                                )

                            if resp_etag:
                                etag = resp_etag
                                _save_part_meta(etag)

                            try:
                                out = part_path.open(open_mode)
                            except OSError as open_exc:
                                if getattr(open_exc, "errno", None) == errno.ENOSPC:
                                    raise UpdateDiskSpaceError("Insufficient free disk space while staging update.") from open_exc
                                raise UpdateValidationError(
                                    "Failed to open staging file for update package.",
                                    code="staging_write_error",
                                ) from open_exc

                            with out:
                                while True:
                                    if self._cancel_event.is_set():
                                        out.flush()
                                        raise UpdateCancelledError()
                                    chunk = response.read(65536)
                                    if not chunk:
                                        break
                                    next_offset = current_offset + len(chunk)
                                    if next_offset >= MAX_PACKAGE_BYTES or (
                                        expected_bytes is not None and next_offset > expected_bytes
                                    ):
                                        out.close()
                                        part_path.unlink(missing_ok=True)
                                        part_meta_path.unlink(missing_ok=True)
                                        raise UpdateValidationError("Update package exceeds expected size limit.")
                                    try:
                                        out.write(chunk)
                                    except OSError as write_exc:
                                        if getattr(write_exc, "errno", None) == errno.ENOSPC:
                                            raise UpdateDiskSpaceError("Insufficient free disk space while staging update.") from write_exc
                                        raise UpdateValidationError(
                                            "Failed to write update package to staging cache.",
                                            code="staging_write_error",
                                        ) from write_exc
                                    current_offset = next_offset
                                    hasher.update(chunk)
                                    bytes_since_tick += len(chunk)
                                    _emit_telemetry()
                                    if self._cancel_event.is_set():
                                        out.flush()
                                        raise UpdateCancelledError()
                                try:
                                    out.flush()
                                except OSError as flush_exc:
                                    if getattr(flush_exc, "errno", None) == errno.ENOSPC:
                                        raise UpdateDiskSpaceError("Insufficient free disk space while staging update.") from flush_exc
                                    raise UpdateValidationError(
                                        "Failed to flush update package to staging cache.",
                                        code="staging_write_error",
                                    ) from flush_exc
                        _emit_telemetry(force_emit=True)
                        break

                    except UpdateCancelledError:
                        raise
                    except UpdateValidationError:
                        raise
                    except urllib.error.HTTPError as exc:
                        code = exc.code
                        retry_after = _parse_retry_after(exc.headers)
                        exc.close()
                        if code == 416 and current_offset > 0 and not retried_416:
                            retried_416 = True
                            part_path.unlink(missing_ok=True)
                            part_meta_path.unlink(missing_ok=True)
                            hasher = hashlib.sha256()
                            current_offset = 0
                            initial_resumed = 0
                            etag = None
                            _save_part_meta(None)
                            continue
                        if code in _TRANSIENT_HTTP_CODES and attempt < max_retries:
                            delay = min(float(retry_after), 5.0) if retry_after is not None else _RETRY_BACKOFFS[attempt]
                            attempt += 1
                            if self._cancel_event.wait(delay):
                                raise UpdateCancelledError() from exc
                            continue
                        raise UpdateUnavailableError(
                            f"Download failed with HTTP {code}.",
                            status_code=code,
                            retry_after=retry_after,
                        ) from exc
                    except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, OSError) as exc:
                        if attempt < max_retries:
                            delay = _RETRY_BACKOFFS[attempt]
                            attempt += 1
                            if self._cancel_event.wait(delay):
                                raise UpdateCancelledError() from exc
                            continue
                        raise UpdateUnavailableError("Failed to download the update package.") from exc

        if self._cancel_event.is_set():
            raise UpdateCancelledError()

        self._transition("verifying", error=None)
        if expected_bytes is not None and current_offset != expected_bytes:
            part_path.unlink(missing_ok=True)
            part_meta_path.unlink(missing_ok=True)
            raise UpdateValidationError("Downloaded update package size does not match manifest.")
        if not hmac.compare_digest(hasher.hexdigest(), expected_sha256):
            part_path.unlink(missing_ok=True)
            part_meta_path.unlink(missing_ok=True)
            raise UpdateValidationError("Update package SHA-256 verification failed.")

        part_path.replace(cached_path)
        part_meta_path.unlink(missing_ok=True)
        return cached_path, False

    def check_for_updates(self, *, force: bool = True) -> dict:
        if not self._op_lock.acquire(blocking=False):
            raise UpdateConflictError("An update operation is already in progress.")
        try:
            self._cancel_event.clear()
            current_version = get_current_version()
            self._transition("checking", error=None)

            manifest, allow_local, manifest_host, stale_cache = self._fetch_manifest(force=force)
            latest_version = manifest["version"]
            suffix = _package_suffix(manifest["download_url"], manifest.get("filename"))
            mode = detect_update_mode(suffix)

            if _parse_version(latest_version) <= _parse_version(current_version):
                seq = self._transition(
                    "up_to_date",
                    latest_version=latest_version,
                    update_available=False,
                    manifest=manifest,
                    error=None,
                )
                return {
                    "status": "up_to_date",
                    "update_available": False,
                    "current_version": current_version,
                    "latest_version": latest_version,
                    "filename": manifest.get("filename"),
                    "signed": manifest.get("signed", False),
                    "preview": manifest.get("preview", False),
                    "offline": manifest.get("offline", False),
                    "notes": manifest.get("notes", ""),
                    "checksum_url": manifest.get("checksum_url"),
                    "published_at": manifest.get("published_at"),
                    "mode": mode,
                    "cached_ready": False,
                    "stale_cache": stale_cache,
                    "instance_id": BOOT_INSTANCE_ID,
                    "seq": seq,
                    "message": "Up to date",
                }

            _validate_download_url(manifest["download_url"], allow_local=allow_local, manifest_host=manifest_host)
            if not _SHA256_RE.fullmatch(manifest["sha256"]):
                raise UpdateValidationError("Update manifest is missing a valid SHA-256 digest.")

            cached_candidate = self._is_cached_package_candidate(manifest)
            seq = self._transition(
                "update_available",
                latest_version=latest_version,
                update_available=True,
                manifest=manifest,
                cached_installer_path=str(cached_candidate) if cached_candidate else None,
                error=None,
            )
            return {
                "status": "update_available",
                "update_available": True,
                "current_version": current_version,
                "latest_version": latest_version,
                "download_url": manifest["download_url"],
                "sha256": manifest["sha256"],
                "bytes": manifest["bytes"],
                "filename": manifest.get("filename"),
                "signed": manifest.get("signed", False),
                "preview": manifest.get("preview", False),
                "offline": manifest.get("offline", False),
                "notes": manifest.get("notes", ""),
                "checksum_url": manifest.get("checksum_url"),
                "published_at": manifest.get("published_at"),
                "mode": mode,
                "cached_ready": cached_candidate is not None,
                "stale_cache": stale_cache,
                "instance_id": BOOT_INSTANCE_ID,
                "seq": seq,
                "message": f"Update {latest_version} available",
            }
        except UpdateCancelledError as exc:
            self._transition("cancelled", error=None)
            raise exc
        except (UpdateValidationError, UpdateUnavailableError) as exc:
            self._transition(
                "error",
                error={
                    "message": str(exc),
                    "code": getattr(exc, "code", "error"),
                    "retry_after": getattr(exc, "retry_after", None),
                },
            )
            raise
        except Exception:
            logger.exception("Unexpected error during update check")
            self._transition(
                "error",
                error={
                    "message": "An unexpected internal error occurred while checking for updates.",
                    "code": "internal_error",
                    "retry_after": None,
                },
            )
            raise
        finally:
            self._op_lock.release()

    def _install_locked(
        self,
        *,
        stage_only: bool,
        launch_installer: bool,
        allow_while_busy: bool,
        busy_probe: Callable[[], bool] | None,
    ) -> dict:
        try:
            current_version = get_current_version()
            self._transition("checking", error=None)

            manifest, allow_local, manifest_host, _ = self._fetch_manifest(force=True)
            latest_version = manifest["version"]

            if _parse_version(latest_version) <= _parse_version(current_version):
                raise UpdateValidationError("Application is already up to date.")

            _validate_download_url(manifest["download_url"], allow_local=allow_local, manifest_host=manifest_host)
            if not _SHA256_RE.fullmatch(manifest["sha256"]):
                raise UpdateValidationError("Update manifest is missing a valid SHA-256 digest.")

            suffix = _package_suffix(manifest["download_url"], manifest.get("filename"))
            mode = detect_update_mode(suffix)

            # Busy workspace check before triggering a restart-requiring install
            is_busy = bool(busy_probe()) if busy_probe is not None else False
            if is_busy and not stage_only and not allow_while_busy and mode in ("desktop_installer", "reload"):
                raise UpdateConflictError(
                    "Active processing or capture is running. Finish active work, stage download only, or confirm force restart.",
                    code="workspace_busy",
                )

            self._transition(
                "update_available",
                latest_version=latest_version,
                update_available=True,
                manifest=manifest,
                error=None,
            )

            install_root_str = os.environ.get("DGP_INSTALL_ROOT", "").strip()
            install_root = Path(install_root_str) if install_root_str else None
            extract_root_str = os.environ.get("DGP_UPDATE_TARGET_ROOT", "").strip()
            extract_root = Path(extract_root_str) if extract_root_str else None

            target_dir: Path | None = None
            if mode == "desktop_installer":
                target_dir = install_root
            elif mode == "reload":
                target_dir = extract_root or install_root

            package_path, cache_hit = self._download_and_verify_package(
                manifest,
                allow_local=allow_local,
                manifest_host=manifest_host,
                target_dir=target_dir,
            )

            if self._cancel_event.is_set():
                raise UpdateCancelledError()

            if stage_only:
                seq = self._transition(
                    "ready_to_install",
                    cached_installer_path=str(package_path),
                    error=None,
                )
                return {
                    "status": "ready_to_install",
                    "state": "ready_to_install",
                    "target_version": latest_version,
                    "restart": False,
                    "restart_scheduled": False,
                    "mode": mode,
                    "installer_path": str(package_path),
                    "sha256": manifest["sha256"],
                    "bytes": manifest["bytes"],
                    "cache_hit": cache_hit,
                    "instance_id": BOOT_INSTANCE_ID,
                    "seq": seq,
                    "message": f"Update {latest_version} verified and ready to install.",
                }

            # Re-check busy guard right before handoff in case work started during download
            is_busy_now = bool(busy_probe()) if busy_probe is not None else False
            if is_busy_now and not allow_while_busy and mode in ("desktop_installer", "reload"):
                raise UpdateConflictError(
                    "Active processing or capture is running. Finish active work, stage download only, or confirm force restart.",
                    code="workspace_busy",
                )

            # Pre-execution SHA-256 TOCTOU re-verification (cancel-aware)
            self._transition("verifying", cached_installer_path=str(package_path), error=None)
            try:
                _verify_file_sha256(
                    package_path,
                    manifest["sha256"],
                    manifest.get("bytes"),
                    cancel_event=self._cancel_event,
                )
            except UpdateValidationError:
                package_path.unlink(missing_ok=True)
                self._transition("error", cached_installer_path=None)
                raise

            if mode == "desktop_installer" and install_root is not None:
                self._enter_installing_locked(str(package_path))
                _launch_desktop_inplace_updater(
                    package_path,
                    install_root,
                    manifest,
                    previous_version=current_version,
                )
                seq = self._transition("restarting", cached_installer_path=str(package_path), error=None)
                return {
                    "status": "updating",
                    "state": "restarting",
                    "target_version": latest_version,
                    "restart": True,
                    "restart_scheduled": True,
                    "mode": "desktop_installer",
                    "cache_hit": cache_hit,
                    "instance_id": BOOT_INSTANCE_ID,
                    "seq": seq,
                    "message": f"Installing update {latest_version} and restarting...",
                }

            if mode == "reload":
                self._enter_installing_locked(str(package_path))
                version_file_str = os.environ.get("DGP_VERSION_FILE", "").strip()
                version_file: Path | None = None
                if version_file_str:
                    version_file = Path(version_file_str)
                elif install_root is not None:
                    version_file = install_root / "release.json"

                metadata_text = _release_metadata_payload(manifest)
                _apply_zip_bundle_atomic(
                    package_path,
                    extract_root if package_path.suffix.lower() == ".zip" else None,
                    version_file,
                    metadata_text,
                )
                package_path.unlink(missing_ok=True)
                _write_last_install_result({
                    "status": "succeeded",
                    "code": "ok",
                    "mode": "reload",
                    "exit_code": 0,
                    "target_version": latest_version,
                    "previous_version": current_version,
                    "installed_version": latest_version,
                    "log_path": None,
                    "log_excerpt": "",
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                })
                restart_scheduled = schedule_process_restart()
                seq = self._transition("restarting", cached_installer_path=None, error=None)
                return {
                    "status": "updating",
                    "state": "restarting",
                    "target_version": latest_version,
                    "restart": True,
                    "restart_scheduled": restart_scheduled,
                    "mode": "reload",
                    "cache_hit": cache_hit,
                    "instance_id": BOOT_INSTANCE_ID,
                    "seq": seq,
                    "message": f"Installing update {latest_version} and restarting...",
                }

            # Truthful standalone_installer (source_checkout) mode:
            # Never write ROOT/release.json, never unlink cached installer, never SIGTERM server.
            installer_launched = False
            if launch_installer:
                self._enter_installing_locked(str(package_path))
                subprocess.Popen(
                    [str(package_path)],
                    creationflags=_DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                )
                installer_launched = True
                seq = self._transition("completed", cached_installer_path=str(package_path), error=None)
                return {
                    "status": "installer_launched",
                    "state": "completed",
                    "target_version": latest_version,
                    "restart": False,
                    "restart_scheduled": False,
                    "mode": "standalone_installer",
                    "installer_path": str(package_path),
                    "installer_launched": True,
                    "sha256": manifest["sha256"],
                    "bytes": manifest["bytes"],
                    "cache_hit": cache_hit,
                    "instance_id": BOOT_INSTANCE_ID,
                    "seq": seq,
                    "message": f"Launched verified setup wizard for update {latest_version}.",
                }

            seq = self._transition(
                "ready_to_install",
                cached_installer_path=str(package_path),
                error=None,
            )
            return {
                "status": "ready_to_install",
                "state": "ready_to_install",
                "target_version": latest_version,
                "restart": False,
                "restart_scheduled": False,
                "mode": "standalone_installer",
                "installer_path": str(package_path),
                "installer_launched": installer_launched,
                "sha256": manifest["sha256"],
                "bytes": manifest["bytes"],
                "cache_hit": cache_hit,
                "instance_id": BOOT_INSTANCE_ID,
                "seq": seq,
                "message": f"Verified installer {latest_version} saved to cache. Launch setup wizard to complete installation.",
            }
        except UpdateCancelledError:
            self._transition("cancelled", error=None)
            return {
                "status": "cancelled",
                "state": "cancelled",
                "restart": False,
                "restart_scheduled": False,
                "instance_id": BOOT_INSTANCE_ID,
                "seq": self.get_status()["seq"],
                "message": "Update cancelled.",
            }
        except UpdateConflictError as exc:
            self._transition(
                "error",
                error={"message": str(exc), "code": exc.code, "retry_after": None},
            )
            raise
        except (UpdateValidationError, UpdateUnavailableError) as exc:
            self._transition(
                "error",
                error={
                    "message": str(exc),
                    "code": getattr(exc, "code", "error"),
                    "retry_after": getattr(exc, "retry_after", None),
                },
            )
            raise
        except Exception:
            logger.exception("Unexpected error during update install")
            self._transition(
                "error",
                error={
                    "message": "An unexpected internal error occurred during update installation.",
                    "code": "internal_error",
                    "retry_after": None,
                },
            )
            raise

    def install_update(
        self,
        *,
        stage_only: bool = False,
        launch_installer: bool = False,
        allow_while_busy: bool = False,
        busy_probe: Callable[[], bool] | None = None,
    ) -> dict:
        if not self._op_lock.acquire(blocking=False):
            raise UpdateConflictError("An update operation is already in progress.")
        try:
            self._cancel_event.clear()
            return self._install_locked(
                stage_only=stage_only,
                launch_installer=launch_installer,
                allow_while_busy=allow_while_busy,
                busy_probe=busy_probe,
            )
        finally:
            self._op_lock.release()

    def start_async_install(
        self,
        *,
        stage_only: bool = False,
        launch_installer: bool = False,
        allow_while_busy: bool = False,
        busy_probe: Callable[[], bool] | None = None,
    ) -> dict:
        is_busy = bool(busy_probe()) if busy_probe is not None else False
        if not self._op_lock.acquire(blocking=False):
            # Idempotent join for concurrent async requests
            return self.get_status(busy=is_busy)

        started = False
        try:
            if is_busy and not stage_only and not allow_while_busy and detect_update_mode() in ("desktop_installer", "reload"):
                raise UpdateConflictError(
                    "Active processing or capture is running. Finish active work, stage download only, or confirm force restart.",
                    code="workspace_busy",
                )

            self._cancel_event.clear()
            self._transition("checking", error=None)

            def _worker() -> None:
                try:
                    self._install_locked(
                        stage_only=stage_only,
                        launch_installer=launch_installer,
                        allow_while_busy=allow_while_busy,
                        busy_probe=busy_probe,
                    )
                except (UpdateValidationError, UpdateUnavailableError, UpdateConflictError, UpdateCancelledError):
                    pass
                except BaseException:
                    logger.exception("Unhandled exception in async update worker")
                    with self._state_lock:
                        if self._state not in ("error", "cancelled", "completed", "ready_to_install", "restarting"):
                            self._transition(
                                "error",
                                error={
                                    "message": "An unexpected internal error occurred during update installation.",
                                    "code": "internal_error",
                                    "retry_after": None,
                                },
                            )
                finally:
                    self._op_lock.release()

            thread = threading.Thread(target=_worker, name="dgp-updater-worker", daemon=True)
            self._active_thread = thread
            thread.start()
            started = True
            return self.get_status(busy=is_busy)
        except BaseException:
            if not started:
                self._op_lock.release()
            raise

    def cancel_update(self, *, busy: bool = False) -> dict:
        with self._state_lock:
            current_state = self._state
            if current_state in _NON_CANCELLABLE_STATES:
                raise UpdateConflictError(
                    "Update handoff has already started and cannot be cancelled.",
                    code="handoff_in_progress",
                )
            self._cancel_event.set()
            if current_state == "ready_to_install" and not self._op_lock.locked():
                self._transition("cancelled", error=None)
        return self.get_status(busy=busy)


_MANAGER = UpdateManager()


def get_update_manager() -> UpdateManager:
    return _MANAGER


def reset_update_manager() -> None:
    _MANAGER.reset()


def get_update_status(*, busy: bool = False) -> dict:
    return _MANAGER.get_status(busy=busy)


def check_for_updates(*, force: bool = True) -> dict:
    """Check whether a newer version is published in the release manifest."""
    return _MANAGER.check_for_updates(force=force)


def install_update(
    *,
    stage_only: bool = False,
    launch_installer: bool = False,
    allow_while_busy: bool = False,
    busy_probe: Callable[[], bool] | None = None,
) -> dict:
    """Download, verify, and apply the latest update in-place, then schedule restart."""
    return _MANAGER.install_update(
        stage_only=stage_only,
        launch_installer=launch_installer,
        allow_while_busy=allow_while_busy,
        busy_probe=busy_probe,
    )


def start_async_install(
    *,
    stage_only: bool = False,
    launch_installer: bool = False,
    allow_while_busy: bool = False,
    busy_probe: Callable[[], bool] | None = None,
) -> dict:
    """Start a background update install/stage operation and return the live status snapshot."""
    return _MANAGER.start_async_install(
        stage_only=stage_only,
        launch_installer=launch_installer,
        allow_while_busy=allow_while_busy,
        busy_probe=busy_probe,
    )


def cancel_update(*, busy: bool = False) -> dict:
    """Cooperatively cancel an in-flight check, download, or staged install."""
    return _MANAGER.cancel_update(busy=busy)
