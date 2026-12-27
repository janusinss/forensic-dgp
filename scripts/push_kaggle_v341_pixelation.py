#!/usr/bin/env python3
"""Pure-Python stdlib Kaggle REST API launcher/poller for V3.4.1 Pixelation 2x T4 training.

Manages the private Kaggle dataset (`janusdominic/forensic-dgp-v341-pixelation-bundle`)
and 2x T4 GPU notebook kernel (`janusdominic/forensic-dgp-v341-pixelation-train`) using
ONLY Python standard library HTTP/REST calls (NEVER installing packages into `venv/`).

Zero-leakage and security invariants:
- HTTPS-only allowlisted Kaggle API calls (`_require_https_url`, `KAGGLE_ALLOWED_HOSTS`).
- Secret redaction (`redact_secrets`) on all logged/raised errors; never prints API keys
  or `Authorization` headers.
- Fail-closed SHA-256 verification of frozen `codeformer.pth` and `v34_precond_modules.npz`
  BEFORE staging the bundle.
- Strict output containment during `--download-output` (blocks path traversal / zip-slip
  and never writes outside `--output-dir`).

Examples:
    venv\\Scripts\\python.exe scripts/push_kaggle_v341_pixelation.py --dry-run
    venv\\Scripts\\python.exe scripts/push_kaggle_v341_pixelation.py --check-only
    venv\\Scripts\\python.exe scripts/push_kaggle_v341_pixelation.py --stage-bundle --upload-dataset
    venv\\Scripts\\python.exe scripts/push_kaggle_v341_pixelation.py --push-kernel --poll --download-output --stitch-visuals
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import http.client
import ipaddress
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Callable, Collection, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request
import zipfile


KAGGLE_API_BASE = "https://www.kaggle.com/api/v1"
KAGGLE_ALLOWED_HOSTS = frozenset({"www.kaggle.com", "api.kaggle.com"})
DEFAULT_KAGGLE_JSON = Path.home() / ".kaggle" / "kaggle.json"
DEFAULT_DATASET_SLUG = "forensic-dgp-v341-pixelation-bundle"
DEFAULT_KERNEL_SLUG = "forensic-dgp-v341-pixelation-train"
DEFAULT_EXTRA_DATASETS: Tuple[str, ...] = (
    "vincenttamml/celebamaskhq512",
    "yazkarajih/scface",
)
EXPECTED_CODEFORMER_SHA256 = "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7"
EXPECTED_V34_NPZ_SHA256 = "65541ac31b50becafec3db34cca8936ab92c5958b0afd75244d85ecd0e0e88b1"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "v341_kaggle_run"
DEFAULT_BUNDLE_DIR = REPO_ROOT / "scratch" / "kaggle-v341-pixelation-bundle"
DEFAULT_NOTEBOOK = REPO_ROOT / "scripts" / "kaggle_v341_pixelation_2xT4.ipynb"
DEFAULT_CODEFORMER = REPO_ROOT / "integrated_app" / "models" / "implementation" / "codeformer.pth"
DEFAULT_V34_NPZ = REPO_ROOT / "integrated_app" / "models" / "implementation" / "v34_precond_modules.npz"
DEFAULT_FIQA_ONNX = REPO_ROOT / "integrated_app" / "models" / "detection" / "ediffiqa_tiny_jun2024.onnx"
DEFAULT_ARCFACE_ONNX = Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"

CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB streaming chunks
MIN_LIVE_POLL_INTERVAL_SEC = 30
DEFAULT_POLL_INTERVAL_SEC = 45
TERMINAL_STATUSES = frozenset({"complete", "error", "cancelacknowledged", "cancelled"})

REPO_ZIP_DIRS: Tuple[str, ...] = (
    "integrated_app/implementation",
    "integrated_app/third_party",
    "research/codeformer_restoration_v3",
    "research/codeformer_adaptation_v1",
)
REPO_ZIP_SCRIPTS: Tuple[str, ...] = (
    "scripts/eval_v341_gate_inputs.py",
    "scripts/gate_v341_candidate.py",
    "scripts/benchmark_pixelation_ablation_v1.py",
    "scripts/benchmark_adaptive_ddnm_v2.py",
    "scripts/identity_eval.py",
)
REPO_SKIP_SUFFIXES = frozenset({".pyc", ".pth", ".onnx", ".npz"})
REPO_SKIP_DIRS = frozenset({"__pycache__"})

_AUTH_TOKEN_RE = re.compile(r"(?i)\b(Basic|Bearer)\s+[A-Za-z0-9+/=._~-]+")
_KGAT_TOKEN_RE = re.compile(r"\bKGAT_[A-Za-z0-9_-]+")
_FORBIDDEN_ARCHIVE_TOKENS = ("reserved_evaluation", "final_holdout", "p1e_s1")


def redact_secrets(text: str, secrets: Sequence[str] = ()) -> str:
    """Replace explicit secret values and auth header tokens with [REDACTED]."""
    out = str(text)
    for secret in secrets:
        s = str(secret or "")
        if len(s) >= 4:
            out = out.replace(s, "[REDACTED]")
    out = _AUTH_TOKEN_RE.sub(r"\1 [REDACTED]", out)
    out = _KGAT_TOKEN_RE.sub("[REDACTED]", out)
    return out


def _extract_push_error(resp: Any) -> Optional[str]:
    """Return a non-empty error description if a Kaggle kernel push response failed."""
    if not isinstance(resp, dict):
        return None
    err_text = str(resp.get("error") or "").strip() or str(resp.get("errorNullable") or "").strip()
    if bool(resp.get("hasError")) or err_text:
        return err_text or "Kaggle kernel push failed (hasError=true)"
    return None


class KaggleApiError(RuntimeError):
    """Raised when a Kaggle REST API request fails (with secrets redacted)."""

    def __init__(self, status: int, message: str, url: str = "", secrets: Sequence[str] = ()):
        safe_msg = redact_secrets(message, secrets)
        safe_url = redact_secrets(url, secrets)
        super().__init__(f"Kaggle API HTTP {status} ({safe_url}): {safe_msg}")
        self.status = int(status)
        self.url = safe_url
        self.body = safe_msg


def _strip_query(parsed: urllib.parse.SplitResult) -> str:
    """Return scheme://netloc/path with query string and fragment stripped."""
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


def _require_https_url(
    url: str,
    *,
    allowed_hosts: Optional[Collection[str]] = None,
) -> urllib.parse.SplitResult:
    """Strictly validate HTTPS-only URLs: reject non-HTTPS, credentials, local/private hosts, and unallowlisted hosts."""
    if not isinstance(url, str) or not url or url != url.strip() or any(ord(ch) < 32 for ch in url):
        raise ValueError("URL must be a non-empty HTTPS string without surrounding whitespace or control characters")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Refusing non-HTTPS URL scheme: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Refusing URL with embedded credentials")
    _ = parsed.port  # Validates numeric port range if specified
    host = (parsed.hostname or "").rstrip(".").lower()
    if not host or "%" in host:
        raise ValueError("Refusing URL with missing or invalid hostname")
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        raise ValueError(f"Refusing local hostname in URL: {host!r}")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        raise ValueError(f"Refusing non-global IP literal in URL: {host!r}")
    if allowed_hosts is not None:
        allowed_norm = {str(h).rstrip(".").lower() for h in allowed_hosts}
        if host not in allowed_norm:
            raise ValueError(f"Refusing URL host {host!r} outside allowed hosts")
    return parsed


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_sha256(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required {label}: {path}")
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {label} ({path}): expected {expected}, got {actual}")
    return actual


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _link_or_copy(src: Path, dst: Path) -> str:
    """Hard-link when on the same volume, falling back to shutil.copy2."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def _safe_member_dest(base_dir: Path, member_name: str) -> Path:
    """Resolve a relative archive/output path strictly inside base_dir, refusing traversal or absolute paths."""
    raw = str(member_name).replace("\\", "/")
    if not raw or "\x00" in raw or raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise ValueError(f"Refusing unsafe absolute/empty output path: {member_name!r}")
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Refusing path traversal in output path: {member_name!r}")
    base_resolved = base_dir.resolve()
    dest = (base_resolved / Path(*parts)).resolve()
    if dest == base_resolved or not dest.is_relative_to(base_resolved):
        raise ValueError(f"Output path escapes target directory: {member_name!r}")
    return dest


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> List[Path]:
    """Safely extract a zip archive into target_dir, rejecting path traversal and symlinks."""
    extracted: List[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            # Reject POSIX symlink entries inside zip archives
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise ValueError(f"Refusing symlink member in archive {zip_path.name}: {info.filename!r}")
            dest = _safe_member_dest(target_dir, info.filename)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_fh, dest.open("wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh, length=CHUNK_SIZE)
            extracted.append(dest)
    return extracted


def _validate_notebook_file(notebook_path: Path) -> Dict[str, Any]:
    """Validate notebook JSON structure, nbformat 4.5, 4 cells, toggles, and Python AST without writing."""
    if not notebook_path.is_file():
        raise FileNotFoundError(f"Missing notebook: {notebook_path}")
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    if not isinstance(nb, dict):
        raise ValueError(f"Notebook is not a JSON object: {notebook_path}")
    if nb.get("nbformat") != 4 or nb.get("nbformat_minor") != 5:
        raise ValueError(f"Expected nbformat 4.5, got {nb.get('nbformat')}.{nb.get('nbformat_minor')}")
    cells = nb.get("cells")
    if not isinstance(cells, list) or len(cells) != 4:
        raise ValueError(f"Expected 4 cells (1 markdown + 3 code), got {len(cells) if isinstance(cells, list) else 'invalid'}")
    code_cells = [c for c in cells if isinstance(c, dict) and c.get("cell_type") == "code"]
    if len(code_cells) != 3:
        raise ValueError(f"Expected 3 code cells, got {len(code_cells)}")
    sources = ["".join(c.get("source", [])) for c in code_cells]
    for idx, (toggle, src) in enumerate(zip(("RUN_CELL_A", "RUN_CELL_B", "RUN_CELL_C"), sources)):
        if toggle not in src:
            raise ValueError(f"Code cell {idx} missing toggle {toggle}")
        ast.parse(src, filename=f"{notebook_path.name}#cell{idx}")
    combined = "\n".join(sources)
    for token in (
        EXPECTED_CODEFORMER_SHA256,
        EXPECTED_V34_NPZ_SHA256,
        "ZeroLeakageSplitGuard",
        "eval_v341_gate_inputs.py",
        "gate_v341_candidate.py",
        "is_bf16_supported",
    ):
        if token not in combined:
            raise ValueError(f"Notebook missing required invariant/token: {token}")
    return {
        "path": str(notebook_path),
        "nbformat": "4.5",
        "cell_count": len(cells),
        "code_cell_count": len(code_cells),
        "valid": True,
    }


def load_kaggle_credentials(kaggle_json_path: Optional[Path] = None) -> Tuple[str, str]:
    """Load (username, key) from env vars or kaggle.json without printing secrets."""
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    env_key = os.environ.get("KAGGLE_KEY", "").strip()
    if env_user and env_key:
        return env_user, env_key

    path = Path(kaggle_json_path) if kaggle_json_path else DEFAULT_KAGGLE_JSON
    if not path.is_file():
        cfg_dir = os.environ.get("KAGGLE_CONFIG_DIR", "").strip()
        if cfg_dir:
            alt = Path(cfg_dir) / "kaggle.json"
            if alt.is_file():
                path = alt
    if not path.is_file():
        raise FileNotFoundError(f"Kaggle credentials not found at {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    username = str(raw.get("username", "")).strip()
    key = str(raw.get("key", "")).strip()
    if not username or not key:
        raise ValueError(f"Invalid kaggle.json at {path}: missing 'username' or 'key'")
    return username, key


class KaggleRestClient:
    """Pure-stdlib HTTPS client for Kaggle API v1 (supports both Basic and KGAT Bearer keys)."""

    def __init__(self, username: str, key: str, timeout: int = 60):
        self.username = username
        self._key = key
        self.timeout = int(timeout)
        self.auth_scheme = "Bearer" if key.startswith("KGAT_") else "Basic"
        self._basic_tok = base64.b64encode(f"{self.username}:{self._key}".encode("utf-8")).decode("ascii")
        self._secrets: Tuple[str, ...] = (self._key, self._basic_tok)

    def _auth_header(self) -> str:
        if self.auth_scheme == "Bearer":
            return f"Bearer {self._key}"
        return f"Basic {self._basic_tok}"

    def _default_headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        hdrs = {
            "Authorization": self._auth_header(),
            "User-Agent": "forensic-dgp-v341-pixelation-launcher/1.0",
            "Accept": "application/json",
        }
        if extra:
            hdrs.update(extra)
        return hdrs

    def request_json(
        self,
        method: str,
        endpoint: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        timeout: Optional[int] = None,
    ) -> Tuple[int, Any]:
        url = (
            KAGGLE_API_BASE + endpoint
            if (isinstance(endpoint, str) and endpoint.startswith("/") and not endpoint.startswith("//"))
            else endpoint
        )
        if params:
            qs = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}{qs}"
        parsed_url = _require_https_url(url, allowed_hosts=KAGGLE_ALLOWED_HOSTS)
        safe_url = _strip_query(parsed_url)

        data: Optional[bytes] = None
        extra_hdrs: Dict[str, str] = {}
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            extra_hdrs["Content-Type"] = "application/json"

        req = urllib.request.Request(
            url,
            data=data,
            headers=self._default_headers(extra_hdrs),
            method=method.upper(),
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw) if raw.strip() else {}
                return int(resp.status), parsed
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise KaggleApiError(int(exc.code), err_body[:500], safe_url, self._secrets) from None
        except urllib.error.URLError as exc:
            raise KaggleApiError(0, redact_secrets(str(exc.reason), self._secrets), safe_url, self._secrets) from None

    def stream_upload_put(
        self,
        signed_url: str,
        file_path: Path,
        content_type: str = "application/octet-stream",
    ) -> int:
        """Stream a file via HTTPS PUT (never HTTP, no Authorization header, query stripped on errors)."""
        parsed = _require_https_url(signed_url)
        safe_url = _strip_query(parsed)
        size = file_path.stat().st_size
        port = parsed.port or 443
        path_qs = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")

        conn = http.client.HTTPSConnection(parsed.hostname, port, timeout=max(300, self.timeout))
        try:
            conn.putrequest("PUT", path_qs)
            conn.putheader("Content-Length", str(size))
            conn.putheader("Content-Type", content_type)
            conn.endheaders()
            with file_path.open("rb") as fh:
                while True:
                    chunk = fh.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    conn.send(chunk)
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            if resp.status not in (200, 201, 204):
                raise KaggleApiError(int(resp.status), body[:500], safe_url, self._secrets)
            return int(resp.status)
        except (http.client.HTTPException, OSError) as exc:
            raise KaggleApiError(0, redact_secrets(str(exc), self._secrets), safe_url, self._secrets) from None
        finally:
            conn.close()

    def upload_blob_file(self, file_path: Path, *, blob_type: str = "DATASET") -> Dict[str, Any]:
        """Upload one local file via Kaggle's Blob Upload API (fallback to legacy datasets/upload/file)."""
        file_path = Path(file_path)
        size = int(file_path.stat().st_size)
        mtime = int(file_path.stat().st_mtime)
        ctype = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"

        start_resp: Optional[Dict[str, Any]] = None
        try:
            _, start_resp = self.request_json(
                "POST",
                "/blobs/upload",
                json_body={
                    "type": blob_type,
                    "name": file_path.name,
                    "contentLength": size,
                    "lastModifiedEpochSeconds": mtime,
                    "contentType": ctype,
                },
            )
        except KaggleApiError:
            start_resp = None

        if not start_resp or not (start_resp.get("createUrl") or start_resp.get("uploadUrl")):
            _, start_resp = self.request_json(
                "POST",
                f"/datasets/upload/file/{size}/{mtime}",
                json_body={"fileName": file_path.name},
            )

        upload_url = start_resp.get("createUrl") or start_resp.get("uploadUrl")
        token = start_resp.get("token")
        if not upload_url or not token:
            raise KaggleApiError(500, "Unexpected upload handshake response (missing uploadUrl or token)", "/blobs/upload", self._secrets)

        self.stream_upload_put(upload_url, file_path, content_type=ctype)
        return {"token": token, "name": file_path.name, "totalBytes": size}

    def check_dataset_exists(self, owner: str, slug: str) -> Tuple[bool, int, str]:
        try:
            status, body = self.request_json("GET", f"/datasets/view/{owner}/{slug}")
            return True, status, str(body.get("title", slug)) if isinstance(body, dict) else slug
        except KaggleApiError as exc:
            if exc.status in (403, 404):
                return False, exc.status, "not_found_or_not_created"
            raise

    def create_or_update_dataset(
        self,
        owner: str,
        slug: str,
        title: str,
        bundle_dir: Path,
        *,
        version_notes: str = "Update V3.4.1 pixelation-aware bundle",
    ) -> Dict[str, Any]:
        files = sorted(
            p for p in bundle_dir.iterdir()
            if p.is_file() and p.name != "dataset-metadata.json"
        )
        if not files:
            raise FileNotFoundError(f"No staged files found in {bundle_dir}")

        uploaded_tokens: List[Dict[str, Any]] = []
        for fp in files:
            print(f"[Kaggle] uploading {fp.name} ({fp.stat().st_size / (1024 * 1024):.2f} MB)...", flush=True)
            info = self.upload_blob_file(fp, blob_type="DATASET")
            uploaded_tokens.append({"token": info["token"]})

        exists, _, _ = self.check_dataset_exists(owner, slug)
        if exists:
            payload = {
                "versionNotes": version_notes,
                "files": uploaded_tokens,
                "deleteOldVersions": False,
                "convertToCsv": False,
            }
            _, resp = self.request_json("POST", f"/datasets/create/version/{owner}/{slug}", json_body=payload)
            return {"action": "version", "response": resp}

        payload = {
            "ownerSlug": owner,
            "slug": slug,
            "title": title,
            "isPrivate": True,
            "licenseName": "other",
            "convertToCsv": False,
            "files": uploaded_tokens,
        }
        _, resp = self.request_json("POST", "/datasets/create/new", json_body=payload)
        return {"action": "create", "response": resp}

    def push_kernel(
        self,
        owner: str,
        kernel_slug: str,
        dataset_refs: Sequence[str],
        notebook_path: Path,
        *,
        title: Optional[str] = None,
        machine_shape: str = "GpuT4x2",
    ) -> Dict[str, Any]:
        nb_path = Path(notebook_path)
        _validate_notebook_file(nb_path)
        nb_text = nb_path.read_text(encoding="utf-8")
        resolved_title = title or kernel_slug.replace("-", " ").title()
        unique_refs = list(dict.fromkeys(str(r).strip() for r in dataset_refs if str(r).strip()))
        payload = {
            "slug": f"{owner}/{kernel_slug}",
            "newTitle": resolved_title,
            "text": nb_text,
            "language": "python",
            "kernelType": "notebook",
            "isPrivate": True,
            "enableGpu": True,
            "enableTpu": False,
            "enableInternet": True,
            "datasetDataSources": unique_refs,
            "competitionDataSources": [],
            "kernelDataSources": [],
            "categoryIds": [],
            "machineShape": machine_shape,
        }
        _, resp = self.request_json("POST", "/kernels/push", json_body=payload)
        out = dict(resp) if isinstance(resp, dict) else {"raw": resp}
        kernel_url = f"https://www.kaggle.com/code/{owner}/{kernel_slug}"
        resp_url = out.get("url")
        if isinstance(resp_url, str) and resp_url.startswith("https://"):
            try:
                _require_https_url(resp_url, allowed_hosts=KAGGLE_ALLOWED_HOSTS)
                kernel_url = resp_url
            except ValueError:
                pass
        out["kernelUrl"] = kernel_url
        out["attachedDatasets"] = unique_refs
        push_err = _extract_push_error(out)
        if push_err is not None:
            safe_err = redact_secrets(push_err, self._secrets)
            raise KaggleApiError(400, safe_err, f"{KAGGLE_API_BASE}/kernels/push")
        print(f"[Kaggle] kernel pushed: {kernel_url}", flush=True)
        return out

    def kernel_status(self, owner: str, kernel_slug: str) -> Tuple[bool, Dict[str, Any]]:
        try:
            _, resp = self.request_json(
                "GET",
                "/kernels/status",
                params={"userName": owner, "kernelSlug": kernel_slug},
            )
            return True, resp if isinstance(resp, dict) else {"raw": resp}
        except KaggleApiError as exc:
            if exc.status in (403, 404):
                return False, {"status": "not_created", "http": exc.status}
            raise

    def poll_kernel(
        self,
        owner: str,
        kernel_slug: str,
        *,
        poll_interval_sec: int = DEFAULT_POLL_INTERVAL_SEC,
        timeout_min: int = 240,
        status_out_path: Optional[Path] = None,
        _sleep_fn: Optional[Callable[[float], None]] = None,
        _monotonic_fn: Optional[Callable[[], float]] = None,
    ) -> Dict[str, Any]:
        """Poll Kaggle kernel gently until terminal status, saving kaggle_run_status.json."""
        mono = _monotonic_fn or time.monotonic
        sleep_fn = _sleep_fn or time.sleep
        effective_interval = (
            max(0, int(poll_interval_sec))
            if _sleep_fn is not None
            else max(MIN_LIVE_POLL_INTERVAL_SEC, int(poll_interval_sec))
        )
        t_start = mono()
        deadline = t_start + float(timeout_min) * 60.0
        polls = 0
        last_record: Dict[str, Any] = {}

        while True:
            polls += 1
            exists, st = self.kernel_status(owner, kernel_slug)
            status_str = str(st.get("status", "unknown")).strip().lower()
            failure = redact_secrets(str(st.get("failureMessage") or ""), self._secrets)
            wall_sec = round(max(0.0, mono() - t_start), 2)
            last_record = {
                "schema": "v341-kaggle-run-status-v1",
                "kernel_ref": f"{owner}/{kernel_slug}",
                "kernel_url": f"https://www.kaggle.com/code/{owner}/{kernel_slug}",
                "exists": exists,
                "status": status_str,
                "failure_message": failure,
                "poll_count": polls,
                "poll_interval_sec": effective_interval,
                "wall_time_sec": wall_sec,
                "updated_at_epoch": round(time.time(), 2),
                "terminal": bool((not exists) or (status_str in TERMINAL_STATUSES)),
            }
            if status_out_path is not None:
                _atomic_write_json(Path(status_out_path), last_record)
            print(
                f"[Kaggle] kernel {owner}/{kernel_slug} status={status_str} wall={wall_sec:.1f}s {failure}".strip(),
                flush=True,
            )
            if last_record["terminal"]:
                return last_record
            if mono() >= deadline:
                raise TimeoutError(
                    f"Timed out polling kernel {owner}/{kernel_slug} after {timeout_min} min (last={status_str})"
                )
            sleep_fn(effective_interval)

    def download_kernel_output(self, owner: str, kernel_slug: str, out_dir: Path) -> Dict[str, Any]:
        """Download all kernel outputs strictly inside out_dir and safely extract any *.zip archives."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _, listing = self.request_json(
            "GET",
            "/kernels/output",
            params={"userName": owner, "kernelSlug": kernel_slug},
        )
        files = listing.get("files", []) if isinstance(listing, dict) else []
        downloaded: List[Dict[str, Any]] = []
        extracted: List[Dict[str, Any]] = []

        for item in files:
            url = item.get("url")
            name = item.get("fileName") or item.get("name")
            if not url or not name:
                continue
            parsed = _require_https_url(url)
            safe_url = _strip_query(parsed)
            dest = _safe_member_dest(out_dir, str(name))
            dest.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "forensic-dgp-v341-pixelation-launcher/1.0"},
            )
            try:
                with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as fh:
                    shutil.copyfileobj(resp, fh, length=CHUNK_SIZE)
            except urllib.error.HTTPError as exc:
                raise KaggleApiError(int(exc.code), "Output file download failed", safe_url, self._secrets) from None
            except urllib.error.URLError as exc:
                raise KaggleApiError(0, redact_secrets(str(exc.reason), self._secrets), safe_url, self._secrets) from None

            downloaded.append(
                {
                    "path": str(dest),
                    "name": dest.name,
                    "bytes": dest.stat().st_size,
                    "sha256": _sha256_file(dest),
                }
            )
            print(f"[Kaggle] downloaded {dest.name} ({dest.stat().st_size} bytes)", flush=True)

            if dest.suffix.lower() == ".zip":
                for ex_path in _safe_extract_zip(dest, out_dir):
                    extracted.append(
                        {
                            "archive": dest.name,
                            "path": str(ex_path),
                            "bytes": ex_path.stat().st_size,
                            "sha256": _sha256_file(ex_path),
                        }
                    )

        return {
            "output_dir": str(out_dir),
            "downloaded": downloaded,
            "extracted": extracted,
        }


# ---------------------------------------------------------------------------
# Bundle Planning & Staging
# ---------------------------------------------------------------------------


def _collect_repo_zip_entries(repo_root: Path) -> List[Tuple[Path, str]]:
    """Collect clean source files for repo.zip, skipping __pycache__, *.pyc, *.pth, *.onnx, *.npz."""
    entries: List[Tuple[Path, str]] = []
    seen_arc: set[str] = set()
    for rel_dir in REPO_ZIP_DIRS:
        base = repo_root / rel_dir
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(repo_root)
            if any(part in REPO_SKIP_DIRS for part in rel.parts):
                continue
            if p.suffix.lower() in REPO_SKIP_SUFFIXES:
                continue
            arc = rel.as_posix()
            if arc not in seen_arc:
                entries.append((p, arc))
                seen_arc.add(arc)

    for rel_script in REPO_ZIP_SCRIPTS:
        sp = repo_root / rel_script
        if not sp.is_file():
            raise FileNotFoundError(f"Missing required script for repo.zip: {sp}")
        arc = sp.relative_to(repo_root).as_posix()
        if arc not in seen_arc:
            entries.append((sp, arc))
            seen_arc.add(arc)
    return entries


def _collect_cohort_and_receipts_entries(repo_root: Path) -> List[Tuple[Path, str]]:
    """Collect cohort_manifest.json, cohort/* (all files incl. gt/), ablation_v2_receipt.json, and manifests/*."""
    entries: List[Tuple[Path, str]] = []
    seen_arc: set[str] = set()

    required_files = (
        repo_root / "outputs" / "pixelation_ablation_v1" / "cohort_manifest.json",
        repo_root / "outputs" / "pixelation_ablation_v2" / "ablation_v2_receipt.json",
    )
    for fp in required_files:
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required cohort/receipt file: {fp}")
        arc = fp.relative_to(repo_root).as_posix()
        entries.append((fp, arc))
        seen_arc.add(arc)

    cohort_dir = repo_root / "outputs" / "pixelation_ablation_v1" / "cohort"
    if not cohort_dir.is_dir():
        raise FileNotFoundError(f"Missing required cohort directory: {cohort_dir}")
    cohort_files = sorted(p for p in cohort_dir.rglob("*") if p.is_file())
    if len(cohort_files) < 88:
        raise ValueError(f"Expected >= 88 cohort files in {cohort_dir}, found {len(cohort_files)}")
    for fp in cohort_files:
        arc = fp.relative_to(repo_root).as_posix()
        if arc not in seen_arc:
            entries.append((fp, arc))
            seen_arc.add(arc)

    manifests_dir = repo_root / "manifests"
    if manifests_dir.is_dir():
        for fp in sorted(p for p in manifests_dir.rglob("*") if p.is_file()):
            low = fp.as_posix().lower()
            if any(tok in low for tok in _FORBIDDEN_ARCHIVE_TOKENS):
                raise ValueError(f"Refusing forbidden manifest file in bundle: {fp}")
            arc = fp.relative_to(repo_root).as_posix()
            if arc not in seen_arc:
                entries.append((fp, arc))
                seen_arc.add(arc)

    return entries


def build_planned_bundle_manifest(
    *,
    owner: str,
    dataset_slug: str,
    kernel_slug: str,
    extra_datasets: Sequence[str],
    repo_root: Path = REPO_ROOT,
    codeformer_path: Path = DEFAULT_CODEFORMER,
    v34_npz_path: Path = DEFAULT_V34_NPZ,
    fiqa_onnx_path: Path = DEFAULT_FIQA_ONNX,
    arcface_onnx_path: Path = DEFAULT_ARCFACE_ONNX,
    notebook_path: Path = DEFAULT_NOTEBOOK,
) -> Dict[str, Any]:
    """Build offline planned bundle manifest (ZERO disk writes, ZERO network calls)."""
    repo_entries = _collect_repo_zip_entries(repo_root)
    cohort_entries = _collect_cohort_and_receipts_entries(repo_root)
    nb_check = _validate_notebook_file(notebook_path)

    weights_plan: Dict[str, Any] = {}
    for label, path, required, expected_sha in (
        ("codeformer.pth", codeformer_path, True, EXPECTED_CODEFORMER_SHA256),
        ("v34_precond_modules.npz", v34_npz_path, True, EXPECTED_V34_NPZ_SHA256),
        ("ediffiqa_tiny_jun2024.onnx", fiqa_onnx_path, True, None),
        ("w600k_r50.onnx", arcface_onnx_path, False, None),
    ):
        exists = path.is_file()
        if required and not exists:
            raise FileNotFoundError(f"Missing required frozen weight {label}: {path}")
        weights_plan[label] = {
            "source_path": str(path),
            "present": exists,
            "bytes": path.stat().st_size if exists else 0,
            "expected_sha256": expected_sha,
        }

    return {
        "schema": "v341-bundle-plan-v1",
        "dataset_ref": f"{owner}/{dataset_slug}",
        "kernel_ref": f"{owner}/{kernel_slug}",
        "attached_datasets": [f"{owner}/{dataset_slug}", *list(extra_datasets)],
        "notebook": nb_check,
        "repo_zip": {
            "file_count": len(repo_entries),
            "uncompressed_bytes": sum(p.stat().st_size for p, _ in repo_entries),
            "scripts_included": list(REPO_ZIP_SCRIPTS),
        },
        "cohort_and_receipts_zip": {
            "file_count": len(cohort_entries),
            "uncompressed_bytes": sum(p.stat().st_size for p, _ in cohort_entries),
        },
        "weights": weights_plan,
        "manifests_present": (repo_root / "manifests").is_dir(),
    }


def stage_v341_bundle(
    bundle_dir: Path,
    *,
    owner: str,
    dataset_slug: str,
    repo_root: Path = REPO_ROOT,
    codeformer_path: Path = DEFAULT_CODEFORMER,
    v34_npz_path: Path = DEFAULT_V34_NPZ,
    fiqa_onnx_path: Path = DEFAULT_FIQA_ONNX,
    arcface_onnx_path: Path = DEFAULT_ARCFACE_ONNX,
) -> Dict[str, Any]:
    """Stage minimal clean V3.4.1 Kaggle dataset bundle with fail-closed SHA-256 verification."""
    bundle_dir = Path(bundle_dir)

    # 1. Fail-closed SHA-256 checks BEFORE creating/writing staged outputs
    cf_sha = _verify_sha256(codeformer_path, EXPECTED_CODEFORMER_SHA256, "frozen codeformer.pth")
    v34_sha = _verify_sha256(v34_npz_path, EXPECTED_V34_NPZ_SHA256, "v34_precond_modules.npz")
    if not fiqa_onnx_path.is_file():
        raise FileNotFoundError(f"Missing required FIQA ONNX: {fiqa_onnx_path}")
    fiqa_sha = _sha256_file(fiqa_onnx_path)
    arcface_sha: Optional[str] = _sha256_file(arcface_onnx_path) if arcface_onnx_path.is_file() else None

    repo_entries = _collect_repo_zip_entries(repo_root)
    cohort_entries = _collect_cohort_and_receipts_entries(repo_root)
    cohort_manifest_path = repo_root / "outputs" / "pixelation_ablation_v1" / "cohort_manifest.json"
    cohort_manifest_sha = _sha256_file(cohort_manifest_path)

    bundle_dir.mkdir(parents=True, exist_ok=True)

    # 2. repo.zip (ZIP_DEFLATED)
    repo_zip_path = bundle_dir / "repo.zip"
    with zipfile.ZipFile(repo_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arc in repo_entries:
            zf.write(src, arcname=arc)

    # 3. cohort_and_receipts.zip (ZIP_STORED)
    cohort_zip_path = bundle_dir / "cohort_and_receipts.zip"
    with zipfile.ZipFile(cohort_zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for src, arc in cohort_entries:
            zf.write(src, arcname=arc)

    # 4. Frozen weights (hard-link or copy)
    weight_methods: Dict[str, str] = {}
    weight_methods["codeformer.pth"] = _link_or_copy(codeformer_path, bundle_dir / "codeformer.pth")
    weight_methods["v34_precond_modules.npz"] = _link_or_copy(v34_npz_path, bundle_dir / "v34_precond_modules.npz")
    weight_methods["ediffiqa_tiny_jun2024.onnx"] = _link_or_copy(fiqa_onnx_path, bundle_dir / "ediffiqa_tiny_jun2024.onnx")
    if arcface_onnx_path.is_file():
        weight_methods["w600k_r50.onnx"] = _link_or_copy(arcface_onnx_path, bundle_dir / "w600k_r50.onnx")

    # 5. dataset-metadata.json
    meta = {
        "title": "Forensic DGP V3.4.1 Pixelation Bundle",
        "id": f"{owner}/{dataset_slug}",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    (bundle_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # 6. bundle_manifest.json with SHA-256 + byte size of EVERY staged file
    staged_files: Dict[str, Dict[str, Any]] = {}
    for fp in sorted(p for p in bundle_dir.iterdir() if p.is_file() and p.name != "bundle_manifest.json"):
        staged_files[fp.name] = {
            "bytes": fp.stat().st_size,
            "sha256": _sha256_file(fp),
        }

    bundle_manifest = {
        "schema": "v341-bundle-manifest-v1",
        "dataset_id": f"{owner}/{dataset_slug}",
        "frozen_weight_proofs": {
            "codeformer.pth": {"sha256": cf_sha, "expected": EXPECTED_CODEFORMER_SHA256, "verified": True, "stage_mode": weight_methods["codeformer.pth"]},
            "v34_precond_modules.npz": {"sha256": v34_sha, "expected": EXPECTED_V34_NPZ_SHA256, "verified": True, "stage_mode": weight_methods["v34_precond_modules.npz"]},
            "ediffiqa_tiny_jun2024.onnx": {"sha256": fiqa_sha, "verified": True, "stage_mode": weight_methods["ediffiqa_tiny_jun2024.onnx"]},
            "w600k_r50.onnx": (
                {"sha256": arcface_sha, "present": True, "stage_mode": weight_methods["w600k_r50.onnx"]}
                if arcface_sha
                else {"sha256": None, "present": False}
            ),
        },
        "cohort_manifest_sha256": cohort_manifest_sha,
        "repo_zip_file_count": len(repo_entries),
        "cohort_zip_file_count": len(cohort_entries),
        "files": staged_files,
    }
    _atomic_write_json(bundle_dir / "bundle_manifest.json", bundle_manifest)
    return {
        "bundle_dir": str(bundle_dir),
        "repo_zip_file_count": len(repo_entries),
        "cohort_zip_file_count": len(cohort_entries),
        "total_bytes": sum(v["bytes"] for v in staged_files.values()),
        "files": staged_files,
    }


# ---------------------------------------------------------------------------
# Visual Stitching (4 x 5-Panel Contact Sheets -> visual_review_all4.png)
# ---------------------------------------------------------------------------


def _strata_sort_key(path: Path) -> Tuple[int, str]:
    name = path.stem.lower()
    if "compound" in name or "jpeg" in name:
        return (3, name)
    if "p16" in name or "coarse" in name:
        return (2, name)
    if "p8" in name or "medium" in name:
        return (1, name)
    if "p4" in name or "fine" in name:
        return (0, name)
    return (9, name)


def _find_contact_sheets(output_dir: Path) -> List[Path]:
    """Find up to 4 contact_*.png sheets across canonical dirs in logical strata order."""
    search_dirs = (
        output_dir / "contact_sheets",
        output_dir / "baseline_pixelation_bench" / "contact_sheets",
        output_dir / "baseline_contact_sheets",
        output_dir,
    )
    chosen_by_slot: Dict[int, Path] = {}
    fallback_extras: List[Path] = []
    seen_real: set[Path] = set()
    for d in search_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("contact_*.png")):
            rp = p.resolve()
            if rp in seen_real:
                continue
            seen_real.add(rp)
            slot, _ = _strata_sort_key(p)
            if slot < 4 and slot not in chosen_by_slot:
                chosen_by_slot[slot] = p
            elif slot >= 4:
                fallback_extras.append(p)
    ordered = [chosen_by_slot[k] for k in sorted(chosen_by_slot.keys())]
    for ex in fallback_extras:
        if len(ordered) >= 4:
            break
        ordered.append(ex)
    return ordered[:4]


def _load_font(size: int) -> Any:
    from PIL import ImageFont

    for candidate in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def stitch_contact_sheets(output_dir: Path, out_name: str = "visual_review_all4.png") -> Dict[str, Any]:
    """Vertically stitch up to 4 5-panel contact sheets with dark header and per-sheet label bars."""
    from PIL import Image, ImageDraw

    output_dir = Path(output_dir)
    sheets = _find_contact_sheets(output_dir)
    if not sheets:
        raise FileNotFoundError(f"No contact_*.png sheets found under {output_dir}")

    images: List[Tuple[Path, Image.Image]] = []
    try:
        for sp in sheets:
            with Image.open(sp) as im:
                images.append((sp, im.convert("RGB")))

        canvas_w = max(im.width for _, im in images)
        header_h = 56
        label_h = 34
        gap_h = 10
        total_h = header_h + sum(label_h + im.height + gap_h for _, im in images)

        canvas = Image.new("RGB", (canvas_w, total_h), (18, 20, 26))
        draw = ImageDraw.Draw(canvas)
        title_font = _load_font(24)
        label_font = _load_font(17)

        draw.rectangle([0, 0, canvas_w, header_h], fill=(12, 14, 19))
        draw.text(
            (18, 15),
            f"V3.4.1 Pixelation Visual Review — {len(images)} Strata (Input | GT | v0.3.8 | B-Spline+DDNM 0.75 | Candidate)",
            fill=(240, 244, 250),
            font=title_font,
        )

        y = header_h
        for idx, (sp, im) in enumerate(images, start=1):
            draw.rectangle([0, y, canvas_w, y + label_h], fill=(32, 37, 48))
            label = f"[{idx}/{len(images)}] {sp.stem}  ({im.width}x{im.height})"
            draw.text((16, y + 7), label, fill=(212, 224, 245), font=label_font)
            y += label_h
            x_off = max(0, (canvas_w - im.width) // 2)
            canvas.paste(im, (x_off, y))
            y += im.height + gap_h

        out_path = _safe_member_dest(output_dir, out_name)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, format="PNG")
    finally:
        for _, im in images:
            im.close()

    return {
        "output_path": str(out_path),
        "width": canvas_w,
        "height": total_h,
        "bytes": out_path.stat().st_size,
        "sha256": _sha256_file(out_path),
        "source_sheets": [str(p) for p in sheets],
    }


# ---------------------------------------------------------------------------
# CLI & Check-Only
# ---------------------------------------------------------------------------


def run_check_only(
    client: KaggleRestClient,
    *,
    owner: str,
    dataset_slug: str,
    kernel_slug: str,
    extra_datasets: Sequence[str],
    notebook_path: Path,
    codeformer_path: Path,
    v34_npz_path: Path,
    fiqa_onnx_path: Path,
    arcface_onnx_path: Path,
) -> Dict[str, Any]:
    """Verify Kaggle auth + REST reachability + local asset readiness + SHA-256 without printing secrets."""
    _, ds_list = client.request_json("GET", "/datasets/list", params={"group": "my", "page": 1})
    _, kn_list = client.request_json("GET", "/kernels/list", params={"user": owner, "page": 1})
    ds_exists, ds_http, ds_info = client.check_dataset_exists(owner, dataset_slug)
    kn_exists, kn_info = client.kernel_status(owner, kernel_slug)

    cf_ok = False
    cf_sha = None
    if codeformer_path.is_file():
        cf_sha = _sha256_file(codeformer_path)
        cf_ok = (cf_sha == EXPECTED_CODEFORMER_SHA256)

    v34_ok = False
    v34_sha = None
    if v34_npz_path.is_file():
        v34_sha = _sha256_file(v34_npz_path)
        v34_ok = (v34_sha == EXPECTED_V34_NPZ_SHA256)

    nb_info = _validate_notebook_file(notebook_path)
    cohort_manifest = REPO_ROOT / "outputs" / "pixelation_ablation_v1" / "cohort_manifest.json"
    ablation_v2 = REPO_ROOT / "outputs" / "pixelation_ablation_v2" / "ablation_v2_receipt.json"
    cohort_dir = REPO_ROOT / "outputs" / "pixelation_ablation_v1" / "cohort"
    cohort_count = len([p for p in cohort_dir.rglob("*") if p.is_file()]) if cohort_dir.is_dir() else 0

    return {
        "api_ready": True,
        "username": owner,
        "auth_scheme": client.auth_scheme,
        "my_datasets_count": len(ds_list) if isinstance(ds_list, list) else -1,
        "my_kernels_count": len(kn_list) if isinstance(kn_list, list) else -1,
        "target_dataset": {"ref": f"{owner}/{dataset_slug}", "exists": ds_exists, "http": ds_http, "info": ds_info},
        "target_kernel": {
            "ref": f"{owner}/{kernel_slug}",
            "url": f"https://www.kaggle.com/code/{owner}/{kernel_slug}",
            "exists": kn_exists,
            "status": kn_info,
        },
        "extra_datasets": list(extra_datasets),
        "notebook": nb_info,
        "local_assets": {
            "codeformer_pth_ok": cf_ok,
            "codeformer_pth_sha256": cf_sha,
            "v34_precond_modules_npz_ok": v34_ok,
            "v34_precond_modules_npz_sha256": v34_sha,
            "ediffiqa_tiny_onnx_present": fiqa_onnx_path.is_file(),
            "w600k_r50_onnx_present": arcface_onnx_path.is_file(),
            "cohort_manifest_present": cohort_manifest.is_file(),
            "cohort_file_count": cohort_count,
            "ablation_v2_receipt_present": ablation_v2.is_file(),
        },
        "launch_ready_now": bool(
            cf_ok
            and v34_ok
            and fiqa_onnx_path.is_file()
            and cohort_manifest.is_file()
            and ablation_v2.is_file()
            and cohort_count >= 88
            and nb_info.get("valid")
        ),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pure-stdlib Kaggle REST launcher/poller for V3.4.1 Pixelation 2x T4")
    p.add_argument("--kaggle-json", type=str, default=str(DEFAULT_KAGGLE_JSON))
    p.add_argument("--dataset-slug", type=str, default=DEFAULT_DATASET_SLUG)
    p.add_argument("--kernel-slug", type=str, default=DEFAULT_KERNEL_SLUG)
    p.add_argument(
        "--extra-datasets",
        type=str,
        nargs="*",
        default=list(DEFAULT_EXTRA_DATASETS),
        help="Additional Kaggle dataset refs attached with zero upload overhead",
    )
    p.add_argument("--notebook", type=str, default=str(DEFAULT_NOTEBOOK))
    p.add_argument("--bundle-dir", type=str, default=str(DEFAULT_BUNDLE_DIR))
    p.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--codeformer-path", type=str, default=str(DEFAULT_CODEFORMER))
    p.add_argument("--v34-npz-path", type=str, default=str(DEFAULT_V34_NPZ))
    p.add_argument("--fiqa-onnx-path", type=str, default=str(DEFAULT_FIQA_ONNX))
    p.add_argument("--arcface-onnx-path", type=str, default=str(DEFAULT_ARCFACE_ONNX))
    p.add_argument("--machine-shape", type=str, default="GpuT4x2")
    p.add_argument("--version-notes", type=str, default="V3.4.1 pixelation-aware preconditioner bundle")
    p.add_argument("--poll-interval", type=int, default=DEFAULT_POLL_INTERVAL_SEC)
    p.add_argument("--timeout-min", type=int, default=240)
    p.add_argument("--dry-run", action="store_true", help="Offline validation with zero network calls and zero disk writes")
    p.add_argument("--check-only", action="store_true", help="Verify Kaggle auth + API reachability + local SHA-256")
    p.add_argument("--stage-bundle", action="store_true", help="Stage minimal clean Kaggle dataset bundle")
    p.add_argument("--upload-dataset", action="store_true", help="Create or update private Kaggle dataset")
    p.add_argument("--push-kernel", action="store_true", help="Push private 2x T4 Kaggle notebook kernel")
    p.add_argument("--poll", action="store_true", help="Poll Kaggle kernel until terminal state")
    p.add_argument("--download-output", action="store_true", help="Download and safely extract kernel outputs")
    p.add_argument("--stitch-visuals", action="store_true", help="Stitch up to 4 5-panel contact sheets vertically")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    extra_datasets = tuple(d for d in (args.extra_datasets or []) if str(d).strip())
    notebook_path = Path(args.notebook)
    bundle_dir = Path(args.bundle_dir)
    output_dir = Path(args.output_dir)
    codeformer_path = Path(args.codeformer_path)
    v34_npz_path = Path(args.v34_npz_path)
    fiqa_onnx_path = Path(args.fiqa_onnx_path)
    arcface_onnx_path = Path(args.arcface_onnx_path)

    # Validate HTTPS API base allowlist up front
    _require_https_url(KAGGLE_API_BASE, allowed_hosts=KAGGLE_ALLOWED_HOSTS)

    if args.dry_run:
        owner = os.environ.get("KAGGLE_USERNAME", "").strip()
        if not owner:
            try:
                kpath = Path(args.kaggle_json)
                if kpath.is_file():
                    owner = str(json.loads(kpath.read_text(encoding="utf-8")).get("username", "")).strip()
            except Exception:
                owner = ""
        owner = owner or "<kaggle-owner>"
        plan = build_planned_bundle_manifest(
            owner=owner,
            dataset_slug=args.dataset_slug,
            kernel_slug=args.kernel_slug,
            extra_datasets=extra_datasets,
            repo_root=REPO_ROOT,
            codeformer_path=codeformer_path,
            v34_npz_path=v34_npz_path,
            fiqa_onnx_path=fiqa_onnx_path,
            arcface_onnx_path=arcface_onnx_path,
            notebook_path=notebook_path,
        )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "network_calls": 0,
                    "disk_writes": 0,
                    "https_allowlist": sorted(KAGGLE_ALLOWED_HOSTS),
                    "machine_shape": args.machine_shape,
                    "poll_interval_effective_live_sec": max(MIN_LIVE_POLL_INTERVAL_SEC, int(args.poll_interval)),
                    "bundle_dir": str(bundle_dir),
                    "output_dir": str(output_dir),
                    "planned_bundle": plan,
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    any_action = any(
        (
            args.check_only,
            args.stage_bundle,
            args.upload_dataset,
            args.push_kernel,
            args.poll,
            args.download_output,
            args.stitch_visuals,
        )
    )
    if args.stitch_visuals and not any(
        (args.check_only, args.stage_bundle, args.upload_dataset, args.push_kernel, args.poll, args.download_output)
    ):
        stitched = stitch_contact_sheets(output_dir)
        print(json.dumps({"stitched_visuals": stitched}, indent=2), flush=True)
        return 0

    username, key = load_kaggle_credentials(Path(args.kaggle_json))
    client = KaggleRestClient(username, key)

    if args.check_only or not any_action:
        report = run_check_only(
            client,
            owner=username,
            dataset_slug=args.dataset_slug,
            kernel_slug=args.kernel_slug,
            extra_datasets=extra_datasets,
            notebook_path=notebook_path,
            codeformer_path=codeformer_path,
            v34_npz_path=v34_npz_path,
            fiqa_onnx_path=fiqa_onnx_path,
            arcface_onnx_path=arcface_onnx_path,
        )
        print(json.dumps(report, indent=2), flush=True)
        return 0

    dataset_ref = f"{username}/{args.dataset_slug}"
    if args.stage_bundle:
        staged = stage_v341_bundle(
            bundle_dir,
            owner=username,
            dataset_slug=args.dataset_slug,
            repo_root=REPO_ROOT,
            codeformer_path=codeformer_path,
            v34_npz_path=v34_npz_path,
            fiqa_onnx_path=fiqa_onnx_path,
            arcface_onnx_path=arcface_onnx_path,
        )
        print(json.dumps({"staged": staged}, indent=2), flush=True)

    if args.upload_dataset:
        res = client.create_or_update_dataset(
            username,
            args.dataset_slug,
            "Forensic DGP V3.4.1 Pixelation Bundle",
            bundle_dir,
            version_notes=args.version_notes,
        )
        print(json.dumps({"dataset_upload": res}, indent=2), flush=True)

    if args.push_kernel:
        try:
            res = client.push_kernel(
                username,
                args.kernel_slug,
                [dataset_ref, *extra_datasets],
                notebook_path,
                machine_shape=args.machine_shape,
            )
        except KaggleApiError as exc:
            print(
                json.dumps(
                    {
                        "kernel_push_error": {
                            "status": exc.status,
                            "error": redact_secrets(exc.body, client._secrets),
                            "url": exc.url,
                        }
                    },
                    indent=2,
                ),
                file=sys.stderr,
                flush=True,
            )
            return 1
        push_err = _extract_push_error(res)
        if push_err is not None:
            print(
                json.dumps(
                    {
                        "kernel_push_error": {
                            "error": redact_secrets(push_err, client._secrets),
                        }
                    },
                    indent=2,
                ),
                file=sys.stderr,
                flush=True,
            )
            return 1
        print(json.dumps({"kernel_push": res}, indent=2), flush=True)

    if args.poll:
        final_st = client.poll_kernel(
            username,
            args.kernel_slug,
            poll_interval_sec=args.poll_interval,
            timeout_min=args.timeout_min,
            status_out_path=output_dir / "kaggle_run_status.json",
        )
        print(json.dumps({"kernel_final_status": final_st}, indent=2), flush=True)

    if args.download_output:
        dl = client.download_kernel_output(username, args.kernel_slug, output_dir)
        print(json.dumps({"download_output": dl}, indent=2), flush=True)

    if args.stitch_visuals:
        stitched = stitch_contact_sheets(output_dir)
        print(json.dumps({"stitched_visuals": stitched}, indent=2), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
