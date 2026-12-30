#!/usr/bin/env python3
"""Pure-stdlib HTTPS Kaggle dataset uploader for Post-SR Polish Rounds 1-3.

Thesis Title:
    Deep Generative Prior Face Reconstruction for Degraded CCTV Video in Zamboanga City

Stages and optionally uploads a new version to the existing private Kaggle code
dataset (janusdominic/forensic-dgp-e2e-100case-code) without calling any batch
kernel submission endpoint. Also emits a self-contained 1-cell bootstrap script
at outputs/exp_post_sr/kaggle_bootstrap_cell.py.

Security invariants:
  - HTTPS-only allowlisted Kaggle API hosts.
  - Secret redaction on every logged/raised error; zero secret printing.
  - Fail-closed SHA-256 verification before staging pinned weights/models.
  - Never calls any batch kernel push endpoint.
"""
from __future__ import annotations

import argparse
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
import subprocess
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request
import zipfile

THESIS_TITLE = "Deep Generative Prior Face Reconstruction for Degraded CCTV Video in Zamboanga City"
KAGGLE_API_BASE = "https://www.kaggle.com/api/v1"
KAGGLE_ALLOWED_HOSTS = frozenset({"www.kaggle.com", "api.kaggle.com"})
UPLOAD_ALLOWED_HOSTS = frozenset(
    {"www.kaggle.com", "api.kaggle.com", "storage.googleapis.com", "www.googleapis.com"}
)
DEFAULT_KAGGLE_JSON = Path.home() / ".kaggle" / "kaggle.json"
DEFAULT_OWNER = "janusdominic"
# Existing attached Kaggle dataset slugs (kept strictly as dataset identifiers).
WEIGHTS_DATASET_SLUG = "forensic-dgp-e2e-100case-weights"
CODE_DATASET_SLUG = "forensic-dgp-e2e-100case-code"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COHORT_DIR = REPO_ROOT / "outputs" / "exp_post_sr" / "fresh_cohort_50_50"
DEFAULT_COHORT_MANIFEST = REPO_ROOT / "outputs" / "exp_post_sr" / "fresh_cohort_50_50.json"
DEFAULT_SR_MODELS_DIR = REPO_ROOT / "outputs" / "exp_post_sr" / "models"
DEFAULT_BOOTSTRAP_OUT = REPO_ROOT / "outputs" / "exp_post_sr" / "kaggle_bootstrap_cell.py"

CHUNK_SIZE = 8 * 1024 * 1024
MAX_REPO_ZIP_BYTES = 35 * 1024 * 1024
VALID_ROUND_IDS = ("round1", "round2", "round3")

PINNED_SR_MODELS: Dict[str, Tuple[int, str]] = {
    "realesr-general-x4v3.pth": (
        4_885_111,
        "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
    ),
    "realesr-general-wdn-x4v3.pth": (
        4_885_111,
        "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca",
    ),
}
PINNED_LORA_REL = "integrated_app/implementation/assets/v351_r1_lora.npz"
PINNED_LORA_SHA256 = "bb34f9d38d61e72e6a929b0d0cc255965cbc7ea529977d6ade0677bb2ec76f7e"

CODE_SKIP_SUFFIXES = frozenset({".pyc", ".pyo", ".pth", ".pt", ".ckpt", ".onnx", ".npz", ".h5", ".bin"})
CODE_SKIP_DIRS = frozenset({"__pycache__", "outputs", "tests", "scratch", "models", "weights", "checkpoints", ".git"})
# Note: On Kaggle, bootstrap ensures v351_r1_lora.npz sits in both runtime paths.
CODE_ALLOWLIST_FILES = (
    "integrated_app/implementation/assets/v351_r1_lora.npz",
    "scripts/run_post_sr_polish_kaggle.py",
)

_AUTH_TOKEN_RE = re.compile(r"(?i)\b(Basic|Bearer)\s+[A-Za-z0-9+/=._~-]+")
_KGAT_TOKEN_RE = re.compile(r"\bKGAT_[A-Za-z0-9_-]+")


def redact_secrets(text: str, secrets: Sequence[str] = ()) -> str:
    out = str(text)
    for secret in secrets:
        s = str(secret or "")
        if len(s) >= 4:
            out = out.replace(s, "[REDACTED]")
    out = _AUTH_TOKEN_RE.sub(r"\1 [REDACTED]", out)
    out = _KGAT_TOKEN_RE.sub("[REDACTED]", out)
    return out


class KaggleApiError(RuntimeError):
    def __init__(self, status: int, message: str, url: str = "", secrets: Sequence[str] = ()):
        safe_msg = redact_secrets(message, secrets)
        safe_url = redact_secrets(url, secrets)
        super().__init__(f"Kaggle API HTTP {status} ({safe_url}): {safe_msg}")
        self.status = int(status)
        self.url = safe_url
        self.body = safe_msg


def _strip_query(parsed: urllib.parse.SplitResult) -> str:
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


def _require_https_url(
    url: str,
    *,
    allowed_hosts: Optional[Collection[str]] = None,
) -> urllib.parse.SplitResult:
    if not isinstance(url, str) or not url or url != url.strip() or any(ord(ch) < 32 for ch in url):
        raise ValueError("URL must be a non-empty HTTPS string without surrounding whitespace or control characters.")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Refusing non-HTTPS URL scheme: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Refusing URL with embedded credentials.")
    _ = parsed.port
    host = (parsed.hostname or "").rstrip(".").lower()
    if not host or "%" in host:
        raise ValueError("Refusing URL with missing or invalid hostname.")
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
            raise ValueError(f"Refusing URL host {host!r} outside allowed hosts.")
    return parsed


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _copy_regular_file(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    shutil.copy2(src, dst)


class _AllowlistedHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        target = urllib.parse.urljoin(req.full_url, newurl)
        _require_https_url(target, allowed_hosts=KAGGLE_ALLOWED_HOSTS)
        return super().redirect_request(req, fp, code, msg, headers, target)


def load_kaggle_credentials(kaggle_json_path: Optional[Path] = None) -> Tuple[str, str]:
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
        raise ValueError(f"Invalid kaggle.json at {path}: missing 'username' or 'key'.")
    return username, key


class KaggleDatasetClient:
    """Pure-stdlib HTTPS client for Kaggle Dataset versioning only (zero kernel push)."""

    def __init__(self, username: str, key: str, timeout: int = 60):
        self.username = username
        self._key = key
        self.timeout = int(timeout)
        self.auth_scheme = "Bearer" if key.startswith("KGAT_") else "Basic"
        self._basic_tok = base64.b64encode(f"{self.username}:{self._key}".encode("utf-8")).decode("ascii")
        self._secrets: Tuple[str, ...] = (self._key, self._basic_tok)

    def _auth_header(self) -> str:
        return f"Bearer {self._key}" if self.auth_scheme == "Bearer" else f"Basic {self._basic_tok}"

    def _default_headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        hdrs = {
            "Authorization": self._auth_header(),
            "User-Agent": "dgp-post-sr-polish-uploader/1.0",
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
        opener = urllib.request.build_opener(_AllowlistedHttpsRedirectHandler())
        try:
            with opener.open(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return int(resp.status), (json.loads(raw) if raw.strip() else {})
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise KaggleApiError(int(exc.code), err_body[:500], safe_url, self._secrets) from None
        except urllib.error.URLError as exc:
            raise KaggleApiError(0, redact_secrets(str(exc.reason), self._secrets), safe_url, self._secrets) from None

    def stream_upload_put(self, signed_url: str, file_path: Path, content_type: str = "application/octet-stream") -> int:
        parsed = _require_https_url(signed_url, allowed_hosts=UPLOAD_ALLOWED_HOSTS)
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
            raise KaggleApiError(500, "Unexpected upload handshake response", "/blobs/upload", self._secrets)
        self.stream_upload_put(upload_url, file_path, content_type=ctype)
        return {"token": token, "name": file_path.name, "totalBytes": size}

    def check_dataset_exists(self, owner: str, slug: str) -> Tuple[bool, int]:
        try:
            status, _ = self.request_json("GET", f"/datasets/view/{owner}/{slug}")
            return True, status
        except KaggleApiError as exc:
            if exc.status in (403, 404):
                return False, exc.status
            raise

    def upload_new_dataset_version(
        self,
        owner: str,
        slug: str,
        stage_dir: Path,
        *,
        version_notes: str,
    ) -> Dict[str, Any]:
        files = sorted(
            p for p in stage_dir.iterdir()
            if p.is_file() and p.name != "dataset-metadata.json"
        )
        if not files:
            raise FileNotFoundError(f"No staged files found in {stage_dir}")

        uploaded_tokens: List[Dict[str, Any]] = []
        for fp in files:
            print(f"[Kaggle] uploading {fp.name} ({fp.stat().st_size / (1024 * 1024):.2f} MB)...", flush=True)
            info = self.upload_blob_file(fp, blob_type="DATASET")
            uploaded_tokens.append({"token": info["token"]})

        exists, _ = self.check_dataset_exists(owner, slug)
        if exists:
            payload = {
                "versionNotes": version_notes,
                "files": uploaded_tokens,
                "deleteOldVersions": False,
                "convertToCsv": False,
            }
            _, resp = self.request_json("POST", f"/datasets/create/version/{owner}/{slug}", json_body=payload)
            return {"action": "version", "dataset_ref": f"{owner}/{slug}", "response": resp}

        payload = {
            "ownerSlug": owner,
            "slug": slug,
            "title": "DGP Post-SR Polish Code Bundle",
            "isPrivate": True,
            "licenseName": "other",
            "convertToCsv": False,
            "files": uploaded_tokens,
        }
        _, resp = self.request_json("POST", "/datasets/create/new", json_body=payload)
        return {"action": "create", "dataset_ref": f"{owner}/{slug}", "response": resp}


def _collect_code_repo_entries(repo_root: Path = REPO_ROOT) -> List[Tuple[Path, str]]:
    rel_candidates: set[str] = set()
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "integrated_app", "research"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            for line in proc.stdout.splitlines():
                line = line.strip()
                if line:
                    rel_candidates.add(line.replace("\\", "/"))
    except OSError:
        pass

    if not rel_candidates:
        for base_name in ("integrated_app", "research"):
            base = repo_root / base_name
            if base.is_dir():
                for fp in sorted(base.rglob("*")):
                    if fp.is_file():
                        rel_candidates.add(fp.relative_to(repo_root).as_posix())

    by_arc: Dict[str, Path] = {}
    for rel_str in sorted(rel_candidates):
        rel = Path(rel_str)
        if any(part in CODE_SKIP_DIRS for part in rel.parts):
            continue
        if rel.suffix.lower() in CODE_SKIP_SUFFIXES:
            continue
        fp = repo_root / rel
        if fp.is_file():
            by_arc[rel.as_posix()] = fp

    # Explicitly include pinned V3.5.1 R1 LoRA + Kaggle runner (bypassing CODE_SKIP_SUFFIXES).
    for req_rel in CODE_ALLOWLIST_FILES:
        fp = repo_root / req_rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required code bundle file: {fp}")
        by_arc[req_rel] = fp

    return [(by_arc[arc], arc) for arc in sorted(by_arc)]


def _collect_cohort_entries(cohort_dir: Path, manifest_path: Path) -> List[Tuple[Path, str]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing cohort manifest: {manifest_path}")
    entries: List[Tuple[Path, str]] = [(manifest_path, "fresh_cohort_50_50.json")]
    for sub_name in ("gt_clean", "degraded"):
        sub_dir = cohort_dir / sub_name
        if not sub_dir.is_dir():
            raise FileNotFoundError(f"Missing cohort directory: {sub_dir}")
        for fp in sorted(p for p in sub_dir.rglob("*") if p.is_file()):
            entries.append((fp, fp.relative_to(cohort_dir).as_posix()))
    return entries


def _render_bootstrap_cell(owner: str, round_id: str) -> str:
    return f'''# Self-contained 1-cell Kaggle bootstrap for Post-SR Polish ({round_id})
# Thesis: {THESIS_TITLE}
from pathlib import Path
import json, os, shutil, subprocess, sys, time, zipfile

WEIGHTS_SLUG = "{WEIGHTS_DATASET_SLUG}"
CODE_SLUG = "{CODE_DATASET_SLUG}"
OWNER = "{owner}"

def _find_dataset_dir(slug: str, marker: str = "") -> Path:
    candidates = [
        Path("/kaggle/input") / slug,
        Path("/kaggle/input/datasets") / OWNER / slug,
    ]
    for p in candidates:
        if p.is_dir():
            return p
    root = Path("/kaggle/input")
    if root.is_dir():
        for p in sorted(root.rglob(slug)):
            if p.is_dir():
                return p
        if marker:
            for hit in sorted(root.rglob(marker)):
                return hit.parent
    raise FileNotFoundError(f"Attached Kaggle dataset not found: {{slug}}")

def _safe_extract_zip(zip_path: Path, dst_dir: Path) -> None:
    dst_resolved = dst_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw = info.filename.replace("\\\\", "/")
            if raw.startswith("/") or ".." in raw.split("/"):
                raise ValueError(f"Unsafe archive member in {{zip_path.name}}: {{info.filename!r}}")
            target = (dst_resolved / raw).resolve()
            if not target.is_relative_to(dst_resolved):
                raise ValueError(f"Archive member escapes workspace: {{info.filename!r}}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as out:
                shutil.copyfileobj(src, out, length=1 << 20)

def _copy_regular(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not dst.is_symlink() and src.resolve() == dst.resolve():
        return
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    shutil.copy2(src, dst)

def _ensure_mirror(dst: Path, candidates: list[Path], label: str) -> None:
    if dst.is_file() and not dst.is_symlink():
        return
    for src in candidates:
        if src.is_file():
            _copy_regular(src, dst)
            return
    raise FileNotFoundError(
        f"Could not populate required regular-file mirror {{label}} at {{dst}} from {{candidates}}"
    )

def _log_progress(log_path: Path, msg: str) -> None:
    line = f"[{{time.strftime('%H:%M:%S')}}] {{msg}}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\\n")

weights_ds = _find_dataset_dir(WEIGHTS_SLUG, "weights_manifest.json")
code_ds = _find_dataset_dir(CODE_SLUG, "polish_round.json")
print(f"[bootstrap] weights_ds={{weights_ds}}")
print(f"[bootstrap] code_ds={{code_ds}}")

work = Path("/kaggle/working")
repo_dir = work / "repo"
cohort_dir = work / "cohort_50_50"
sr_models_dir = work / "sr_models"
cache_dir = work / "native_256_cache"
out_dir = work / "post_sr_polish_out"

for d in (repo_dir, cohort_dir, sr_models_dir, out_dir):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)

# Handle Kaggle auto-extracted .zip archives alongside raw .zip files.
if (code_ds / "repo.zip").is_file():
    print("[bootstrap] Extracting repo.zip...")
    _safe_extract_zip(code_ds / "repo.zip", repo_dir)
elif (code_ds / "repo").is_dir():
    print("[bootstrap] Copying auto-extracted repo/...")
    shutil.copytree(code_ds / "repo", repo_dir, dirs_exist_ok=True)
else:
    copied_repo = False
    for sub in ("integrated_app", "research", "scripts"):
        if (code_ds / sub).is_dir():
            shutil.copytree(code_ds / sub, repo_dir / sub, dirs_exist_ok=True)
            copied_repo = True
    if not copied_repo:
        raise FileNotFoundError(f"Could not find repo.zip or extracted repo directories in {{code_ds}}")

if (code_ds / "fresh_cohort_50_50.zip").is_file():
    print("[bootstrap] Extracting fresh_cohort_50_50.zip...")
    _safe_extract_zip(code_ds / "fresh_cohort_50_50.zip", cohort_dir)
elif (code_ds / "fresh_cohort_50_50").is_dir():
    print("[bootstrap] Copying auto-extracted fresh_cohort_50_50/...")
    shutil.copytree(code_ds / "fresh_cohort_50_50", cohort_dir, dirs_exist_ok=True)
else:
    copied_cohort = False
    for sub in ("gt_clean", "degraded"):
        if (code_ds / sub).is_dir():
            shutil.copytree(code_ds / sub, cohort_dir / sub, dirs_exist_ok=True)
            copied_cohort = True
    manifest_src = code_ds / "fresh_cohort_50_50.json"
    if manifest_src.is_file():
        _copy_regular(manifest_src, cohort_dir / "fresh_cohort_50_50.json")
        copied_cohort = True
    if not copied_cohort:
        raise FileNotFoundError(
            f"Could not find fresh_cohort_50_50.zip or extracted cohort directories in {{code_ds}}"
        )

# Remove any stale root third_party so third_party.* imports strictly from integrated_app/third_party.
shutil.rmtree(repo_dir / "third_party", ignore_errors=True)

for sr_name in ("realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth"):
    _copy_regular(code_ds / sr_name, sr_models_dir / sr_name)

# Copy all weights from attached weights dataset as ordinary regular files (no symlinks).
wm = json.loads((weights_ds / "weights_manifest.json").read_text(encoding="utf-8"))
for flat_name, spec in wm["weights"].items():
    src = weights_ds / flat_name
    target_rel = str(spec["target_rel_path"])
    if target_rel.startswith("~/"):
        dst = Path.home() / target_rel[2:]
    else:
        dst = repo_dir / target_rel
    _copy_regular(src, dst)

# Ensure required runtime weight mirrors exist as regular files (NO symlinks).
buffalo_dir = Path.home() / ".insightface" / "models" / "buffalo_l"
_ensure_mirror(
    repo_dir / "integrated_app/implementation/assets/v34_precond_modules.npz",
    [
        repo_dir / "integrated_app/models/implementation/v34_precond_modules.npz",
        weights_ds / "v34_precond_modules.npz",
    ],
    "v34_precond_modules.npz",
)
_ensure_mirror(
    repo_dir / "integrated_app/implementation/assets/filipino_codebook_prior_v1.npz",
    [
        repo_dir / "integrated_app/models/completion/filipino_codebook_prior_v1.npz",
        weights_ds / "filipino_codebook_prior_v1.npz",
    ],
    "filipino_codebook_prior_v1.npz",
)
_ensure_mirror(
    buffalo_dir / "2d106det.onnx",
    [
        repo_dir / "integrated_app/models/occlusion/2d106det.onnx",
        weights_ds / "2d106det.onnx",
    ],
    "2d106det.onnx",
)
_ensure_mirror(
    repo_dir / "integrated_app/implementation/assets/face_detection_yunet_2023mar.onnx",
    [
        weights_ds / "face_detection_yunet_2023mar.onnx",
    ],
    "face_detection_yunet_2023mar.onnx",
)
_ensure_mirror(
    repo_dir / "integrated_app/models/implementation/v351_r1_lora.npz",
    [
        repo_dir / "integrated_app/implementation/assets/v351_r1_lora.npz",
    ],
    "v351_r1_lora.npz",
)

# Install lightweight missing runtime dependencies quietly (matching proven 2xT4 audit notebook).
for _mod_name, _pip_pkgs, _required in (
    ("fastapi", ["fastapi"], True),
    ("multipart", ["python-multipart"], True),
    ("psutil", ["psutil"], True),
    ("onnxruntime", ["onnxruntime"], True),
    ("insightface", ["insightface"], False),
):
    try:
        __import__(_mod_name)
    except ImportError:
        print(f"[bootstrap] Installing {{_pip_pkgs}}...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_pip_pkgs], check=_required)

round_cfg_path = code_ds / "polish_round.json"
round_cfg = json.loads(round_cfg_path.read_text(encoding="utf-8"))
round_id = round_cfg["round_id"]
progress_log = work / f"progress_{{round_id}}.log"
error_log = work / f"error_{{round_id}}.log"

cmd = [
    sys.executable, "-u",
    str(repo_dir / "scripts/run_post_sr_polish_kaggle.py"),
    "--cohort-dir", str(cohort_dir),
    "--manifest", str(cohort_dir / "fresh_cohort_50_50.json"),
    "--weights-root", str(repo_dir),
    "--sr-models-dir", str(sr_models_dir),
    "--round-config", str(round_cfg_path),
    "--out-dir", str(out_dir / round_id),
    "--progress-log", str(progress_log),
    "--error-log", str(error_log),
    "--device", "cuda",
]

cache_zip = code_ds / "native_256_cache.zip"
cache_src_dir = code_ds / "native_256_cache"
if cache_zip.is_file():
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    _safe_extract_zip(cache_zip, cache_dir)
    print(f"[bootstrap] Using pre-computed native_256_cache.zip from {{code_ds}}")
elif cache_src_dir.is_dir():
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(cache_src_dir, cache_dir, dirs_exist_ok=True)
    print(f"[bootstrap] Using auto-extracted native_256_cache/ from {{code_ds}}")
cmd.extend(["--native-cache-dir", str(cache_dir)])

print("[bootstrap] Launching:", " ".join(cmd), flush=True)
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
_pp_prev = env.get("PYTHONPATH", "")
env["PYTHONPATH"] = os.pathsep.join(
    [str(repo_dir / "integrated_app"), str(repo_dir)] + ([_pp_prev] if _pp_prev else [])
)
subprocess.run(["nvidia-smi"], check=False)
proc = subprocess.run(cmd, env=env, check=False)
if proc.returncode != 0:
    if error_log.is_file():
        print("=== ERROR LOG ===")
        print(error_log.read_text(encoding="utf-8"))
    raise RuntimeError(f"Post-SR polish runner exited with code {{proc.returncode}}")

# Copy top-level downloadable artifacts to /kaggle/working/.
receipt_src = out_dir / round_id / f"sr_polish_{{round_id}}.json"
receipt_dst = work / f"sr_polish_{{round_id}}.json"
if not receipt_src.is_file():
    raise FileNotFoundError(f"Missing expected receipt JSON: {{receipt_src}}")
_copy_regular(receipt_src, receipt_dst)

res_zip_src = out_dir / f"{{round_id}}_results.zip"
res_zip_dst = work / f"{{round_id}}_results.zip"
if not res_zip_src.is_file():
    raise FileNotFoundError(f"Missing expected results zip: {{res_zip_src}}")
_copy_regular(res_zip_src, res_zip_dst)

_log_progress(
    progress_log,
    f"ARTIFACT sr_polish_{{round_id}}.json={{receipt_dst}} ({{receipt_dst.stat().st_size}} bytes)",
)
_log_progress(
    progress_log,
    f"ARTIFACT {{round_id}}_results.zip={{res_zip_dst}} ({{res_zip_dst.stat().st_size}} bytes, "
    f"{{res_zip_dst.stat().st_size / (1024*1024):.2f}} MB)",
)

cache_out_zip = out_dir / round_id / "native_256_cache.zip"
if cache_out_zip.is_file():
    cache_dst = work / "native_256_cache.zip"
    _copy_regular(cache_out_zip, cache_dst)
    _log_progress(
        progress_log,
        f"ARTIFACT native_256_cache.zip={{cache_dst}} ({{cache_dst.stat().st_size}} bytes, "
        f"{{cache_dst.stat().st_size / (1024*1024):.2f}} MB)",
    )

_log_progress(progress_log, f"BOOTSTRAP_POLISH_COMPLETE:{{round_id}}")
'''


def _plan_bundle(
    *,
    owner: str,
    round_id: str,
    round_config_path: Optional[Path],
    cohort_dir: Path,
    cohort_manifest: Path,
    sr_models_dir: Path,
    native_cache_zip: Optional[Path],
    bootstrap_out: Path,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    code_entries = _collect_code_repo_entries(repo_root)
    lora_path = repo_root / PINNED_LORA_REL
    lora_ok = lora_path.is_file() and _sha256_file(lora_path) == PINNED_LORA_SHA256
    sr_status: Dict[str, Any] = {}
    for name, (exp_bytes, exp_sha) in PINNED_SR_MODELS.items():
        fp = sr_models_dir / name
        sr_status[name] = {
            "path": str(fp),
            "present": fp.is_file(),
            "bytes": int(fp.stat().st_size) if fp.is_file() else 0,
            "expected_bytes": exp_bytes,
            "expected_sha256": exp_sha,
        }
    cohort_ready = (
        cohort_manifest.is_file()
        and (cohort_dir / "gt_clean").is_dir()
        and (cohort_dir / "degraded").is_dir()
    )
    return {
        "schema": "post-sr-polish-stage-plan-v1",
        "thesis_title": THESIS_TITLE,
        "dataset_ref": f"{owner}/{CODE_DATASET_SLUG}",
        "weights_dataset_ref": f"{owner}/{WEIGHTS_DATASET_SLUG}",
        "round_id": round_id,
        "round_config": str(round_config_path) if round_config_path else None,
        "round_config_present": bool(round_config_path and round_config_path.is_file()),
        "repo_zip_file_count": len(code_entries),
        "repo_zip_uncompressed_bytes": sum(p.stat().st_size for p, _ in code_entries),
        "includes_runner": any(arc == "scripts/run_post_sr_polish_kaggle.py" for _, arc in code_entries),
        "includes_v351_r1_lora": lora_ok,
        "cohort_dir": str(cohort_dir),
        "cohort_manifest": str(cohort_manifest),
        "cohort_ready": cohort_ready,
        "sr_models": sr_status,
        "native_cache_zip": str(native_cache_zip) if native_cache_zip else None,
        "native_cache_zip_present": bool(native_cache_zip and native_cache_zip.is_file()),
        "bootstrap_out": str(bootstrap_out),
    }


def stage_polish_bundle(
    *,
    stage_dir: Path,
    owner: str,
    round_id: str,
    round_config_path: Path,
    cohort_dir: Path,
    cohort_manifest: Path,
    sr_models_dir: Path,
    native_cache_zip: Optional[Path],
    bootstrap_out: Path,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    if not round_config_path.is_file():
        raise FileNotFoundError(f"Missing --round-config JSON: {round_config_path}")
    round_cfg = json.loads(round_config_path.read_text(encoding="utf-8"))
    # Validate round config using runner's canonical validator.
    import sys

    scripts_dir = str((repo_root / "scripts").resolve())
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from run_post_sr_polish_kaggle import validate_round_config

    validated_cfg = validate_round_config(round_cfg)
    if validated_cfg["round_id"] != round_id:
        raise ValueError(
            f"round_id mismatch: CLI --round-id={round_id!r} vs config round_id={validated_cfg['round_id']!r}"
        )

    # Verify pinned V3.5.1 R1 LoRA + SR models fail-closed.
    lora_path = repo_root / PINNED_LORA_REL
    if not lora_path.is_file() or _sha256_file(lora_path) != PINNED_LORA_SHA256:
        raise ValueError(f"Pinned V3.5.1 R1 LoRA missing or SHA-256 mismatch: {lora_path}")

    verified_sr: Dict[str, Dict[str, Any]] = {}
    for name, (exp_bytes, exp_sha) in PINNED_SR_MODELS.items():
        fp = sr_models_dir / name
        if not fp.is_file() or fp.is_symlink():
            raise FileNotFoundError(f"Missing or non-regular SR model '{name}': {fp}")
        if int(fp.stat().st_size) != exp_bytes:
            raise ValueError(f"Size mismatch for SR model '{name}': expected {exp_bytes}, got {fp.stat().st_size}")
        actual_sha = _sha256_file(fp)
        if actual_sha != exp_sha:
            raise ValueError(f"SHA-256 mismatch for SR model '{name}': expected {exp_sha}, got {actual_sha}")
        verified_sr[name] = {"bytes": exp_bytes, "sha256": actual_sha}

    code_entries = _collect_code_repo_entries(repo_root)
    cohort_entries = _collect_cohort_entries(cohort_dir, cohort_manifest)

    stage_dir.mkdir(parents=True, exist_ok=True)
    # 1. Build repo.zip
    repo_zip = stage_dir / "repo.zip"
    with zipfile.ZipFile(repo_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arc in code_entries:
            zf.write(src, arcname=arc)
    if int(repo_zip.stat().st_size) >= MAX_REPO_ZIP_BYTES:
        raise ValueError(
            f"repo.zip exceeds size limit ({repo_zip.stat().st_size} >= {MAX_REPO_ZIP_BYTES} bytes)"
        )

    # 2. Build fresh_cohort_50_50.zip
    cohort_zip = stage_dir / "fresh_cohort_50_50.zip"
    with zipfile.ZipFile(cohort_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for src, arc in cohort_entries:
            zf.write(src, arcname=arc)

    # 3. Copy pinned SR checkpoints + polish_round.json + optional native cache zip.
    for name in PINNED_SR_MODELS:
        _copy_regular_file(sr_models_dir / name, stage_dir / name)
    polish_round_dst = stage_dir / "polish_round.json"
    _atomic_write_json(polish_round_dst, validated_cfg)

    cache_info: Optional[Dict[str, Any]] = None
    if native_cache_zip is not None:
        if not native_cache_zip.is_file():
            raise FileNotFoundError(f"Missing --native-cache-zip: {native_cache_zip}")
        dst_cache = stage_dir / "native_256_cache.zip"
        _copy_regular_file(native_cache_zip, dst_cache)
        cache_info = {"bytes": int(dst_cache.stat().st_size), "sha256": _sha256_file(dst_cache)}

    # 4. Write polish_bundle_manifest.json + dataset-metadata.json.
    manifest = {
        "schema": "post-sr-polish-bundle-manifest-v1",
        "thesis_title": THESIS_TITLE,
        "dataset_id": f"{owner}/{CODE_DATASET_SLUG}",
        "weights_dataset_id": f"{owner}/{WEIGHTS_DATASET_SLUG}",
        "round_id": round_id,
        "repo_zip": {
            "bytes": int(repo_zip.stat().st_size),
            "sha256": _sha256_file(repo_zip),
            "file_count": len(code_entries),
        },
        "fresh_cohort_50_50_zip": {
            "bytes": int(cohort_zip.stat().st_size),
            "sha256": _sha256_file(cohort_zip),
            "file_count": len(cohort_entries),
        },
        "sr_models": verified_sr,
        "v351_r1_lora_sha256": PINNED_LORA_SHA256,
        "polish_round_sha256": _sha256_file(polish_round_dst),
        "native_256_cache_zip": cache_info,
    }
    _atomic_write_json(stage_dir / "polish_bundle_manifest.json", manifest)
    _atomic_write_json(
        stage_dir / "dataset-metadata.json",
        {
            "title": "DGP Post-SR Polish Code Bundle",
            "id": f"{owner}/{CODE_DATASET_SLUG}",
            "licenses": [{"name": "other"}],
            "isPrivate": True,
        },
    )

    # 5. Write self-contained 1-cell bootstrap script.
    bootstrap_out.parent.mkdir(parents=True, exist_ok=True)
    bootstrap_out.write_text(_render_bootstrap_cell(owner, round_id), encoding="utf-8")

    return {
        "stage_dir": str(stage_dir),
        "bootstrap_out": str(bootstrap_out),
        "manifest": manifest,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pure-stdlib HTTPS Kaggle dataset uploader for Post-SR Polish Rounds")
    p.add_argument("--round-id", required=True, choices=VALID_ROUND_IDS)
    p.add_argument("--round-config", type=str, default=None)
    p.add_argument("--cohort-dir", type=str, default=str(DEFAULT_COHORT_DIR))
    p.add_argument("--cohort-manifest", type=str, default=str(DEFAULT_COHORT_MANIFEST))
    p.add_argument("--sr-models-dir", type=str, default=str(DEFAULT_SR_MODELS_DIR))
    p.add_argument("--native-cache-zip", type=str, default=None)
    p.add_argument("--stage-dir", type=str, default=None)
    p.add_argument("--bootstrap-out", type=str, default=str(DEFAULT_BOOTSTRAP_OUT))
    p.add_argument("--owner", type=str, default=DEFAULT_OWNER)
    p.add_argument("--kaggle-json", type=str, default=str(DEFAULT_KAGGLE_JSON))
    p.add_argument("--stage-only", action="store_true")
    p.add_argument("--upload", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Offline validation with zero network calls and zero writes")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    stage_dir = Path(args.stage_dir) if args.stage_dir else (REPO_ROOT / "scratch" / f"kaggle-post-sr-{args.round_id}")
    round_cfg_path = Path(args.round_config) if args.round_config else None
    native_cache_zip = Path(args.native_cache_zip) if args.native_cache_zip else None
    bootstrap_out = Path(args.bootstrap_out)

    if args.dry_run:
        plan = _plan_bundle(
            owner=args.owner,
            round_id=args.round_id,
            round_config_path=round_cfg_path,
            cohort_dir=Path(args.cohort_dir),
            cohort_manifest=Path(args.cohort_manifest),
            sr_models_dir=Path(args.sr_models_dir),
            native_cache_zip=native_cache_zip,
            bootstrap_out=bootstrap_out,
        )
        print(json.dumps({"dry_run": True, "plan": plan}, indent=2))
        return 0

    if round_cfg_path is None:
        raise ValueError("--round-config <json> is required unless --dry-run is set.")

    out: Dict[str, Any] = {"dry_run": False}
    if args.stage_only or args.upload:
        out["staged"] = stage_polish_bundle(
            stage_dir=stage_dir,
            owner=args.owner,
            round_id=args.round_id,
            round_config_path=round_cfg_path,
            cohort_dir=Path(args.cohort_dir),
            cohort_manifest=Path(args.cohort_manifest),
            sr_models_dir=Path(args.sr_models_dir),
            native_cache_zip=native_cache_zip,
            bootstrap_out=bootstrap_out,
        )

    if args.upload:
        username, key = load_kaggle_credentials(Path(args.kaggle_json))
        client = KaggleDatasetClient(username, key)
        out["uploaded"] = client.upload_new_dataset_version(
            args.owner,
            CODE_DATASET_SLUG,
            stage_dir,
            version_notes=f"Post-SR polish {args.round_id} (50/50 fresh cohort + V3.5.1 R1 + SRVGGNetCompact)",
        )

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
