#!/usr/bin/env python3
"""Pure-stdlib HTTPS Kaggle dataset uploader for the E2E 100-Case Audit.

Stages and uploads two private Kaggle datasets without touching any batch kernel
submission endpoint (interactive Draft Sessions ONLY):
  1. ``janusdominic/forensic-dgp-e2e-100case-weights`` (one-time ~1.3 GB):
       - ``cohort_100.zip`` (``cohort_100_manifest.json``, ``gt_clean/``, ``degraded/``)
       - All 14 model/detector/evaluator weights + ``weights_manifest.json``
  2. ``janusdominic/forensic-dgp-e2e-100case-code`` (~15 MB per round):
       - ``repo.zip`` (git-tracked files + working-tree edits in ``integrated_app/``,
         ``research/``, and ``scripts/run_e2e_100case_audit.py``)
       - ``audit_round.txt`` (``r0`` / ``r1`` / ``r2``)

Security invariants:
  - HTTPS-only allowlisted Kaggle API hosts (``KAGGLE_ALLOWED_HOSTS``).
  - Secret redaction on every logged/raised error; zero secret printing.
  - Fail-closed SHA-256 verification before staging weights.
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
import sys
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request
import zipfile


KAGGLE_API_BASE = "https://www.kaggle.com/api/v1"
KAGGLE_ALLOWED_HOSTS = frozenset({"www.kaggle.com", "api.kaggle.com"})
UPLOAD_ALLOWED_HOSTS = frozenset(
    {"www.kaggle.com", "api.kaggle.com", "storage.googleapis.com", "www.googleapis.com"}
)
DEFAULT_KAGGLE_JSON = Path.home() / ".kaggle" / "kaggle.json"
DEFAULT_OWNER = "janusdominic"
WEIGHTS_DATASET_SLUG = "forensic-dgp-e2e-100case-weights"
CODE_DATASET_SLUG = "forensic-dgp-e2e-100case-code"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_STAGE_DIR = REPO_ROOT / "scratch" / "kaggle-e2e-100case-weights"
DEFAULT_CODE_STAGE_DIR = REPO_ROOT / "scratch" / "kaggle-e2e-100case-code"
DEFAULT_COHORT_DIR = REPO_ROOT / "outputs" / "e2e_100case_audit"

CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB streaming chunks

# Pinned SHA-256 checks (fail-closed)
PINNED_WEIGHT_SHA256: Dict[str, str] = {
    "v34_precond_modules.npz": "1b8267cdeb1da7f4ee86dbf84a43f645981c643896a8db5c85303ed648586a55",
    "codeformer.pth": "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",
    "codeformer_completion_r2.pth": "ed9f92baf06a73090343ad00cdc23b8493c9dde738a90cde9bdb650e69fee07c",
    "covering_detector_segmenter_v1.pth": "8c522e6abfac29502dac091c534b1dd51115367174da72c381accd4cfadb8f28",
    "ediffiqa_tiny_jun2024.onnx": "9426c899cc0f01665240cb7d9e7f98e18e24e456c178326c771a43da289bfc6a",
    "face_detection_yunet_2023mar.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "dgp_epoch_5.pth": "ae314c965daccd9cf003fadad9139ffc1d65f98b12e3fba6f0bc105a88ac1e4e",
}

# Exact 15 weights required for the weights dataset: (flat_name, src_path, target_rel_path)
def _weight_specs(repo_root: Path = REPO_ROOT) -> List[Tuple[str, Path, str]]:
    buffalo = Path.home() / ".insightface" / "models" / "buffalo_l"
    return [
        (
            "codeformer.pth",
            repo_root / "integrated_app" / "models" / "implementation" / "codeformer.pth",
            "integrated_app/models/implementation/codeformer.pth",
        ),
        (
            "codeformer_completion_r2.pth",
            repo_root / "integrated_app" / "models" / "completion" / "codeformer_completion_r2.pth",
            "integrated_app/models/completion/codeformer_completion_r2.pth",
        ),
        (
            "covering_detector_segmenter_v1.pth",
            repo_root / "integrated_app" / "models" / "completion" / "covering_detector_segmenter_v1.pth",
            "integrated_app/models/completion/covering_detector_segmenter_v1.pth",
        ),
        (
            "filipino_codebook_prior_v1.npz",
            repo_root / "integrated_app" / "models" / "completion" / "filipino_codebook_prior_v1.npz",
            "integrated_app/models/completion/filipino_codebook_prior_v1.npz",
        ),
        (
            "v34_precond_modules.npz",
            repo_root / "integrated_app" / "models" / "implementation" / "v34_precond_modules.npz",
            "integrated_app/models/implementation/v34_precond_modules.npz",
        ),
        (
            "fbcnn_color.pth",
            repo_root / "integrated_app" / "models" / "implementation" / "fbcnn_color.pth",
            "integrated_app/models/implementation/fbcnn_color.pth",
        ),
        (
            "det_2.5g.onnx",
            repo_root / "integrated_app" / "models" / "detection" / "det_2.5g.onnx",
            "integrated_app/models/detection/det_2.5g.onnx",
        ),
        (
            "ediffiqa_tiny_jun2024.onnx",
            repo_root / "integrated_app" / "models" / "detection" / "ediffiqa_tiny_jun2024.onnx",
            "integrated_app/models/detection/ediffiqa_tiny_jun2024.onnx",
        ),
        (
            "2d106det.onnx",
            repo_root / "integrated_app" / "models" / "occlusion" / "2d106det.onnx",
            "integrated_app/models/occlusion/2d106det.onnx",
        ),
        (
            "bisenet_resnet18_qdq_int8.onnx",
            repo_root / "integrated_app" / "models" / "occlusion" / "bisenet_resnet18_qdq_int8.onnx",
            "integrated_app/models/occlusion/bisenet_resnet18_qdq_int8.onnx",
        ),
        (
            "ofiq_face_occlusion_qdq_int8.onnx",
            repo_root / "integrated_app" / "models" / "occlusion" / "ofiq_face_occlusion_qdq_int8.onnx",
            "integrated_app/models/occlusion/ofiq_face_occlusion_qdq_int8.onnx",
        ),
        (
            "w600k_r50.onnx",
            buffalo / "w600k_r50.onnx",
            "~/.insightface/models/buffalo_l/w600k_r50.onnx",
        ),
        (
            "det_10g.onnx",
            buffalo / "det_10g.onnx",
            "~/.insightface/models/buffalo_l/det_10g.onnx",
        ),
        (
            "face_detection_yunet_2023mar.onnx",
            repo_root / "integrated_app" / "implementation" / "assets" / "face_detection_yunet_2023mar.onnx",
            "integrated_app/implementation/assets/face_detection_yunet_2023mar.onnx",
        ),
        (
            "dgp_epoch_5.pth",
            repo_root / "checkpoints" / "dgp_epoch_5.pth",
            "checkpoints/dgp_epoch_5.pth",
        ),
    ]


CODE_SKIP_SUFFIXES = frozenset({".pyc", ".pyo", ".pth", ".pt", ".ckpt", ".onnx", ".npz", ".h5", ".bin"})
CODE_SKIP_DIRS = frozenset({"__pycache__", "outputs", "tests", "scratch", "models", "weights", "checkpoints", ".git"})
MAX_REPO_ZIP_BYTES = 25 * 1024 * 1024

# Explicit allowlist bypassing CODE_SKIP_DIRS for the fail-closed Kaggle pre-audit gate.
PREAUDIT_REQUIRED_FILES: Tuple[str, ...] = (
    "scripts/run_kaggle_preaudit_tests.py",
    "tests/test_adaptive_ddnm_runtime.py",
    "integrated_app/tests/__init__.py",
    "integrated_app/tests/test_capture_api.py",
    "integrated_app/tests/test_degradation_solvers.py",
    "integrated_app/tests/test_automatic_preparation.py",
    "integrated_app/tests/test_automatic_covering.py",
    "integrated_app/tests/test_completion_runtime.py",
    "integrated_app/tests/test_implementation_app.py",
)

PREAUDIT_OPTIONAL_GLOBS: Tuple[str, ...] = (
    "scripts/benchmark_pixelation_ablation_v1.py",
    "scripts/curate_v31_training_pack.py",
    "outputs/pixelation_ablation_v1/cohort_manifest.json",
    "outputs/pixelation_ablation_v1/cohort/**/*",
    "outputs/pixelation_ablation_v1/cohort/*",
    "outputs/pixelation_ablation_v2/ablation_v2_receipt.json",
    "outputs/pixelation_ablation_v2/contact_sheets/contact_*.png",
    "test_images/face [1-5] - default.jpg",
    "test_images/wild[1-5].png",
    "test_images/synthetic_data_1.png",
    "test_images/synthetic_data_2.png",
    "test_images/synthetic_data_4.png",
    "test_images/synthetic_data_6.png",
    "test_images/synthetic_data_7.png",
    "test_images/synthetic_data_9.png",
    "test_images/synthetic_data_10.png",
    "test_images/851128671_*.png",
    "test_images/internet_samples/restoration/cctv_01*",
    "test_images/internet_samples/restoration/cctv_02*",
    "test_images/internet_samples/restoration/cctv_03*",
    "test_images/internet_samples/restoration/cctv_06*",
    "test_images/internet_samples/restoration/clean_01*",
    "test_images/internet_samples/restoration/clean_02*",
    "test_images/internet_samples/restoration/clean_03*",
    "test_images/internet_samples/restoration/clean_04*",
    "test_images/internet_samples/restoration/clean_05*",
    "test_images/internet_samples/restoration/blur_04*",
    "test_images/internet_samples/restoration/blur_08*",
    "test_images/internet_samples/restoration/degraded_09*",
    "test_images/internet_samples/restoration/mosaic_04*",
    "test_images/internet_samples/covering/control_*",
    "test_images/internet_samples/covering/mask_02*",
    "test_images/internet_samples/covering/mask_03*",
    "test_images/internet_samples/covering/compound_05*",
    "scratch/eval-v5-20faces/restoration/rest_01.jpg",
    "scratch/eval-v5-20faces/restoration/rest_07.jpg",
    "scratch/cctv-browser-eval/outputs/masked_05_restoration.zip",
)

_AUTH_TOKEN_RE = re.compile(r"(?i)\b(Basic|Bearer)\s+[A-Za-z0-9+/=._~-]+")
_KGAT_TOKEN_RE = re.compile(r"\bKGAT_[A-Za-z0-9_-]+")


# ---------------------------------------------------------------------------
# Security & Helper Primitives
# ---------------------------------------------------------------------------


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
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


def _require_https_url(
    url: str,
    *,
    allowed_hosts: Optional[Collection[str]] = None,
) -> urllib.parse.SplitResult:
    """Strictly validate HTTPS-only URLs: reject non-HTTPS, credentials, local/private IPs, and unallowlisted hosts."""
    if not isinstance(url, str) or not url or url != url.strip() or any(ord(ch) < 32 for ch in url):
        raise ValueError("URL must be a non-empty HTTPS string without surrounding whitespace or control characters")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Refusing non-HTTPS URL scheme: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Refusing URL with embedded credentials")
    _ = parsed.port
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


def _copy_regular_file(src: Path, dst: Path) -> str:
    """Always copy as an ordinary standalone file so live local weights retain st_nlink == 1."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    shutil.copy2(src, dst)
    return "copy"


class _AllowlistedHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect handler enforcing HTTPS and KAGGLE_ALLOWED_HOSTS on every redirect hop."""

    def redirect_request(self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        target = urllib.parse.urljoin(req.full_url, newurl)
        _require_https_url(target, allowed_hosts=KAGGLE_ALLOWED_HOSTS)
        return super().redirect_request(req, fp, code, msg, headers, target)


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


# ---------------------------------------------------------------------------
# Pure-Stdlib HTTPS Kaggle Dataset Client (NO batch kernel endpoint!)
# ---------------------------------------------------------------------------


class KaggleDatasetClient:
    """Pure-stdlib HTTPS client for Kaggle Dataset creation and versioning only."""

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
            "User-Agent": "forensic-dgp-e2e-100case-uploader/1.0",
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
            raise KaggleApiError(
                500,
                "Unexpected upload handshake response (missing uploadUrl or token)",
                "/blobs/upload",
                self._secrets,
            )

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

        exists, _, _ = self.check_dataset_exists(owner, slug)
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
            "title": title,
            "isPrivate": True,
            "licenseName": "other",
            "convertToCsv": False,
            "files": uploaded_tokens,
        }
        _, resp = self.request_json("POST", "/datasets/create/new", json_body=payload)
        return {"action": "create", "dataset_ref": f"{owner}/{slug}", "response": resp}


# ---------------------------------------------------------------------------
# Staging Functions (Weights Dataset + Code Dataset)
# ---------------------------------------------------------------------------


def _collect_cohort_entries(cohort_dir: Path) -> List[Tuple[Path, str]]:
    manifest = cohort_dir / "cohort_100_manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing cohort manifest: {manifest}")
    entries: List[Tuple[Path, str]] = [(manifest, "cohort_100_manifest.json")]
    for sub_name in ("gt_clean", "degraded"):
        sub_dir = cohort_dir / sub_name
        if not sub_dir.is_dir():
            raise FileNotFoundError(f"Missing cohort directory: {sub_dir}")
        for fp in sorted(p for p in sub_dir.rglob("*") if p.is_file()):
            rel = fp.relative_to(cohort_dir).as_posix()
            entries.append((fp, rel))
    return entries


def _collect_code_repo_entries(repo_root: Path = REPO_ROOT) -> List[Tuple[Path, str]]:
    """Collect git-tracked files + working-tree edits in integrated_app/, research/, and run script."""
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
            if not base.is_dir():
                continue
            for fp in sorted(base.rglob("*")):
                if fp.is_file():
                    rel_candidates.add(fp.relative_to(repo_root).as_posix())

    rel_candidates.add("scripts/run_e2e_100case_audit.py")
    rel_candidates.add("scripts/kaggle_e2e_100case_audit_2xT4.ipynb")

    by_arc: Dict[str, Path] = {}
    for rel_str in sorted(rel_candidates):
        rel = Path(rel_str)
        if any(part in CODE_SKIP_DIRS for part in rel.parts):
            continue
        if rel.suffix.lower() in CODE_SKIP_SUFFIXES:
            continue
        fp = repo_root / rel
        if not fp.is_file():
            continue
        by_arc[rel.as_posix()] = fp

    # Explicit pre-audit allowlist: fail closed if any required test or runner is missing.
    missing_required: List[str] = []
    for req_rel in PREAUDIT_REQUIRED_FILES:
        fp = repo_root / req_rel
        if not fp.is_file():
            missing_required.append(req_rel)
        elif fp.suffix.lower() not in CODE_SKIP_SUFFIXES:
            by_arc[req_rel] = fp
    if missing_required:
        raise FileNotFoundError(
            "Missing required pre-audit files for code bundle: " + ", ".join(missing_required)
        )

    for pattern in PREAUDIT_OPTIONAL_GLOBS:
        for match in sorted(repo_root.glob(pattern)):
            if not match.is_file():
                continue
            if match.suffix.lower() in CODE_SKIP_SUFFIXES:
                continue
            arc = match.relative_to(repo_root).as_posix()
            by_arc[arc] = match

    return [(by_arc[arc], arc) for arc in sorted(by_arc)]


def plan_weights_dataset(
    *,
    owner: str,
    repo_root: Path = REPO_ROOT,
    cohort_dir: Path = DEFAULT_COHORT_DIR,
) -> Dict[str, Any]:
    specs = _weight_specs(repo_root)
    weights_summary: Dict[str, Any] = {}
    for flat_name, src, dst_rel in specs:
        exists = src.is_file()
        weights_summary[flat_name] = {
            "source_path": str(src),
            "target_rel_path": dst_rel,
            "present": exists,
            "bytes": int(src.stat().st_size) if exists else 0,
            "expected_sha256": PINNED_WEIGHT_SHA256.get(flat_name),
        }
    cohort_manifest = cohort_dir / "cohort_100_manifest.json"
    cohort_ready = (
        cohort_manifest.is_file()
        and (cohort_dir / "gt_clean").is_dir()
        and (cohort_dir / "degraded").is_dir()
    )
    return {
        "schema": "e2e-100case-weights-plan-v1",
        "dataset_ref": f"{owner}/{WEIGHTS_DATASET_SLUG}",
        "cohort_dir": str(cohort_dir),
        "cohort_ready": cohort_ready,
        "weight_count": len(specs),
        "missing_weights": [k for k, v in weights_summary.items() if not v["present"]],
        "weights": weights_summary,
    }


def plan_code_dataset(
    *,
    owner: str,
    round_label: str,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    entries = _collect_code_repo_entries(repo_root)
    return {
        "schema": "e2e-100case-code-plan-v1",
        "dataset_ref": f"{owner}/{CODE_DATASET_SLUG}",
        "round_label": round_label,
        "repo_zip_file_count": len(entries),
        "repo_zip_uncompressed_bytes": sum(p.stat().st_size for p, _ in entries),
        "includes_run_script": any(arc == "scripts/run_e2e_100case_audit.py" for _, arc in entries),
    }


def stage_weights_dataset(
    stage_dir: Path,
    *,
    owner: str,
    repo_root: Path = REPO_ROOT,
    cohort_dir: Path = DEFAULT_COHORT_DIR,
) -> Dict[str, Any]:
    stage_dir = Path(stage_dir)
    specs = _weight_specs(repo_root)

    # 1. Fail-closed verification of ALL required weights & pinned SHA-256s BEFORE writing
    verified_weights: Dict[str, Dict[str, Any]] = {}
    for flat_name, src, dst_rel in specs:
        if not src.is_file():
            raise FileNotFoundError(f"Missing required weight '{flat_name}': {src}")
        expected = PINNED_WEIGHT_SHA256.get(flat_name)
        actual = _verify_sha256(src, expected, flat_name) if expected else _sha256_file(src)
        verified_weights[flat_name] = {
            "source_path": str(src),
            "target_rel_path": dst_rel,
            "bytes": int(src.stat().st_size),
            "sha256": actual,
            "expected_sha256": expected,
            "pinned_verified": bool(expected is not None),
        }

    cohort_entries = _collect_cohort_entries(cohort_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    # 2. Build cohort_100.zip
    cohort_zip = stage_dir / "cohort_100.zip"
    with zipfile.ZipFile(cohort_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for src, arc in cohort_entries:
            zf.write(src, arcname=arc)

    # 3. Copy all weights as standalone files (never hardlink, preserving live st_nlink == 1)
    stage_modes: Dict[str, str] = {}
    for flat_name, src, _ in specs:
        stage_modes[flat_name] = _copy_regular_file(src, stage_dir / flat_name)
        verified_weights[flat_name]["stage_mode"] = stage_modes[flat_name]

    # 4. Write dataset-metadata.json + weights_manifest.json
    meta = {
        "title": "Forensic DGP E2E 100-Case Weights",
        "id": f"{owner}/{WEIGHTS_DATASET_SLUG}",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    _atomic_write_json(stage_dir / "dataset-metadata.json", meta)

    weights_manifest = {
        "schema": "e2e-100case-weights-manifest-v1",
        "dataset_id": f"{owner}/{WEIGHTS_DATASET_SLUG}",
        "cohort_zip": {
            "bytes": int(cohort_zip.stat().st_size),
            "sha256": _sha256_file(cohort_zip),
            "file_count": len(cohort_entries),
        },
        "weights": verified_weights,
    }
    _atomic_write_json(stage_dir / "weights_manifest.json", weights_manifest)
    return {
        "stage_dir": str(stage_dir),
        "weight_count": len(verified_weights),
        "cohort_file_count": len(cohort_entries),
        "cohort_zip_bytes": int(cohort_zip.stat().st_size),
        "total_bytes": sum(p.stat().st_size for p in stage_dir.iterdir() if p.is_file()),
    }


def stage_code_dataset(
    stage_dir: Path,
    *,
    owner: str,
    round_label: str,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    if round_label not in ("r0", "r1", "r2"):
        raise ValueError(f"Invalid round_label: {round_label!r} (expected r0, r1, or r2)")
    stage_dir = Path(stage_dir)
    entries = _collect_code_repo_entries(repo_root)
    if not any(arc == "scripts/run_e2e_100case_audit.py" for _, arc in entries):
        raise FileNotFoundError("Missing scripts/run_e2e_100case_audit.py in code bundle")

    stage_dir.mkdir(parents=True, exist_ok=True)
    repo_zip = stage_dir / "repo.zip"
    with zipfile.ZipFile(repo_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arc in entries:
            zf.write(src, arcname=arc)
    repo_zip_size = int(repo_zip.stat().st_size)
    if repo_zip_size >= MAX_REPO_ZIP_BYTES:
        raise ValueError(
            f"repo.zip exceeds compact size limit ({repo_zip_size} bytes >= {MAX_REPO_ZIP_BYTES} bytes)"
        )

    round_file = stage_dir / "audit_round.txt"
    round_file.write_text(f"{round_label}\n", encoding="utf-8")
    nb_src = repo_root / "scripts" / "kaggle_e2e_100case_audit_2xT4.ipynb"
    if nb_src.is_file():
        _copy_regular_file(nb_src, stage_dir / "kaggle_e2e_100case_audit_2xT4.ipynb")

    meta = {
        "title": "Forensic DGP E2E 100-Case Code",
        "id": f"{owner}/{CODE_DATASET_SLUG}",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    _atomic_write_json(stage_dir / "dataset-metadata.json", meta)

    code_manifest = {
        "schema": "e2e-100case-code-manifest-v1",
        "dataset_id": f"{owner}/{CODE_DATASET_SLUG}",
        "round_label": round_label,
        "repo_zip": {
            "bytes": int(repo_zip.stat().st_size),
            "sha256": _sha256_file(repo_zip),
            "file_count": len(entries),
        },
        "audit_round_sha256": _sha256_file(round_file),
    }
    _atomic_write_json(stage_dir / "code_manifest.json", code_manifest)
    return {
        "stage_dir": str(stage_dir),
        "round_label": round_label,
        "repo_zip_file_count": len(entries),
        "repo_zip_bytes": int(repo_zip.stat().st_size),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pure-stdlib HTTPS Kaggle dataset uploader for E2E 100-Case Audit")
    p.add_argument("--kaggle-json", type=str, default=str(DEFAULT_KAGGLE_JSON))
    p.add_argument("--owner", type=str, default=DEFAULT_OWNER)
    p.add_argument("--cohort-dir", type=str, default=str(DEFAULT_COHORT_DIR))
    p.add_argument("--weights-stage-dir", type=str, default=str(DEFAULT_WEIGHTS_STAGE_DIR))
    p.add_argument("--code-stage-dir", type=str, default=str(DEFAULT_CODE_STAGE_DIR))
    p.add_argument("--round-label", type=str, default="r0", choices=("r0", "r1", "r2"))
    p.add_argument("--stage-weights", action="store_true")
    p.add_argument("--upload-weights", action="store_true")
    p.add_argument("--stage-code", action="store_true")
    p.add_argument("--upload-code", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Offline validation with zero network calls and zero disk writes")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out: Dict[str, Any] = {"dry_run": bool(args.dry_run)}

    if args.dry_run:
        if args.stage_weights or args.upload_weights or not (args.stage_code or args.upload_code):
            out["weights_plan"] = plan_weights_dataset(
                owner=args.owner,
                repo_root=REPO_ROOT,
                cohort_dir=Path(args.cohort_dir),
            )
        if args.stage_code or args.upload_code or not (args.stage_weights or args.upload_weights):
            out["code_plan"] = plan_code_dataset(
                owner=args.owner,
                round_label=args.round_label,
                repo_root=REPO_ROOT,
            )
        print(json.dumps(out, indent=2))
        return 0

    if args.stage_weights:
        out["stage_weights"] = stage_weights_dataset(
            Path(args.weights_stage_dir),
            owner=args.owner,
            repo_root=REPO_ROOT,
            cohort_dir=Path(args.cohort_dir),
        )

    if args.stage_code:
        out["stage_code"] = stage_code_dataset(
            Path(args.code_stage_dir),
            owner=args.owner,
            round_label=args.round_label,
            repo_root=REPO_ROOT,
        )

    if args.upload_weights or args.upload_code:
        username, key = load_kaggle_credentials(Path(args.kaggle_json))
        client = KaggleDatasetClient(username, key)
        if args.upload_weights:
            out["upload_weights"] = client.create_or_update_dataset(
                args.owner,
                WEIGHTS_DATASET_SLUG,
                "Forensic DGP E2E 100-Case Weights",
                Path(args.weights_stage_dir),
                version_notes="E2E 100-case cohort + 15 pinned weights",
            )
        if args.upload_code:
            out["upload_code"] = client.create_or_update_dataset(
                args.owner,
                CODE_DATASET_SLUG,
                "Forensic DGP E2E 100-Case Code",
                Path(args.code_stage_dir),
                version_notes=f"E2E 100-case audit code ({args.round_label})",
            )

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
