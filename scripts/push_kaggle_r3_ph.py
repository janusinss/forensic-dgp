#!/usr/bin/env python3
"""Pure-Python stdlib Kaggle REST API launcher/poller for R3-PH Filipino Completion training.

Manages the private Kaggle dataset (`janusdominic/forensic-dgp-r3-ph-bundle`) and
2x T4 GPU notebook kernel (`janusdominic/forensic-dgp-r3-ph-train`) using ONLY
Python standard library HTTP/REST calls (NEVER installing packages into `venv/`).

Optional `--use-isolated-cli` flag can delegate dataset/kernel push to an isolated
helper virtualenv under `scratch/kaggle-cli-venv/` (completely outside `venv/`) if
Kaggle changes its resumable GCS blob upload handshake.

Examples:
    venv\\Scripts\\python.exe scripts/push_kaggle_r3_ph.py --check-only
    venv\\Scripts\\python.exe scripts/push_kaggle_r3_ph.py --stage-bundle --upload-dataset
    venv\\Scripts\\python.exe scripts/push_kaggle_r3_ph.py --push-kernel --poll --download-output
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
import shutil
import subprocess
import sys
import time
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request
import zipfile


KAGGLE_API_BASE = "https://www.kaggle.com/api/v1"
KAGGLE_ALLOWED_HOSTS = frozenset({"www.kaggle.com", "api.kaggle.com"})
DEFAULT_KAGGLE_JSON = Path.home() / ".kaggle" / "kaggle.json"
DEFAULT_DATASET_SLUG = "forensic-dgp-r3-ph-bundle"
DEFAULT_KERNEL_SLUG = "forensic-dgp-r3-ph-train"
REPO_ROOT = Path(__file__).resolve().parent.parent
CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB streaming chunks


class KaggleApiError(RuntimeError):
    """Raised when a Kaggle REST API request fails."""

    def __init__(self, status: int, message: str, url: str = ""):
        super().__init__(f"Kaggle API HTTP {status} ({url}): {message}")
        self.status = int(status)
        self.url = url
        self.body = message


def _require_https_url(
    url: str,
    *,
    allowed_hosts: Optional[Collection[str]] = None,
) -> urllib.parse.SplitResult:
    """Strictly validate an HTTPS-only URL, rejecting non-HTTPS, credentials, local/private hosts, and unallowlisted hosts."""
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


def load_kaggle_credentials(kaggle_json_path: Optional[Path] = None) -> Tuple[str, str]:
    """Load (username, key) from kaggle.json or environment variables without printing secrets."""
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
    """Pure-stdlib HTTP client for Kaggle API v1 (supports both legacy Basic and KGAT Bearer keys)."""

    def __init__(self, username: str, key: str, timeout: int = 60):
        self.username = username
        self._key = key
        self.timeout = int(timeout)
        self.auth_scheme = "Bearer" if key.startswith("KGAT_") else "Basic"

    def _auth_header(self) -> str:
        if self.auth_scheme == "Bearer":
            return f"Bearer {self._key}"
        tok = base64.b64encode(f"{self.username}:{self._key}".encode("utf-8")).decode("ascii")
        return f"Basic {tok}"

    def _default_headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        hdrs = {
            "Authorization": self._auth_header(),
            "User-Agent": "forensic-dgp-r3-ph-launcher/1.0",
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
        url = (KAGGLE_API_BASE + endpoint) if (isinstance(endpoint, str) and endpoint.startswith("/") and not endpoint.startswith("//")) else endpoint
        if params:
            qs = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}{qs}"
        parsed_url = _require_https_url(url, allowed_hosts=KAGGLE_ALLOWED_HOSTS)
        safe_url = f"{parsed_url.scheme}://{parsed_url.netloc}{parsed_url.path}"

        data: Optional[bytes] = None
        extra_hdrs: Dict[str, str] = {}
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            extra_hdrs["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=self._default_headers(extra_hdrs), method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw) if raw.strip() else {}
                return int(resp.status), parsed
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise KaggleApiError(int(exc.code), err_body[:500], safe_url) from exc

    def stream_upload_put(self, signed_url: str, file_path: Path, content_type: str = "application/octet-stream") -> int:
        """Stream a potentially large file via HTTPS PUT without buffering the entire file in RAM."""
        parsed = _require_https_url(signed_url)
        safe_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        size = file_path.stat().st_size
        port = parsed.port or 443
        path_qs = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")

        conn = http.client.HTTPSConnection(parsed.hostname, port, timeout=max(300, self.timeout))
        try:
            conn.putrequest("PUT", path_qs)
            conn.putheader("Content-Length", str(size))
            conn.putheader("Content-Type", content_type)
            conn.endheaders()
            sent = 0
            with file_path.open("rb") as fh:
                while True:
                    chunk = fh.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    conn.send(chunk)
                    sent += len(chunk)
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            if resp.status not in (200, 201, 204):
                raise KaggleApiError(int(resp.status), body[:500], safe_url)
            return int(resp.status)
        finally:
            conn.close()

    def upload_blob_file(self, file_path: Path, *, blob_type: str = "DATASET") -> Dict[str, Any]:
        """Upload one local file via Kaggle's Blob Upload API (fallback to legacy datasets/upload/file)."""
        file_path = Path(file_path)
        size = int(file_path.stat().st_size)
        mtime = int(file_path.stat().st_mtime)
        ctype = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"

        start_resp: Optional[Dict[str, Any]] = None
        # Attempt 1: Modern Blob Upload API (POST /api/v1/blobs/upload)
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

        # Attempt 2: Legacy dataset upload initiation endpoint
        if not start_resp or not (start_resp.get("createUrl") or start_resp.get("uploadUrl")):
            _, start_resp = self.request_json(
                "POST",
                f"/datasets/upload/file/{size}/{mtime}",
                json_body={"fileName": file_path.name},
            )

        upload_url = start_resp.get("createUrl") or start_resp.get("uploadUrl")
        token = start_resp.get("token")
        if not upload_url or not token:
            raise KaggleApiError(500, f"Unexpected upload handshake response: {start_resp}", "/blobs/upload")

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
        version_notes: str = "Update R3-PH Filipino completion bundle",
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
        dataset_ref: str,
        notebook_path: Path,
        *,
        title: Optional[str] = None,
        machine_shape: str = "GpuT4x2",
    ) -> Dict[str, Any]:
        nb_text = Path(notebook_path).read_text(encoding="utf-8")
        # Validate notebook JSON before pushing
        json.loads(nb_text)
        # Kaggle derives the slug of a brand-new kernel from `newTitle`; align it with kernel_slug.
        resolved_title = title or kernel_slug.replace("-", " ").title()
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
            "datasetDataSources": [dataset_ref],
            "competitionDataSources": [],
            "kernelDataSources": [],
            "categoryIds": [],
            "machineShape": machine_shape,
        }
        _, resp = self.request_json("POST", "/kernels/push", json_body=payload)
        return resp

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
        poll_interval_sec: int = 30,
        timeout_min: int = 240,
    ) -> Dict[str, Any]:
        deadline = time.monotonic() + float(timeout_min) * 60.0
        terminal = {"complete", "error", "cancelacknowledged", "cancelled"}
        while True:
            exists, st = self.kernel_status(owner, kernel_slug)
            status_str = str(st.get("status", "unknown")).strip().lower()
            failure = st.get("failureMessage") or ""
            print(f"[Kaggle] kernel {owner}/{kernel_slug} status={status_str} {failure}".strip(), flush=True)
            if not exists or status_str in terminal:
                return st
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out polling kernel {owner}/{kernel_slug} after {timeout_min} min")
            time.sleep(max(5, int(poll_interval_sec)))

    def download_kernel_output(self, owner: str, kernel_slug: str, out_dir: Path) -> List[Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _, listing = self.request_json(
            "GET",
            "/kernels/output",
            params={"userName": owner, "kernelSlug": kernel_slug},
        )
        files = listing.get("files", []) if isinstance(listing, dict) else []
        downloaded: List[Path] = []
        for item in files:
            url = item.get("url")
            name = item.get("fileName") or item.get("name")
            if not url or not name:
                continue
            _require_https_url(url)
            dest = out_dir / Path(name).name
            req = urllib.request.Request(url, headers={"User-Agent": "forensic-dgp-r3-ph-launcher/1.0"})
            with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as fh:
                shutil.copyfileobj(resp, fh, length=CHUNK_SIZE)
            downloaded.append(dest)
            print(f"[Kaggle] downloaded {dest.name} ({dest.stat().st_size} bytes)", flush=True)
        return downloaded


# ---------------------------------------------------------------------------
# Bundle Staging & Optional Isolated CLI Fallback (NEVER touches app venv/)
# ---------------------------------------------------------------------------
def _find_cohort_manifest(cohort_dir: Path) -> Optional[Path]:
    for name in ("manifest.json", "split_manifest.json"):
        cand = cohort_dir / name
        if cand.is_file():
            return cand
    return None


def stage_r3_bundle(
    bundle_dir: Path,
    *,
    owner: str,
    dataset_slug: str,
    cohort_dir: Path,
    init_weights: Path,
    train_script: Path,
    arch_dir: Path,
) -> Dict[str, Any]:
    """Assemble Kaggle dataset staging folder with single-zip cohort + architecture + R2 weights."""
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    if not train_script.is_file():
        raise FileNotFoundError(f"Missing training script: {train_script}")
    if not init_weights.is_file():
        raise FileNotFoundError(f"Missing R2 checkpoint: {init_weights}")
    manifest_src = _find_cohort_manifest(cohort_dir)
    if manifest_src is None:
        raise FileNotFoundError(
            f"Missing Phase 2 Filipino cohort manifest in {cohort_dir} (expected manifest.json or split_manifest.json). "
            "Wait for Phase 2 cohort curation before staging/uploading."
        )

    # 1. Copy training script
    shutil.copy2(train_script, bundle_dir / "train_r3_filipino_completion.py")

    # 2. Pack canonical CodeFormer architecture files
    arch_zip = bundle_dir / "codeformer_completion.zip"
    with zipfile.ZipFile(arch_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ("codeformer_arch.py", "vqgan_arch.py", "registry.py"):
            src = arch_dir / fname
            if not src.is_file():
                raise FileNotFoundError(f"Missing architecture file: {src}")
            zf.write(src, arcname=fname)

    # 3. Pack Filipino + SEA cohort into single ZIP_STORED archive (fast Kaggle blob upload)
    cohort_zip = bundle_dir / "filipino_cohort.zip"
    packed_count = 0
    with zipfile.ZipFile(cohort_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(cohort_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(cohort_dir).as_posix())
                packed_count += 1
        # If Phase 2 wrote split_manifest.json without manifest.json, synthesize portable relative manifest.json
        if manifest_src.name == "split_manifest.json" and not (cohort_dir / "manifest.json").is_file():
            raw_sm = json.loads(manifest_src.read_text(encoding="utf-8"))
            portable_samples: List[Dict[str, Any]] = []
            for key, cohort, sp in (
                ("train_filipino", "filipino", "train"),
                ("val_filipino", "filipino", "val"),
                ("train_sea", "sea", "train"),
                ("val_sea", "sea", "val"),
            ):
                for item in raw_sm.get(key) or []:
                    p_str = str(item).replace("\\", "/")
                    try:
                        rel_p = Path(item).resolve().relative_to(cohort_dir.resolve()).as_posix()
                    except ValueError:
                        parts = p_str.split("/")
                        rel_p = "/".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
                    portable_samples.append({"path": rel_p, "cohort": cohort, "split": sp})
            zf.writestr("manifest.json", json.dumps({"samples": portable_samples}, indent=2))
            packed_count += 1

    # 4. Link or copy R2 checkpoint
    dst_weights = bundle_dir / "codeformer_completion_r2.pth"
    if dst_weights.exists():
        dst_weights.unlink()
    try:
        os.link(init_weights, dst_weights)
    except OSError:
        shutil.copy2(init_weights, dst_weights)

    # 5. Write dataset-metadata.json (used both for provenance and --use-isolated-cli)
    meta = {
        "title": "Forensic DGP R3-PH Filipino Completion Bundle",
        "id": f"{owner}/{dataset_slug}",
        "licenses": [{"name": "other"}],
    }
    (bundle_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "bundle_dir": str(bundle_dir),
        "cohort_files_packed": packed_count,
        "files": {
            p.name: p.stat().st_size
            for p in sorted(bundle_dir.iterdir())
            if p.is_file()
        },
    }


def _ensure_isolated_kaggle_cli(isolated_venv: Path) -> Path:
    """Provision an isolated Kaggle CLI venv ONLY under scratch/ (never touches app venv/)."""
    isolated_venv = Path(isolated_venv).resolve()
    app_venv = (REPO_ROOT / "venv").resolve()
    if isolated_venv == app_venv or app_venv in isolated_venv.parents:
        raise ValueError("Refusing to install Kaggle CLI inside the app's venv/")

    kaggle_exe = isolated_venv / ("Scripts" if os.name == "nt" else "bin") / ("kaggle.exe" if os.name == "nt" else "kaggle")
    if kaggle_exe.is_file():
        return kaggle_exe

    isolated_venv.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "venv", str(isolated_venv)], check=True)
    pip_exe = isolated_venv / ("Scripts" if os.name == "nt" else "bin") / ("pip.exe" if os.name == "nt" else "pip")
    subprocess.run([str(pip_exe), "install", "-q", "kaggle"], check=True)
    if not kaggle_exe.is_file():
        raise RuntimeError(f"Expected isolated kaggle CLI at {kaggle_exe}")
    return kaggle_exe


def run_check_only(
    client: KaggleRestClient,
    *,
    owner: str,
    dataset_slug: str,
    kernel_slug: str,
    cohort_dir: Path,
    init_weights: Path,
    train_script: Path,
    notebook_path: Path,
    arch_dir: Path,
) -> Dict[str, Any]:
    """Verify Kaggle auth + dataset/kernel API endpoints + local asset readiness without launching."""
    _, ds_list = client.request_json("GET", "/datasets/list", params={"group": "my", "page": 1})
    _, kn_list = client.request_json("GET", "/kernels/list", params={"user": owner, "page": 1})
    ds_exists, ds_http, ds_info = client.check_dataset_exists(owner, dataset_slug)
    kn_exists, kn_info = client.kernel_status(owner, kernel_slug)

    arch_ok = all((arch_dir / f).is_file() for f in ("codeformer_arch.py", "vqgan_arch.py", "registry.py"))
    notebook_ok = False
    if notebook_path.is_file():
        nb_obj = json.loads(notebook_path.read_text(encoding="utf-8"))
        notebook_ok = isinstance(nb_obj, dict) and isinstance(nb_obj.get("cells"), list) and len(nb_obj["cells"]) >= 4

    cohort_manifest = _find_cohort_manifest(cohort_dir)
    cohort_ready = cohort_manifest is not None

    report = {
        "api_ready": True,
        "username": owner,
        "auth_scheme": client.auth_scheme,
        "my_datasets_count": len(ds_list) if isinstance(ds_list, list) else -1,
        "my_kernels_count": len(kn_list) if isinstance(kn_list, list) else -1,
        "target_dataset": {
            "ref": f"{owner}/{dataset_slug}",
            "exists": ds_exists,
            "http": ds_http,
            "info": ds_info,
        },
        "target_kernel": {
            "ref": f"{owner}/{kernel_slug}",
            "exists": kn_exists,
            "status": kn_info,
        },
        "local_assets": {
            "train_script_ready": train_script.is_file(),
            "notebook_ready": notebook_ok,
            "arch_sources_ready": arch_ok,
            "r2_weights_ready": init_weights.is_file(),
            "r2_weights_bytes": init_weights.stat().st_size if init_weights.is_file() else 0,
            "phase2_cohort_manifest_ready": cohort_ready,
            "phase2_cohort_manifest_path": str(cohort_manifest or (cohort_dir / "split_manifest.json")),
        },
        "launch_ready_now": bool(train_script.is_file() and notebook_ok and arch_ok and init_weights.is_file() and cohort_ready),
    }
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pure-stdlib Kaggle REST launcher/poller for R3-PH 2x T4 training")
    p.add_argument("--kaggle-json", type=str, default=str(DEFAULT_KAGGLE_JSON))
    p.add_argument("--dataset-slug", type=str, default=DEFAULT_DATASET_SLUG)
    p.add_argument("--kernel-slug", type=str, default=DEFAULT_KERNEL_SLUG)
    p.add_argument("--cohort-dir", type=str, default=str(REPO_ROOT / "scratch" / "friday-benchmark" / "filipino_cohort"))
    p.add_argument(
        "--init-weights",
        type=str,
        default=str(REPO_ROOT / "integrated_app" / "models" / "completion" / "codeformer_completion_r2.pth"),
    )
    p.add_argument("--train-script", type=str, default=str(REPO_ROOT / "scripts" / "train_r3_filipino_completion.py"))
    p.add_argument("--notebook", type=str, default=str(REPO_ROOT / "scripts" / "kaggle_r3_ph_2xT4.ipynb"))
    p.add_argument(
        "--arch-dir",
        type=str,
        default=str(REPO_ROOT / "integrated_app" / "third_party" / "codeformer_completion"),
    )
    p.add_argument("--bundle-dir", type=str, default=str(REPO_ROOT / "scratch" / "kaggle-r3-ph-bundle"))
    p.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "scratch" / "friday-benchmark" / "r3_ph_kaggle_out"))
    p.add_argument("--machine-shape", type=str, default="GpuT4x2")
    p.add_argument("--version-notes", type=str, default="R3-PH Filipino cohort + training bundle")
    p.add_argument("--poll-interval", type=int, default=30)
    p.add_argument("--timeout-min", type=int, default=240)
    p.add_argument("--check-only", action="store_true", help="Verify Kaggle auth + API readiness without launching")
    p.add_argument("--stage-bundle", action="store_true", help="Build local Kaggle dataset bundle folder")
    p.add_argument("--upload-dataset", action="store_true", help="Create or update private Kaggle dataset")
    p.add_argument("--push-kernel", action="store_true", help="Push and trigger Kaggle 2x T4 kernel")
    p.add_argument("--poll", action="store_true", help="Poll Kaggle kernel until completion")
    p.add_argument("--download-output", action="store_true", help="Download completed kernel outputs")
    p.add_argument("--run-all", action="store_true", help="Stage + upload dataset + push kernel + poll + download")
    p.add_argument(
        "--use-isolated-cli",
        action="store_true",
        help="Optional fallback using isolated scratch/kaggle-cli-venv (never touches app venv/)",
    )
    p.add_argument(
        "--isolated-cli-venv",
        type=str,
        default=str(REPO_ROOT / "scratch" / "kaggle-cli-venv"),
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    username, key = load_kaggle_credentials(Path(args.kaggle_json))
    client = KaggleRestClient(username, key)

    if args.check_only or not any(
        (args.stage_bundle, args.upload_dataset, args.push_kernel, args.poll, args.download_output, args.run_all)
    ):
        report = run_check_only(
            client,
            owner=username,
            dataset_slug=args.dataset_slug,
            kernel_slug=args.kernel_slug,
            cohort_dir=Path(args.cohort_dir),
            init_weights=Path(args.init_weights),
            train_script=Path(args.train_script),
            notebook_path=Path(args.notebook),
            arch_dir=Path(args.arch_dir),
        )
        print(json.dumps(report, indent=2), flush=True)
        return 0

    do_stage = args.stage_bundle or args.run_all
    do_upload = args.upload_dataset or args.run_all
    do_push = args.push_kernel or args.run_all
    do_poll = args.poll or args.run_all
    do_download = args.download_output or args.run_all

    bundle_dir = Path(args.bundle_dir)
    dataset_ref = f"{username}/{args.dataset_slug}"

    if do_stage:
        staged = stage_r3_bundle(
            bundle_dir,
            owner=username,
            dataset_slug=args.dataset_slug,
            cohort_dir=Path(args.cohort_dir),
            init_weights=Path(args.init_weights),
            train_script=Path(args.train_script),
            arch_dir=Path(args.arch_dir),
        )
        print(json.dumps({"staged": staged}, indent=2), flush=True)

    if do_upload:
        if args.use_isolated_cli:
            kexe = _ensure_isolated_kaggle_cli(Path(args.isolated_cli_venv))
            exists, _, _ = client.check_dataset_exists(username, args.dataset_slug)
            cmd = (
                [str(kexe), "datasets", "version", "-p", str(bundle_dir), "-m", args.version_notes]
                if exists
                else [str(kexe), "datasets", "create", "-p", str(bundle_dir)]
            )
            subprocess.run(cmd, check=True)
        else:
            res = client.create_or_update_dataset(
                username,
                args.dataset_slug,
                "Forensic DGP R3-PH Filipino Completion Bundle",
                bundle_dir,
                version_notes=args.version_notes,
            )
            print(json.dumps({"dataset_upload": res}, indent=2), flush=True)

    if do_push:
        if args.use_isolated_cli:
            kexe = _ensure_isolated_kaggle_cli(Path(args.isolated_cli_venv))
            kdir = REPO_ROOT / "scratch" / "kaggle-r3-ph-kernel"
            kdir.mkdir(parents=True, exist_ok=True)
            nb_dst = kdir / Path(args.notebook).name
            shutil.copy2(Path(args.notebook), nb_dst)
            kmeta = {
                "id": f"{username}/{args.kernel_slug}",
                "title": "Forensic DGP R3-PH Filipino Completion 2xT4",
                "code_file": nb_dst.name,
                "language": "python",
                "kernel_type": "notebook",
                "is_private": "true",
                "enable_gpu": "true",
                "enable_tpu": "false",
                "enable_internet": "true",
                "dataset_sources": [dataset_ref],
                "competition_sources": [],
                "kernel_sources": [],
            }
            (kdir / "kernel-metadata.json").write_text(json.dumps(kmeta, indent=2), encoding="utf-8")
            subprocess.run([str(kexe), "kernels", "push", "-p", str(kdir)], check=True)
        else:
            res = client.push_kernel(
                username,
                args.kernel_slug,
                dataset_ref,
                Path(args.notebook),
                machine_shape=args.machine_shape,
            )
            print(json.dumps({"kernel_push": res}, indent=2), flush=True)

    if do_poll:
        final_st = client.poll_kernel(
            username,
            args.kernel_slug,
            poll_interval_sec=args.poll_interval,
            timeout_min=args.timeout_min,
        )
        print(json.dumps({"kernel_final_status": final_st}, indent=2), flush=True)

    if do_download:
        files = client.download_kernel_output(username, args.kernel_slug, Path(args.output_dir))
        print(
            json.dumps(
                {
                    "downloaded": [
                        {"path": str(f), "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
                        for f in files
                    ]
                },
                indent=2,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
