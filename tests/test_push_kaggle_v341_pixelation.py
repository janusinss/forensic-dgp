#!/usr/bin/env python3
"""Offline deterministic unit tests for scripts/push_kaggle_v341_pixelation.py.

Coverage:
1. HTTPS host allowlist, SSRF defense, signed-URL query stripping, and AST/source security audit.
2. Secret redaction across raw keys, KGAT_ Bearer tokens, Basic auth headers, errors, and --check-only output.
3. Bundle staging SHA-256 integrity, archive hygiene (no __pycache__ / forbidden suffixes), and fail-closed weight pinning.
4. Offline --dry-run CLI contract (exit 0, valid JSON, zero network calls, zero disk writes).
5. --stitch-visuals & stitch_contact_sheets on 4 synthetic PNGs + fail-closed empty-dir behavior.
6. Zip-slip / output-boundary protection on --download-output + mocked --push-kernel payload contract.
"""
from __future__ import annotations

import ast
import base64
import contextlib
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.request
import zipfile

from PIL import Image, ImageStat

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import push_kaggle_v341_pixelation as launcher  # noqa: E402


SCRIPT_PATH = REPO_ROOT / "scripts" / "push_kaggle_v341_pixelation.py"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_fake_http_response(payload: bytes, status: int = 200) -> mock.MagicMock:
    resp = mock.MagicMock()
    resp.status = status
    buf = io.BytesIO(payload)
    resp.read.side_effect = buf.read
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def _write_valid_minimal_notebook(path: Path) -> None:
    """Write a minimal valid nbformat 4.5 notebook matching _validate_notebook_file invariants."""
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# V3.4.1 Test Notebook\n"]},
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "RUN_CELL_A = True\n",
                    f"CODEFORMER_SHA = '{launcher.EXPECTED_CODEFORMER_SHA256}'\n",
                    f"V34_NPZ_SHA = '{launcher.EXPECTED_V34_NPZ_SHA256}'\n",
                    "def check_split():\n",
                    "    return 'ZeroLeakageSplitGuard'\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "RUN_CELL_B = True\n",
                    "BF16_CHECK = 'is_bf16_supported'\n",
                ],
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [
                    "RUN_CELL_C = True\n",
                    "EVAL_SCRIPT = 'eval_v341_gate_inputs.py'\n",
                    "GATE_SCRIPT = 'gate_v341_candidate.py'\n",
                ],
            },
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=2), encoding="utf-8")


def _create_temp_repo_and_weights(root: Path) -> dict[str, Path]:
    """Create a tiny self-contained repo tree + weight fixtures for fast offline staging tests."""
    repo_dir = root / "repo"
    weights_dir = root / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    # Required scripts for repo.zip
    for rel_script in launcher.REPO_ZIP_SCRIPTS:
        sp = repo_dir / rel_script
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(f"# stub for {rel_script}\nVALUE = 1\n", encoding="utf-8")

    # Source files in REPO_ZIP_DIRS plus junk files that must be excluded
    sample_py = repo_dir / "integrated_app" / "implementation" / "sample_mod.py"
    sample_py.parent.mkdir(parents=True, exist_ok=True)
    sample_py.write_text("def hello():\n    return 'ok'\n", encoding="utf-8")

    res_py = repo_dir / "research" / "codeformer_restoration_v3" / "precond.py"
    res_py.parent.mkdir(parents=True, exist_ok=True)
    res_py.write_text("PRECOND = True\n", encoding="utf-8")

    pycache_pyc = repo_dir / "integrated_app" / "implementation" / "__pycache__" / "sample_mod.cpython-311.pyc"
    pycache_pyc.parent.mkdir(parents=True, exist_ok=True)
    pycache_pyc.write_bytes(b"\x00\x01compiled_bytecode")

    for forbidden_name in ("stray.pyc", "stray.pth", "stray.onnx", "stray.npz"):
        (repo_dir / "integrated_app" / "implementation" / forbidden_name).write_bytes(b"forbidden")

    # Cohort + receipts (>= 88 cohort files including nested gt/)
    ablation_v1 = repo_dir / "outputs" / "pixelation_ablation_v1"
    ablation_v2 = repo_dir / "outputs" / "pixelation_ablation_v2"
    (ablation_v1 / "cohort" / "gt").mkdir(parents=True, exist_ok=True)
    ablation_v2.mkdir(parents=True, exist_ok=True)

    (ablation_v1 / "cohort_manifest.json").write_text(json.dumps({"cohort_count": 88}), encoding="utf-8")
    (ablation_v2 / "ablation_v2_receipt.json").write_text(json.dumps({"schema": "v2", "ok": True}), encoding="utf-8")

    for idx in range(44):
        (ablation_v1 / "cohort" / f"deg_{idx:03d}.png").write_bytes(f"deg-{idx}".encode("ascii"))
        (ablation_v1 / "cohort" / "gt" / f"gt_{idx:03d}.png").write_bytes(f"gt-{idx}".encode("ascii"))

    # Clean non-forbidden manifest
    manifests_dir = repo_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (manifests_dir / "train_manifest.json").write_text(json.dumps({"split": "train"}), encoding="utf-8")

    # Lightweight dummy weights
    cf_path = weights_dir / "codeformer.pth"
    v34_path = weights_dir / "v34_precond_modules.npz"
    fiqa_path = weights_dir / "ediffiqa_tiny_jun2024.onnx"
    arcface_path = weights_dir / "w600k_r50.onnx"
    nb_path = root / "test_notebook.ipynb"

    cf_path.write_bytes(b"dummy-codeformer-weights-v341-bytes")
    v34_path.write_bytes(b"dummy-v34-precond-npz-weights-bytes")
    fiqa_path.write_bytes(b"dummy-ediffiqa-onnx-bytes")
    arcface_path.write_bytes(b"dummy-arcface-onnx-bytes")
    _write_valid_minimal_notebook(nb_path)

    return {
        "repo_root": repo_dir,
        "codeformer": cf_path,
        "v34_npz": v34_path,
        "fiqa_onnx": fiqa_path,
        "arcface_onnx": arcface_path,
        "notebook": nb_path,
    }


def _create_synthetic_rgb_png(path: Path, width: int, height: int, seed_offset: int) -> None:
    """Create a deterministic, high-variance synthetic RGB PNG."""
    im = Image.new("RGB", (width, height))
    pixels = [
        (
            (x * 7 + seed_offset * 37) % 256,
            (y * 11 + seed_offset * 73) % 256,
            ((x + y) * 5 + seed_offset * 109) % 256,
        )
        for y in range(height)
        for x in range(width)
    ]
    im.putdata(pixels)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, format="PNG")
    im.close()


class TestHttpsAllowlistAndSsrfDefense(unittest.TestCase):
    """1. HTTPS host allowlist, SSRF rejection, signed-URL query stripping, and source audit."""

    def test_accepts_allowlisted_kaggle_https_urls(self) -> None:
        p1 = launcher._require_https_url(
            "https://www.kaggle.com/api/v1/datasets/list",
            allowed_hosts=launcher.KAGGLE_ALLOWED_HOSTS,
        )
        p2 = launcher._require_https_url(
            "https://api.kaggle.com/api/v1/kernels/status",
            allowed_hosts=launcher.KAGGLE_ALLOWED_HOSTS,
        )
        self.assertEqual(p1.hostname, "www.kaggle.com")
        self.assertEqual(p2.hostname, "api.kaggle.com")

    def test_rejects_ssrf_non_https_credentials_local_private_and_control_chars(self) -> None:
        rejected_allowlisted = [
            "http://www.kaggle.com/api/v1/datasets/list",
            "https://evil.example.com/api/v1/datasets/list",
            "https://user:pass@www.kaggle.com/api/v1/datasets/list",
            "https://localhost/api/v1/datasets/list",
            "https://127.0.0.1/api/v1/datasets/list",
            "https://169.254.169.254/latest/meta-data/",
            "https://10.0.0.1/internal",
            "https://foo.local/api/v1/datasets/list",
            " https://www.kaggle.com/api/v1/datasets/list",
            "https://www.kaggle.com/api/v1/datasets/list ",
            "https://www.kaggle.com/api/v1/datasets/list\n",
            "https://www.kaggle.com/api/v1/datasets/list\r\nX-Injected: 1",
            "https://www.kaggle.com/api/v1/datasets/list\x00",
            "",
        ]
        for bad_url in rejected_allowlisted:
            with self.subTest(url=bad_url):
                with self.assertRaises(ValueError):
                    launcher._require_https_url(bad_url, allowed_hosts=launcher.KAGGLE_ALLOWED_HOSTS)

        # Even without allowed_hosts (signed upload/download URLs), local/private/metadata/non-HTTPS must fail.
        rejected_unrestricted = [
            "http://storage.googleapis.com/bucket/file.bin",
            "https://user:pass@storage.googleapis.com/bucket/file.bin",
            "https://localhost/bucket/file.bin",
            "https://127.0.0.1/bucket/file.bin",
            "https://169.254.169.254/latest/meta-data/",
            "https://10.0.0.1/bucket/file.bin",
            "https://foo.local/bucket/file.bin",
        ]
        for bad_url in rejected_unrestricted:
            with self.subTest(unrestricted_url=bad_url):
                with self.assertRaises(ValueError):
                    launcher._require_https_url(bad_url)

    def test_signed_url_upload_error_strips_query_string_and_omits_auth(self) -> None:
        client = launcher.KaggleRestClient("testuser", "KGAT_dummy_secret_key_123456")
        secret_sig = "SECRET_SIG_DO_NOT_LEAK_987654"
        signed_url = f"https://storage.googleapis.com/kaggle-blobs/upload-obj?X-Goog-Signature={secret_sig}&Expires=99999"

        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "payload.bin"
            fp.write_bytes(b"hello-kaggle-blob")

            # Case A: Non-200 HTTP status from signed GCS URL
            fake_conn = mock.MagicMock()
            fake_resp = mock.MagicMock()
            fake_resp.status = 403
            fake_resp.read.return_value = b"SignatureDoesNotMatch"
            fake_conn.getresponse.return_value = fake_resp

            with mock.patch.object(http.client, "HTTPSConnection", return_value=fake_conn):
                with self.assertRaises(launcher.KaggleApiError) as ctx:
                    client.stream_upload_put(signed_url, fp)

            err_text = str(ctx.exception)
            self.assertIn("https://storage.googleapis.com/kaggle-blobs/upload-obj", err_text)
            self.assertNotIn(secret_sig, err_text)
            self.assertNotIn("X-Goog-Signature", err_text)
            self.assertNotIn(secret_sig, ctx.exception.url)

            # Confirm Authorization header was NEVER sent to signed upload host
            sent_headers = [call.args[0].lower() for call in fake_conn.putheader.call_args_list]
            self.assertNotIn("authorization", sent_headers)

            # Case B: Transport-level OSError
            fake_conn_err = mock.MagicMock()
            fake_conn_err.putrequest.side_effect = OSError("connection reset by peer")
            with mock.patch.object(http.client, "HTTPSConnection", return_value=fake_conn_err):
                with self.assertRaises(launcher.KaggleApiError) as ctx2:
                    client.stream_upload_put(signed_url, fp)

            self.assertNotIn(secret_sig, str(ctx2.exception))
            self.assertNotIn("X-Goog-Signature", str(ctx2.exception))

    def test_source_ast_audit_https_only_and_no_venv_mutation(self) -> None:
        source = SCRIPT_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(SCRIPT_PATH))

        # Never references HTTPConnection (text or AST); uses HTTPSConnection.
        self.assertNotIn("HTTPConnection", source)
        found_https_conn = False
        forbidden_imports = {"subprocess", "pip", "ensurepip", "setuptools", "pkg_resources"}

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    self.assertNotIn(top_pkg, forbidden_imports, f"Forbidden import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top_pkg = node.module.split(".")[0]
                    self.assertNotIn(top_pkg, forbidden_imports, f"Forbidden from-import: {node.module}")
                for alias in node.names:
                    self.assertNotEqual(alias.name, "HTTPConnection")
            elif isinstance(node, ast.Attribute):
                self.assertNotEqual(node.attr, "HTTPConnection")
                if node.attr == "HTTPSConnection":
                    found_https_conn = True
                if isinstance(node.value, ast.Name) and node.value.id == "os":
                    self.assertNotIn(node.attr, {"system", "popen", "execv", "execve", "spawnv"})
            elif isinstance(node, ast.Name):
                self.assertNotEqual(node.id, "HTTPConnection")

        self.assertTrue(found_https_conn, "Expected http.client.HTTPSConnection usage in launcher")
        self.assertNotIn("pip install", source.lower())


class TestSecretRedaction(unittest.TestCase):
    """2. Secret redaction across raw keys, KGAT_ Bearer, Basic auth, errors, and --check-only."""

    def test_redact_secrets_masks_raw_key_kgat_bearer_and_basic_tokens(self) -> None:
        raw_key = "super_secret_raw_api_key_991122"
        kgat_tok = "KGAT_live_token_abcdef0123456789"
        basic_b64 = base64.b64encode(f"alice:{raw_key}".encode("utf-8")).decode("ascii")

        msg = (
            f"Failed request with key={raw_key}, "
            f"Authorization: Bearer {kgat_tok}, "
            f"Authorization: Basic {basic_b64}, "
            f"bare={kgat_tok}"
        )
        redacted = launcher.redact_secrets(msg, secrets=(raw_key, basic_b64))

        self.assertNotIn(raw_key, redacted)
        self.assertNotIn(kgat_tok, redacted)
        self.assertNotIn(basic_b64, redacted)
        self.assertIn("Bearer [REDACTED]", redacted)
        self.assertIn("Basic [REDACTED]", redacted)

    def test_kaggle_rest_client_error_redacts_secrets(self) -> None:
        for dummy_key in ("raw_hex_secret_key_a1b2c3d4e5f6", "KGAT_bearer_secret_token_a1b2c3d4"):
            with self.subTest(key_prefix=dummy_key[:5]):
                client = launcher.KaggleRestClient("alice", dummy_key)
                basic_b64 = base64.b64encode(f"alice:{dummy_key}".encode("utf-8")).decode("ascii")
                leaked_body = (
                    f"Echo key={dummy_key} header={client._auth_header()} "
                    f"Basic {basic_b64} KGAT_extra_leaked_token_777"
                ).encode("utf-8")
                http_err = urllib.error.HTTPError(
                    url="https://www.kaggle.com/api/v1/datasets/list",
                    code=401,
                    msg="Unauthorized",
                    hdrs={},
                    fp=io.BytesIO(leaked_body),
                )
                with mock.patch.object(urllib.request, "urlopen", side_effect=http_err):
                    with self.assertRaises(launcher.KaggleApiError) as ctx:
                        client.request_json("GET", "/datasets/list")

                err_str = str(ctx.exception)
                self.assertNotIn(dummy_key, err_str)
                self.assertNotIn(basic_b64, err_str)
                self.assertNotIn("KGAT_extra_leaked_token_777", err_str)
                self.assertIn("[REDACTED]", err_str)

    def test_check_only_cli_output_never_leaks_key_or_authorization_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _create_temp_repo_and_weights(root)
            dummy_key = "KGAT_dummy_checkonly_key_9988776655"
            basic_b64 = base64.b64encode(f"testuser:{dummy_key}".encode("utf-8")).decode("ascii")
            kaggle_json = root / "kaggle.json"
            kaggle_json.write_text(json.dumps({"username": "testuser", "key": dummy_key}), encoding="utf-8")

            cf_sha = _sha256_bytes(fx["codeformer"].read_bytes())
            v34_sha = _sha256_bytes(fx["v34_npz"].read_bytes())

            def fake_urlopen(req: urllib.request.Request, timeout: int = 60) -> mock.MagicMock:
                url = req.full_url
                if "/datasets/list" in url:
                    return _make_fake_http_response(json.dumps([{"ref": "testuser/d1"}]).encode("utf-8"))
                if "/kernels/list" in url:
                    return _make_fake_http_response(json.dumps([{"ref": "testuser/k1"}]).encode("utf-8"))
                if "/datasets/view/" in url:
                    return _make_fake_http_response(json.dumps({"title": "Bundle"}).encode("utf-8"))
                if "/kernels/status" in url:
                    return _make_fake_http_response(json.dumps({"status": "complete"}).encode("utf-8"))
                raise AssertionError(f"Unexpected URL in mocked check-only: {url}")

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            clean_env = {k: v for k, v in os.environ.items() if k not in ("KAGGLE_USERNAME", "KAGGLE_KEY")}

            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.object(launcher, "REPO_ROOT", fx["repo_root"]),
                mock.patch.object(launcher, "EXPECTED_CODEFORMER_SHA256", cf_sha),
                mock.patch.object(launcher, "EXPECTED_V34_NPZ_SHA256", v34_sha),
                mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
                contextlib.redirect_stdout(stdout_buf),
                contextlib.redirect_stderr(stderr_buf),
            ):
                # Re-write notebook so it contains the patched SHAs
                _write_valid_minimal_notebook(fx["notebook"])
                rc = launcher.main(
                    [
                        "--check-only",
                        "--kaggle-json",
                        str(kaggle_json),
                        "--notebook",
                        str(fx["notebook"]),
                        "--codeformer-path",
                        str(fx["codeformer"]),
                        "--v34-npz-path",
                        str(fx["v34_npz"]),
                        "--fiqa-onnx-path",
                        str(fx["fiqa_onnx"]),
                        "--arcface-onnx-path",
                        str(fx["arcface_onnx"]),
                    ]
                )

            self.assertEqual(rc, 0)
            combined_out = stdout_buf.getvalue() + stderr_buf.getvalue()
            parsed = json.loads(stdout_buf.getvalue())
            self.assertTrue(parsed["api_ready"])
            self.assertTrue(parsed["launch_ready_now"])
            self.assertEqual(parsed["auth_scheme"], "Bearer")
            self.assertNotIn(dummy_key, combined_out)
            self.assertNotIn(basic_b64, combined_out)
            self.assertNotIn("Authorization", combined_out)


class TestBundleManifestAndFailClosedPinning(unittest.TestCase):
    """3. Bundle manifest SHA-256 integrity, archive hygiene, and fail-closed weight pinning."""

    def test_stage_bundle_writes_verified_manifest_clean_zips_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _create_temp_repo_and_weights(root)
            bundle_dir = root / "staged_bundle"

            cf_sha = _sha256_bytes(fx["codeformer"].read_bytes())
            v34_sha = _sha256_bytes(fx["v34_npz"].read_bytes())

            with (
                mock.patch.object(launcher, "EXPECTED_CODEFORMER_SHA256", cf_sha),
                mock.patch.object(launcher, "EXPECTED_V34_NPZ_SHA256", v34_sha),
            ):
                summary = launcher.stage_v341_bundle(
                    bundle_dir,
                    owner="testowner",
                    dataset_slug="forensic-dgp-v341-test",
                    repo_root=fx["repo_root"],
                    codeformer_path=fx["codeformer"],
                    v34_npz_path=fx["v34_npz"],
                    fiqa_onnx_path=fx["fiqa_onnx"],
                    arcface_onnx_path=fx["arcface_onnx"],
                )

            manifest_path = bundle_dir / "bundle_manifest.json"
            meta_path = bundle_dir / "dataset-metadata.json"
            self.assertTrue(manifest_path.is_file())
            self.assertTrue(meta_path.is_file())

            # Validate dataset-metadata.json
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["id"], "testowner/forensic-dgp-v341-test")
            self.assertTrue(meta["isPrivate"])

            # Validate bundle_manifest.json covers EVERY staged file with exact live SHA-256 & byte size
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema"], "v341-bundle-manifest-v1")
            actual_staged = sorted(
                p.name for p in bundle_dir.iterdir() if p.is_file() and p.name != "bundle_manifest.json"
            )
            self.assertEqual(sorted(manifest["files"].keys()), actual_staged)
            for fname, entry in manifest["files"].items():
                fp = bundle_dir / fname
                self.assertEqual(entry["bytes"], fp.stat().st_size, f"Byte count mismatch for {fname}")
                self.assertEqual(entry["sha256"], launcher._sha256_file(fp), f"SHA-256 mismatch for {fname}")
            self.assertEqual(summary["total_bytes"], sum(v["bytes"] for v in manifest["files"].values()))

            # Validate repo.zip: valid zip, zero __pycache__ or forbidden suffixes, all required scripts present
            with zipfile.ZipFile(bundle_dir / "repo.zip", "r") as zf:
                self.assertIsNone(zf.testzip())
                names = set(zf.namelist())
                for req_script in launcher.REPO_ZIP_SCRIPTS:
                    self.assertIn(req_script, names)
                for member in names:
                    self.assertNotIn("__pycache__", member)
                    self.assertFalse(member.endswith((".pyc", ".pth", ".onnx", ".npz")), f"Unexpected member: {member}")

            # Validate cohort_and_receipts.zip: valid zip with cohort_manifest, ablation_v2_receipt, >=88 cohort files
            with zipfile.ZipFile(bundle_dir / "cohort_and_receipts.zip", "r") as zf:
                self.assertIsNone(zf.testzip())
                names = set(zf.namelist())
                self.assertIn("outputs/pixelation_ablation_v1/cohort_manifest.json", names)
                self.assertIn("outputs/pixelation_ablation_v2/ablation_v2_receipt.json", names)
                cohort_members = [n for n in names if n.startswith("outputs/pixelation_ablation_v1/cohort/")]
                self.assertGreaterEqual(len(cohort_members), 88)

    def test_stage_bundle_fails_closed_on_1_byte_weight_corruption(self) -> None:
        for corrupt_target in ("codeformer", "v34_npz"):
            with self.subTest(corrupt_target=corrupt_target):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    fx = _create_temp_repo_and_weights(root)
                    cf_sha = _sha256_bytes(fx["codeformer"].read_bytes())
                    v34_sha = _sha256_bytes(fx["v34_npz"].read_bytes())

                    # Flip 1 byte in the chosen weight file AFTER recording expected SHA-256
                    target_path = fx[corrupt_target]
                    raw = bytearray(target_path.read_bytes())
                    raw[0] ^= 0xFF
                    target_path.write_bytes(bytes(raw))

                    bundle_dir = root / "should_not_be_written"
                    with (
                        mock.patch.object(launcher, "EXPECTED_CODEFORMER_SHA256", cf_sha),
                        mock.patch.object(launcher, "EXPECTED_V34_NPZ_SHA256", v34_sha),
                    ):
                        with self.assertRaises(ValueError) as ctx:
                            launcher.stage_v341_bundle(
                                bundle_dir,
                                owner="testowner",
                                dataset_slug="forensic-dgp-v341-test",
                                repo_root=fx["repo_root"],
                                codeformer_path=fx["codeformer"],
                                v34_npz_path=fx["v34_npz"],
                                fiqa_onnx_path=fx["fiqa_onnx"],
                                arcface_onnx_path=fx["arcface_onnx"],
                            )

                    self.assertIn("SHA-256 mismatch", str(ctx.exception))
                    self.assertFalse((bundle_dir / "bundle_manifest.json").exists())
                    self.assertFalse(bundle_dir.exists())

    def test_stage_bundle_rejects_forbidden_reserved_evaluation_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _create_temp_repo_and_weights(root)
            cf_sha = _sha256_bytes(fx["codeformer"].read_bytes())
            v34_sha = _sha256_bytes(fx["v34_npz"].read_bytes())
            (fx["repo_root"] / "manifests" / "reserved_evaluation_split.json").write_text("{}", encoding="utf-8")

            bundle_dir = root / "blocked_bundle"
            with (
                mock.patch.object(launcher, "EXPECTED_CODEFORMER_SHA256", cf_sha),
                mock.patch.object(launcher, "EXPECTED_V34_NPZ_SHA256", v34_sha),
            ):
                with self.assertRaises(ValueError) as ctx:
                    launcher.stage_v341_bundle(
                        bundle_dir,
                        owner="testowner",
                        dataset_slug="forensic-dgp-v341-test",
                        repo_root=fx["repo_root"],
                        codeformer_path=fx["codeformer"],
                        v34_npz_path=fx["v34_npz"],
                        fiqa_onnx_path=fx["fiqa_onnx"],
                        arcface_onnx_path=fx["arcface_onnx"],
                    )

            self.assertIn("forbidden", str(ctx.exception).lower())
            self.assertFalse((bundle_dir / "bundle_manifest.json").exists())


class TestOfflineDryRunCli(unittest.TestCase):
    """4. Offline --dry-run CLI contract: exit 0, valid JSON, zero network calls, zero disk writes."""

    def test_dry_run_makes_zero_network_calls_and_does_not_create_bundle_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _create_temp_repo_and_weights(root)
            nonexistent_bundle = root / "nonexistent_bundle_dir"
            nonexistent_output = root / "nonexistent_output_dir"
            nonexistent_kaggle_json = root / "missing_kaggle.json"

            def forbid_network(*args: object, **kwargs: object) -> object:
                raise AssertionError("network forbidden")

            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            clean_env = {k: v for k, v in os.environ.items() if k not in ("KAGGLE_USERNAME", "KAGGLE_KEY")}

            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.object(launcher, "REPO_ROOT", fx["repo_root"]),
                mock.patch.object(urllib.request, "urlopen", side_effect=forbid_network),
                mock.patch.object(http.client, "HTTPSConnection", side_effect=forbid_network),
                contextlib.redirect_stdout(stdout_buf),
                contextlib.redirect_stderr(stderr_buf),
            ):
                rc = launcher.main(
                    [
                        "--dry-run",
                        "--kaggle-json",
                        str(nonexistent_kaggle_json),
                        "--bundle-dir",
                        str(nonexistent_bundle),
                        "--output-dir",
                        str(nonexistent_output),
                        "--notebook",
                        str(fx["notebook"]),
                        "--codeformer-path",
                        str(fx["codeformer"]),
                        "--v34-npz-path",
                        str(fx["v34_npz"]),
                        "--fiqa-onnx-path",
                        str(fx["fiqa_onnx"]),
                        "--arcface-onnx-path",
                        str(fx["arcface_onnx"]),
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual(stderr_buf.getvalue(), "")
            payload = json.loads(stdout_buf.getvalue())
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["network_calls"], 0)
            self.assertEqual(payload["disk_writes"], 0)
            self.assertTrue(payload["planned_bundle"]["notebook"]["valid"])
            self.assertFalse(nonexistent_bundle.exists(), "--dry-run must NOT create --bundle-dir on disk")
            self.assertFalse(nonexistent_output.exists(), "--dry-run must NOT create --output-dir on disk")


class TestStitchVisuals(unittest.TestCase):
    """5. --stitch-visuals & stitch_contact_sheets on 4 synthetic PNGs + empty dir fail-closed."""

    def _populate_4_contact_sheets(self, target_dir: Path) -> list[tuple[str, int, int]]:
        specs = [
            ("contact_fine_p4.png", 320, 80, 1),
            ("contact_medium_p8.png", 360, 90, 2),
            ("contact_coarse_p16.png", 300, 85, 3),
            ("contact_compound_jpeg_p8.png", 340, 95, 4),
        ]
        for fname, w, h, seed in specs:
            _create_synthetic_rgb_png(target_dir / fname, w, h, seed)
        return [(fname, w, h) for fname, w, h, _ in specs]

    def _assert_valid_stitched_result(self, result: dict, out_dir: Path, specs: list[tuple[str, int, int]]) -> None:
        out_path = out_dir / "visual_review_all4.png"
        self.assertTrue(out_path.is_file())
        self.assertEqual(Path(result["output_path"]).resolve(), out_path.resolve())

        max_w = max(w for _, w, _ in specs)
        sum_h = sum(h for _, _, h in specs)

        with Image.open(out_path) as im:
            self.assertEqual(im.format, "PNG")
            self.assertEqual(im.mode, "RGB")
            self.assertGreaterEqual(im.width, max_w)
            self.assertGreater(im.height, sum_h)
            self.assertEqual(result["width"], im.width)
            self.assertEqual(result["height"], im.height)
            stat = ImageStat.Stat(im)
            self.assertGreater(sum(stat.stddev), 15.0, "Stitched PNG must have non-blank pixel variance")

        self.assertEqual(result["bytes"], out_path.stat().st_size)
        self.assertEqual(result["sha256"], launcher._sha256_file(out_path))
        stems = [Path(p).stem for p in result["source_sheets"]]
        self.assertEqual(
            stems,
            ["contact_fine_p4", "contact_medium_p8", "contact_coarse_p16", "contact_compound_jpeg_p8"],
        )

    def test_stitch_contact_sheets_direct_and_cli_on_4_synthetic_pngs(self) -> None:
        # Direct function test
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            specs = self._populate_4_contact_sheets(out_dir)
            result = launcher.stitch_contact_sheets(out_dir)
            self._assert_valid_stitched_result(result, out_dir, specs)

        # CLI --stitch-visuals test (zero network calls, no credentials required)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            specs = self._populate_4_contact_sheets(out_dir / "contact_sheets")
            stdout_buf = io.StringIO()

            def forbid_network(*args: object, **kwargs: object) -> object:
                raise AssertionError("network forbidden")

            with (
                mock.patch.object(urllib.request, "urlopen", side_effect=forbid_network),
                contextlib.redirect_stdout(stdout_buf),
            ):
                rc = launcher.main(["--stitch-visuals", "--output-dir", str(out_dir)])

            self.assertEqual(rc, 0)
            payload = json.loads(stdout_buf.getvalue())
            self._assert_valid_stitched_result(payload["stitched_visuals"], out_dir, specs)

    def test_stitch_contact_sheets_empty_dir_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                launcher.stitch_contact_sheets(Path(td))


class TestZipSlipProtectionAndPushKernel(unittest.TestCase):
    """6. Zip-slip / output-boundary protection on --download-output & mocked --push-kernel contract."""

    def test_zip_slip_blocked_fail_closed_direct_and_via_download_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "nested" / "output_dir"
            out_dir.mkdir(parents=True, exist_ok=True)
            escape_target = root / "evil_escape.txt"

            # Craft synthetic malicious zip with ../../evil_escape.txt
            malicious_zip_bytes = io.BytesIO()
            with zipfile.ZipFile(malicious_zip_bytes, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("../../evil_escape.txt", "pwned")
            zip_raw = malicious_zip_bytes.getvalue()

            # Direct _safe_extract_zip check
            malicious_zip_file = root / "malicious.zip"
            malicious_zip_file.write_bytes(zip_raw)
            with self.assertRaises(ValueError):
                launcher._safe_extract_zip(malicious_zip_file, out_dir)
            self.assertFalse(escape_target.exists(), "Zip-slip created file outside output_dir")

            # End-to-end via KaggleRestClient.download_kernel_output
            client = launcher.KaggleRestClient("testuser", "KGAT_dummy_dl_key_123456")

            def fake_urlopen(req: urllib.request.Request, timeout: int = 60) -> mock.MagicMock:
                if "/kernels/output" in req.full_url:
                    listing = {
                        "files": [
                            {
                                "fileName": "outputs.zip",
                                "url": "https://storage.googleapis.com/kaggle-out/outputs.zip?X-Goog-Signature=SECRET",
                            }
                        ]
                    }
                    return _make_fake_http_response(json.dumps(listing).encode("utf-8"))
                if "storage.googleapis.com" in req.full_url:
                    return _make_fake_http_response(zip_raw)
                raise AssertionError(f"Unexpected URL: {req.full_url}")

            with (
                mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(ValueError):
                    client.download_kernel_output("testuser", "test-kernel", out_dir)

            self.assertFalse(escape_target.exists(), "download_kernel_output escaped output_dir via zip-slip")

    def test_download_output_error_strips_signed_url_query_string(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            client = launcher.KaggleRestClient("testuser", "KGAT_dummy_dl_err_key_123456")
            secret_sig = "SECRET_DOWNLOAD_SIG_554433"
            signed_url = f"https://storage.googleapis.com/kaggle-out/receipt.json?X-Goog-Signature={secret_sig}"

            def fake_urlopen(req: urllib.request.Request, timeout: int = 60) -> mock.MagicMock:
                if "/kernels/output" in req.full_url:
                    return _make_fake_http_response(
                        json.dumps({"files": [{"fileName": "receipt.json", "url": signed_url}]}).encode("utf-8")
                    )
                raise urllib.error.HTTPError(
                    url=signed_url,
                    code=403,
                    msg="Forbidden",
                    hdrs={},
                    fp=io.BytesIO(b"AccessDenied"),
                )

            with mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
                with self.assertRaises(launcher.KaggleApiError) as ctx:
                    client.download_kernel_output("testuser", "test-kernel", out_dir)

            self.assertNotIn(secret_sig, str(ctx.exception))
            self.assertNotIn("X-Goog-Signature", str(ctx.exception))
            self.assertIn("https://storage.googleapis.com/kaggle-out/receipt.json", str(ctx.exception))

    def test_download_output_blocks_traversal_filename_and_symlink_zip_member(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "nested" / "output_dir"
            out_dir.mkdir(parents=True, exist_ok=True)
            escape_direct = root / "escaped_direct.txt"

            client = launcher.KaggleRestClient("testuser", "KGAT_dummy_dl_key_654321")

            def fake_urlopen_traversal(req: urllib.request.Request, timeout: int = 60) -> mock.MagicMock:
                if "/kernels/output" in req.full_url:
                    listing = {
                        "files": [
                            {
                                "fileName": "../../escaped_direct.txt",
                                "url": "https://storage.googleapis.com/kaggle-out/a.txt",
                            }
                        ]
                    }
                    return _make_fake_http_response(json.dumps(listing).encode("utf-8"))
                raise AssertionError("Should refuse unsafe fileName before downloading file bytes")

            with mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen_traversal):
                with self.assertRaises(ValueError):
                    client.download_kernel_output("testuser", "test-kernel", out_dir)
            self.assertFalse(escape_direct.exists())

            # POSIX symlink member inside zip must also be refused fail-closed
            symlink_zip = root / "symlink.zip"
            with zipfile.ZipFile(symlink_zip, "w") as zf:
                zi = zipfile.ZipInfo("link_out.txt")
                zi.external_attr = (0o120777 << 16)
                zf.writestr(zi, "../../escaped_direct.txt")
            with self.assertRaises(ValueError):
                launcher._safe_extract_zip(symlink_zip, out_dir)

    def test_push_kernel_cli_sends_expected_t4x2_private_gpu_internet_payload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nb_path = root / "train_v341.ipynb"
            _write_valid_minimal_notebook(nb_path)
            kaggle_json = root / "kaggle.json"
            kaggle_json.write_text(
                json.dumps({"username": "testuser", "key": "KGAT_dummy_push_key_123456"}),
                encoding="utf-8",
            )

            captured_requests: list[tuple[str, str, dict]] = []

            def fake_urlopen(req: urllib.request.Request, timeout: int = 60) -> mock.MagicMock:
                body = json.loads(req.data.decode("utf-8")) if req.data else {}
                captured_requests.append((req.get_method(), req.full_url, body))
                return _make_fake_http_response(
                    json.dumps(
                        {
                            "ref": "testuser/forensic-dgp-v341-pixelation-train",
                            "url": "https://www.kaggle.com/code/testuser/forensic-dgp-v341-pixelation-train",
                            "versionNumber": 1,
                        }
                    ).encode("utf-8")
                )

            stdout_buf = io.StringIO()
            clean_env = {k: v for k, v in os.environ.items() if k not in ("KAGGLE_USERNAME", "KAGGLE_KEY")}

            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
                contextlib.redirect_stdout(stdout_buf),
            ):
                rc = launcher.main(
                    [
                        "--push-kernel",
                        "--kaggle-json",
                        str(kaggle_json),
                        "--notebook",
                        str(nb_path),
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual(len(captured_requests), 1)
            method, url, payload = captured_requests[0]
            self.assertEqual(method, "POST")
            self.assertEqual(url, "https://www.kaggle.com/api/v1/kernels/push")
            self.assertIs(payload["enableGpu"], True)
            self.assertIs(payload["enableInternet"], True)
            self.assertIs(payload["isPrivate"], True)
            self.assertEqual(payload["machineShape"], "GpuT4x2")
            self.assertEqual(payload["language"], "python")
            self.assertEqual(payload["kernelType"], "notebook")
            self.assertIn(f"testuser/{launcher.DEFAULT_DATASET_SLUG}", payload["datasetDataSources"])

    def test_push_kernel_cli_exits_nonzero_and_skips_poll_on_has_error_true(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nb_path = root / "train_v341.ipynb"
            _write_valid_minimal_notebook(nb_path)
            raw_secret_key = "legacy_non_kgat_secret_token_987654"
            kaggle_json = root / "kaggle.json"
            kaggle_json.write_text(
                json.dumps({"username": "testuser", "key": raw_secret_key}),
                encoding="utf-8",
            )

            cases = [
                (
                    "has_error_true_with_message",
                    {
                        "hasError": True,
                        "error": f"Maximum batch GPU session count of 2 reached. ({raw_secret_key})",
                        "versionNumber": 0,
                    },
                    "Maximum batch GPU session count of 2 reached.",
                ),
                (
                    "whitespace_error_masks_error_nullable",
                    {
                        "hasError": False,
                        "error": "   ",
                        "errorNullable": f"quota exceeded ({raw_secret_key})",
                        "versionNumber": 0,
                    },
                    "quota exceeded",
                ),
                (
                    "has_error_true_with_empty_error",
                    {
                        "hasError": True,
                        "error": "",
                        "errorNullable": None,
                        "versionNumber": 0,
                    },
                    "Kaggle kernel push failed (hasError=true)",
                ),
            ]
            clean_env = {k: v for k, v in os.environ.items() if k not in ("KAGGLE_USERNAME", "KAGGLE_KEY")}

            for case_name, resp_obj, expected_msg in cases:
                with self.subTest(case=case_name):
                    captured_urls: list[str] = []

                    def fake_urlopen(req: urllib.request.Request, timeout: int = 60, _obj=resp_obj) -> mock.MagicMock:
                        captured_urls.append(req.full_url)
                        return _make_fake_http_response(json.dumps(_obj).encode("utf-8"))

                    stdout_buf = io.StringIO()
                    stderr_buf = io.StringIO()
                    with (
                        mock.patch.dict(os.environ, clean_env, clear=True),
                        mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
                        contextlib.redirect_stdout(stdout_buf),
                        contextlib.redirect_stderr(stderr_buf),
                    ):
                        rc = launcher.main(
                            [
                                "--push-kernel",
                                "--poll",
                                "--download-output",
                                "--machine-shape",
                                "NvidiaTeslaP100",
                                "--kaggle-json",
                                str(kaggle_json),
                                "--notebook",
                                str(nb_path),
                                "--output-dir",
                                str(root / "out"),
                            ]
                        )

                    self.assertNotEqual(rc, 0)
                    self.assertEqual(len(captured_urls), 1)
                    self.assertTrue(captured_urls[0].endswith("/kernels/push"))
                    self.assertEqual(stdout_buf.getvalue().strip(), "")
                    self.assertIn(expected_msg, stderr_buf.getvalue())
                    self.assertNotIn(raw_secret_key, stderr_buf.getvalue())
                    self.assertNotIn(raw_secret_key, stdout_buf.getvalue())

            # Direct client.push_kernel() raises KaggleApiError with raw secret redacted
            client = launcher.KaggleRestClient("testuser", raw_secret_key)
            with mock.patch.object(
                urllib.request,
                "urlopen",
                return_value=_make_fake_http_response(
                    json.dumps({"hasError": False, "error": "  ", "errorNullable": f"bad push {raw_secret_key}"}).encode("utf-8")
                ),
            ):
                with self.assertRaises(launcher.KaggleApiError) as ctx:
                    client.push_kernel("testuser", "test-kernel", ["testuser/ds"], nb_path)
            self.assertIn("bad push", str(ctx.exception))
            self.assertNotIn(raw_secret_key, str(ctx.exception))

            # Defensive main() guard when push_kernel returns an error dict directly (no stdout leak, no poll)
            stdout_def = io.StringIO()
            stderr_def = io.StringIO()
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.object(
                    launcher.KaggleRestClient,
                    "push_kernel",
                    return_value={"hasError": True, "error": "  ", "errorNullable": f"defensive fail {raw_secret_key}"},
                ),
                mock.patch.object(
                    launcher.KaggleRestClient,
                    "poll_kernel",
                    side_effect=AssertionError("poll_kernel must not run after push error"),
                ),
                contextlib.redirect_stdout(stdout_def),
                contextlib.redirect_stderr(stderr_def),
            ):
                rc_def = launcher.main(
                    [
                        "--push-kernel",
                        "--poll",
                        "--kaggle-json",
                        str(kaggle_json),
                        "--notebook",
                        str(nb_path),
                    ]
                )
            self.assertNotEqual(rc_def, 0)
            self.assertEqual(stdout_def.getvalue().strip(), "")
            self.assertIn("defensive fail", stderr_def.getvalue())
            self.assertNotIn(raw_secret_key, stderr_def.getvalue())


if __name__ == "__main__":
    unittest.main()
