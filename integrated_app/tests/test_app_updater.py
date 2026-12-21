"""Unit and ASGI integration tests for the in-place application self-updater and UI chrome."""
from __future__ import annotations

import asyncio
import ctypes
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.request
import uuid
import zipfile

from implementation import app as controller
from implementation import updater
from tests.test_capture_api import asgi_request

APP_ROOT = Path(__file__).resolve().parents[1]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


async def _asgi_request_full(app, method: str, target: str, *, body: bytes = b"", headers: dict | None = None):
    headers = headers or {}
    if "?" in target:
        path, query = target.split("?", 1)
    else:
        path, query = target, ""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query.encode("ascii"),
        "headers": [(k.lower().encode("ascii"), v.encode("ascii")) for k, v in headers.items()],
        "client": ("127.0.0.1", 1234),
        "server": ("127.0.0.1", 8000),
        "root_path": "",
    }
    sent = []
    delivered = False

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    start = next(message for message in sent if message["type"] == "http.response.start")
    resp_headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in start.get("headers", [])}
    content = b"".join(message.get("body", b"") for message in sent if message["type"] == "http.response.body")
    return start["status"], resp_headers, content


def _json_headers() -> dict[str, str]:
    return {"Content-Type": "application/json"}


def _find_csc_exe() -> Path | None:
    for candidate in (
        Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"),
        Path(r"C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"),
    ):
        if candidate.is_file():
            return candidate
    found = shutil.which("csc.exe")
    return Path(found) if found else None


def _compile_stub_exe(csc_exe: Path, source_code: str, out_exe: Path) -> Path:
    cs_path = out_exe.with_suffix(".cs")
    cs_path.write_text(source_code, encoding="utf-8")
    result = subprocess.run(
        [str(csc_exe), "/nologo", "/optimize+", f"/out:{out_exe}", str(cs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not out_exe.is_file():
        raise RuntimeError(f"csc.exe failed ({result.returncode}): {result.stdout}\n{result.stderr}")
    return out_exe


class AppUpdaterTests(unittest.TestCase):
    def setUp(self):
        fixture_root = Path(os.environ.get("IMPLEMENTATION_TEST_SCRATCH", "scratch/implementation_app_tests")).resolve()
        fixture_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=fixture_root)
        self.root = Path(self.temporary.name).resolve()
        self.saved_env = {
            key: os.environ.get(key)
            for key in (
                "DGP_APP_VERSION",
                "DGP_VERSION_FILE",
                "DGP_INSTALL_ROOT",
                "DGP_UPDATE_MANIFEST_URL",
                "DGP_UPDATE_MANIFEST_FILE",
                "DGP_UPDATE_MANIFEST_file",
                "DGP_INPLACE_UPDATE_MODE",
                "DGP_UPDATE_TARGET_ROOT",
                "DGP_UPDATE_ALLOWED_HOSTS",
                "DGP_UPDATE_CACHE_DIR",
                "DGP_UPDATE_MIN_FREE_BYTES",
                "DGP_DESKTOP_MUTEX_NAME",
                "DGP_HANDOFF_CLOSE_TIMEOUT_SECONDS",
                "LOCALAPPDATA",
            )
        }
        for key in self.saved_env:
            if key != "LOCALAPPDATA":
                os.environ.pop(key, None)
        os.environ["DGP_UPDATE_CACHE_DIR"] = str(self.root / "updater_cache")
        updater.reset_update_manager()

    def tearDown(self):
        updater.reset_update_manager()
        for key, value in self.saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self.temporary.cleanup()

    # ------------------------------------------------------------------
    # Existing 7 baseline tests (preserved intact, zero weakened asserts)
    # ------------------------------------------------------------------

    def test_get_app_version_precedence_and_endpoint(self):
        status, body = asyncio.run(asgi_request(controller.app, "GET", "/app/version"))
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"version": updater.APP_VERSION})

        install_dir = self.root / "install"
        install_dir.mkdir()
        (install_dir / "release.json").write_text(json.dumps({"version": "0.3.9"}), encoding="utf-8")
        os.environ["DGP_INSTALL_ROOT"] = str(install_dir)
        self.assertEqual(updater.get_current_version(), "0.3.9")

        version_file = self.root / "version.json"
        version_file.write_text(json.dumps({"version": "0.3.10"}), encoding="utf-8")
        os.environ["DGP_VERSION_FILE"] = str(version_file)
        self.assertEqual(updater.get_current_version(), "0.3.10")

        os.environ["DGP_APP_VERSION"] = "0.3.11"
        status, body = asyncio.run(asgi_request(controller.app, "GET", "/app/version"))
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"version": "0.3.11"})

    def test_check_update_up_to_date_and_available_via_file_manifest(self):
        package_bytes = b"dummy-installer-payload"
        package_path = self.root / "ForensicDGP_Setup-0.3.9.exe"
        package_path.write_bytes(package_bytes)

        manifest_path = self.root / "release.json"
        manifest_path.write_text(
            json.dumps({
                "schema": 1,
                "version": "0.3.8",
                "bytes": len(package_bytes),
                "sha256": _sha256_bytes(package_bytes),
                "downloadUrl": package_path.as_uri(),
            }),
            encoding="utf-8",
        )
        os.environ["DGP_UPDATE_MANIFEST_URL"] = manifest_path.as_uri()

        status, body = asyncio.run(asgi_request(controller.app, "POST", "/app/update/check"))
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["status"], "up_to_date")
        self.assertFalse(data["update_available"])
        self.assertEqual(data["current_version"], "0.3.8")
        self.assertEqual(data["latest_version"], "0.3.8")
        self.assertEqual(data["message"], "Up to date")

        manifest_path.write_text(
            json.dumps({
                "schema": 1,
                "version": "0.3.9",
                "bytes": len(package_bytes),
                "sha256": _sha256_bytes(package_bytes),
                "downloadUrl": package_path.as_uri(),
            }),
            encoding="utf-8",
        )
        status, body = asyncio.run(asgi_request(controller.app, "POST", "/app/update/check"))
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["status"], "update_available")
        self.assertTrue(data["update_available"])
        self.assertEqual(data["latest_version"], "0.3.9")
        self.assertEqual(data["sha256"], _sha256_bytes(package_bytes))
        self.assertEqual(data["bytes"], len(package_bytes))
        self.assertEqual(data["message"], "Update 0.3.9 available")

    def test_check_update_rejects_untrusted_download_host(self):
        manifest_path = self.root / "release.json"
        manifest_path.write_text(
            json.dumps({
                "schema": 1,
                "version": "0.3.9",
                "bytes": 100,
                "sha256": "a" * 64,
                "downloadUrl": "https://evil.example.com/ForensicDGP_Setup-0.3.9.exe",
            }),
            encoding="utf-8",
        )
        os.environ["DGP_UPDATE_MANIFEST_URL"] = manifest_path.as_uri()

        status, body = asyncio.run(asgi_request(controller.app, "POST", "/app/update/check"))
        self.assertEqual(status, 400)
        self.assertIn("Untrusted", json.loads(body)["detail"])

    def test_install_update_rejects_sha256_mismatch(self):
        package_path = self.root / "ForensicDGP_Setup-0.3.9.exe"
        package_path.write_bytes(b"tampered-payload")
        manifest_path = self.root / "release.json"
        manifest_path.write_text(
            json.dumps({
                "schema": 1,
                "version": "0.3.9",
                "bytes": len(b"tampered-payload"),
                "sha256": "0" * 64,
                "downloadUrl": package_path.as_uri(),
            }),
            encoding="utf-8",
        )
        os.environ["DGP_UPDATE_MANIFEST_URL"] = manifest_path.as_uri()

        status, body = asyncio.run(asgi_request(controller.app, "POST", "/app/update/install"))
        self.assertEqual(status, 400)
        self.assertIn("SHA-256", json.loads(body)["detail"])

    def test_install_update_reload_mode_via_loopback_http_server(self):
        zip_path = self.root / "update-0.3.9.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("VERSION.txt", "0.3.9\n")
        zip_bytes = zip_path.read_bytes()
        zip_sha = _sha256_bytes(zip_bytes)

        manifest_holder = {}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/release.json":
                    payload = json.dumps(manifest_holder["manifest"]).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path == "/update-0.3.9.zip":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.end_headers()
                    self.wfile.write(zip_bytes)
                else:
                    self.send_response(404)
                    self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        manifest_holder["manifest"] = {
            "schema": 1,
            "version": "0.3.9",
            "bytes": len(zip_bytes),
            "sha256": zip_sha,
            "downloadUrl": f"http://127.0.0.1:{port}/update-0.3.9.zip",
        }
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            version_file = self.root / "active_release.json"
            version_file.write_text(json.dumps({"version": "0.3.8"}), encoding="utf-8")
            target_root = self.root / "extracted"
            os.environ["DGP_VERSION_FILE"] = str(version_file)
            os.environ["DGP_UPDATE_MANIFEST_URL"] = f"http://127.0.0.1:{port}/release.json"
            os.environ["DGP_INPLACE_UPDATE_MODE"] = "reload"
            os.environ["DGP_UPDATE_TARGET_ROOT"] = str(target_root)

            with patch.object(updater, "schedule_process_restart", return_value=True) as mock_restart:
                status, body = asyncio.run(asgi_request(controller.app, "POST", "/app/update/install"))
            self.assertEqual(status, 200, body)
            data = json.loads(body)
            self.assertEqual(data["status"], "updating")
            self.assertEqual(data["target_version"], "0.3.9")
            self.assertTrue(data["restart"])
            self.assertTrue(data["restart_scheduled"])
            mock_restart.assert_called_once()
            self.assertEqual((target_root / "VERSION.txt").read_text(encoding="utf-8"), "0.3.9\n")

            status, version_body = asyncio.run(asgi_request(controller.app, "GET", "/app/version"))
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(version_body), {"version": "0.3.9"})
        finally:
            server.shutdown()
            server.server_close()

    def test_install_update_desktop_mode_launches_detached_powershell_helper(self):
        install_root = self.root / "Forensic DGP"
        install_root.mkdir()
        (install_root / "ForensicDGP.exe").write_bytes(b"MZ-stub")
        (install_root / "release.json").write_text(json.dumps({"version": "0.3.8"}), encoding="utf-8")

        installer_bytes = b"MZ-new-installer-0.3.9"
        installer_src = self.root / "ForensicDGP_Setup-0.3.9.exe"
        installer_src.write_bytes(installer_bytes)

        manifest_path = self.root / "manifest.json"
        manifest_path.write_text(
            json.dumps({
                "schema": 1,
                "version": "0.3.9",
                "filename": "ForensicDGP_Setup-0.3.9.exe",
                "bytes": len(installer_bytes),
                "sha256": _sha256_bytes(installer_bytes),
                "downloadUrl": installer_src.as_uri(),
            }),
            encoding="utf-8",
        )
        os.environ["DGP_INSTALL_ROOT"] = str(install_root)
        os.environ["DGP_UPDATE_MANIFEST_FILE"] = str(manifest_path)

        captured = {}

        def fake_popen(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            script_path = Path(cmd[-1])
            captured["script_text"] = script_path.read_text(encoding="utf-8")
            script_path.unlink(missing_ok=True)
            return None

        with patch.object(updater.subprocess, "Popen", side_effect=fake_popen):
            status, body = asyncio.run(asgi_request(controller.app, "POST", "/app/update/install"))
        self.assertEqual(status, 200, body)
        data = json.loads(body)
        self.assertEqual(data["status"], "updating")
        self.assertEqual(data["target_version"], "0.3.9")
        self.assertTrue(data["restart"])
        self.assertEqual(data["mode"], "desktop_installer")

        script_text = captured["script_text"]
        self.assertIn("/VERYSILENT", script_text)
        self.assertIn("/SUPPRESSMSGBOXES", script_text)
        self.assertIn("/NORESTART", script_text)
        self.assertIn("/CLOSEAPPLICATIONS", script_text)
        self.assertIn("ForensicDGP.exe", script_text)
        self.assertIn("release.json", script_text)

        # Clean up staged installer temp file captured in script
        match = re.search(r"\$installer = '([^']+)'", script_text)
        if match:
            Path(match.group(1).replace("''", "'")).unlink(missing_ok=True)

    def test_ui_chrome_markup_styles_and_cache_versions(self):
        html = (APP_ROOT / "templates" / "implementation.html").read_text(encoding="utf-8")
        for element_id in (
            'id="app-update-prompt"',
            'id="app-update-prompt-text"',
            'id="app-install-update"',
            'id="app-menu-container"',
            'id="app-menu-button"',
            'id="app-menu-dropdown"',
            'id="app-check-update"',
            'id="app-update-status"',
        ):
            self.assertIn(element_id, html)
        js_ver = re.search(r'/static/implementation\.js\?v=(\d+)', html)
        self.assertIsNotNone(js_ver)
        self.assertGreaterEqual(int(js_ver.group(1)), 40)
        vw_ver = re.search(r'/static/viewport-workbench\.js\?v=(\d+)', html)
        self.assertIsNotNone(vw_ver)
        self.assertGreaterEqual(int(vw_ver.group(1)), 22)
        css_ver = re.search(r'/static/viewport-workbench\.css\?v=(\d+)', html)
        self.assertIsNotNone(css_ver)
        self.assertGreaterEqual(int(css_ver.group(1)), 29)

        css = (APP_ROOT / "static" / "viewport-workbench.css").read_text(encoding="utf-8")
        self.assertIn(".app-update-prompt.hidden { display: none !important; }", css)
        self.assertIn(".app-menu-dropdown.hidden { display: none !important; }", css)
        self.assertIn("z-index: 1200;", css)

        js = (APP_ROOT / "static" / "implementation.js").read_text(encoding="utf-8")
        self.assertIn("/app/update/check", js)
        self.assertIn("/app/update/install", js)
        self.assertIn("/app/version", js)

    # ------------------------------------------------------------------
    # New Backend Security, Resilience, HTTP 206, PowerShell & API Tests
    # ------------------------------------------------------------------

    def test_redirect_ssrf_downgrade_file_and_hop_limit_defense(self):
        payload = b"MZ-trusted-package-bytes"
        payload_sha = _sha256_bytes(payload)
        untrusted_hits = []

        class UntrustedHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                untrusted_hits.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"leaked")

        class RedirectHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/to-evil":
                    self.send_response(302)
                    self.send_header("Location", "https://evil.example.com/payload.exe")
                    self.end_headers()
                elif self.path == "/to-file":
                    self.send_response(302)
                    self.send_header("Location", (self.server.test_root / "secret.txt").as_uri())
                    self.end_headers()
                elif self.path.startswith("/hop/"):
                    n = int(self.path.split("/")[-1])
                    self.send_response(302)
                    self.send_header("Location", f"/hop/{n + 1}")
                    self.end_headers()
                elif self.path == "/allowed-redir":
                    self.send_response(302)
                    self.send_header("Location", "/final-package.exe")
                    self.end_headers()
                elif self.path == "/final-package.exe":
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path.startswith("/manifest/"):
                    target_path = "/" + self.path[len("/manifest/"):]
                    manifest = {
                        "schema": 1,
                        "version": "0.3.9",
                        "bytes": len(payload),
                        "sha256": payload_sha,
                        "downloadUrl": f"http://127.0.0.1:{self.server.server_address[1]}{target_path}",
                    }
                    raw = json.dumps(manifest).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self.send_response(404)
                    self.end_headers()

        untrusted_srv = ThreadingHTTPServer(("127.0.0.1", 0), UntrustedHandler)
        redirect_srv = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
        redirect_srv.test_root = self.root
        t1 = threading.Thread(target=untrusted_srv.serve_forever, daemon=True)
        t2 = threading.Thread(target=redirect_srv.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            port = redirect_srv.server_address[1]
            untrusted_port = untrusted_srv.server_address[1]

            # 1) Redirect to untrusted HTTPS host blocked with 400
            os.environ["DGP_UPDATE_MANIFEST_URL"] = f"http://127.0.0.1:{port}/manifest/to-evil"
            status, _, body = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/install"))
            self.assertEqual(status, 400)
            self.assertIn("Untrusted", json.loads(body)["detail"])

            # 2) Redirect to file:// blocked with 400
            os.environ["DGP_UPDATE_MANIFEST_URL"] = f"http://127.0.0.1:{port}/manifest/to-file"
            status, _, body = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/install"))
            self.assertEqual(status, 400)
            self.assertIn("file://", json.loads(body)["detail"])

            # 3) >5 redirect hops blocked with 400
            os.environ["DGP_UPDATE_MANIFEST_URL"] = f"http://127.0.0.1:{port}/manifest/hop/1"
            status, _, body = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/install"))
            self.assertEqual(status, 400)
            self.assertIn("Too many update redirects", json.loads(body)["detail"])

            # 4) HTTPS -> HTTP loopback downgrade blocked directly in _ValidatedRedirectHandler
            handler = updater._ValidatedRedirectHandler(
                initial_scheme="https",
                manifest_host="forensic-dgp.pages.dev",
            )
            req = urllib.request.Request("https://forensic-dgp.pages.dev/release.json")
            with self.assertRaises(updater.UpdateValidationError) as ctx:
                handler.redirect_request(
                    req, None, 302, "Found", {}, f"http://127.0.0.1:{untrusted_port}/leak"
                )
            self.assertIn("downgrade", str(ctx.exception).lower())
            self.assertEqual(untrusted_hits, [])

            # 5) Allowed HTTPS redirect manifest_host -> release-assets.githubusercontent.com succeeds
            new_req = handler.redirect_request(
                req,
                None,
                302,
                "Found",
                {},
                "https://release-assets.githubusercontent.com/ForensicDGP_Setup-0.3.9.exe",
            )
            self.assertIsNotNone(new_req)
            self.assertEqual(
                new_req.full_url,
                "https://release-assets.githubusercontent.com/ForensicDGP_Setup-0.3.9.exe",
            )

            # 6) Allowed loopback redirect succeeds
            os.environ["DGP_UPDATE_MANIFEST_URL"] = f"http://127.0.0.1:{port}/manifest/allowed-redir"
            status, _, body = asyncio.run(
                _asgi_request_full(
                    controller.app,
                    "POST",
                    "/app/update/install",
                    body=json.dumps({"stage_only": True}).encode("utf-8"),
                    headers=_json_headers(),
                )
            )
            self.assertEqual(status, 200, body)
            self.assertEqual(json.loads(body)["status"], "ready_to_install")
        finally:
            untrusted_srv.shutdown()
            untrusted_srv.server_close()
            redirect_srv.shutdown()
            redirect_srv.server_close()

    def test_http_error_fidelity_retry_after_and_transient_backoff(self):
        payload = b"MZ-transient-recovery-payload"
        payload_sha = _sha256_bytes(payload)
        state = {"pkg_calls": 0, "rl_calls": 0}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/manifest-404":
                    self.send_response(404)
                    self.end_headers()
                elif self.path == "/manifest-429":
                    self.send_response(429)
                    self.send_header("Retry-After", "7")
                    self.end_headers()
                elif self.path == "/manifest-503-recover":
                    raw = json.dumps({
                        "schema": 1,
                        "version": "0.3.9",
                        "bytes": len(payload),
                        "sha256": payload_sha,
                        "downloadUrl": f"http://127.0.0.1:{self.server.server_address[1]}/pkg-flaky.exe",
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(raw)
                elif self.path == "/pkg-flaky.exe":
                    state["pkg_calls"] += 1
                    if state["pkg_calls"] <= 2:
                        self.send_response(503)
                        self.end_headers()
                    else:
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                elif self.path == "/manifest-429-pkg":
                    raw = json.dumps({
                        "schema": 1,
                        "version": "0.3.10",
                        "bytes": len(payload),
                        "sha256": payload_sha,
                        "downloadUrl": f"http://127.0.0.1:{self.server.server_address[1]}/pkg-429.exe",
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(raw)
                elif self.path == "/pkg-429.exe":
                    state["rl_calls"] += 1
                    self.send_response(429)
                    self.send_header("Retry-After", "1")
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # 404 fails immediately with HTTP 404 preserved
            os.environ["DGP_UPDATE_MANIFEST_URL"] = f"http://127.0.0.1:{port}/manifest-404"
            status, _, body = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/check"))
            self.assertEqual(status, 502)
            self.assertIn("HTTP 404", json.loads(body)["detail"])

            # 429 on manifest preserves Retry-After in header and status snapshot
            os.environ["DGP_UPDATE_MANIFEST_URL"] = f"http://127.0.0.1:{port}/manifest-429"
            status, resp_headers, body = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/check"))
            self.assertEqual(status, 502)
            self.assertEqual(resp_headers.get("retry-after"), "7")
            _, _, st_body = asyncio.run(_asgi_request_full(controller.app, "GET", "/app/update/status"))
            self.assertEqual(json.loads(st_body)["error"]["retry_after"], 7)

            # Two transient 503s followed by 200 succeed via backoff
            os.environ["DGP_UPDATE_MANIFEST_URL"] = f"http://127.0.0.1:{port}/manifest-503-recover"
            with patch.object(updater, "_RETRY_BACKOFFS", (0.01, 0.01, 0.01)):
                status, _, body = asyncio.run(
                    _asgi_request_full(
                        controller.app,
                        "POST",
                        "/app/update/install",
                        body=json.dumps({"stage_only": True}).encode("utf-8"),
                        headers=_json_headers(),
                    )
                )
            self.assertEqual(status, 200, body)
            self.assertEqual(state["pkg_calls"], 3)

            # Persistent 429 on package retries and preserves retry_after metadata
            os.environ["DGP_UPDATE_MANIFEST_URL"] = f"http://127.0.0.1:{port}/manifest-429-pkg"
            with patch.object(updater, "_RETRY_BACKOFFS", (0.01,)):
                # Override delay wait via Retry-After=1 on a 1-retry budget
                status, resp_headers, body = asyncio.run(
                    _asgi_request_full(
                        controller.app,
                        "POST",
                        "/app/update/install",
                        body=json.dumps({"stage_only": True}).encode("utf-8"),
                        headers=_json_headers(),
                    )
                )
            self.assertEqual(status, 502)
            self.assertEqual(state["rl_calls"], 2)
            self.assertEqual(resp_headers.get("retry-after"), "1")
            _, _, st_body = asyncio.run(_asgi_request_full(controller.app, "GET", "/app/update/status"))
            self.assertEqual(json.loads(st_body)["error"]["retry_after"], 1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_manifest_etag_304_and_ttl_cache(self):
        payload = b"MZ-etag-payload"
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/release.json":
                    inm = self.headers.get("If-None-Match")
                    calls.append(inm)
                    if inm == '"etag-035"':
                        self.send_response(304)
                        self.end_headers()
                        return
                    raw = json.dumps({
                        "schema": 1,
                        "version": "0.3.9",
                        "bytes": len(payload),
                        "sha256": _sha256_bytes(payload),
                        "downloadUrl": f"http://127.0.0.1:{self.server.server_address[1]}/pkg.exe",
                        "notes": "Security and resume upgrade",
                        "signed": False,
                        "preview": True,
                        "offline": True,
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("ETag", '"etag-035"')
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self.send_response(404)
                    self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            os.environ["DGP_UPDATE_MANIFEST_URL"] = f"http://127.0.0.1:{port}/release.json"

            # First check (force=False): fetches from network
            st1, _, b1 = asyncio.run(
                _asgi_request_full(
                    controller.app,
                    "POST",
                    "/app/update/check",
                    body=json.dumps({"force": False}).encode("utf-8"),
                    headers=_json_headers(),
                )
            )
            self.assertEqual(st1, 200, b1)
            d1 = json.loads(b1)
            self.assertEqual(d1["latest_version"], "0.3.9")
            self.assertEqual(d1["notes"], "Security and resume upgrade")
            self.assertTrue(d1["preview"])
            self.assertTrue(d1["offline"])
            self.assertEqual(len(calls), 1)

            # Second check (force=False): served from 300s TTL cache (0 network requests)
            st2, _, b2 = asyncio.run(
                _asgi_request_full(
                    controller.app,
                    "POST",
                    "/app/update/check",
                    body=json.dumps({"force": False}).encode("utf-8"),
                    headers=_json_headers(),
                )
            )
            self.assertEqual(st2, 200)
            self.assertEqual(json.loads(b2)["latest_version"], "0.3.9")
            self.assertEqual(len(calls), 1)

            # Third check (force=True): sends If-None-Match and handles 304 cleanly
            st3, _, b3 = asyncio.run(
                _asgi_request_full(
                    controller.app,
                    "POST",
                    "/app/update/check",
                    body=json.dumps({"force": True}).encode("utf-8"),
                    headers=_json_headers(),
                )
            )
            self.assertEqual(st3, 200, b3)
            self.assertEqual(json.loads(b3)["latest_version"], "0.3.9")
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[1], '"etag-035"')
        finally:
            srv.shutdown()
            srv.server_close()

    def test_http_206_resume_cancel_fallback_and_cache_reuse(self):
        # 512 KiB deterministic payload (8 chunks of 64 KiB)
        payload = bytes((i % 251 for i in range(512 * 1024)))
        payload_sha = _sha256_bytes(payload)
        server_state = {
            "mode": "slow_206",  # slow_206 | ignore_range_200 | send_416_once
            "pkg_requests": [],
            "halfway_reached": threading.Event(),
            "release_gate": threading.Event(),
            "sent_416": False,
        }

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/release.json":
                    raw = json.dumps({
                        "schema": 1,
                        "version": "0.3.9",
                        "bytes": len(payload),
                        "sha256": payload_sha,
                        "downloadUrl": f"http://127.0.0.1:{self.server.server_address[1]}/ForensicDGP_Setup-0.3.9.exe",
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if self.path == "/ForensicDGP_Setup-0.3.9.exe":
                    rng = self.headers.get("Range")
                    server_state["pkg_requests"].append(rng)

                    if server_state["mode"] == "send_416_once" and rng and not server_state["sent_416"]:
                        server_state["sent_416"] = True
                        self.send_response(416)
                        self.end_headers()
                        return

                    if server_state["mode"] == "ignore_range_200" or not rng:
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("ETag", '"pkg-035"')
                        self.end_headers()
                        if server_state["mode"] == "slow_206":
                            chunk_sz = 65536
                            for idx, pos in enumerate(range(0, len(payload), chunk_sz)):
                                try:
                                    self.wfile.write(payload[pos:pos + chunk_sz])
                                    self.wfile.flush()
                                except OSError:
                                    return
                                if idx == 2:
                                    server_state["halfway_reached"].set()
                                    server_state["release_gate"].wait(timeout=5.0)
                        else:
                            self.wfile.write(payload)
                        return

                    m = re.match(r"^bytes=(\d+)-$", rng)
                    start = int(m.group(1))
                    body_slice = payload[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                    self.send_header("Content-Length", str(len(body_slice)))
                    self.send_header("ETag", '"pkg-035"')
                    self.end_headers()
                    self.wfile.write(body_slice)
                    return

                self.send_response(404)
                self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            os.environ["DGP_UPDATE_MANIFEST_URL"] = f"http://127.0.0.1:{port}/release.json"

            # 1) Start async stage-only download, cancel mid-stream, assert .part retained
            st, _, body = asyncio.run(
                _asgi_request_full(
                    controller.app,
                    "POST",
                    "/app/update/install",
                    body=json.dumps({"async": True, "stage_only": True}).encode("utf-8"),
                    headers=_json_headers(),
                )
            )
            self.assertEqual(st, 202, body)
            self.assertTrue(server_state["halfway_reached"].wait(timeout=5.0))

            # Wait until client has actually received & written partial chunks before cancelling
            rx_deadline = time.monotonic() + 5.0
            while time.monotonic() < rx_deadline:
                _, _, pbody = asyncio.run(_asgi_request_full(controller.app, "GET", "/app/update/status"))
                pdata = json.loads(pbody)
                if pdata["progress"]["downloaded_bytes"] >= 65536:
                    break
                time.sleep(0.02)
            self.assertGreaterEqual(pdata["progress"]["downloaded_bytes"], 65536)

            cst, _, cbody = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/cancel"))
            self.assertEqual(cst, 200, cbody)
            server_state["release_gate"].set()

            # Wait for worker to reach cancelled state
            deadline = time.monotonic() + 5.0
            final_state = None
            while time.monotonic() < deadline:
                _, _, sbody = asyncio.run(_asgi_request_full(controller.app, "GET", "/app/update/status"))
                final_state = json.loads(sbody)
                if final_state["state"] == "cancelled":
                    break
                time.sleep(0.05)
            self.assertIsNotNone(final_state)
            self.assertEqual(final_state["state"], "cancelled")

            packages_dir = Path(os.environ["DGP_UPDATE_CACHE_DIR"]) / "packages"
            part_files = list(packages_dir.glob("*.part"))
            self.assertEqual(len(part_files), 1)
            partial_size = part_files[0].stat().st_size
            self.assertGreater(partial_size, 0)
            self.assertLess(partial_size, len(payload))

            # 2) Resume download: server receives Range: bytes=<partial_size>- and returns 206
            server_state["mode"] = "fast_206"
            rst, _, rbody = asyncio.run(
                _asgi_request_full(
                    controller.app,
                    "POST",
                    "/app/update/install",
                    body=json.dumps({"stage_only": True}).encode("utf-8"),
                    headers=_json_headers(),
                )
            )
            self.assertEqual(rst, 200, rbody)
            rdata = json.loads(rbody)
            self.assertEqual(rdata["status"], "ready_to_install")
            self.assertFalse(rdata["cache_hit"])
            self.assertEqual(server_state["pkg_requests"][-1], f"bytes={partial_size}-")

            _, _, st_after = asyncio.run(_asgi_request_full(controller.app, "GET", "/app/update/status"))
            self.assertEqual(json.loads(st_after)["progress"]["resumed_from_bytes"], partial_size)

            # 3) Verified cache reuse: 0 HTTP package GETs on second call
            count_before = len(server_state["pkg_requests"])
            cst2, _, cbody2 = asyncio.run(
                _asgi_request_full(
                    controller.app,
                    "POST",
                    "/app/update/install",
                    body=json.dumps({"stage_only": True}).encode("utf-8"),
                    headers=_json_headers(),
                )
            )
            self.assertEqual(cst2, 200, cbody2)
            self.assertTrue(json.loads(cbody2)["cache_hit"])
            self.assertEqual(len(server_state["pkg_requests"]), count_before)

            # 4) 200 fallback when server ignores Range header (no hash corruption)
            cached_file = Path(rdata["installer_path"])
            cached_file.unlink()
            part_path = cached_file.with_name(cached_file.name + ".part")
            part_meta = cached_file.with_name(cached_file.name + ".part.json")
            part_path.write_bytes(payload[:10000])
            part_meta.write_text(
                json.dumps({"version": "0.3.9", "sha256": payload_sha, "expected_bytes": len(payload), "etag": '"pkg-035"'}),
                encoding="utf-8",
            )
            server_state["mode"] = "ignore_range_200"
            st200, _, b200 = asyncio.run(
                _asgi_request_full(
                    controller.app,
                    "POST",
                    "/app/update/install",
                    body=json.dumps({"stage_only": True}).encode("utf-8"),
                    headers=_json_headers(),
                )
            )
            self.assertEqual(st200, 200, b200)
            self.assertEqual(_sha256_bytes(Path(json.loads(b200)["installer_path"]).read_bytes()), payload_sha)

            # 5) 416 Range Not Satisfiable resets .part and retries from byte 0
            cached_file.unlink()
            part_path.write_bytes(payload[:10000])
            part_meta.write_text(
                json.dumps({"version": "0.3.9", "sha256": payload_sha, "expected_bytes": len(payload), "etag": '"pkg-035"'}),
                encoding="utf-8",
            )
            server_state["mode"] = "send_416_once"
            server_state["sent_416"] = False
            st416, _, b416 = asyncio.run(
                _asgi_request_full(
                    controller.app,
                    "POST",
                    "/app/update/install",
                    body=json.dumps({"stage_only": True}).encode("utf-8"),
                    headers=_json_headers(),
                )
            )
            self.assertEqual(st416, 200, b416)
            self.assertTrue(server_state["sent_416"])
            self.assertEqual(_sha256_bytes(Path(json.loads(b416)["installer_path"]).read_bytes()), payload_sha)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_pre_exec_sha256_toctou_tampering_blocks_execution(self):
        install_root = self.root / "Forensic DGP"
        install_root.mkdir()
        (install_root / "ForensicDGP.exe").write_bytes(b"MZ-stub")
        (install_root / "release.json").write_text(json.dumps({"version": "0.3.8"}), encoding="utf-8")

        installer_bytes = b"MZ-valid-installer-bytes"
        installer_src = self.root / "ForensicDGP_Setup-0.3.9.exe"
        installer_src.write_bytes(installer_bytes)

        manifest_path = self.root / "manifest.json"
        manifest_path.write_text(
            json.dumps({
                "schema": 1,
                "version": "0.3.9",
                "filename": "ForensicDGP_Setup-0.3.9.exe",
                "bytes": len(installer_bytes),
                "sha256": _sha256_bytes(installer_bytes),
                "downloadUrl": installer_src.as_uri(),
            }),
            encoding="utf-8",
        )
        os.environ["DGP_INSTALL_ROOT"] = str(install_root)
        os.environ["DGP_UPDATE_MANIFEST_FILE"] = str(manifest_path)

        mgr = updater.get_update_manager()
        orig_dl = mgr._download_and_verify_package
        tampered_paths = []

        def dl_then_tamper(*args, **kwargs):
            pkg_path, hit = orig_dl(*args, **kwargs)
            # Simulate TOCTOU tampering between download verify and pre-exec verify
            pkg_path.write_bytes(b"MZ-TAMPERED-IN-TOCTOU-WD")
            tampered_paths.append(pkg_path)
            return pkg_path, hit

        with patch.object(mgr, "_download_and_verify_package", side_effect=dl_then_tamper), \
             patch.object(updater.subprocess, "Popen") as mock_popen:
            status, _, body = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/install"))

        self.assertEqual(status, 400)
        self.assertIn("SHA-256", json.loads(body)["detail"])
        mock_popen.assert_not_called()
        self.assertEqual(len(tampered_paths), 1)
        self.assertFalse(tampered_paths[0].exists())

    def test_single_flight_concurrency_and_disk_space_preflight(self):
        mgr = updater.get_update_manager()

        # Single-flight lock: sync install -> 409, async install -> 202 idempotent join
        self.assertTrue(mgr._op_lock.acquire(blocking=False))
        try:
            st_sync, _, b_sync = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/install"))
            self.assertEqual(st_sync, 409)
            self.assertIn("already in progress", json.loads(b_sync)["detail"].lower())

            st_async, _, b_async = asyncio.run(
                _asgi_request_full(
                    controller.app,
                    "POST",
                    "/app/update/install",
                    body=json.dumps({"async": True}).encode("utf-8"),
                    headers=_json_headers(),
                )
            )
            self.assertEqual(st_async, 202, b_async)
            self.assertEqual(json.loads(b_async)["instance_id"], updater.BOOT_INSTANCE_ID)
        finally:
            mgr._op_lock.release()

        # Non-cancellable states (installing/restarting) reject cancel with 409
        mgr._transition("installing")
        st_cancel, _, b_cancel = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/cancel"))
        self.assertEqual(st_cancel, 409)
        self.assertIn("cannot be cancelled", json.loads(b_cancel)["detail"].lower())
        updater.reset_update_manager()

        # Disk-space preflight failure prevents download
        pkg_path = self.root / "ForensicDGP_Setup-0.3.9.exe"
        pkg_bytes = b"MZ-disk-preflight-test"
        pkg_path.write_bytes(pkg_bytes)
        manifest_path = self.root / "manifest.json"
        manifest_path.write_text(
            json.dumps({
                "schema": 1,
                "version": "0.3.9",
                "bytes": len(pkg_bytes),
                "sha256": _sha256_bytes(pkg_bytes),
                "downloadUrl": pkg_path.as_uri(),
            }),
            encoding="utf-8",
        )
        os.environ["DGP_UPDATE_MANIFEST_FILE"] = str(manifest_path)

        fake_usage = shutil._ntuple_diskusage(total=100 * 1024**2, used=99 * 1024**2, free=1024)
        with patch.object(updater.shutil, "disk_usage", return_value=fake_usage):
            st_disk, _, b_disk = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/install"))
        self.assertEqual(st_disk, 400)
        self.assertIn("disk space", json.loads(b_disk)["detail"].lower())

        _, _, status_body = asyncio.run(_asgi_request_full(controller.app, "GET", "/app/update/status"))
        self.assertEqual(json.loads(status_body)["error"]["code"], "insufficient_disk_space")

    def test_real_powershell_handoff_quoting_mutex_and_release_json_integrity(self):
        if os.name != "nt":
            self.skipTest("PowerShell desktop handoff execution test requires Windows")
        csc_exe = _find_csc_exe()
        if csc_exe is None:
            self.skipTest("csc.exe not available to compile Win32 stub executables")

        # Install path intentionally contains BOTH spaces AND an apostrophe
        install_root = self.root / "Forensic DGP's App"
        install_root.mkdir(parents=True)

        events_log = self.root / "handoff_events.log"
        argv_dump = self.root / "installer_argv.json"
        exit_code_file = self.root / "installer_exit_code.txt"

        # Compile stub ForensicDGP.exe that logs --request-close or relaunch
        desktop_src = f"""
using System;
using System.IO;
class DesktopStub {{
    static int Main(string[] args) {{
        string log = @"{str(events_log).replace('"', '""')}";
        File.AppendAllText(log, "DESKTOP:" + string.Join("|", args) + "\\n");
        return 0;
    }}
}}
"""
        _compile_stub_exe(csc_exe, desktop_src, install_root / "ForensicDGP.exe")

        # Compile stub Inno Setup installer that records exact Win32 argv, writes >6 KiB log, exits with code
        installer_src_code = f"""
using System;
using System.IO;
using System.Text;
class InstallerStub {{
    static string EscapeJson(string s) {{
        return s.Replace("\\\\", "\\\\\\\\").Replace("\\\"", "\\\\\\\"");
    }}
    static int Main(string[] args) {{
        string eventsLog = @"{str(events_log).replace('"', '""')}";
        string argvPath = @"{str(argv_dump).replace('"', '""')}";
        string codePath = @"{str(exit_code_file).replace('"', '""')}";
        File.AppendAllText(eventsLog, "INSTALLER_START\\n");
        var sb = new StringBuilder();
        sb.Append("[");
        for (int i = 0; i < args.Length; i++) {{
            if (i > 0) sb.Append(",");
            sb.Append("\\\"").Append(EscapeJson(args[i])).Append("\\\"");
            if (args[i].StartsWith("/LOG=")) {{
                string lp = args[i].Substring(5);
                string dir = Path.GetDirectoryName(lp);
                if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
                var logText = new StringBuilder();
                logText.AppendLine("INNO-HEADER-LINE");
                for (int k = 0; k < 200; k++) logText.AppendLine("PADDING-LINE-" + k + "-0123456789ABCDEF0123456789");
                logText.AppendLine("INNO-TAIL-MARKER-END");
                File.WriteAllText(lp, logText.ToString(), new UTF8Encoding(false));
            }}
        }}
        sb.Append("]");
        File.WriteAllText(argvPath, sb.ToString(), new UTF8Encoding(false));
        int code = 0;
        if (File.Exists(codePath)) int.TryParse(File.ReadAllText(codePath).Trim(), out code);
        return code;
    }}
}}
"""
        compiled_installer = _compile_stub_exe(
            csc_exe,
            installer_src_code,
            self.root / "ForensicDGP_Setup-0.3.9.exe",
        )
        installer_bytes = compiled_installer.read_bytes()
        installer_sha = _sha256_bytes(installer_bytes)

        # Full release.json with commit + files that MUST remain 100% untouched
        original_release = {
            "schema": 1,
            "version": "0.3.8",
            "commit": "abcdef1234567890",
            "files": {
                "ForensicDGP.exe": {"sha256": "1" * 64, "bytes": 1234},
                "app/main.py": {"sha256": "2" * 64, "bytes": 5678},
            },
        }
        release_json_path = install_root / "release.json"
        release_json_text = json.dumps(original_release, indent=2) + "\n"
        release_json_path.write_text(release_json_text, encoding="utf-8")

        manifest = {
            "schema": 1,
            "version": "0.3.9",
            "filename": "ForensicDGP_Setup-0.3.9.exe",
            "bytes": len(installer_bytes),
            "sha256": installer_sha,
            "download_url": compiled_installer.as_uri(),
        }
        test_mutex_name = f"Local\\ForensicDGP-Test-{uuid.uuid4().hex[:12]}"

        def run_ps(script_path: Path):
            return subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(script_path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )

        # --- Sub-case A: Held mutex blocks Inno launch cleanly and preserves installer ---
        staged_a = updater._updater_root() / "packages" / "staged-a.exe"
        shutil.copy2(compiled_installer, staged_a)
        events_log.unlink(missing_ok=True)
        argv_dump.unlink(missing_ok=True)

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        mutex_handle = kernel32.CreateMutexW(None, True, test_mutex_name)
        self.assertTrue(mutex_handle, "CreateMutexW failed")
        try:
            script_a, _ = updater._prepare_desktop_handoff_files(
                staged_a,
                install_root,
                manifest,
                previous_version="0.3.8",
                server_pid=0,
                mutex_name=test_mutex_name,
                close_timeout_seconds=0.8,
                initial_delay_ms=50,
                relaunch_desktop=False,
            )
            res_a = run_ps(script_a)
            self.assertEqual(res_a.returncode, 0, res_a.stderr)
        finally:
            kernel32.ReleaseMutex(mutex_handle)
            kernel32.CloseHandle(mutex_handle)

        self.assertTrue(events_log.is_file())
        self.assertIn("DESKTOP:--request-close", events_log.read_text(encoding="utf-8"))
        self.assertFalse(argv_dump.exists(), "Installer must NOT run while desktop mutex is held")
        self.assertTrue(staged_a.exists(), "Verified installer must be preserved on app_close_timeout")
        last_a = updater._read_last_install_result()
        self.assertIsNotNone(last_a)
        self.assertEqual(last_a["status"], "failed")
        self.assertEqual(last_a["code"], "app_close_timeout")

        # --- Sub-case B: Released mutex -> Win32 space+apostrophe /DIR= quoting, release.json untouched, exit 0 ---
        staged_b = updater._updater_root() / "packages" / "staged-b.exe"
        shutil.copy2(compiled_installer, staged_b)
        events_log.unlink(missing_ok=True)
        argv_dump.unlink(missing_ok=True)
        exit_code_file.write_text("0", encoding="utf-8")

        script_b, config_b = updater._prepare_desktop_handoff_files(
            staged_b,
            install_root,
            manifest,
            previous_version="0.3.8",
            server_pid=0,
            mutex_name=test_mutex_name,
            close_timeout_seconds=2.0,
            initial_delay_ms=50,
            relaunch_desktop=True,
        )
        res_b = run_ps(script_b)
        self.assertEqual(res_b.returncode, 0, res_b.stderr)

        # Verify close signal preceded installer start, and relaunch happened after
        event_lines = [line.strip() for line in events_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(event_lines), 3, event_lines)
        self.assertEqual(event_lines[0], "DESKTOP:--request-close")
        self.assertEqual(event_lines[1], "INSTALLER_START")
        self.assertEqual(event_lines[2], "DESKTOP:")

        # Verify exact Win32 argv tokens (single intact /DIR= with spaces and apostrophe!)
        args_b = json.loads(argv_dump.read_text(encoding="utf-8"))
        self.assertIn("/VERYSILENT", args_b)
        self.assertIn("/SUPPRESSMSGBOXES", args_b)
        self.assertIn("/NORESTART", args_b)
        self.assertIn("/CLOSEAPPLICATIONS", args_b)
        expected_dir_arg = f"/DIR={install_root}"
        self.assertIn(expected_dir_arg, args_b, f"Expected intact /DIR arg in {args_b}")
        log_args = [a for a in args_b if a.startswith("/LOG=")]
        self.assertEqual(len(log_args), 1)

        # Verify {app}\release.json was NEVER overwritten (commit & files 100% preserved)
        self.assertEqual(release_json_path.read_text(encoding="utf-8"), release_json_text)
        post_release = json.loads(release_json_path.read_text(encoding="utf-8"))
        self.assertEqual(post_release["commit"], "abcdef1234567890")
        self.assertEqual(post_release["files"], original_release["files"])

        # Verify result JSON, installer unlink on success, and handoff self-cleanup
        last_b = updater._read_last_install_result()
        self.assertIsNotNone(last_b)
        self.assertEqual(last_b["status"], "succeeded")
        self.assertEqual(last_b["exit_code"], 0)
        self.assertEqual(last_b["installed_version"], "0.3.8")
        self.assertLessEqual(len(last_b["log_excerpt"].encode("utf-8")), 4096)
        self.assertIn("INNO-TAIL-MARKER-END", last_b["log_excerpt"])
        self.assertFalse(staged_b.exists(), "Installer should be unlinked on exit code 0")
        self.assertFalse(script_b.exists(), "Handoff ps1 should self-delete")
        self.assertFalse(config_b.exists(), "Handoff json should self-delete")

        # --- Sub-case C: Non-zero exit code preserves verified installer and records <=4 KiB log excerpt ---
        staged_c = updater._updater_root() / "packages" / "staged-c.exe"
        shutil.copy2(compiled_installer, staged_c)
        exit_code_file.write_text("5", encoding="utf-8")

        script_c, _ = updater._prepare_desktop_handoff_files(
            staged_c,
            install_root,
            manifest,
            previous_version="0.3.8",
            server_pid=0,
            mutex_name=test_mutex_name,
            close_timeout_seconds=2.0,
            initial_delay_ms=50,
            relaunch_desktop=False,
        )
        res_c = run_ps(script_c)
        self.assertEqual(res_c.returncode, 0, res_c.stderr)

        self.assertTrue(staged_c.exists(), "Verified installer MUST be preserved on non-zero exit code")
        last_c = updater._read_last_install_result()
        self.assertIsNotNone(last_c)
        self.assertEqual(last_c["status"], "failed")
        self.assertEqual(last_c["code"], "installer_failed")
        self.assertEqual(last_c["exit_code"], 5)
        self.assertLessEqual(len(last_c["log_excerpt"].encode("utf-8")), 4096)
        self.assertIn("INNO-TAIL-MARKER-END", last_c["log_excerpt"])

    def test_standalone_installer_honesty_and_busy_guard(self):
        installer_bytes = b"MZ-standalone-installer-0.3.9"
        installer_src = self.root / "ForensicDGP_Setup-0.3.9.exe"
        installer_src.write_bytes(installer_bytes)

        manifest_path = self.root / "manifest.json"
        manifest_path.write_text(
            json.dumps({
                "schema": 1,
                "version": "0.3.9",
                "filename": "ForensicDGP_Setup-0.3.9.exe",
                "bytes": len(installer_bytes),
                "sha256": _sha256_bytes(installer_bytes),
                "downloadUrl": installer_src.as_uri(),
            }),
            encoding="utf-8",
        )
        os.environ["DGP_UPDATE_MANIFEST_FILE"] = str(manifest_path)

        root_release = updater.ROOT / "release.json"
        existed_before = root_release.exists()
        content_before = root_release.read_bytes() if existed_before else None

        # Non-desktop .exe install: stages & verifies, NEVER writes ROOT/release.json, NEVER restarts
        with patch.object(updater, "schedule_process_restart") as mock_restart:
            st, _, body = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/install"))
        self.assertEqual(st, 200, body)
        data = json.loads(body)
        self.assertEqual(data["mode"], "standalone_installer")
        self.assertEqual(data["status"], "ready_to_install")
        self.assertFalse(data["restart"])
        self.assertFalse(data["restart_scheduled"])
        self.assertFalse(data["installer_launched"])
        mock_restart.assert_not_called()
        cached_exe = Path(data["installer_path"])
        self.assertTrue(cached_exe.is_file())
        self.assertEqual(root_release.exists(), existed_before)
        if existed_before:
            self.assertEqual(root_release.read_bytes(), content_before)

        # Optional launch_installer=True spawns interactive wizard without /VERYSILENT
        launched = {}

        def fake_wizard(cmd, **kwargs):
            launched["cmd"] = cmd
            return None

        with patch.object(updater.subprocess, "Popen", side_effect=fake_wizard):
            st2, _, body2 = asyncio.run(
                _asgi_request_full(
                    controller.app,
                    "POST",
                    "/app/update/install",
                    body=json.dumps({"launch_installer": True}).encode("utf-8"),
                    headers=_json_headers(),
                )
            )
        self.assertEqual(st2, 200, body2)
        d2 = json.loads(body2)
        self.assertEqual(d2["status"], "installer_launched")
        self.assertTrue(d2["installer_launched"])
        self.assertFalse(d2["restart"])
        self.assertEqual(launched["cmd"], [str(cached_exe)])

        # Busy guard in desktop mode: 409 when controller.LOCK is held unless stage_only or allow_while_busy
        install_root = self.root / "Forensic DGP"
        install_root.mkdir()
        (install_root / "ForensicDGP.exe").write_bytes(b"MZ-stub")
        (install_root / "release.json").write_text(json.dumps({"version": "0.3.8"}), encoding="utf-8")
        os.environ["DGP_INSTALL_ROOT"] = str(install_root)

        self.assertTrue(controller.LOCK.acquire(blocking=False))
        try:
            st_busy, _, b_busy = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/install"))
            self.assertEqual(st_busy, 409, b_busy)
            self.assertIn("active", json.loads(b_busy)["detail"].lower())

            st_stage, _, b_stage = asyncio.run(
                _asgi_request_full(
                    controller.app,
                    "POST",
                    "/app/update/install",
                    body=json.dumps({"stage_only": True}).encode("utf-8"),
                    headers=_json_headers(),
                )
            )
            self.assertEqual(st_stage, 200, b_stage)
            self.assertEqual(json.loads(b_stage)["status"], "ready_to_install")

            with patch.object(updater.subprocess, "Popen", return_value=None):
                st_force, _, b_force = asyncio.run(
                    _asgi_request_full(
                        controller.app,
                        "POST",
                        "/app/update/install",
                        body=json.dumps({"allow_while_busy": True}).encode("utf-8"),
                        headers=_json_headers(),
                    )
                )
            self.assertEqual(st_force, 200, b_force)
            self.assertEqual(json.loads(b_force)["mode"], "desktop_installer")
        finally:
            controller.LOCK.release()

    def test_atomic_zip_rollback_and_symlink_rejection(self):
        # 1) Symlink entry inside zip is rejected
        bad_zip = self.root / "symlink.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            info = zipfile.ZipInfo("evil_link")
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "/etc/passwd")
        with self.assertRaises(updater.UpdateValidationError):
            updater._safe_extract_zip(bad_zip, self.root / "out_sym")

        # 2) Mid-update failure rolls back target_root cleanly
        good_zip = self.root / "good.zip"
        with zipfile.ZipFile(good_zip, "w") as zf:
            zf.writestr("NEW.txt", "new-version")

        target_dir = self.root / "live_target"
        target_dir.mkdir()
        (target_dir / "OLD.txt").write_text("old-version", encoding="utf-8")

        with patch.object(updater, "_write_json_atomic", side_effect=OSError("simulated write failure")):
            with self.assertRaises(OSError):
                updater._apply_zip_bundle_atomic(
                    good_zip,
                    target_dir,
                    self.root / "version.json",
                    '{"version":"0.3.9"}\n',
                )

        self.assertTrue((target_dir / "OLD.txt").is_file())
        self.assertEqual((target_dir / "OLD.txt").read_text(encoding="utf-8"), "old-version")
        self.assertFalse((target_dir / "NEW.txt").exists())

    def test_strict_schema_validation_sse_events_and_private_cache_dir(self):
        # Unknown keys & wrong types rejected with HTTP 400
        bad_requests = [
            ("/app/update/check", json.dumps({"evil": 1})),
            ("/app/update/check", json.dumps({"force": "yes"})),
            ("/app/update/check", json.dumps(["not-object"])),
            ("/app/update/install", json.dumps({"unknown": True})),
            ("/app/update/install", json.dumps({"async": 1})),
            ("/app/update/install", json.dumps({"stage_only": "true"})),
            ("/app/update/cancel", json.dumps({"force": True})),
            ("/app/update/check", "{not-valid-json"),
        ]
        self.assertGreater(len(bad_requests), 0)
        for path, raw_body in bad_requests:
            st, _, body = asyncio.run(
                _asgi_request_full(
                    controller.app,
                    "POST",
                    path,
                    body=raw_body.encode("utf-8"),
                    headers=_json_headers(),
                )
            )
            self.assertEqual(st, 400, f"{path} with {raw_body} returned {st}: {body}")

        # SSE endpoint with ?once=1 emits deterministic snapshot and closes cleanly
        st_sse, headers_sse, body_sse = asyncio.run(
            _asgi_request_full(controller.app, "GET", "/app/update/events?once=1")
        )
        self.assertEqual(st_sse, 200)
        self.assertIn("text/event-stream", headers_sse.get("content-type", ""))
        self.assertEqual(headers_sse.get("cache-control"), "no-cache")
        sse_text = body_sse.decode("utf-8")
        self.assertIn("event: status\n", sse_text)
        data_line = next(line for line in sse_text.splitlines() if line.startswith("data: "))
        snap = json.loads(data_line[len("data: "):])
        self.assertEqual(snap["instance_id"], updater.BOOT_INSTANCE_ID)
        self.assertIn("progress", snap)
        self.assertIn("state", snap)

        # Invalid SSE query params return 400
        bad_sse_paths = ("/app/update/events?once=2", "/app/update/events?evil=1", "/app/update/events?once=1&once=1")
        self.assertGreater(len(bad_sse_paths), 0)
        for bad_sse in bad_sse_paths:
            st_bad, _, _ = asyncio.run(_asgi_request_full(controller.app, "GET", bad_sse))
            self.assertEqual(st_bad, 400, bad_sse)

        # Default private cache dir resolves to %LOCALAPPDATA%\DGP\updater when override unset
        fake_local = self.root / "FakeLocalAppData"
        fake_local.mkdir()
        os.environ.pop("DGP_UPDATE_CACHE_DIR", None)
        os.environ["LOCALAPPDATA"] = str(fake_local)
        resolved = updater._updater_root()
        self.assertEqual(resolved, fake_local / "DGP" / "updater")
        self.assertTrue((resolved / "packages").is_dir())
        self.assertTrue((resolved / "handoff").is_dir())
        self.assertTrue((resolved / "logs").is_dir())

        # Reparse-point guard rejects directories flagged with FILE_ATTRIBUTE_REPARSE_POINT
        fake_stat = type("FakeStat", (), {"st_mode": stat.S_IFDIR | 0o755, "st_file_attributes": 0x400})()
        with patch.object(updater.os, "lstat", return_value=fake_stat):
            with self.assertRaises(updater.UpdateValidationError):
                updater._assert_ordinary_dir(resolved)

    def test_ssrf_remote_loopback_and_url_parser_differential_rejected(self):
        bad_urls = (
            "http://127.0.0.1:8080/pkg.exe",
            "http://localhost:8000/pkg.exe",
            "http://[::1]:8000/pkg.exe",
            "https://github.com@evil.com/pkg.exe",
            "https://user:pass@github.com/pkg.exe",
            "https://evil.com%40.githubusercontent.com/pkg.exe",
            "https://evil.com\\.githubusercontent.com/pkg.exe",
            "https://github.com:8443/pkg.exe",
            "https://[::1/pkg.exe",
        )
        self.assertGreater(len(bad_urls), 0)
        for url in bad_urls:
            with self.assertRaises(updater.UpdateValidationError, msg=f"Expected rejection for {url}"):
                updater._validate_download_url(
                    url,
                    allow_local=False,
                    manifest_host="forensic-dgp.pages.dev",
                )

        # Malformed redirect target is rejected cleanly as UpdateValidationError
        handler = updater._ValidatedRedirectHandler(
            initial_scheme="https",
            manifest_host="forensic-dgp.pages.dev",
        )
        req = urllib.request.Request("https://forensic-dgp.pages.dev/release.json")
        with self.assertRaises(updater.UpdateValidationError):
            handler.redirect_request(req, None, 302, "Found", {}, "https://[::1/bad")

        # POST /app/update/check against manifest with malformed IPv6 downloadUrl returns 400 (not 500)
        bad_ipv6_manifest = self.root / "bad_ipv6_manifest.json"
        bad_ipv6_manifest.write_text(
            json.dumps({
                "schema": 1,
                "version": "0.3.9",
                "bytes": 100,
                "sha256": "a" * 64,
                "downloadUrl": "https://[::1/pkg.exe",
            }),
            encoding="utf-8",
        )
        os.environ["DGP_UPDATE_MANIFEST_FILE"] = str(bad_ipv6_manifest)
        st_ipv6, _, body_ipv6 = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/check"))
        self.assertEqual(st_ipv6, 400, body_ipv6)
        self.assertIn("Malformed", json.loads(body_ipv6)["detail"])

    def test_csrf_content_type_413_and_sse_concurrency_cap(self):
        # Cross-origin Sec-Fetch-Site and Origin blocked with 403 across all POST endpoints
        csrf_cases = (
            ("/app/update/check", {"Sec-Fetch-Site": "cross-site"}),
            ("/app/update/install", {"Sec-Fetch-Site": "cross-site"}),
            ("/app/update/cancel", {"Sec-Fetch-Site": "cross-site"}),
            ("/app/update/install", {"Origin": "https://evil.example", "Host": "127.0.0.1:8000"}),
            ("/app/update/install", {"Origin": "null", "Host": "127.0.0.1:8000"}),
            ("/app/update/install", {"Host": "evil.example:8000", "Origin": "http://evil.example:8000"}),
            ("/app/update/check", {"Host": "[::1:8000"}),
        )
        self.assertGreater(len(csrf_cases), 0)
        for path, hdrs in csrf_cases:
            st, _, _ = asyncio.run(_asgi_request_full(controller.app, "POST", path, headers=hdrs))
            self.assertEqual(st, 403, f"Expected 403 for {path} {hdrs}, got {st}")

        # Non-empty body without application/json rejected with 415
        st_ct, _, _ = asyncio.run(
            _asgi_request_full(
                controller.app,
                "POST",
                "/app/update/install",
                body=b'{"stage_only": true}',
                headers={"Content-Type": "text/plain"},
            )
        )
        self.assertEqual(st_ct, 415)

        # Oversized body (> 4096 bytes) rejected with 413 (both via Content-Length and streamed)
        big_body = b"{" + b" " * 5000 + b"}"
        st_413_cl, _, _ = asyncio.run(
            _asgi_request_full(
                controller.app,
                "POST",
                "/app/update/check",
                body=big_body,
                headers={"Content-Type": "application/json", "Content-Length": str(len(big_body))},
            )
        )
        self.assertEqual(st_413_cl, 413)
        st_413_stream, _, _ = asyncio.run(
            _asgi_request_full(
                controller.app,
                "POST",
                "/app/update/check",
                body=big_body,
                headers={"Content-Type": "application/json"},
            )
        )
        self.assertEqual(st_413_stream, 413)

        # Same-origin Origin + application/json succeeds
        st_ok, _, _ = asyncio.run(
            _asgi_request_full(
                controller.app,
                "POST",
                "/app/update/cancel",
                body=b"{}",
                headers={
                    "Host": "127.0.0.1:8000",
                    "Origin": "http://127.0.0.1:8000",
                    "Sec-Fetch-Site": "same-origin",
                    "Content-Type": "application/json",
                },
            )
        )
        self.assertEqual(st_ok, 200)

        # Concurrent live SSE streams capped at _MAX_UPDATE_SSE_STREAMS -> 429 + Retry-After: 2
        with controller._UPDATE_SSE_LOCK:
            saved_active = controller._ACTIVE_UPDATE_SSE_STREAMS
            controller._ACTIVE_UPDATE_SSE_STREAMS = controller._MAX_UPDATE_SSE_STREAMS
        try:
            st_429, hdrs_429, _ = asyncio.run(_asgi_request_full(controller.app, "GET", "/app/update/events"))
            self.assertEqual(st_429, 429)
            self.assertEqual(hdrs_429.get("retry-after"), "2")
        finally:
            with controller._UPDATE_SSE_LOCK:
                controller._ACTIVE_UPDATE_SSE_STREAMS = saved_active

    def test_powershell_unicode_single_quote_escaping_and_catch_relaunch(self):
        # Verify ASCII and Unicode curly single quotes are doubled
        quoted = updater._ps_single_quote("C:\\Users\\O\u2019Connor\\A\u2018B\u201aC\u201bD'E")
        self.assertIn("\u2019\u2019", quoted)
        self.assertIn("\u2018\u2018", quoted)
        self.assertIn("\u201a\u201a", quoted)
        self.assertIn("\u201b\u201b", quoted)
        self.assertIn("''", quoted)

        unicode_installer = self.root / "O\u2019Connor" / "ForensicDGP_Setup-0.3.9.exe"
        unicode_cfg = self.root / "O\u2019Connor" / "handoff-test.json"
        script_text = updater._build_handoff_script(unicode_installer, unicode_cfg)
        self.assertIn("$appClosed = $true", script_text)
        self.assertIn("if ($appClosed) {", script_text)

        if os.name == "nt":
            script_file = self.root / "parse_unicode_test.ps1"
            script_file.write_text(script_text, encoding="utf-8-sig")
            check_cmd = (
                "$tokens = $null; $errors = $null; "
                f"$src = [System.IO.File]::ReadAllText({updater._ps_single_quote(str(script_file))}, [System.Text.Encoding]::UTF8); "
                "[void][System.Management.Automation.Language.Parser]::ParseInput($src, [ref]$tokens, [ref]$errors); "
                "Write-Output $errors.Count"
            )
            res = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", check_cmd],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.strip(), "0")

    def test_content_range_stream_bounds_pre_exec_cancel_and_worker_exception_safety(self):
        payload = b"A" * 2048
        payload_sha = _sha256_bytes(payload)
        srv_mode = {"kind": "bad_cr_order", "hits": 0}

        class MaliciousHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/release.json":
                    raw = json.dumps({
                        "schema": 1,
                        "version": "0.3.9",
                        "bytes": len(payload),
                        "sha256": payload_sha,
                        "downloadUrl": f"http://127.0.0.1:{self.server.server_address[1]}/pkg.exe",
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(raw)
                elif self.path == "/pkg.exe":
                    srv_mode["hits"] += 1
                    if srv_mode["kind"] == "bad_cr_order":
                        self.send_response(206)
                        self.send_header("Content-Range", "bytes 100-50/2048")
                        self.end_headers()
                        self.wfile.write(b"X" * 10)
                    elif srv_mode["kind"] == "bad_cr_total":
                        self.send_response(206)
                        self.send_header("Content-Range", "bytes 100-199/9999")
                        self.end_headers()
                        self.wfile.write(b"X" * 100)
                    elif srv_mode["kind"] == "overflow_stream":
                        self.send_response(200)
                        # Omit Content-Length and stream expected_bytes + 100 bytes
                        self.end_headers()
                        self.wfile.write(b"B" * (len(payload) + 100))
                    else:
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                else:
                    self.send_response(404)
                    self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MaliciousHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            os.environ["DGP_UPDATE_MANIFEST_URL"] = f"http://127.0.0.1:{port}/release.json"
            manifest = {
                "version": "0.3.9",
                "sha256": payload_sha,
                "bytes": len(payload),
                "download_url": f"http://127.0.0.1:{port}/pkg.exe",
                "filename": "pkg.exe",
            }
            cached_path = updater._canonical_package_path(manifest)
            part_path = cached_path.with_name(cached_path.name + ".part")
            part_meta = cached_path.with_name(cached_path.name + ".part.json")

            for kind in ("bad_cr_order", "bad_cr_total"):
                part_path.write_bytes(payload[:100])
                part_meta.write_text(
                    json.dumps({"version": "0.3.9", "sha256": payload_sha, "expected_bytes": len(payload), "etag": None}),
                    encoding="utf-8",
                )
                srv_mode["kind"] = kind
                st, _, _ = asyncio.run(
                    _asgi_request_full(
                        controller.app,
                        "POST",
                        "/app/update/install",
                        body=json.dumps({"stage_only": True}).encode("utf-8"),
                        headers=_json_headers(),
                    )
                )
                self.assertEqual(st, 400, kind)
                self.assertFalse(part_path.exists(), f".part must be unlinked for {kind}")

            # Streaming > expected_bytes aborts immediately with 400 and unlinks .part
            srv_mode["kind"] = "overflow_stream"
            st_ov, _, _ = asyncio.run(
                _asgi_request_full(
                    controller.app,
                    "POST",
                    "/app/update/install",
                    body=json.dumps({"stage_only": True}).encode("utf-8"),
                    headers=_json_headers(),
                )
            )
            self.assertEqual(st_ov, 400)
            self.assertFalse(part_path.exists())

            # Async worker PermissionError on part_path.replace transitions cleanly to error (not wedged)
            srv_mode["kind"] = "good"
            with patch.object(Path, "replace", side_effect=PermissionError("antivirus lock")):
                st_async, _, _ = asyncio.run(
                    _asgi_request_full(
                        controller.app,
                        "POST",
                        "/app/update/install",
                        body=json.dumps({"async": True, "stage_only": True}).encode("utf-8"),
                        headers=_json_headers(),
                    )
                )
                self.assertEqual(st_async, 202)
                deadline = time.monotonic() + 5.0
                snap = None
                while time.monotonic() < deadline:
                    _, _, sb = asyncio.run(_asgi_request_full(controller.app, "GET", "/app/update/status"))
                    snap = json.loads(sb)
                    if snap["state"] == "error" and not snap["op_active"]:
                        break
                    time.sleep(0.02)
            self.assertIsNotNone(snap)
            self.assertEqual(snap["state"], "error")
            self.assertEqual(snap["error"]["code"], "internal_error")
            self.assertFalse(snap["op_active"])
        finally:
            srv.shutdown()
            srv.server_close()

        # Pre-exec cancel during _verify_file_sha256 aborts handoff cleanly
        install_root = self.root / "Forensic DGP"
        install_root.mkdir(exist_ok=True)
        (install_root / "ForensicDGP.exe").write_bytes(b"MZ-stub")
        (install_root / "release.json").write_text(json.dumps({"version": "0.3.8"}), encoding="utf-8")
        pkg_src = self.root / "ForensicDGP_Setup-0.3.9.exe"
        pkg_src.write_bytes(payload)
        manifest_path = self.root / "cancel_manifest.json"
        manifest_path.write_text(
            json.dumps({
                "schema": 1,
                "version": "0.3.9",
                "filename": "ForensicDGP_Setup-0.3.9.exe",
                "bytes": len(payload),
                "sha256": payload_sha,
                "downloadUrl": pkg_src.as_uri(),
            }),
            encoding="utf-8",
        )
        os.environ["DGP_INSTALL_ROOT"] = str(install_root)
        os.environ["DGP_UPDATE_MANIFEST_FILE"] = str(manifest_path)

        orig_verify = updater._verify_file_sha256

        def verify_with_cancel(path, expected_sha256, expected_bytes=None, *, cancel_event=None):
            if cancel_event is not None:
                updater.cancel_update()
            return orig_verify(path, expected_sha256, expected_bytes, cancel_event=cancel_event)

        with patch.object(updater, "_verify_file_sha256", side_effect=verify_with_cancel), \
             patch.object(updater.subprocess, "Popen") as mock_popen:
            st_can, _, b_can = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/install"))
        self.assertEqual(st_can, 200, b_can)
        self.assertEqual(json.loads(b_can)["state"], "cancelled")
        mock_popen.assert_not_called()

        # Full auto-install does NOT emit premature ready_to_install before installing -> restarting
        observed_states = []
        mgr = updater.get_update_manager()
        orig_trans = mgr._transition

        def record_trans(state, **kwargs):
            observed_states.append(state)
            return orig_trans(state, **kwargs)

        with patch.object(mgr, "_transition", side_effect=record_trans), \
             patch.object(updater.subprocess, "Popen", return_value=None):
            st_full, _, b_full = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/install"))
        self.assertEqual(st_full, 200, b_full)
        self.assertNotIn("ready_to_install", observed_states)
        self.assertIn("restarting", observed_states)

        # BadZipFile converted to UpdateValidationError
        bad_zip = self.root / "corrupt.zip"
        bad_zip.write_bytes(b"not-a-valid-zip")
        with self.assertRaises(updater.UpdateValidationError):
            updater._safe_extract_zip(bad_zip, self.root / "corrupt_out")

    def test_manifest_sha256_validation_on_up_to_date_and_filename_sanitization(self):
        # up_to_date manifest with non-hex sha256 rejected with 400
        bad_manifest = self.root / "bad_sha_manifest.json"
        bad_manifest.write_text(
            json.dumps({
                "schema": 1,
                "version": "0.3.8",
                "sha256": "not-a-valid-sha256; rm -rf /",
                "downloadUrl": "https://github.com/org/repo/releases/download/v0.3.8/setup.exe",
            }),
            encoding="utf-8",
        )
        os.environ["DGP_UPDATE_MANIFEST_FILE"] = str(bad_manifest)
        st, _, body = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/check"))
        self.assertEqual(st, 400)
        self.assertIn("SHA-256", json.loads(body)["detail"])

        # Bidi-override and control characters stripped from filename
        bidi_manifest = self.root / "bidi_manifest.json"
        bidi_manifest.write_text(
            json.dumps({
                "schema": 1,
                "version": "0.3.8",
                "sha256": "a" * 64,
                "filename": "Setup\u202eexe.png\x00\n",
                "downloadUrl": "https://github.com/org/repo/releases/download/v0.3.8/setup.exe",
            }),
            encoding="utf-8",
        )
        os.environ["DGP_UPDATE_MANIFEST_FILE"] = str(bidi_manifest)
        st2, _, b2 = asyncio.run(_asgi_request_full(controller.app, "POST", "/app/update/check"))
        self.assertEqual(st2, 200, b2)
        self.assertEqual(json.loads(b2)["filename"], "Setupexe.png")


if __name__ == "__main__":
    unittest.main()
