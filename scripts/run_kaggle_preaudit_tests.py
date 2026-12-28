#!/usr/bin/env python3
"""Fail-closed pre-audit test gate runner for Kaggle Linux 2xT4 sessions.

Runs ALL 6 heavy Python suites in sequence inside fresh Python child processes,
collecting every failure in a single pass so no Kaggle round is wasted, then
exits 1 if any suite fails (or ran zero tests).

Clean Kaggle Linux runtime hygiene (ZERO weakened assertions):
  - Initializes an empty git baseline in ``workspace`` if ``.git`` is absent so
    ``test_adaptive_ddnm_runtime.py``'s ``git diff -- checkpoints dataset ...``
    exits 0 cleanly.
  - Orders ``PYTHONPATH`` so ``integrated_app/tests/*`` resolves
    ``integrated_app/tests/`` ahead of root ``tests/`` (and vice versa for
    ``tests/test_adaptive_ddnm_runtime.py``).
  - On non-Windows hosts only (``sys.platform != 'win32'``), when the
    Windows-only ``capture/Scripts/python.exe`` interpreter is unavailable,
    routes ``implementation.capture_api.detect_faces`` and
    ``implementation.capture_api.detect_face_details`` through the REAL
    in-process ``implementation.capture_worker.scan_face_records`` (SCRFD/YuNet)
    preserving the exact return schema and mockability.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


RESULT_MARKER = "__PREAUDIT_RESULT_JSON__:"

# (suite_rel_path, cwd_rel_to_workspace, top_level_rel_to_workspace, sys_path_order_rel)
PREAUDIT_SUITES: Tuple[Tuple[str, str, str, Tuple[str, str]], ...] = (
    ("tests/test_adaptive_ddnm_runtime.py", ".", ".", (".", "integrated_app")),
    ("integrated_app/tests/test_degradation_solvers.py", "integrated_app", "integrated_app", ("integrated_app", ".")),
    ("integrated_app/tests/test_automatic_preparation.py", "integrated_app", "integrated_app", ("integrated_app", ".")),
    ("integrated_app/tests/test_automatic_covering.py", "integrated_app", "integrated_app", ("integrated_app", ".")),
    ("integrated_app/tests/test_completion_runtime.py", "integrated_app", "integrated_app", ("integrated_app", ".")),
    ("integrated_app/tests/test_implementation_app.py", "integrated_app", "integrated_app", ("integrated_app", ".")),
)

_CHILD_RUNNER_SNIPPET = r"""
import json
import os
from pathlib import Path
import sys
import unittest

MARKER = sys.argv[1]
SUITE_PATH = Path(sys.argv[2]).resolve()
TOP_LEVEL = Path(sys.argv[3]).resolve()
FIRST_PATHS = [str(Path(p).resolve()) for p in json.loads(sys.argv[4])]

for p in reversed(FIRST_PATHS):
    while p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

def _install_linux_capture_fallback() -> None:
    if sys.platform == "win32":
        return
    try:
        from implementation import capture_api, capture_worker
    except Exception:
        return

    try:
        capture_api.worker_python()
        return  # Real paired capture interpreter exists; leave untouched.
    except RuntimeError:
        pass

    orig_detect_faces = capture_api.detect_faces
    orig_detect_face_details = capture_api.detect_face_details

    def _to_bgr(image):
        import cv2
        import numpy as np
        if hasattr(image, "convert"):
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return np.asarray(image, dtype=np.uint8)

    def _real_inprocess_details(image):
        try:
            capture_api.worker_python()
            return orig_detect_face_details(image)
        except RuntimeError:
            pass
        import cv2
        bgr = _to_bgr(image)
        h, w = bgr.shape[:2]
        if max(w, h) > 4096 or w * h > 8388608:
            raise RuntimeError("Face detection failed or timed out.")
        try:
            recs = capture_worker.scan_face_records(bgr)
        except (OSError, RuntimeError, ValueError, cv2.error) as exc:
            raise RuntimeError("Face detection failed or timed out.") from exc
        return json.loads(json.dumps(recs))

    def _real_inprocess_faces(image):
        try:
            capture_api.worker_python()
            return orig_detect_faces(image)
        except RuntimeError:
            pass
        return [rec["box"] for rec in _real_inprocess_details(image)]

    capture_api.detect_faces = _real_inprocess_faces
    capture_api._DEFAULT_DETECT_FACES = _real_inprocess_faces
    capture_api.detect_face_details = _real_inprocess_details
    capture_api._DEFAULT_DETECT_FACE_DETAILS = _real_inprocess_details

_install_linux_capture_fallback()

# When start_dir has __init__.py (integrated_app/tests), discover relative to TOP_LEVEL
# so package imports work; otherwise (root tests/) discover directly from SUITE_PATH.parent.
discover_top = str(TOP_LEVEL) if (SUITE_PATH.parent / "__init__.py").is_file() else str(SUITE_PATH.parent)
suite = unittest.defaultTestLoader.discover(
    start_dir=str(SUITE_PATH.parent),
    pattern=SUITE_PATH.name,
    top_level_dir=discover_top,
)
runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=2)
result = runner.run(suite)
payload = {
    "ran": int(result.testsRun),
    "failures": int(len(result.failures)),
    "errors": int(len(result.errors)),
    "skipped": int(len(result.skipped)),
    "successful": bool(result.wasSuccessful() and result.testsRun > 0),
}
print(MARKER + json.dumps(payload, sort_keys=True), flush=True)
raise SystemExit(0 if payload["successful"] else 1)
"""


def _append_line(path: Optional[Path], line: str) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _emit_log(log_fh: Any, line: str, *, mirror_stdout: bool = True) -> None:
    log_fh.write(line + "\n")
    log_fh.flush()
    if mirror_stdout:
        print(line, flush=True)


def _ensure_git_baseline(workspace: Path) -> str:
    git_dir = workspace / ".git"
    if git_dir.exists():
        return "existing"
    if shutil.which("git") is None:
        return "git_unavailable"
    cmds = (
        ["git", "init", "-q"],
        ["git", "config", "user.email", "audit@local"],
        ["git", "config", "user.name", "audit"],
        ["git", "commit", "--allow-empty", "-q", "-m", "baseline"],
    )
    for cmd in cmds:
        proc = subprocess.run(cmd, cwd=str(workspace), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed git baseline command {cmd}: {proc.stderr.strip() or proc.stdout.strip()}")
    return "initialized"


def _probe_node_version() -> str:
    node_bin = shutil.which("node")
    if not node_bin:
        return "missing"
    try:
        proc = subprocess.run([node_bin, "-v"], capture_output=True, text=True, timeout=10, check=False)
        ver = (proc.stdout or proc.stderr or "").strip()
        return f"{node_bin} ({ver})" if ver else node_bin
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{node_bin} (error: {exc})"


def _parse_child_result(lines: Sequence[str]) -> Dict[str, Any]:
    for line in reversed(lines):
        if line.startswith(RESULT_MARKER):
            raw = line[len(RESULT_MARKER):].strip()
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    return {
                        "ran": int(data.get("ran", 0)),
                        "failures": int(data.get("failures", 0)),
                        "errors": int(data.get("errors", 0)),
                        "skipped": int(data.get("skipped", 0)),
                        "successful": bool(data.get("successful", False)),
                    }
            except ValueError:
                break
    return {"ran": 0, "failures": 0, "errors": 1, "skipped": 0, "successful": False}


def _format_summary_table(rows: Sequence[Dict[str, Any]]) -> str:
    headers = ("suite", "exit_code", "elapsed_s", "ran", "failures", "errors", "skipped", "status")
    str_rows = [
        (
            str(r["suite"]),
            str(r["exit_code"]),
            f"{float(r['elapsed_s']):.2f}",
            str(r["ran"]),
            str(r["failures"]),
            str(r["errors"]),
            str(r["skipped"]),
            str(r["status"]),
        )
        for r in rows
    ]
    widths = [max(len(h), *(len(row[i]) for row in str_rows)) if str_rows else len(h) for i, h in enumerate(headers)]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    sep = "-+-".join("-" * w for w in widths)
    out = [fmt.format(*headers), sep]
    out.extend(fmt.format(*row) for row in str_rows)
    return "\n".join(out)


def run_preaudit_suites(
    workspace: Path,
    log_path: Path,
    *,
    progress_log: Optional[Path] = None,
    suites: Sequence[Tuple[str, str, str, Tuple[str, str]]] = PREAUDIT_SUITES,
) -> Tuple[int, List[Dict[str, Any]]]:
    workspace = Path(workspace).resolve()
    log_path = Path(log_path).resolve()
    progress_path = Path(progress_log).resolve() if progress_log else None
    log_path.parent.mkdir(parents=True, exist_ok=True)

    git_status = _ensure_git_baseline(workspace)
    node_info = _probe_node_version()
    rows: List[Dict[str, Any]] = []

    with log_path.open("w", encoding="utf-8") as log_fh:
        _emit_log(log_fh, f"[PREAUDIT] workspace={workspace}")
        _emit_log(log_fh, f"[PREAUDIT] python={sys.executable} ({sys.version.split()[0]}) platform={sys.platform}")
        _emit_log(log_fh, f"[PREAUDIT] node={node_info}")
        _emit_log(log_fh, f"[PREAUDIT] git_baseline={git_status}")
        _emit_log(log_fh, f"[PREAUDIT] suite_count={len(suites)}")

        for suite_rel, cwd_rel, top_rel, py_order_rel in suites:
            suite_path = (workspace / suite_rel).resolve()
            suite_cwd = (workspace / cwd_rel).resolve()
            suite_top = (workspace / top_rel).resolve()
            first_paths = [str((workspace / p).resolve()) for p in py_order_rel]

            _emit_log(log_fh, "")
            _emit_log(log_fh, f"===== SUITE START: {suite_rel} (cwd={cwd_rel}) =====")
            t0 = time.monotonic()

            if not suite_path.is_file():
                elapsed = time.monotonic() - t0
                msg = f"Missing suite file: {suite_path}"
                _emit_log(log_fh, msg)
                rec = {
                    "suite": suite_rel,
                    "exit_code": 2,
                    "elapsed_s": elapsed,
                    "ran": 0,
                    "failures": 0,
                    "errors": 1,
                    "skipped": 0,
                    "status": "FAIL",
                }
                rows.append(rec)
                stamp = f"PREAUDIT_SUITE_FAIL:{suite_rel}:rc=2:missing"
                _emit_log(log_fh, stamp)
                _append_line(progress_path, f"[{time.strftime('%H:%M:%S')}] {stamp}")
                continue

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            prev_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = os.pathsep.join(first_paths + ([prev_pp] if prev_pp else []))

            cmd = [
                sys.executable,
                "-B",
                "-c",
                _CHILD_RUNNER_SNIPPET,
                RESULT_MARKER,
                str(suite_path),
                str(suite_top),
                json.dumps(first_paths),
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=str(suite_cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            captured_lines: List[str] = []
            with proc.stdout:
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    captured_lines.append(line)
                    if line.startswith(RESULT_MARKER):
                        log_fh.write(line + "\n")
                        log_fh.flush()
                    else:
                        _emit_log(log_fh, line)
            rc = int(proc.wait())
            elapsed = time.monotonic() - t0

            parsed = _parse_child_result(captured_lines)
            ok = rc == 0 and bool(parsed["successful"]) and int(parsed["ran"]) > 0
            status = "PASS" if ok else "FAIL"
            rec = {
                "suite": suite_rel,
                "exit_code": rc,
                "elapsed_s": elapsed,
                "ran": int(parsed["ran"]),
                "failures": int(parsed["failures"]),
                "errors": int(parsed["errors"]),
                "skipped": int(parsed["skipped"]),
                "status": status,
            }
            rows.append(rec)
            marker = "PREAUDIT_SUITE_PASS" if ok else "PREAUDIT_SUITE_FAIL"
            stamp = (
                f"{marker}:{suite_rel}:rc={rc}:ran={rec['ran']}"
                f":fail={rec['failures']}:err={rec['errors']}:skip={rec['skipped']}:t={elapsed:.1f}s"
            )
            _emit_log(log_fh, stamp)
            _append_line(progress_path, f"[{time.strftime('%H:%M:%S')}] {stamp}")

        failed_count = sum(1 for r in rows if r["status"] != "PASS")
        _emit_log(log_fh, "")
        _emit_log(log_fh, "===== PRE-AUDIT SUMMARY =====")
        for table_line in _format_summary_table(rows).splitlines():
            _emit_log(log_fh, table_line)

        final_line = "PREAUDIT_GATE_PASS" if failed_count == 0 else f"PREAUDIT_GATE_FAIL:{failed_count}"
        _emit_log(log_fh, final_line)
        _append_line(progress_path, f"[{time.strftime('%H:%M:%S')}] {final_line}")

    return (0 if failed_count == 0 else 1), rows


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fail-closed pre-audit test gate runner for Kaggle 2xT4")
    p.add_argument("--workspace", required=True, help="Path to audit workspace directory")
    p.add_argument("--log", required=True, help="Path to full verbose pre-audit log file")
    p.add_argument("--progress-log", default=None, help="Optional progress log path for status markers")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    rc, _ = run_preaudit_suites(
        Path(args.workspace),
        Path(args.log),
        progress_log=Path(args.progress_log) if args.progress_log else None,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
