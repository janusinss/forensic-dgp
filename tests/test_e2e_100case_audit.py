"""Offline unit tests for the E2E 100-case audit runner, Kaggle uploader, and notebook."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from contextlib import redirect_stdout

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
RUNNER_PATH = SCRIPTS_DIR / "run_e2e_100case_audit.py"
UPLOADER_PATH = SCRIPTS_DIR / "stage_kaggle_e2e_100case_audit.py"
NOTEBOOK_PATH = SCRIPTS_DIR / "kaggle_e2e_100case_audit_2xT4.ipynb"
COHORT_MANIFEST_PATH = REPO_ROOT / "outputs" / "e2e_100case_audit" / "cohort_100_manifest.json"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestAuditMetricsAndRatchet(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.runner = _load_module("run_e2e_100case_audit_test", RUNNER_PATH)

    def test_confusion_matrix_and_f1_math(self) -> None:
        records = [
            # 3 TP, 1 FN (masked=4; 1 vis_rejected)
            {"is_masked": True, "auto_detected_pixels": 500, "visibility_rejected": False, "mask_area_pct": 10.0, "face_roi_occlusion_pct": 25.0, "mask_review_required": True},
            {"is_masked": True, "auto_detected_pixels": 800, "visibility_rejected": True, "mask_area_pct": 20.0, "face_roi_occlusion_pct": 70.0, "mask_review_required": True},
            {"is_masked": True, "auto_detected_pixels": 400, "visibility_rejected": False, "mask_area_pct": 8.0, "face_roi_occlusion_pct": 20.0, "mask_review_required": True},
            {"is_masked": True, "auto_detected_pixels": 0, "visibility_rejected": False, "mask_area_pct": 0.0, "face_roi_occlusion_pct": 0.0, "mask_review_required": True},
            # 1 FP, 3 TN (unmasked=4; 0 vis_rejected)
            {"is_masked": False, "auto_detected_pixels": 300, "visibility_rejected": False, "mask_area_pct": 5.0, "face_roi_occlusion_pct": 12.0, "mask_review_required": True},
            {"is_masked": False, "auto_detected_pixels": 0, "visibility_rejected": False, "mask_area_pct": 0.0, "face_roi_occlusion_pct": 0.0, "mask_review_required": True},
            {"is_masked": False, "auto_detected_pixels": 0, "visibility_rejected": False, "mask_area_pct": 0.0, "face_roi_occlusion_pct": 0.0, "mask_review_required": True},
            {"is_masked": False, "auto_detected_pixels": 0, "visibility_rejected": False, "mask_area_pct": 0.0, "face_roi_occlusion_pct": 0.0, "mask_review_required": True},
        ]
        cm = self.runner.compute_confusion_matrix_metrics(records)
        self.assertEqual(cm["TP"], 3)
        self.assertEqual(cm["FN"], 1)
        self.assertEqual(cm["FP"], 1)
        self.assertEqual(cm["TN"], 3)
        self.assertAlmostEqual(cm["precision"], 0.75, places=6)
        self.assertAlmostEqual(cm["recall"], 0.75, places=6)
        self.assertAlmostEqual(cm["f1"], 0.75, places=6)
        self.assertAlmostEqual(cm["visibility_refusal_rate_masked"], 0.25, places=6)
        self.assertAlmostEqual(cm["visibility_refusal_rate_unmasked"], 0.0, places=6)
        self.assertTrue(cm["mask_review_required_all_true"])

    def test_outside_mask_gt_vs_s2b_invariant(self) -> None:
        gt_rgb = np.full((256, 256, 3), 200, dtype=np.uint8)
        s2_ref_rgb = np.full((256, 256, 3), 120, dtype=np.uint8)
        out_rgb = s2_ref_rgb.copy()
        mask_u8 = np.zeros((256, 256), dtype=np.uint8)
        mask_u8[100:160, 100:160] = 255

        orig_fiqa = self.runner._score_fiqa
        self.runner._score_fiqa = lambda _rgb: 0.5
        try:
            row = self.runner._evaluate_path_outputs(
                path_name="s2_raw_only",
                case={"case_id": "t01", "regime": "fine_pixelation", "is_masked": True, "is_clean_control": False},
                gt_rgb=gt_rgb,
                deg_rgb=s2_ref_rgb,
                out_rgb=out_rgb,
                s2_ref_rgb=s2_ref_rgb,
                mask_u8=mask_u8,
                s1_info=None,
                s2a_info={"auto_detected_pixels": int((mask_u8 > 0).sum()), "mask_review_required": True},
                s2b_info={"stage2b_ran": True, "outside_mask_changed_bytes": 0},
                gt_emb=None,
                deg_cos=None,
                arc_eval=None,
            )
        finally:
            self.runner._score_fiqa = orig_fiqa

        self.assertGreater(row["outside_mask_mae"], 0.0)
        self.assertEqual(row["outside_mask_changed_bytes"], 0)
        self.assertEqual(row["stage2b_outside_mask_changed_bytes"], 0)

    def test_seam_discontinuity_metric(self) -> None:
        empty_mask = np.zeros((64, 64), dtype=np.uint8)
        full_mask = np.full((64, 64), 255, dtype=np.uint8)
        uniform_img = np.full((64, 64, 3), 120, dtype=np.uint8)
        self.assertEqual(self.runner.compute_seam_discontinuity(uniform_img, empty_mask), 0.0)
        self.assertEqual(self.runner.compute_seam_discontinuity(uniform_img, full_mask), 0.0)

        step_mask = np.zeros((64, 64), dtype=np.uint8)
        step_mask[16:48, 16:48] = 255
        self.assertEqual(self.runner.compute_seam_discontinuity(uniform_img, step_mask), 0.0)

        jump_img = np.zeros((64, 64, 3), dtype=np.uint8)
        jump_img[16:48, 16:48] = 200
        seam = self.runner.compute_seam_discontinuity(jump_img, step_mask, ring_px=2)
        self.assertAlmostEqual(seam, 200.0, delta=0.5)

    def test_catastrophic_id_flip_logic(self) -> None:
        flip, reasons = self.runner.is_catastrophic_id_flip(0.50, 0.20)
        self.assertTrue(flip)
        self.assertIn("abs_flip", reasons)
        self.assertIn("rel_drop", reasons)

        flip2, reasons2 = self.runner.is_catastrophic_id_flip(0.80, 0.60)
        self.assertTrue(flip2)
        self.assertNotIn("abs_flip", reasons2)
        self.assertIn("rel_drop", reasons2)

        ok, reasons3 = self.runner.is_catastrophic_id_flip(0.60, 0.58)
        self.assertFalse(ok)
        self.assertEqual(reasons3, [])

    def test_monotonic_ratchet_gate(self) -> None:
        base = {
            "clean_control_mae": 0.0,
            "outside_mask_changed_bytes_max": 0,
            "mask_review_required_all_true": True,
            "catastrophic_id_flips": 1,
            "f1": 0.80,
            "unmasked_arcface_cos": 0.70,
            "unmasked_fiqa": 0.50,
            "unmasked_mae": 0.05,
            "masked_fiqa": 0.45,
            "masked_seam_discontinuity": 12.0,
        }

        # Strict improvement -> accept
        improved = dict(base, f1=0.86, masked_seam_discontinuity=9.5)
        res_ok = self.runner.evaluate_ratchet_gate(base, improved)
        self.assertTrue(res_ok["approved"])
        self.assertTrue(res_ok["strict_improvement"])

        # No improvement -> reject
        res_flat = self.runner.evaluate_ratchet_gate(base, dict(base))
        self.assertFalse(res_flat["approved"])

        # Clean-control MAE regression -> reject
        res_cc = self.runner.evaluate_ratchet_gate(base, dict(improved, clean_control_mae=0.001))
        self.assertFalse(res_cc["approved"])
        self.assertFalse(res_cc["checks"]["clean_control_mae_non_regressed"])

        # Outside-mask byte mutation -> reject
        res_out = self.runner.evaluate_ratchet_gate(base, dict(improved, outside_mask_changed_bytes_max=1))
        self.assertFalse(res_out["approved"])
        self.assertFalse(res_out["checks"]["outside_mask_bit_exact"])

        # New catastrophic ID flip -> reject
        res_flip = self.runner.evaluate_ratchet_gate(base, dict(improved, catastrophic_id_flips=2))
        self.assertFalse(res_flip["approved"])
        self.assertFalse(res_flip["checks"]["catastrophic_id_flips_non_regressed"])

        # F1 drop -> reject
        res_f1 = self.runner.evaluate_ratchet_gate(base, dict(base, unmasked_fiqa=0.55, f1=0.79))
        self.assertFalse(res_f1["approved"])
        self.assertFalse(res_f1["checks"]["stage2a_f1_non_regressed"])

        # Probe-true clean_control_v34_probe_true_mae takes precedence over clean_control_mae (H1)
        base_p = dict(base, clean_control_mae=0.05, clean_control_v34_probe_true_mae=0.0)
        cand_p_ok = dict(improved, clean_control_mae=0.05, clean_control_v34_probe_true_mae=0.0)
        cand_p_bad = dict(improved, clean_control_mae=0.01, clean_control_v34_probe_true_mae=0.002)
        self.assertTrue(self.runner.evaluate_ratchet_gate(base_p, cand_p_ok)["approved"])
        self.assertFalse(self.runner.evaluate_ratchet_gate(base_p, cand_p_bad)["approved"])

    def test_round_label_validation(self) -> None:
        for ok in ("r0", "r1", "r2", "smoke", "round_2-test"):
            self.assertEqual(self.runner._validate_round_label(ok), ok)
        import argparse
        for bad in ("../evil", "R0", "has space", "a" * 25):
            with self.assertRaises(argparse.ArgumentTypeError):
                self.runner._validate_round_label(bad)

    def test_load_cohort_cases_relpath_schema(self) -> None:
        if not COHORT_MANIFEST_PATH.is_file():
            self.skipTest(f"Cohort manifest not yet generated: {COHORT_MANIFEST_PATH}")
        _, cases = self.runner.load_cohort_cases(COHORT_MANIFEST_PATH, COHORT_MANIFEST_PATH.parent)
        self.assertEqual(len(cases), 100)
        cc = [c for c in cases if c["is_clean_control"]]
        self.assertEqual(len(cc), 10)
        probe_true = [c for c in cc if c["v34_is_clean_control_probe"]]
        self.assertEqual(len(probe_true), 5)
        regimes = {c["regime"] for c in cases}
        self.assertEqual(regimes, set(self.runner.EXPECTED_REGIMES_DEFAULT_ORDER))


class TestKaggleUploaderSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.uploader = _load_module("stage_kaggle_e2e_100case_audit_test", UPLOADER_PATH)

    def test_https_only_allowlist(self) -> None:
        parsed = self.uploader._require_https_url(
            "https://www.kaggle.com/api/v1/datasets/list",
            allowed_hosts=self.uploader.KAGGLE_ALLOWED_HOSTS,
        )
        self.assertEqual(parsed.scheme, "https")

        for bad_url in (
            "http://www.kaggle.com/api/v1/datasets/list",
            "https://user:pass@www.kaggle.com/api/v1/datasets/list",
            "https://localhost/api/v1/datasets/list",
            "https://127.0.0.1/api/v1/datasets/list",
            "https://10.0.0.1/api/v1/datasets/list",
            "https://evil.example.com/api/v1/datasets/list",
        ):
            with self.assertRaises(ValueError, msg=bad_url):
                self.uploader._require_https_url(bad_url, allowed_hosts=self.uploader.KAGGLE_ALLOWED_HOSTS)

    def test_secret_redaction(self) -> None:
        raw = "Authorization: Bearer KGAT_secret1234567890 key=mysecretvalue99"
        redacted = self.uploader.redact_secrets(raw, ("mysecretvalue99",))
        self.assertNotIn("KGAT_secret1234567890", redacted)
        self.assertNotIn("mysecretvalue99", redacted)
        self.assertIn("[REDACTED]", redacted)

    def test_no_batch_kernel_push_endpoint(self) -> None:
        src = UPLOADER_PATH.read_text(encoding="utf-8")
        self.assertNotIn("kernels/push", src)
        self.assertNotIn("os.link(", src)
        self.assertIn("_AllowlistedHttpsRedirectHandler", src)
        self.assertIn("UPLOAD_ALLOWED_HOSTS", src)
        self.assertIn("face_detection_yunet_2023mar.onnx", src)
        spec_names = {row[0] for row in self.uploader._weight_specs(REPO_ROOT)}
        self.assertIn("face_detection_yunet_2023mar.onnx", spec_names)
        self.assertEqual(len(spec_names), 15)

    def test_dry_run_code_plan(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = self.uploader.main(["--stage-code", "--round-label", "r0", "--dry-run"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["dry_run"])
        self.assertTrue(payload["code_plan"]["includes_run_script"])
        self.assertEqual(payload["code_plan"]["round_label"], "r0")


class TestKaggleNotebookContract(unittest.TestCase):
    def test_notebook_nbformat_and_invariants(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}")
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertEqual(nb.get("nbformat_minor"), 4)
        cells = nb.get("cells")
        self.assertIsInstance(cells, list)
        self.assertEqual(len(cells), 3)

        for idx, cell in enumerate(cells):
            self.assertEqual(cell.get("cell_type"), "code")
            src = "".join(cell.get("source", []))
            ast.parse(src, filename=f"{NOTEBOOK_PATH.name}#cell{idx}")

        cell_a = "".join(cells[0]["source"])
        cell_b = "".join(cells[1]["source"])
        cell_c = "".join(cells[2]["source"])
        combined = cell_a + "\n" + cell_b + "\n" + cell_c

        self.assertIn("shutil.copy2", cell_a)
        self.assertNotIn("os.symlink", combined)
        self.assertIn("ediffiqa_tiny_jun2024.onnx", cell_a)
        self.assertIn("face_detection_yunet_2023mar.onnx", cell_a)
        self.assertIn("integrated_app/implementation/assets/v34_precond_modules.npz", cell_a)
        self.assertIn("integrated_app/implementation/assets/filipino_codebook_prior_v1.npz", cell_a)
        self.assertIn("fastapi", cell_a)
        self.assertIn("python-multipart", cell_a)
        self.assertIn("psutil", cell_a)
        self.assertIn("from implementation import app as _app_smoke", cell_a)
        self.assertIn("raise FileNotFoundError", cell_a)
        self.assertNotIn("and not tp_dst.exists()", cell_a)
        self.assertIn("[str(WORKSPACE / 'integrated_app'), str(WORKSPACE)]", cell_a)
        self.assertIn("progress_audit.log", combined)
        self.assertIn("cell_error_audit.txt", combined)
        self.assertIn("run_kaggle_preaudit_tests.py", cell_b)
        self.assertIn("preaudit_tests_", cell_b)
        self.assertIn("CELL_B_PREAUDIT_COMPLETE", cell_b)
        self.assertIn("subprocess.Popen", cell_b)
        self.assertIn("subprocess.Popen", cell_c)
        self.assertIn("maxlen=200", cell_c)
        self.assertIn("CELL_B_AUDIT_COMPLETE", cell_c)
        self.assertIn("e2e_100case_audit_", cell_c)
        self.assertIn("receipt_", cell_c)
        self.assertIn("summary_", cell_c)
        self.assertNotIn("kernels/push", combined)

    def test_preaudit_runner_collects_all_failures_and_exits_nonzero(self) -> None:
        import tempfile

        preaudit_path = SCRIPTS_DIR / "run_kaggle_preaudit_tests.py"
        preaudit = _load_module("run_kaggle_preaudit_tests_test", preaudit_path)
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            (ws / "tests").mkdir(parents=True)
            (ws / "integrated_app" / "tests").mkdir(parents=True)
            (ws / "integrated_app" / "tests" / "__init__.py").write_text("", encoding="utf-8")
            (ws / "tests" / "test_pass.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertEqual(1, 1)\n",
                encoding="utf-8",
            )
            (ws / "integrated_app" / "tests" / "test_fail.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_bad(self): self.assertEqual(1, 2)\n",
                encoding="utf-8",
            )
            (ws / "integrated_app" / "tests" / "test_pass2.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_ok2(self): self.assertTrue(True)\n",
                encoding="utf-8",
            )
            log_p = Path(tmp) / "preaudit.log"
            prog_p = Path(tmp) / "progress.log"
            suites = (
                ("tests/test_pass.py", ".", ".", (".", "integrated_app")),
                ("integrated_app/tests/test_fail.py", "integrated_app", "integrated_app", ("integrated_app", ".")),
                ("integrated_app/tests/test_pass2.py", "integrated_app", "integrated_app", ("integrated_app", ".")),
            )
            rc, rows = preaudit.run_preaudit_suites(ws, log_p, progress_log=prog_p, suites=suites)
            self.assertEqual(rc, 1)
            self.assertEqual([r["status"] for r in rows], ["PASS", "FAIL", "PASS"])
            self.assertEqual(rows[1]["failures"], 1)
            log_txt = log_p.read_text(encoding="utf-8")
            self.assertIn("PREAUDIT_GATE_FAIL:1", log_txt)
            self.assertIn("[PREAUDIT] node=", log_txt)
            prog_txt = prog_p.read_text(encoding="utf-8")
            self.assertIn("PREAUDIT_SUITE_PASS:tests/test_pass.py", prog_txt)
            self.assertIn("PREAUDIT_SUITE_FAIL:integrated_app/tests/test_fail.py", prog_txt)
            self.assertIn("PREAUDIT_SUITE_PASS:integrated_app/tests/test_pass2.py", prog_txt)
            self.assertIn("PREAUDIT_GATE_FAIL:1", prog_txt)

    def test_code_plan_includes_preaudit_allowlist_and_excludes_review_zips(self) -> None:
        uploader = _load_module("stage_kaggle_e2e_100case_audit_allowlist_test", UPLOADER_PATH)
        entries = uploader._collect_code_repo_entries(REPO_ROOT)
        arcs = {arc for _, arc in entries}
        for req in uploader.PREAUDIT_REQUIRED_FILES:
            self.assertIn(req, arcs, msg=f"Missing required pre-audit file in code bundle: {req}")
        self.assertIn("outputs/pixelation_ablation_v1/cohort_manifest.json", arcs)
        self.assertIn("outputs/pixelation_ablation_v2/ablation_v2_receipt.json", arcs)
        self.assertFalse(any(arc.startswith("review files/") for arc in arcs))
        self.assertFalse(any(arc.endswith((".pth", ".onnx", ".npz")) for arc in arcs))


class TestCohortManifestIfPresent(unittest.TestCase):
    def test_cohort_manifest_contract(self) -> None:
        if not COHORT_MANIFEST_PATH.is_file():
            self.skipTest(f"Cohort manifest not yet generated: {COHORT_MANIFEST_PATH}")

        cohort_dir = COHORT_MANIFEST_PATH.parent
        data = json.loads(COHORT_MANIFEST_PATH.read_text(encoding="utf-8"))
        cases = data.get("cases") if isinstance(data, dict) else data
        self.assertIsInstance(cases, list)
        self.assertEqual(len(cases), 100)

        masked = [c for c in cases if bool(c.get("is_masked", c.get("masked", False)))]
        unmasked = [c for c in cases if not bool(c.get("is_masked", c.get("masked", False)))]
        self.assertEqual(len(masked), 50)
        self.assertEqual(len(unmasked), 50)

        by_regime: dict[str, int] = {}
        for c in cases:
            reg = str(c.get("regime") or c.get("stratum") or "")
            self.assertTrue(reg, f"Missing regime on case: {c}")
            by_regime[reg] = by_regime.get(reg, 0) + 1
        self.assertEqual(len(by_regime), 10)
        for reg, count in by_regime.items():
            self.assertEqual(count, 10, f"Regime {reg!r} has {count} cases, expected 10")

        # Zero leakage overlap with detector_supported_review_v3
        leak_manifest = REPO_ROOT / "dataset" / "detector_supported_review_v3" / "manifest.json"
        if leak_manifest.is_file():
            lm = json.loads(leak_manifest.read_text(encoding="utf-8"))
            banned_shas = {
                str(r.get("source_sha256", "")).lower()
                for r in lm.get("supported_records", [])
                if r.get("source_sha256")
            }
            for c in cases:
                ssha = str(c.get("source_sha256", "")).lower()
                if ssha:
                    self.assertNotIn(ssha, banned_shas, f"Leakage SHA overlap in {c.get('case_id')}")

        # Exact clean_control SHA-256 equality (gt == degraded)
        cc_cases = [
            c for c in cases
            if bool(c.get("is_clean_control", c.get("clean_control", False)))
            or str(c.get("regime", "")).lower() == "clean_control"
        ]
        self.assertGreater(len(cc_cases), 0)
        for c in cc_cases:
            deg_rel = c.get("degraded_relpath") or c.get("degraded_path") or c.get("input_path")
            gt_rel = c.get("gt_clean_relpath") or c.get("gt_clean_path") or c.get("gt_path")
            self.assertTrue(deg_rel and gt_rel, f"Missing relpath fields on clean_control: {c.get('case_id')}")
            deg_p = cohort_dir / str(deg_rel)
            gt_p = cohort_dir / str(gt_rel)
            self.assertTrue(deg_p.is_file(), f"Missing clean_control degraded PNG: {deg_p}")
            self.assertTrue(gt_p.is_file(), f"Missing clean_control gt_clean PNG: {gt_p}")
            self.assertEqual(_sha256_file(deg_p), _sha256_file(gt_p), f"clean_control mismatch: {c.get('case_id')}")


class TestPhase4Round1Regressions(unittest.TestCase):
    """Targeted regression tests for retained Phase 4 Round 1 fixes and hardened ratchet gates."""

    @classmethod
    def setUpClass(cls) -> None:
        integrated_dir = str(REPO_ROOT / "integrated_app")
        if integrated_dir not in sys.path:
            sys.path.insert(0, integrated_dir)
        cls.audit_dir = REPO_ROOT / "outputs" / "e2e_100case_audit"
        cls.degraded_dir = cls.audit_dir / "degraded"
        cls.runner = _load_module("run_e2e_100case_audit_reg", RUNNER_PATH)

    @staticmethod
    def _load_rgb256(path: Path) -> np.ndarray:
        from PIL import Image

        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if rgb.shape[:2] != (256, 256):
            import cv2

            rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
        return rgb

    @staticmethod
    def _make_synthetic_portrait(seed: int = 11) -> np.ndarray:
        import cv2

        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[:256, :256]
        img = np.full((256, 256, 3), (42, 48, 56), dtype=np.float32)
        face = ((xx - 128.0) / 68.0) ** 2 + ((yy - 132.0) / 86.0) ** 2 <= 1.0
        shading = 1.0 - 0.25 * (((xx - 118.0) / 72.0) ** 2 + ((yy - 116.0) / 96.0) ** 2)
        skin = np.stack([208.0 * shading, 162.0 * shading, 136.0 * shading], axis=-1)
        img[face] = skin[face]
        # Rich facial structure so block interiors are genuinely non-flat (brows, eyes, nose, lips)
        cv2.ellipse(img, (98, 106), (14, 7), 0, 0, 360, (240, 236, 232), -1)
        cv2.ellipse(img, (158, 106), (14, 7), 0, 0, 360, (240, 236, 232), -1)
        cv2.circle(img, (98, 106), 5, (32, 26, 22), -1)
        cv2.circle(img, (158, 106), 5, (32, 26, 22), -1)
        cv2.line(img, (80, 90), (114, 88), (48, 36, 28), 4)
        cv2.line(img, (142, 88), (176, 90), (48, 36, 28), 4)
        cv2.line(img, (128, 112), (124, 152), (138, 100, 82), 3)
        cv2.ellipse(img, (128, 178), (22, 8), 0, 0, 360, (168, 86, 86), -1)
        img += rng.normal(0.0, 2.5, size=img.shape).astype(np.float32)
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)

    @staticmethod
    def _pixelate_flat(rgb: np.ndarray, period: int) -> np.ndarray:
        import cv2

        h, w = rgb.shape[:2]
        small = cv2.resize(rgb, (max(1, w // period), max(1, h // period)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    @staticmethod
    def _jpeg_roundtrip(rgb: np.ndarray, quality: int) -> np.ndarray:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=int(quality), subsampling=2)
        buf.seek(0)
        with Image.open(buf) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    def test_fix1a_estimate_pixelation_grid_rejects_24px_jpeg_harmonic(self) -> None:
        from implementation import runtime

        base = self._make_synthetic_portrait(17)
        for mosaic_p in (4, 6):
            comp = self._jpeg_roundtrip(self._pixelate_flat(base, mosaic_p), quality=20)
            est = runtime.estimate_pixelation_grid(comp)
            self.assertTrue(
                (not est["high_confidence"]) or float(est["period_eff"]) <= 10.0,
                msg=f"Unexpected coarse harmonic lock for P={mosaic_p}+JPEG Q20: {est}",
            )

        u17_path = self.degraded_dir / "u17_compound_jpeg_mosaic.png"
        if u17_path.is_file():
            u17_rgb = self._load_rgb256(u17_path)
            est_u17 = runtime.estimate_pixelation_grid(u17_rgb)
            self.assertTrue(
                (not est_u17["high_confidence"]) or float(est_u17["period_eff"]) <= 10.0,
                msg=f"u17_compound_jpeg_mosaic locked onto coarse harmonic: {est_u17}",
            )

        # Genuine flat coarse mosaics P=12 and P=16 remain confidently detected.
        for flat_p in (12, 16):
            flat_rgb = self._pixelate_flat(base, flat_p)
            est_flat = runtime.estimate_pixelation_grid(flat_rgb)
            self.assertTrue(est_flat["high_confidence"], msg=f"Lost flat P={flat_p}: {est_flat}")
            self.assertAlmostEqual(float(est_flat["period_eff"]), float(flat_p), delta=1.5)

    def test_ratchet_gate_rejects_masked_seam_and_cos_regression(self) -> None:
        base = {
            "clean_control_v34_probe_true_mae": 0.0,
            "outside_mask_changed_bytes_max": 0,
            "mask_review_required_all_true": True,
            "catastrophic_id_flips": 8,
            "f1": 0.9245,
            "unmasked_arcface_cos": 0.6527,
            "unmasked_fiqa": 0.5297,
            "unmasked_mae": 0.0919,
            "masked_fiqa": 0.4727,
            "masked_seam_discontinuity": 18.10,
            "masked_arcface_cos": 0.4136,
        }
        # Masked seam jump (18.10 -> 25.11) must fail closed even when F1 and unmasked Cos improve.
        cand_seam_bad = dict(base, f1=0.9333, unmasked_arcface_cos=0.6589, masked_seam_discontinuity=25.11)
        res_seam = self.runner.evaluate_ratchet_gate(base, cand_seam_bad)
        self.assertFalse(res_seam["approved"])
        self.assertFalse(res_seam["checks"]["masked_seam_non_regressed"])
        self.assertTrue(any("masked_seam_discontinuity" in r for r in res_seam["reasons"]))

        # Masked ArcFace Cos drop (0.4136 -> 0.3953) must fail closed even when F1 and unmasked Cos improve.
        cand_cos_bad = dict(base, f1=0.9333, unmasked_arcface_cos=0.6589, masked_arcface_cos=0.3953)
        res_cos = self.runner.evaluate_ratchet_gate(base, cand_cos_bad)
        self.assertFalse(res_cos["approved"])
        self.assertFalse(res_cos["checks"]["masked_arcface_non_regressed"])
        self.assertTrue(any("masked_arcface_cos" in r for r in res_cos["reasons"]))

        # Within tolerances with strict F1 + unmasked Cos improvement -> approved.
        cand_ok = dict(
            base,
            f1=0.9423,
            unmasked_arcface_cos=0.6662,
            masked_seam_discontinuity=18.40,
            masked_arcface_cos=0.4100,
        )
        res_ok = self.runner.evaluate_ratchet_gate(base, cand_ok)
        self.assertTrue(res_ok["approved"])
        self.assertTrue(res_ok["checks"]["masked_seam_non_regressed"])
        self.assertTrue(res_ok["checks"]["masked_arcface_non_regressed"])

    def test_cast_dehaze_v341_exposure_047_and_negative_045(self) -> None:
        from implementation import cast_dehaze as cd

        yy, xx = np.mgrid[:47, :42]
        crop = np.clip(22.0 + 0.35 * yy + 0.25 * xx, 8.0, 58.0).astype(np.uint8)
        rgb = np.stack([crop, np.clip(crop.astype(np.int16) - 2, 0, 255).astype(np.uint8), crop], axis=-1)

        hit = cd.detect_low_light_glare(rgb, v34_probe={"exposure": 0.4765, "p_clean": 0.0})
        self.assertIsNotNone(hit, "Expected tiny dark crop detection at exposure=0.4765, p_clean=0.0")
        self.assertIsInstance(hit, dict)

        miss = cd.detect_low_light_glare(rgb, v34_probe={"exposure": 0.45, "p_clean": 0.0})
        self.assertIsNone(miss, "Expected None at exposure=0.45, p_clean=0.0 on 47x42 tiny crop")

    def test_runtime_v341_multihead_clean_noop_condition(self) -> None:
        from implementation import runtime

        # Multi-head clean control accepted
        self.assertTrue(
            runtime.is_implicit_clean_noop_metrics(0.54, 0.02, 0.008, 0.98)
        )
        # Degraded sample rejected
        self.assertFalse(
            runtime.is_implicit_clean_noop_metrics(0.54, 0.50, 0.35, 0.98)
        )
        # Legacy single-head clean threshold still accepted
        self.assertTrue(
            runtime.is_implicit_clean_noop_metrics(0.85, 0.15, 0.10, 0.50)
        )

    def test_cuda_adapter_and_runtime_share_implicit_clean_noop_helper(self) -> None:
        from implementation import runtime

        # Positive cases: legacy single-head + V3.4.1 multi-head
        self.assertTrue(runtime.is_implicit_clean_noop_metrics(0.82, 0.20))
        self.assertTrue(runtime.is_implicit_clean_noop_metrics(0.6672, 0.0427, 0.015, 0.980))
        # Negative cases: boundary misses + non-finite inputs
        self.assertFalse(runtime.is_implicit_clean_noop_metrics(0.81, 0.20, 0.05, 0.95))
        self.assertFalse(runtime.is_implicit_clean_noop_metrics(0.20, 0.12, 0.021, 0.98))
        self.assertFalse(runtime.is_implicit_clean_noop_metrics(0.20, 0.12, 0.01, 0.974))
        self.assertFalse(runtime.is_implicit_clean_noop_metrics(0.19, 0.10, 0.01, 0.99))
        for bad in (float("nan"), float("inf"), float("-inf")):
            self.assertFalse(runtime.is_implicit_clean_noop_metrics(bad, 0.01, 0.01, 0.99))
            self.assertFalse(runtime.is_implicit_clean_noop_metrics(0.95, bad, 0.01, 0.99))
            self.assertFalse(runtime.is_implicit_clean_noop_metrics(0.50, 0.05, bad, 0.99))
            self.assertFalse(runtime.is_implicit_clean_noop_metrics(0.50, 0.05, 0.01, bad))

        # AST parity check: both runtime.py and run_e2e_100case_audit.py invoke is_implicit_clean_noop_metrics
        def _count_helper_calls(py_path: Path) -> int:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            count = 0
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = node.func
                    if (
                        (isinstance(func, ast.Name) and func.id == "is_implicit_clean_noop_metrics")
                        or (isinstance(func, ast.Attribute) and func.attr == "is_implicit_clean_noop_metrics")
                    ):
                        count += 1
            return count

        runtime_path = REPO_ROOT / "integrated_app" / "implementation" / "runtime.py"
        self.assertGreaterEqual(_count_helper_calls(runtime_path), 1, "runtime.py must call is_implicit_clean_noop_metrics")
        self.assertGreaterEqual(_count_helper_calls(RUNNER_PATH), 1, "run_e2e_100case_audit.py must call is_implicit_clean_noop_metrics")

    def test_ratchet_gate_fails_closed_on_candidate_none_or_nan(self) -> None:
        base = {
            "clean_control_v34_probe_true_mae": 0.0,
            "outside_mask_changed_bytes_max": 0,
            "mask_review_required_all_true": True,
            "catastrophic_id_flips": 8,
            "f1": 0.9245,
            "unmasked_arcface_cos": 0.6527,
            "unmasked_fiqa": 0.5297,
            "unmasked_mae": 0.0919,
            "masked_fiqa": 0.4727,
            "masked_seam_discontinuity": 18.10,
            "masked_arcface_cos": 0.4136,
        }
        field_to_check = (
            ("unmasked_arcface_cos", "unmasked_arcface_non_regressed"),
            ("unmasked_fiqa", "unmasked_fiqa_non_regressed"),
            ("masked_seam_discontinuity", "masked_seam_non_regressed"),
            ("masked_arcface_cos", "masked_arcface_non_regressed"),
        )
        for field, check_key in field_to_check:
            for bad_val in (None, float("nan"), float("inf")):
                cand = dict(base, f1=0.9423)
                cand[field] = bad_val
                res = self.runner.evaluate_ratchet_gate(base, cand)
                self.assertFalse(res["approved"], msg=f"Expected fail-closed for {field}={bad_val!r}")
                self.assertFalse(res["checks"][check_key], msg=f"Expected {check_key}=False for {field}={bad_val!r}")

        # Baseline None skips optional Stage-2 checks cleanly (s1_auto_only compatibility).
        s1_base = dict(base, f1=0.80, masked_seam_discontinuity=None, masked_arcface_cos=None)
        s1_cand = dict(s1_base, unmasked_arcface_cos=0.6662)
        res_s1 = self.runner.evaluate_ratchet_gate(s1_base, s1_cand)
        self.assertTrue(res_s1["approved"])
        self.assertTrue(res_s1["checks"]["masked_seam_non_regressed"])
        self.assertTrue(res_s1["checks"]["masked_arcface_non_regressed"])

    def test_fix3a_glare_cand_zero_fp_on_cheek_highlight_both_eyes_visible(self) -> None:
        import cv2
        from implementation import automatic_covering as ac

        rgb = np.full((256, 256, 3), (204, 160, 136), dtype=np.uint8)
        # Bright low-chroma specular highlight on cheek below visible eye (NOT eyewear/lens glare).
        cv2.ellipse(rgb, (100, 122), (10, 8), 0, 0, 360, (254, 254, 254), -1)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        observed = np.ones((256, 256), dtype=bool)
        bface = ac._INNER_FACE.copy()
        seg = np.zeros((256, 256), dtype=np.int64)
        seg[bface] = 1
        seg[96:110, 82:108] = 4
        seg[96:110, 148:174] = 5
        bprob = np.zeros((19, 256, 256), dtype=np.float32)
        for cls in (0, 1, 4, 5):
            bprob[cls] = (seg == cls).astype(np.float32) * 0.95
        px = np.full((256, 256), 0.92, dtype=np.float32)
        skin = bface.copy()
        skin[114:130, 90:110] = False  # force glare_cand to see highlight patch

        _, glare_fp = ac._detect_eyewear_and_glare(
            lab, skin, observed, l_ref=170.0, seg=seg, px=px, both_eyes_visible=True, bprob=bprob, bface=bface, split_glare=True
        )
        self.assertEqual(int(glare_fp.sum()), 0)

        # Positive control: when seg==6 glasses support exists at the glare patch, keep detecting it.
        seg_g = seg.copy()
        seg_g[114:130, 90:110] = 6
        bprob_g = bprob.copy()
        bprob_g[6, 114:130, 90:110] = 0.90
        _, glare_tp = ac._detect_eyewear_and_glare(
            lab, skin, observed, l_ref=170.0, seg=seg_g, px=px, both_eyes_visible=True, bprob=bprob_g, bface=bface, split_glare=True
        )
        self.assertGreater(int(glare_tp.sum()), 0)

        # Real audit artifact u50_clean_control must yield 0 px (mock ONNX outputs for instant unit test).
        u50_path = self.degraded_dir / "u50_clean_control.png"
        if u50_path.is_file():
            from unittest.mock import patch

            u50_rgb = self._load_rgb256(u50_path)
            zp = np.zeros((256, 256), dtype=np.float32)
            zb = np.zeros((256, 256), dtype=np.uint8)
            lab_u50 = cv2.cvtColor(u50_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            ycrcb_u50 = cv2.cvtColor(u50_rgb, cv2.COLOR_RGB2YCrCb).astype(np.int16)
            skin_u50 = ac._skin_mask(lab_u50, ycrcb_u50)
            seg_u50 = np.zeros((256, 256), dtype=np.int64)
            seg_u50[skin_u50 & ac._INNER_FACE] = 1
            seg_u50[96:110, 82:108] = 4
            seg_u50[96:110, 148:174] = 5
            seg_u50[120:155, 118:138] = 10
            seg_u50[170:186, 108:148] = 12
            bprob_u50 = np.zeros((19, 256, 256), dtype=np.float32)
            for cls in (0, 1, 4, 5, 10, 12):
                bprob_u50[cls] = (seg_u50 == cls).astype(np.float32) * 0.95
            px_u50 = np.full((256, 256), 0.92, dtype=np.float32)
            pts_u50 = np.zeros((106, 2), dtype=np.float32)
            th = np.linspace(0.0, np.pi, 33)
            pts_u50[0:33, 0] = 128.0 - 70.0 * np.cos(th)
            pts_u50[0:33, 1] = 124.0 + 96.0 * np.sin(th)
            pts_u50[33:43, 0] = np.linspace(78.0, 114.0, 10)
            pts_u50[33:43, 1] = 88.0
            pts_u50[43:52, 0] = np.linspace(142.0, 178.0, 9)
            pts_u50[43:52, 1] = 88.0
            pts_u50[52:, 0] = 128.0
            pts_u50[52:, 1] = 140.0
            with patch.object(ac, "_run_onnx_models", return_value=(bprob_u50, px_u50)), \
                 patch.object(ac, "_run_landmarks_106", return_value=pts_u50):
                mask_u50, meta_u50 = ac.detect_face_covering(u50_rgb, zp, zb, observed)
            self.assertEqual(int((mask_u50 > 0).sum()), 0, msg=f"u50_clean_control FP: {meta_u50}")

    def test_fix3b_face_roi_containment_drops_exterior_wall_spill_preserves_half_face_sheet(self) -> None:
        from unittest.mock import patch
        from implementation import automatic_covering as ac

        # 1) Intact visible face with half_face_asym candidate into empty exterior wall must be vetoed.
        seg_intact = np.zeros((256, 256), dtype=np.int64)
        seg_intact[ac._INNER_FACE] = 1
        seg_intact[96:110, 82:108] = 4
        seg_intact[96:110, 148:174] = 5
        bprob_intact = np.zeros((19, 256, 256), dtype=np.float32)
        for cls in (0, 1, 4, 5):
            bprob_intact[cls] = (seg_intact == cls).astype(np.float32) * 0.95
        px_intact = np.full((256, 256), 0.90, dtype=np.float32)
        px_intact[:, 195:] = 0.05  # exterior wall right of face
        pts106 = np.zeros((106, 2), dtype=np.float32)
        pts106[0:33, 0] = np.linspace(62.0, 192.0, 33)
        pts106[0:33, 1] = 128.0 + 72.0 * np.sin(np.linspace(0.0, np.pi, 33))
        pts106[33:43, 0] = np.linspace(78.0, 114.0, 10)
        pts106[33:43, 1] = 88.0
        pts106[43:52, 0] = np.linspace(142.0, 178.0, 9)
        pts106[43:52, 1] = 88.0
        pts106[52:, 0] = 128.0
        pts106[52:, 1] = 140.0
        left_eye = seg_intact == 4
        right_eye = seg_intact == 5
        nose_mask = np.zeros((256, 256), dtype=bool)
        nose_mask[115:155, 118:138] = True
        half_asym, _, _, _, _ = ac._build_symmetric_face_hull(
            pts106,
            ac._INNER_FACE,
            seg_intact,
            px_intact,
            left_eye,
            right_eye,
            True,
            False,
            nose_mask,
            np.ones((256, 256), dtype=bool),
        )
        self.assertFalse(half_asym, "Intact 106-pt visible face must veto half_face_asym exterior wall mirror")

        # 2) Real exterior wall spill check on u04/u12/u16 if present (mock ONNX outputs for instant unit test).
        observed = np.ones((256, 256), dtype=bool)
        zp = np.zeros((256, 256), dtype=np.float32)
        zb = np.zeros((256, 256), dtype=np.uint8)
        import cv2
        for fname in ("u04_fine_pixelation.png", "u12_coarse_pixelation.png", "u16_compound_jpeg_mosaic.png"):
            p = self.degraded_dir / fname
            if not p.is_file():
                continue
            rgb = self._load_rgb256(p)
            with patch.object(ac, "_run_onnx_models", return_value=(bprob_intact, px_intact)), \
                 patch.object(ac, "_run_landmarks_106", return_value=pts106):
                mask, meta = ac.detect_face_covering(rgb, zp, zb, observed)
                if int((mask > 0).sum()) >= 400:
                    pts = ac._run_landmarks_106(rgb)
                    if pts is not None:
                        roi = ac.face_hull_from_106(pts, dilate_px=0, forehead_lift=0.20)
                        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
                        for idx in range(1, n_cc):
                            area = int(st[idx, cv2.CC_STAT_AREA])
                            if area >= 400:
                                frac = float(((lbl == idx) & roi).sum()) / float(area)
                                self.assertGreaterEqual(frac, 0.15, msg=f"Exterior spill survived on {fname}: area={area}, frac={frac:.3f}, meta={meta}")

        # 3) Genuine half-face white paper sheet remains detected with in_face_roi_frac >= 0.45.
        face1_path = REPO_ROOT / "test_images" / "face 1 - default.jpg"
        if face1_path.is_file():
            paper = self._load_rgb256(face1_path)
            paper[:, :128] = (242, 242, 240)
            pts_paper = np.zeros((106, 2), dtype=np.float32)
            th_p = np.linspace(0.0, np.pi, 33)
            pts_paper[0:33, 0] = 128.0 - 70.0 * np.cos(th_p)
            pts_paper[0:33, 1] = 124.0 + 96.0 * np.sin(th_p)
            pts_paper[33:43, 0] = np.linspace(78.0, 114.0, 10)
            pts_paper[33:43, 1] = 88.0
            pts_paper[43:52, 0] = np.linspace(142.0, 178.0, 9)
            pts_paper[43:52, 1] = 88.0
            pts_paper[52:, 0] = 128.0
            pts_paper[52:, 1] = 140.0
            seg_paper = np.zeros((256, 256), dtype=np.int64)
            seg_paper[ac._INNER_FACE] = 1
            seg_paper[96:110, 148:174] = 5
            seg_paper[115:155, 128:138] = 10
            seg_paper[:, :128] = 0
            bprob_paper = np.zeros((19, 256, 256), dtype=np.float32)
            for cls in (0, 1, 5, 10):
                bprob_paper[cls] = (seg_paper == cls).astype(np.float32) * 0.95
            px_paper = np.full((256, 256), 0.90, dtype=np.float32)
            px_paper[:, :128] = 0.08
            with patch.object(ac, "_run_onnx_models", return_value=(bprob_paper, px_paper)), \
                 patch.object(ac, "_run_landmarks_106", return_value=pts_paper):
                mask_p, _ = ac.detect_face_covering(paper, zp, zb, observed)
                self.assertGreater(int((mask_p > 0).sum()), 1500)
                pts_p = ac._run_landmarks_106(paper)
                if pts_p is not None:
                    roi_p = ac.face_hull_from_106(pts_p, dilate_px=0, forehead_lift=0.20)
                    in_roi = float(((mask_p > 0) & roi_p).sum()) / float(max(1, int((mask_p > 0).sum())))
                    self.assertGreaterEqual(in_roi, 0.45)


if __name__ == "__main__":
    unittest.main()
