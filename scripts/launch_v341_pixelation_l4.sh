#!/usr/bin/env bash
set -euo pipefail

# V3.4.1 Pixelation-Aware Preconditioner Training & Promotion Gate Launcher (L4 VM)
# Warm-starts from production v34_precond_modules.npz with frozen codeformer.pth.
# Never promotes unverified checkpoints; final step runs fail-closed gate_v341_candidate.py.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_DIR="${DATA_DIR:-dataset/ffhq512}"
MANIFESTS_DIR="${MANIFESTS_DIR:-manifests}"
DEV_MANIFEST="${DEV_MANIFEST:-outputs/codeformer_restoration_v3_eval/dev_syn_240/manifest.json}"
NATIVE_CCTV_DIR="${NATIVE_CCTV_DIR:-}"

CODEFORMER_PATH="${CODEFORMER_PATH:-integrated_app/models/implementation/codeformer.pth}"
WARM_INIT_NPZ="${WARM_INIT_NPZ:-integrated_app/models/implementation/v34_precond_modules.npz}"
PERCEPTUAL_DIR="${PERCEPTUAL_DIR:-outputs/codeformer_perceptual_assets_v1}"
ARCFACE_ONNX="${ARCFACE_ONNX:-${HOME}/.insightface/models/buffalo_l/w600k_r50.onnx}"

OUT_ROOT="${OUT_ROOT:-outputs/codeformer_restoration_v341_pixelation}"
S2_OUT="${OUT_ROOT}/stage2v4_pix"
SOUP_OUT="${OUT_ROOT}/soup_v341"

BATCH_SIZE="${BATCH_SIZE:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
STAGE2_STEPS="${STAGE2_STEPS:-4500}"
WARMUP_STEPS="${WARMUP_STEPS:-200}"
EVAL_EVERY="${EVAL_EVERY:-500}"
SAVE_EVERY="${SAVE_EVERY:-250}"
MID_NPZ_EVERY="${MID_NPZ_EVERY:-1500}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED="${SEED:-42}"
W_BLOCK_CONS="${W_BLOCK_CONS:-0.25}"
W_ANTI_RING="${W_ANTI_RING:-0.15}"

EXPECTED_CODEFORMER_SHA256="${EXPECTED_CODEFORMER_SHA256:-1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7}"
EXPECTED_WARM_INIT_SHA256="${EXPECTED_WARM_INIT_SHA256:-65541ac31b50becafec3db34cca8936ab92c5958b0afd75244d85ecd0e0e88b1}"

PIX_CAND_JSON="${PIX_CAND_JSON:-${OUT_ROOT}/pixelation_candidate_receipt.json}"
PIX_BASE_JSON="${PIX_BASE_JSON:-outputs/pixelation_ablation_v2/ablation_v2_receipt.json}"
DEV_SYN_CAND_JSON="${DEV_SYN_CAND_JSON:-${OUT_ROOT}/dev_syn_candidate.json}"
DEV_SYN_BASE_JSON="${DEV_SYN_BASE_JSON:-${OUT_ROOT}/dev_syn_baseline.json}"
DEV_NATIVE_CAND_JSON="${DEV_NATIVE_CAND_JSON:-${OUT_ROOT}/dev_native_candidate.json}"
DEV_NATIVE_BASE_JSON="${DEV_NATIVE_BASE_JSON:-${OUT_ROOT}/dev_native_baseline.json}"
IDENTITY_FLIP_JSON="${IDENTITY_FLIP_JSON:-${OUT_ROOT}/identity_flip_guardrail.json}"

mkdir -p "${S2_OUT}" "${SOUP_OUT}"

verify_sha256() {
  local file_path="$1"
  local expected_sha="$2"
  local label="$3"
  if [[ ! -f "${file_path}" ]]; then
    echo "[PREFLIGHT FAIL] Missing ${label}: ${file_path}" >&2
    exit 1
  fi
  local actual_sha
  actual_sha="$(sha256sum "${file_path}" | awk '{print $1}')"
  if [[ "${actual_sha}" != "${expected_sha}" ]]; then
    echo "[PREFLIGHT FAIL] SHA-256 mismatch for ${label}: expected ${expected_sha}, got ${actual_sha}" >&2
    exit 1
  fi
  echo "[PREFLIGHT OK] ${label} sha256=${actual_sha}"
}

echo "=== V3.4.1 Pre-flight Checks ==="
command -v "${PYTHON_BIN}" >/dev/null 2>&1 || { echo "[PREFLIGHT FAIL] Python binary not found: ${PYTHON_BIN}" >&2; exit 1; }
command -v sha256sum >/dev/null 2>&1 || { echo "[PREFLIGHT FAIL] sha256sum not found" >&2; exit 1; }

verify_sha256 "${CODEFORMER_PATH}" "${EXPECTED_CODEFORMER_SHA256}" "frozen codeformer.pth"
verify_sha256 "${WARM_INIT_NPZ}" "${EXPECTED_WARM_INIT_SHA256}" "warm-init v34_precond_modules.npz"

if [[ ! -f "${DEV_MANIFEST}" ]]; then
  echo "[PREFLIGHT FAIL] Missing DEV manifest: ${DEV_MANIFEST}" >&2
  exit 1
fi
if [[ ! -d "${DATA_DIR}" ]]; then
  echo "[PREFLIGHT FAIL] Missing DATA_DIR: ${DATA_DIR}" >&2
  exit 1
fi

# Verify ZeroLeakageSplitGuard manifests fail-closed before launching GPU run
"${PYTHON_BIN}" - <<PY
from pathlib import Path
from research.codeformer_restoration_v3.datasets_v3 import ZeroLeakageSplitGuard
g = ZeroLeakageSplitGuard(workspace_root=Path("${REPO_ROOT}"), manifests_dir=Path("${MANIFESTS_DIR}"), strict_files=True)
print("[PREFLIGHT OK] ZeroLeakageSplitGuard loaded (strict_files=True)")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "[PREFLIGHT WARN] nvidia-smi not found; ensure CUDA GPU is available on L4 VM." >&2
fi

EXTRA_NATIVE_ARGS=()
if [[ -n "${NATIVE_CCTV_DIR}" ]]; then
  EXTRA_NATIVE_ARGS+=(--native-cctv-dir "${NATIVE_CCTV_DIR}")
fi

RESUME_ARGS=()
if [[ -f "${S2_OUT}/latest.pt" ]]; then
  echo "[STAGE 2v4] Resuming from ${S2_OUT}/latest.pt"
  RESUME_ARGS+=(--resume "${S2_OUT}/latest.pt")
fi

echo "=== Stage 2v4 (V3.4.1 Pixelation-Aware Fine-Tuning, frozen CodeFormer) ==="
"${PYTHON_BIN}" -m research.codeformer_restoration_v3.train_v3 \
  --stage 2v4 \
  --arch-variant v34 \
  --calibration v34 \
  --include-pixelation-regimes \
  --w-block-cons "${W_BLOCK_CONS}" \
  --w-anti-ring "${W_ANTI_RING}" \
  --init-from "${WARM_INIT_NPZ}" \
  --data-dir "${DATA_DIR}" \
  --manifests-dir "${MANIFESTS_DIR}" \
  --dev-manifest "${DEV_MANIFEST}" \
  --codeformer-path "${CODEFORMER_PATH}" \
  --perceptual-dir "${PERCEPTUAL_DIR}" \
  --arcface-onnx "${ARCFACE_ONNX}" \
  --out-dir "${S2_OUT}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --max-steps "${STAGE2_STEPS}" \
  --warmup-steps "${WARMUP_STEPS}" \
  --eval-every "${EVAL_EVERY}" \
  --save-every "${SAVE_EVERY}" \
  --mid-npz-every "${MID_NPZ_EVERY}" \
  --num-workers "${NUM_WORKERS}" \
  --seed "${SEED}" \
  --bf16 \
  --grad-checkpoint \
  "${EXTRA_NATIVE_ARGS[@]}" \
  "${RESUME_ARGS[@]}"

S2_BEST="${S2_OUT}/best_v3_modules_ema.npz"
if [[ ! -f "${S2_BEST}" ]]; then
  S2_BEST="${S2_OUT}/v3_modules_ema.npz"
fi
if [[ ! -f "${S2_BEST}" ]]; then
  echo "[ERROR] Expected Stage 2v4 EMA export not found in ${S2_OUT}" >&2
  exit 1
fi

echo "=== Stage Soup (Pareto Interpolation: Production v3.4 <-> Candidate V3.4.1) ==="
"${PYTHON_BIN}" -m research.codeformer_restoration_v3.train_v3 \
  --stage soup \
  --arch-variant v34 \
  --soup-s2 "${WARM_INIT_NPZ}" \
  --soup-s3 "${S2_BEST}" \
  --dev-manifest "${DEV_MANIFEST}" \
  --codeformer-path "${CODEFORMER_PATH}" \
  --perceptual-dir "${PERCEPTUAL_DIR}" \
  --arcface-onnx "${ARCFACE_ONNX}" \
  --out-dir "${SOUP_OUT}" \
  --seed "${SEED}" \
  "${EXTRA_NATIVE_ARGS[@]}"

CANDIDATE_NPZ="${SOUP_OUT}/v3_modules_ema.npz"
if [[ ! -f "${CANDIDATE_NPZ}" ]]; then
  echo "ERROR: Expected Pareto soup export not found: ${CANDIDATE_NPZ}" >&2
  exit 1
fi

echo "=== Fail-Closed Promotion Gate ==="
"${PYTHON_BIN}" scripts/gate_v341_candidate.py \
  --candidate-npz "${CANDIDATE_NPZ}" \
  --baseline-npz "${WARM_INIT_NPZ}" \
  --cohort-manifest outputs/pixelation_ablation_v1/cohort_manifest.json \
  --pixelation-candidate-json "${PIX_CAND_JSON}" \
  --pixelation-baseline-json "${PIX_BASE_JSON}" \
  --dev-syn-json "${DEV_SYN_CAND_JSON}" \
  --dev-syn-baseline-json "${DEV_SYN_BASE_JSON}" \
  --dev-native-json "${DEV_NATIVE_CAND_JSON}" \
  --dev-native-baseline-json "${DEV_NATIVE_BASE_JSON}" \
  --identity-flip-json "${IDENTITY_FLIP_JSON}" \
  --out-json "${OUT_ROOT}/gate_receipt.json"

echo "[DONE] V3.4.1 candidate passed fail-closed promotion gate: ${CANDIDATE_NPZ}"
