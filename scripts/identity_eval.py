"""Identity-preservation evaluation for restored faces.

Folder convention (matching file stems, any image extension):
    <root>/gt/        ground-truth high-quality faces
    <root>/degraded/  degraded inputs
    <root>/restored/  model outputs (may be repeated with --extra name=dir)

Reports, per condition (degraded, restored, ...) against gt:
  * mean ArcFace cosine (+ 95% bootstrap CI), paired delta vs degraded
  * rank-1 / rank-5 identification, gallery = all gt embeddings
  * verification TAR at fixed FAR (impostor pairs = different stems)
  * false-match rate: share of probes whose best gallery match is the WRONG
    identity with cosine above the genuine-pair operating threshold
  * optional PSNR / SSIM / LPIPS if scikit-image / lpips are installed

Assumes one image per identity unless --id-regex is given (regex group 1 =
identity, so several images of one person never count as impostors).

Usage:
    python scripts/identity_eval.py --root eval_set --out outputs/identity_eval
    python scripts/identity_eval.py --selftest
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def list_images(d):
    return {p.stem: p for p in sorted(Path(d).iterdir()) if p.suffix.lower() in EXTS}


class ArcFaceEmbedder:
    """InsightFace buffalo_l (same recognizer as models/identity_loss.py)."""

    def __init__(self, ctx_id=-1):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=ctx_id, det_size=(256, 256))

    def __call__(self, path):
        import cv2
        img = cv2.imread(str(path))
        if img is None:
            return None
        # Tiny crops: pad so the detector can fire; fall back to upscaling.
        for scale in (1, 2, 4):
            im = img if scale == 1 else cv2.resize(img, None, fx=scale, fy=scale,
                                                   interpolation=cv2.INTER_CUBIC)
            faces = self.app.get(cv2.copyMakeBorder(im, 40, 40, 40, 40, cv2.BORDER_REPLICATE))
            if faces:
                f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                e = f.normed_embedding
                return e / (np.linalg.norm(e) + 1e-9)
        return None  # no face detected: counted as a detection failure


def bootstrap_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"),) * 2
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def tar_at_far(genuine, impostor, far):
    if len(impostor) == 0 or len(genuine) == 0:
        return float("nan"), float("nan")
    thr = float(np.quantile(impostor, 1 - far))
    return float((np.asarray(genuine) > thr).mean()), thr


def identification(probes, gallery, ids, genuine_thr):
    """probes: (N,D) aligned with gallery rows by index; ids: identity label per row."""
    sims = probes @ gallery.T
    order = np.argsort(-sims, axis=1)
    ids = np.asarray(ids)
    r1 = np.mean([ids[order[i, 0]] == ids[i] for i in range(len(ids))])
    r5 = np.mean([ids[i] in ids[order[i, :5]] for i in range(len(ids))])
    top = order[:, 0]
    wrong = ids[top] != ids
    fmr = float(np.mean(wrong & (sims[np.arange(len(ids)), top] > genuine_thr)))
    return float(r1), float(r5), fmr


def evaluate(embs, ids, ref_key="gt", baseline="degraded", fars=(1e-1, 1e-2, 1e-3)):
    """embs: {condition: (N,D) array aligned with `ids`}; includes ref_key."""
    ref = embs[ref_key]
    ids = np.asarray(ids)
    same = ids[:, None] == ids[None, :]
    iu = np.triu_indices(len(ids), 1)
    # Impostor reference distribution: gt vs gt, different identity.
    gt_sims = ref @ ref.T
    impostor = gt_sims[iu][~same[iu]]
    out = {}
    base_cos = None
    for name, E in embs.items():
        if name == ref_key:
            continue
        cos = np.sum(E * ref, axis=1)
        res = {"n": int(len(cos)), "cosine_mean": float(cos.mean()),
               "cosine_ci95": bootstrap_ci(cos)}
        for far in fars:
            tar, thr = tar_at_far(cos, impostor, far)
            res[f"TAR@FAR={far:g}"] = tar
        _, thr = tar_at_far(cos, impostor, 1e-2)
        res["rank1"], res["rank5"], res["false_match_rate@FAR=1e-2"] = identification(
            E, ref, ids, thr)
        if name == baseline:
            base_cos = cos
        out[name] = (res, cos)
    final = {}
    for name, (res, cos) in out.items():
        if base_cos is not None and name != baseline:
            d = cos - base_cos
            res["delta_vs_" + baseline] = float(d.mean())
            res["delta_ci95"] = bootstrap_ci(d)
            res["frac_improved"] = float((d > 0).mean())
            res["frac_identity_worse"] = float((d < -0.05).mean())
        final[name] = res
    return final, {k: v[1] for k, v in out.items()}


def pixel_metrics(gt_path, other_path, lpips_fn=None):
    import cv2
    a, b = cv2.imread(str(gt_path)), cv2.imread(str(other_path))
    if a is None or b is None:
        return {}
    b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC)
    res = {}
    try:
        from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
        res["psnr"] = float(psnr(a, b))
        res["ssim"] = float(ssim(a, b, channel_axis=2))
    except ImportError:
        pass
    if lpips_fn is not None:
        import torch
        t = lambda x: torch.from_numpy(x[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
        with torch.no_grad():
            res["lpips"] = float(lpips_fn(t(a), t(b)).item())
    return res


def _spreadsheet_safe_str(val):
    if isinstance(val, str):
        stripped = val.lstrip(" \t\r\n")
        if (val and val[0] in ("=", "+", "-", "@", "\t", "\r")) or (
            stripped and stripped[0] in ("=", "+", "-", "@", "\t", "\r")
        ):
            return "'" + val
    return val


def run(args):
    root = Path(args.root)
    conds = {"gt": root / "gt", "degraded": root / "degraded", "restored": root / "restored"}
    for e in args.extra or []:
        k, v = e.split("=", 1)
        conds[k] = Path(v)
    files = {k: list_images(v) for k, v in conds.items()}
    stems = sorted(set.intersection(*[set(f) for f in files.values()]))
    if not stems:
        sys.exit("No matching file stems across all folders.")
    try:
        rx = re.compile(args.id_regex) if args.id_regex else None
    except re.error as exc:
        sys.exit(f"Invalid --id-regex pattern: {exc}")
    ids_all = [(rx.match(s).group(1) if rx and rx.match(s) else s) for s in stems]
    emb = ArcFaceEmbedder()
    raw = {k: [emb(files[k][s]) for s in stems] for k in conds}
    # Keep only samples where every condition detected a face; report the rest.
    ok = [i for i in range(len(stems)) if all(raw[k][i] is not None for k in conds)]
    det_fail = {k: int(sum(r is None for r in raw[k])) for k in conds}
    embs = {k: np.stack([raw[k][i] for i in ok]) for k in conds}
    ids = [ids_all[i] for i in ok]
    summary, cos = evaluate(embs, ids)
    lp = None
    try:
        import lpips
        lp = lpips.LPIPS(net="alex")
    except ImportError:
        pass
    for k in conds:
        if k == "gt":
            continue
        pm = [pixel_metrics(files["gt"][stems[i]], files[k][stems[i]], lp) for i in ok]
        for key in ("psnr", "ssim", "lpips"):
            vals = [p[key] for p in pm if key in p]
            if vals:
                summary[k][key] = float(np.mean(vals))
    report = {"n_total": len(stems), "n_evaluated": len(ok),
              "detection_failures": det_fail, "results": summary,
              "note": "Identity metrics support investigative use only; they do not "
                      "establish identification."}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "identity_eval.json").write_text(json.dumps(report, indent=2))
    with open(out / "per_image_cosine.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem"] + list(cos))
        for j, i in enumerate(ok):
            w.writerow([_spreadsheet_safe_str(stems[i])] + [f"{cos[k][j]:.4f}" for k in cos])
    print(json.dumps(report, indent=2))


def selftest():
    rng = np.random.default_rng(1)
    n, d = 200, 64
    gt = rng.normal(size=(n, d))
    gt /= np.linalg.norm(gt, axis=1, keepdims=True)

    def noisy(s):
        x = gt + rng.normal(scale=s, size=gt.shape)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    embs = {"gt": gt, "degraded": noisy(0.25), "restored": noisy(0.12)}
    res, _ = evaluate(embs, [f"id{i}" for i in range(n)])
    r, dg = res["restored"], res["degraded"]
    assert r["cosine_mean"] > dg["cosine_mean"], "restored should beat degraded"
    assert r["rank1"] >= dg["rank1"] and r["delta_vs_degraded"] > 0
    assert r["delta_ci95"][0] > 0
    print(json.dumps(res, indent=2))
    print("SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root")
    ap.add_argument("--out", default="outputs/identity_eval")
    ap.add_argument("--extra", nargs="*", help="extra conditions as name=dir (e.g. codeformer=dir)")
    ap.add_argument("--id-regex", help="regex whose group 1 is the identity of a filename stem")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.root:
        run(a)
    else:
        ap.error("--root or --selftest required")
