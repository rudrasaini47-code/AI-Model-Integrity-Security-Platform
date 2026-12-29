"""Low-level visual-statistic distribution-shift screening."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.stats import ks_2samp
from .dataset_integrity import IMAGE_EXTS
from .utils import write_json

def _features(path):
    im = Image.open(path).convert("RGB").resize((128, 128))
    a = np.asarray(im, dtype=np.float32) / 255.0
    gray = .299*a[...,0] + .587*a[...,1] + .114*a[...,2]
    return [float(gray.mean()), float(gray.std()), float(a.mean()), float(a.std()),
            float(np.abs(np.diff(gray, axis=0)).mean()),
            float(np.abs(np.diff(gray, axis=1)).mean())]

def _folder(folder):
    paths = sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    good, feats, bad = [], [], []
    for p in paths:
        try:
            feats.append(_features(p))
            good.append(p)
        except (OSError, SyntaxError, ValueError) as exc:
            bad.append({"path": str(p), "reason": str(exc)})
    if not good:
        raise ValueError(f"No readable images found in {folder}")
    return good, np.asarray(feats, dtype=np.float64), bad

def assess_shift(reference_dir, incoming_dir, output_path, alpha=0.01):
    rp, ref, rbad = _folder(reference_dir)
    ip, inc, ibad = _folder(incoming_dir)
    names = ["brightness_mean", "brightness_std", "rgb_mean", "rgb_std",
             "vertical_edge_mean", "horizontal_edge_mean"]
    comparisons = []
    for i, name in enumerate(names):
        stat, p = ks_2samp(ref[:, i], inc[:, i], alternative="two-sided", method="auto")
        comparisons.append({
            "feature": name, "reference_mean": float(ref[:, i].mean()),
            "incoming_mean": float(inc[:, i].mean()), "ks_statistic": float(stat),
            "p_value": float(p), "significant_at_alpha": bool(p < alpha)
        })
    significant = sum(x["significant_at_alpha"] for x in comparisons)
    result = {
        "module": "distribution_shift",
        "status": "SHIFT_DETECTED" if significant >= 2 else "NO_MATERIAL_SHIFT_DETECTED",
        "risk_score": significant / len(names),
        "risk_score_interpretation": "Fraction of tested visual-statistic features with significant differences; not attack probability.",
        "reference_image_count": len(rp), "incoming_image_count": len(ip),
        "alpha": alpha, "feature_comparisons": comparisons,
        "limitations": [
            "Uses low-level image statistics, not semantic embeddings.",
            "A detected shift may result from terrain, season, sensor, illumination or compression.",
            "A shift is not evidence of malicious manipulation.",
            "Calibrate on representative benign shifts and held-out data."
        ]
    }
    write_json(output_path, result)
    return result
