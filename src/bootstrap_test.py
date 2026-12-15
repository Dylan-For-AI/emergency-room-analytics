"""Bootstrap 95% CI for validation ROC-AUC."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "reports" / "model_summary.json"
OUT = ROOT / "reports" / "bootstrap_report.json"


def roc_auc(y, p):
    order = np.argsort(-p)
    y = y[order]
    p = p[order]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.empty(len(p), dtype=float)
    i = 0
    while i < len(p):
        j = i + 1
        while j < len(p) and p[j] == p[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    sum_pos = ranks[y == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    m = json.loads(SUMMARY.read_text(encoding="utf-8"))
    if "validation_predictions" not in m:
        raise RuntimeError("validation_predictions missing — rerun src.train_model first")
    y = np.array(m["validation_predictions"]["y_true"], dtype=int)
    p = np.array(m["validation_predictions"]["y_prob"], dtype=float)
    n = len(y)
    point = roc_auc(y, p)
    rng = np.random.default_rng(42)
    aucs = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        aucs.append(roc_auc(y[idx], p[idx]))
    aucs = np.array(aucs)
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    inside = bool(lo <= 0.5 <= hi)
    report = {
        "n_validation": n,
        "auc_point": round(point, 4),
        "n_bootstrap": 2000,
        "auc_ci95_low": round(float(lo), 4),
        "auc_ci95_high": round(float(hi), 4),
        "chance_inside_ci": inside,
        "verdict": "NO SIGNAL — 0.50 is inside the 95% CI" if inside else "Signal distinguishable from chance at 95% confidence",
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
