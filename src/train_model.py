from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "clean" / "er_clean.csv"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["age_group", "department", "time_slot", "is_weekend"]

def to_bool(v):
    s = str(v).strip().lower()
    if s in ("true", "1", "yes", "y"):
        return True
    if s in ("false", "0", "no", "n"):
        return False
    return None

df = pd.read_csv(CLEAN_PATH, parse_dates=["admission_datetime"])
df["admitted_bool"] = df["admitted"].map(to_bool)
for c in FEATURES:
    df[c] = df[c].fillna("unknown").astype(str)
df["is_weekend"] = df["is_weekend"].astype(str)

def build_design(sub, categories):
    cols = []
    names = []
    for feat in FEATURES:
        for lvl in categories[feat]:
            cols.append((sub[feat].values == lvl).astype(float))
            names.append(f"{feat}={lvl}")
    X = np.column_stack(cols) if cols else np.zeros((len(sub), 0))
    X = np.column_stack([np.ones(len(sub)), X])
    return X, ["intercept"] + names

def sigmoid(z):
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out

def fit_logreg(X, y, l2=1e-3, max_iter=40, tol=1e-7):
    n, p = X.shape
    w = np.zeros(p)
    reg = np.eye(p) * l2
    reg[0, 0] = 0.0
    for _ in range(max_iter):
        z = X @ w
        prob = sigmoid(z)
        W = prob * (1.0 - prob) + 1e-9
        grad = X.T @ (y - prob) - reg @ w
        H = (X.T * W) @ X + reg
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        w_new = w + step
        if np.max(np.abs(w_new - w)) < tol:
            w = w_new
            break
        w = w_new
    return w

def roc_auc_score(y, p):
    order = np.argsort(-p)
    y_sorted = y[order]
    p_sorted = p[order]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.empty(len(p), dtype=float)
    i = 0
    while i < len(p):
        j = i + 1
        while j < len(p) and p_sorted[j] == p_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = ranks[y_sorted == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

def average_precision_score(y, p):
    order = np.argsort(-p)
    y_sorted = y[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    prec = tps / np.maximum(tps + fps, 1)
    rec = tps / max(1, int((y == 1).sum()))
    ap = 0.0
    prev_rec = 0.0
    for i in range(len(p)):
        if y_sorted[i] == 1:
            ap += (rec[i] - prev_rec) * prec[i]
            prev_rec = rec[i]
    return float(ap)

def brier_score_loss(y, p):
    return float(np.mean((p - y) ** 2))

def roc_curve_points(y, p):
    thresholds = np.unique(np.quantile(p, np.linspace(0, 1, 60)))
    fprs, tprs = [], []
    pos = max(1, int((y == 1).sum()))
    neg = max(1, int((y == 0).sum()))
    for t in thresholds:
        pred = p >= t
        fprs.append(float((pred & (y == 0)).sum() / neg))
        tprs.append(float((pred & (y == 1)).sum() / pos))
    return fprs, tprs

def calibration_points(y, p, n_bins=6):
    order = np.argsort(p)
    chunks = np.array_split(order, n_bins)
    pts = []
    for ch in chunks:
        if len(ch) == 0:
            continue
        pts.append((float(p[ch].mean()), float(y[ch].mean())))
    return pts

def stratified_folds(y, n_splits=5, seed=42):
    rng = np.random.default_rng(seed)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    rng.shuffle(idx_pos)
    rng.shuffle(idx_neg)
    pos_folds = np.array_split(idx_pos, n_splits)
    neg_folds = np.array_split(idx_neg, n_splits)
    folds = []
    all_idx = np.arange(len(y))
    for k in range(n_splits):
        val_idx = np.concatenate([pos_folds[k], neg_folds[k]])
        train_idx = np.setdiff1d(all_idx, val_idx)
        folds.append((train_idx, val_idx))
    return folds

df["high_wait"] = (df["wait_time"] >= 45).astype(int)

candidates = {}
if df["admitted_bool"].dropna().nunique() == 2:
    candidates["admission_risk"] = ("admitted_bool", "Hospital admission risk at triage")
candidates["high_wait_risk"] = ("high_wait", "High wait risk (>= 45 min) at arrival")

results = {}
for key, (target_col, label) in candidates.items():
    sub = df[df[target_col].notna()].copy()
    y = sub[target_col].astype(int).values
    if len(np.unique(y)) < 2:
        continue
    categories = {f: sorted(sub[f].unique().tolist()) for f in FEATURES}
    X, names = build_design(sub, categories)

    folds = stratified_folds(y, 5, 42)
    cv_auc, cv_pr, cv_brier = [], [], []
    for tr, va in folds:
        w = fit_logreg(X[tr], y[tr])
        p_va = sigmoid(X[va] @ w)
        cv_auc.append(roc_auc_score(y[va], p_va))
        cv_pr.append(average_precision_score(y[va], p_va))
        cv_brier.append(brier_score_loss(y[va], p_va))

    rng = np.random.default_rng(42)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    rng.shuffle(idx_pos)
    rng.shuffle(idx_neg)
    n_val_pos = max(1, int(0.2 * len(idx_pos)))
    n_val_neg = max(1, int(0.2 * len(idx_neg)))
    val_idx = np.concatenate([idx_pos[:n_val_pos], idx_neg[:n_val_neg]])
    tr_idx = np.setdiff1d(np.arange(len(y)), val_idx)
    w = fit_logreg(X[tr_idx], y[tr_idx])
    p_va = sigmoid(X[val_idx] @ w)

    val_roc = roc_auc_score(y[val_idx], p_va)
    val_pr = average_precision_score(y[val_idx], p_va)
    val_brier = brier_score_loss(y[val_idx], p_va)
    fprs, tprs = roc_curve_points(y[val_idx], p_va)
    cal = calibration_points(y[val_idx], p_va, 6)

    # permutation importance
    perm_imp = {}
    base_auc = val_roc
    X_val = X[val_idx].copy()
    for j, feat in enumerate(FEATURES):
        cols = [i for i, n in enumerate(names) if n.startswith(feat + "=")]
        drops = []
        for _ in range(8):
            X_perm = X_val.copy()
            for c in cols:
                X_perm[:, c] = np.random.permutation(X_perm[:, c])
            p_perm = sigmoid(X_perm @ w)
            drops.append(base_auc - roc_auc_score(y[val_idx], p_perm))
        perm_imp[feat] = (float(np.mean(drops)), float(np.std(drops)))

    results[key] = {
        "target_col": target_col,
        "label": label,
        "positive_rate": float(y.mean()),
        "categories": categories,
        "X": X, "y": y, "names": names, "w": w,
        "cv_roc_auc_mean": float(np.mean(cv_auc)),
        "cv_roc_auc_std": float(np.std(cv_auc)),
        "cv_pr_auc_mean": float(np.mean(cv_pr)),
        "cv_pr_auc_std": float(np.std(cv_pr)),
        "cv_brier_mean": float(np.mean(cv_brier)),
        "val_roc_auc": float(val_roc),
        "val_pr_auc": float(val_pr),
        "val_brier": float(val_brier),
        "fpr": fprs, "tpr": tprs,
        "cal": cal,
        "perm": perm_imp,
        "val_idx": val_idx,
        "p_va": p_va,
        "sub": sub,
    }

primary_key = max(results.keys(), key=lambda k: results[k]["cv_roc_auc_mean"])
prim = results[primary_key]
sub = prim["sub"]
X = prim["X"]
y = prim["y"]
w = prim["w"]
names = prim["names"]
categories = prim["categories"]

weights = {f: {} for f in FEATURES}
drivers = []
for name, coef in zip(names[1:], w[1:]):
    if "=" not in name:
        continue
    feat, level = name.split("=", 1)
    c = float(coef)
    weights.setdefault(feat, {})[level] = round(c, 6)
    drivers.append({
        "feature": feat,
        "level": level,
        "log_odds": round(c, 4),
        "odds_ratio": round(float(np.exp(c)), 4),
        "abs_log_odds": round(abs(c), 4),
    })
drivers.sort(key=lambda d: d["abs_log_odds"], reverse=True)
top_drivers = drivers[:12]

perm_importance = [
    {"feature": f, "importance_mean": round(prim["perm"][f][0], 4), "importance_std": round(prim["perm"][f][1], 4)}
    for f in FEATURES
]

# Fairness slice audit on validation split
val_idx = prim["val_idx"]
p_va = prim["p_va"]
y_va = y[val_idx]
val_df = sub.iloc[val_idx].copy()
val_df["_p"] = p_va
val_df["_y"] = y_va
fairness = {}
for slice_col in ["gender", "race", "age_group"]:
    groups = []
    for g, gdf in val_df.groupby(slice_col):
        if len(gdf) < 20:
            continue
        pred = gdf["_p"].values
        true = gdf["_y"].values
        sel = float((pred >= 0.5).mean())
        pos_mask = true == 1
        recall = float((pred[pos_mask] >= 0.5).mean()) if pos_mask.sum() > 0 else None
        groups.append({
            "group": str(g),
            "n": int(len(gdf)),
            "mean_pred": round(float(pred.mean()), 4),
            "selection_rate": round(sel, 4),
            "actual_positive_rate": round(float(true.mean()), 4),
            "recall": round(recall, 4) if recall is not None else None,
        })
    groups.sort(key=lambda x: x["n"], reverse=True)
    if len(groups) >= 2:
        sels = [g["selection_rate"] for g in groups]
        recs = [g["recall"] for g in groups if g["recall"] is not None]
        fairness[slice_col] = {
            "groups": groups,
            "selection_rate_gap": round(max(sels) - min(sels), 4),
            "recall_gap": round(max(recs) - min(recs), 4) if len(recs) >= 2 else None,
        }
    else:
        fairness[slice_col] = {"groups": groups, "selection_rate_gap": None, "recall_gap": None}

# Figures 06/07
plt.rcParams.update({
    "figure.facecolor": "#F4F1EA",
    "axes.facecolor": "#FBFAF6",
    "axes.edgecolor": "#DDD8CC",
    "axes.labelcolor": "#1A1F1C",
    "axes.titlecolor": "#1A1F1C",
    "text.color": "#1A1F1C",
    "xtick.color": "#6B7268",
    "ytick.color": "#6B7268",
    "grid.color": "#E7E2D6",
    "font.size": 10,
})

fig, ax = plt.subplots(figsize=(10, 6))
top_plot = top_drivers[:10][::-1]
ax.barh(range(len(top_plot)), [d["log_odds"] for d in top_plot],
        color=["#C8452D" if d["log_odds"] > 0 else "#1F6F5C" for d in top_plot], height=0.62)
ax.set_yticks(range(len(top_plot)))
ax.set_yticklabels([f"{d['feature']} · {d['level']}" for d in top_plot])
ax.axvline(0, color="#1A1F1C", linewidth=1)
ax.set_xlabel("Log-odds coefficient (positive = higher risk)")
ax.set_title(f"AI drivers — {prim['label']} (CV ROC-AUC = {prim['cv_roc_auc_mean']:.2f})")
ax.grid(axis="x", alpha=0.7)
fig.tight_layout()
fig.savefig(FIG_DIR / "06_ai_drivers.png", dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].plot(prim["fpr"], prim["tpr"], color="#1F6F5C", linewidth=2.2, label=f"AUC = {prim['val_roc_auc']:.3f}")
axes[0].plot([0, 1], [0, 1], "--", color="#8C9A93", linewidth=1)
axes[0].set_title("Validation ROC curve")
axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
axes[0].legend(frameon=False); axes[0].grid(alpha=0.7)

cal = prim["cal"]
axes[1].plot([c[0] for c in cal], [c[1] for c in cal], marker="o", color="#C8452D", linewidth=2)
axes[1].plot([0, 1], [0, 1], "--", color="#8C9A93", linewidth=1)
axes[1].set_title(f"Calibration (Brier = {prim['val_brier']:.3f})")
axes[1].set_xlabel("Mean predicted probability"); axes[1].set_ylabel("Fraction of positives")
axes[1].grid(alpha=0.7)
fig.tight_layout()
fig.savefig(FIG_DIR / "07_ai_roc_calibration.png", dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)

# save validation predictions for downstream statistics
summary_validation = {
    "y_true": [int(v) for v in y[val_idx].tolist()],
    "y_prob": [round(float(v), 6) for v in p_va.tolist()],
}

# save validation predictions for downstream statistics
summary_validation = {
    "y_true": [int(v) for v in y[val_idx].tolist()],
    "y_prob": [round(float(v), 6) for v in p_va.tolist()],
}

summary = {
    "primary_target": primary_key,
    "target_label": prim["label"],
    "positive_rate": round(float(prim["positive_rate"]), 4),
    "candidates": {
        k: {
            "label": v["label"],
            "cv_roc_auc_mean": round(v["cv_roc_auc_mean"], 4),
            "cv_roc_auc_std": round(v["cv_roc_auc_std"], 4),
            "cv_pr_auc_mean": round(v["cv_pr_auc_mean"], 4),
            "cv_brier_mean": round(v["cv_brier_mean"], 4),
            "val_roc_auc": round(v["val_roc_auc"], 4),
            "val_pr_auc": round(v["val_pr_auc"], 4),
            "val_brier": round(v["val_brier"], 4),
        }
        for k, v in results.items()
    },
    "metrics": {
        "cv_roc_auc_mean": round(prim["cv_roc_auc_mean"], 4),
        "cv_roc_auc_std": round(prim["cv_roc_auc_std"], 4),
        "cv_pr_auc_mean": round(prim["cv_pr_auc_mean"], 4),
        "cv_pr_auc_std": round(prim["cv_pr_auc_std"], 4),
        "cv_brier_mean": round(prim["cv_brier_mean"], 4),
        "val_roc_auc": round(prim["val_roc_auc"], 4),
        "val_pr_auc": round(prim["val_pr_auc"], 4),
        "val_brier": round(prim["val_brier"], 4),
        "baseline_roc_auc": 0.5,
    },
    "features": FEATURES,
    "intercept": round(float(w[0]), 6),
    "weights": weights,
    "top_drivers": top_drivers,
    "permutation_importance": perm_importance,
    "roc_curve": {
        "fpr": [round(float(x), 4) for x in prim["fpr"]],
        "tpr": [round(float(x), 4) for x in prim["tpr"]],
    },
    "calibration": [{"pred": round(float(a), 4), "true": round(float(b), 4)} for a, b in cal],
    "fairness": fairness,
    "caveats": [
        "Synthetic dataset; satisfaction has 73% missing and is statistically independent of wait time (Spearman rho ~ -0.02).",
        "Protected attributes (race, gender) are excluded from model features to avoid disparate impact; audited post-hoc by slice.",
        "Wait times are capped at 60 minutes in the source data.",
        "Model is a pure NumPy logistic regression (IRLS) to avoid Windows Smart App Control DLL blocks on compiled ML libraries.",
    ],
}
summary["validation_predictions"] = summary_validation
summary["validation_predictions"] = summary_validation
(REPORT_DIR / "model_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print("Primary target:", primary_key, "—", prim["label"])
print("Positive rate:", round(float(prim["positive_rate"]), 4))
print("CV ROC-AUC:", round(prim["cv_roc_auc_mean"], 4), "+/-", round(prim["cv_roc_auc_std"], 4))
print("CV PR-AUC:", round(prim["cv_pr_auc_mean"], 4), "| Brier:", round(prim["cv_brier_mean"], 4))
print("Saved model_summary.json and figures 06/07.")
