from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "clean" / "er_clean.csv", parse_dates=["admission_datetime"])
model = json.loads((ROOT / "reports" / "model_summary.json").read_text(encoding="utf-8"))
boot_path = ROOT / "reports" / "bootstrap_report.json"
boot = json.loads(boot_path.read_text(encoding="utf-8")) if boot_path.exists() else {}

def to_bool(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    s = str(v).strip().lower()
    if s in ("true", "1", "yes", "y"):
        return True
    if s in ("false", "0", "no", "n"):
        return False
    return None

df["admitted_bool"] = df["admitted"].map(to_bool)
sat = df["satisfaction"].dropna()
adm = df["admitted_bool"].dropna()

wait_mean = float(df["wait_time"].mean())
wait_p90 = float(df["wait_time"].quantile(0.90))
cap60 = float((df["wait_time"] == 60).mean())
sat_cov = float(df["satisfaction"].notna().mean())
sat_corr = float(sat.corr(df.loc[df["satisfaction"].notna(), "wait_time"], method="spearman")) if len(sat) > 2 else 0.0
adm_rate = float(adm.mean()) if len(adm) else 0.0
top_dep = ", ".join([f"{d} ({n})" for d, n in df["department"].value_counts().head(6).items()])

m = model["metrics"]
subs = {
    "__VISITS__": f"{len(df):,}",
    "__DATE_MIN__": str(df["admission_datetime"].min().date()),
    "__DATE_MAX__": str(df["admission_datetime"].max().date()),
    "__WAIT_MEAN__": f"{wait_mean:.1f}",
    "__WAIT_P90__": f"{wait_p90:.1f}",
    "__CAP60__": f"{cap60:.1%}",
    "__SAT_COV__": f"{sat_cov:.1%}",
    "__SAT_CORR__": f"{sat_corr:.3f}",
    "__ADM_RATE__": f"{adm_rate:.1%}",
    "__TOP_DEPT__": top_dep,
    "__TARGET_LABEL__": model["target_label"],
    "__POS_RATE__": f"{model['positive_rate']:.1%}",
    "__CV_AUC__": f"{m['cv_roc_auc_mean']:.4f} +/- {m['cv_roc_auc_std']:.4f}",
    "__CV_PR__": f"{m['cv_pr_auc_mean']:.4f}",
    "__CV_BRIER__": f"{m['cv_brier_mean']:.4f}",
    "__CI_LOW__": f"{boot.get('auc_ci95_low', 0):.4f}" if boot else "n/a",
    "__CI_HIGH__": f"{boot.get('auc_ci95_high', 0):.4f}" if boot else "n/a",
    "__CHANCE_INSIDE__": str(boot.get("chance_inside_ci", "n/a")) if boot else "n/a",
    "__VERDICT__": boot.get("verdict", "run src.bootstrap_test first") if boot else "run src.bootstrap_test first",
}

tpl = (ROOT / "docs" / "readme_template.md").read_text(encoding="utf-8")
readme = tpl
for k, v in subs.items():
    readme = readme.replace(k, v)
(ROOT / "README.md").write_text(readme, encoding="utf-8")
print("README v2 generated from template.")
