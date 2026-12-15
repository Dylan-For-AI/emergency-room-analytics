from pathlib import Path
import json
import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def test_clean_data():
    df = pd.read_csv(ROOT / "data" / "clean" / "er_clean.csv", parse_dates=["admission_datetime"])
    assert len(df) > 9000
    assert df["admission_datetime"].notna().all()
    assert df["wait_time"].between(10, 60).all()
    assert 0.20 <= df["satisfaction"].notna().mean() <= 0.35
    assert df["department"].notna().all()
    assert set(df["time_slot"].unique()) <= {"night", "morning", "afternoon", "evening"}
    adm = df["admitted"].astype(str).str.lower()
    assert adm.isin(["true", "false"]).mean() > 0.95

def test_model_artifacts():
    p = ROOT / "reports" / "model_summary.json"
    assert p.exists()
    m = json.loads(p.read_text(encoding="utf-8"))
    assert 0.4 <= m["metrics"]["cv_roc_auc_mean"] <= 1.0
    assert len(m["weights"]) >= 3
    assert len(m["roc_curve"]["fpr"]) == len(m["roc_curve"]["tpr"])
    assert len(m["top_drivers"]) > 0
    assert (ROOT / "reports" / "figures" / "06_ai_drivers.png").exists()
    assert (ROOT / "reports" / "figures" / "07_ai_roc_calibration.png").exists()

def test_risk_simulator_logic():
    m = json.loads((ROOT / "reports" / "model_summary.json").read_text(encoding="utf-8"))
    weights = m["weights"]
    intercept = m["intercept"]
    def predict(profile):
        logit = intercept
        for feat, val in profile.items():
            logit += weights.get(feat, {}).get(str(val), 0.0)
        return 1.0 / (1.0 + math.exp(-logit))
    p1 = predict({"age_group": "76+", "time_slot": "evening", "is_weekend": "True"})
    p2 = predict({"age_group": "0-17", "time_slot": "morning", "is_weekend": "False"})
    assert 0.0 <= p1 <= 1.0
    assert 0.0 <= p2 <= 1.0
