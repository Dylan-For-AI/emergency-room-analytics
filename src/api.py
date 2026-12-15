"""Minimal Flask API for the interpretable triage risk baseline."""
from pathlib import Path
import json
import math
from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "reports" / "model_summary.json"

app = Flask(__name__)


def _load_model():
    m = json.loads(SUMMARY.read_text(encoding="utf-8"))
    return {
        "intercept": float(m["intercept"]),
        "weights": m["weights"],
        "metrics": m["metrics"],
        "target": m["target_label"],
        "positive_rate": m["positive_rate"],
    }


MODEL = _load_model()


def _tier(p):
    if p < 0.25:
        return "Low"
    if p < 0.55:
        return "Moderate"
    return "High"


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/model")
def model_info():
    return jsonify({
        "target": MODEL["target"],
        "positive_rate": MODEL["positive_rate"],
        "intercept": MODEL["intercept"],
        "weights": MODEL["weights"],
        "metrics": MODEL["metrics"],
        "caveat": "Synthetic data. Near-chance AUC (~0.50). Illustrative only, never for clinical use.",
    })


@app.post("/predict")
def predict():
    body = request.get_json(force=True, silent=True) or {}
    required = ["age_group", "department", "time_slot", "is_weekend"]
    missing = [k for k in required if k not in body]
    if missing:
        return jsonify({"error": "missing fields: " + ", ".join(missing)}), 400

    logit = MODEL["intercept"]
    contribs = []
    for feat, val in body.items():
        if feat not in required:
            continue
        w = MODEL["weights"].get(feat, {}).get(str(val), 0.0)
        logit += w
        contribs.append({"feature": feat, "value": str(val), "log_odds": round(w, 4)})
    p = 1.0 / (1.0 + math.exp(-logit))
    contribs.sort(key=lambda c: abs(c["log_odds"]), reverse=True)

    return jsonify({
        "probability": round(p, 6),
        "tier": _tier(p),
        "contributions": contribs,
        "disclaimer": "Synthetic dataset, AUC ~ 0.50. Illustrative only.",
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
