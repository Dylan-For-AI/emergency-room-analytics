# Emergency-Room-Pressure

**Emergency Room Analytics & AI feasibility audit** — a portfolio project built as an AI Engineer.

[![CI](https://github.com/Dylan-For-AI/emergency-room-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/Dylan-For-AI/emergency-room-analytics/actions/workflows/ci.yml)

**Live dashboard:** https://dylan-for-ai.github.io/emergency-room-analytics/

> **Synthetic dataset, illustrative only — not a clinical tool.** This project is about rigor: clean data, answer real business questions, audit feasibility honestly, ship a reproducible dashboard + API + tests.

---

## Why this project is different

- Starts from **5 operational questions**, not from a dataset.
- Treats data quality as a first-class finding: **73% satisfaction missing**, **60-minute wait cap**, **mixed US/EU date formats**, **~50/50 synthetic admission**, and **no arrival-time signal** for wait prediction.
- Reports an **honest negative result** for the AI layer instead of overfitting or faking a signal.
- Includes **5-fold stratified CV**, PR-AUC, Brier, calibration, permutation importance, logistic odds ratios, and a **fairness slice audit** (protected attributes excluded from features).
- Ships an **editorial dashboard** (`app/index.html` + `docs/index.html`) with filters, drill-down and an illustrative risk simulator.
- Ships a **Flask API** (`/health`, `/model`, `/predict`) + **Dockerfile** + **TestClient tests**.
- Engineering hygiene: pure Python/pandas/NumPy/Flask, **pytest**, **GitHub Actions CI**, clean Git history.

---

## Key findings

| Metric | Value |
|---|---|
| Visits | **9,216** |
| Observation window | **2023-04-01 → 2024-12-10** |
| Mean wait time | **35.3 min** (P90 **56.0 min**) |
| Visits hitting the 60-min cap | **2.0%** |
| Satisfaction survey coverage | **27.3%** |
| Spearman wait vs satisfaction | **ρ = -0.020** |
| Admission rate | **50.0%** (synthetic ~50/50 split) |
| Top departments | No referral / Walk-in (5400), General Practice (1840), Orthopedics (995), Physiotherapy (276), Cardiology (248), Neurology (193) |

---

## The 5 business questions

1. **Where and when** are the longest wait times concentrated (department × time slot)?
2. Does wait time degrade patient satisfaction — and above which threshold?
3. Which departments are **structurally overloaded** (high admission + high wait) vs punctually saturated?
4. Are there **predictable peaks** (day of week, hour) to anticipate in staffing?
5. Which **patient profiles** (age) experience longer waits — an equity check?

---

## AI / ML layer — honest negative result

**Primary target:** High wait risk (>= 45 min) at arrival · positive rate **32.0%**

**5-fold stratified CV:** ROC-AUC **0.5065 +/- 0.0086**, PR-AUC **0.3161**, Brier **0.2181**

**Bootstrap 95% CI for validation AUC (2,000 resamples):** [0.4825, 0.5384]
**Chance inside CI:** True
**Verdict:** NO SIGNAL — 0.50 is inside the 95% CI

**Narrative:** arrival-time features (age group, department, time slot, weekend) are **near chance** on this synthetic dataset. That is a data-generation limitation, not a tuning failure.

**What would make it useful:**
- queue length at arrival,
- triage acuity (ESI / vital signs),
- staffing & bay availability by hour,
- real timestamps & arrival mode.

**Implementation:** logistic regression in **pure NumPy (IRLS)** — no compiled ML libraries, runs under Windows Smart App Control. Protected attributes excluded from features, audited post-hoc.

![AI drivers](reports/figures/06_ai_drivers.png)
![Validation ROC and calibration](reports/figures/07_ai_roc_calibration.png)

---

## API (Flask)

    python -m pip install flask
    python -m src.api

Routes: `GET /health`, `GET /model`, `POST /predict`.

Docker:

    docker build -t er-pressure-api .
    docker run -p 8000:8000 er-pressure-api

---

## Data quality notes

- **Satisfaction ~73% missing** and **statistically independent** of wait time (Spearman ρ ≈ -0.020).
- **Wait time capped at 60 min** in the source data.
- **Mixed date formats** (US M/D/YYYY for 2024, EU D/M/YYYY for 2023) — parsed explicitly.
- **Admission flag** raw values `Admission` / `Not Admission` (~50/50) — mapped to boolean.
- **No referral (~59%)** is a legitimate care pathway (`No referral / Walk-in`).

---

## Project structure

    emergency-room-analytics/
      data/raw/
      data/clean/er_clean.csv
      notebooks/01_eda.ipynb
      src/
        data_processing.py
        train_model.py
        bootstrap_test.py
        build_dashboard.py
        write_readme.py
        api.py
      reports/
        kpi_summary.json
        model_summary.json
        bootstrap_report.json
        figures/01..07.png
      app/index.html
      docs/
        index.html
        video_script.md
        posts.md
        readme_template.md
      tests/
        test_pipeline.py
        test_api.py
      Dockerfile
      .github/workflows/ci.yml
      requirements.txt
      README.md

---

## Reproduce locally

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

    python -m src.data_processing
    python -m src.train_model
    python -m src.bootstrap_test
    python -m src.build_dashboard
    python -m pytest -q

For GitHub Pages: **Settings → Pages → main / docs**.

---

## Stack

Python 3.12 · pandas · NumPy · matplotlib · Flask · Chart.js · pytest · Docker · GitHub Actions · GitHub Pages

---

## Limitations

- Synthetic dataset; operational insights are illustrative, not clinical evidence.
- No causal inference; correlations are descriptive only.
- AI model is a transparent baseline; with AUC ~ 0.50 it is a **feasibility audit**, not a predictor.

---

## License

MIT
