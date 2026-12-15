# Emergency Room Analytics

Exploratory analysis and dashboard of emergency room patient flow
to identify bottlenecks, satisfaction drivers, and operational
recommendations for hospital managers.

## Business context

Emergency departments face growing wait times (20–40 minutes on
average), which directly impacts patient satisfaction and care quality.
This project builds an analytics application that helps hospital
managers visualize **where and when** congestion happens, and
**what to do about it**.

## Business questions

1. **Where and when** are the longest wait times concentrated?
   (department × hour)
2. Does wait time degrade patient satisfaction — and **above which
   threshold**?
3. Which departments are **structurally overloaded** (high admission
   rate), as opposed to punctually saturated?
4. Are there **predictable peaks** (day of week, season) to anticipate
   in staff planning?
5. Which **patient profiles** (age, referral) experience longer waits
   — an equity check.

## Dataset

- **Name**: `healthcare_analytics_patient_flow_data`
- **Source**: Kaggle — <https://www.kaggle.com/datasets/hassanjameelahmed/healthcare-analytics-patient-flow-data>
- **License**: CC0: Public Domain
- **Downloaded on**: 2026-12-15
- **Rows**: 9 216
- **Columns**: 11
- **Period covered**: <e.g. Sept 2023 – Dec 2024, to confirm in analysis>

### Columns

| Column | Type | Meaning |
|---|---|---|
| `Patient Id` | str | Unique patient identifier |
| `Patient Admission Date` | str | Admission date (YYYY-MM-DD) |
| `Patient Admission Time` | str | Admission time (HH:MM:SS) |
| `Merged` | str | Combined date + time |
| `Patient Gender` | str | M / F |
| `Patient Age` | int | Age in years (1–79) |
| `Patient Race` | str | Self-reported race |
| `Department Referral` | str | Referred department (or NaN) |
| `Patient Admission Flag` | str | Whether the patient was admitted |
| `Patient Satisfaction Score` | float | 0–10 (NaN if not surveyed) |
| `Patient Waittime` | int | Minutes waited before being seen |

### Data quality notes

- **`Patient Satisfaction Score` is 73% missing** (6 699 / 9 216).
  → Will be treated as a **sub-sample** analysis: any satisfaction
  metric is computed only on the 2 517 answered surveys, and the
  coverage rate is reported alongside.
- **`Department Referral` is 59% missing** (5 400 / 9 216).
  → Missing values are **not dropped**; they will be mapped to
  `"None / General Practice"` as a legitimate category.
- **`Patient Admission Date` and `Patient Admission Time` are strings**,
  → Will be parsed and merged into a single `datetime` column;
  the existing `Merged` column will be cross-checked against it.
- **`Patient Waittime` ranges from 10 to 60 minutes**, mean 35.3.
  → No out-of-range values; the mass at 60 min will be investigated
  (possible saturation cap).
- **`Patient Age` ranges from 1 to 79**, mean 39.9.
  → No aberrant values.

## Project structure
