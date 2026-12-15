from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "healthcare_analytics_patient_flow_data.csv"
CLEAN_PATH = ROOT / "data" / "clean" / "er_clean.csv"

RENAME_MAP = {
    "Patient Id": "patient_id",
    "Patient Admission Date": "admission_date_raw",
    "Patient Admission Time": "admission_time_raw",
    "Merged": "doctor_name",
    "Patient Gender": "gender",
    "Patient Age": "age",
    "Patient Race": "race",
    "Department Referral": "department",
    "Patient Admission Flag": "admitted",
    "Patient Satisfaction Score": "satisfaction",
    "Patient Waittime": "wait_time",
}

def parse_dt(row):
    d = str(row["admission_date_raw"]).strip()
    t = str(row["admission_time_raw"]).strip()
    parts = d.split("/")
    if len(parts) != 3:
        return pd.NaT
    a, b, y = int(parts[0]), int(parts[1]), int(parts[2])
    if a > 12:
        day, month = a, b
    elif b > 12:
        month, day = a, b
    else:
        month, day = (a, b) if y == 2024 else (b, a)
    try:
        tp = pd.to_datetime(t, format="%I:%M:%S %p").time()
        return pd.Timestamp(year=y, month=month, day=day, hour=tp.hour, minute=tp.minute, second=tp.second)
    except Exception:
        return pd.NaT

def parse_admitted(v):
    s = str(v).strip().lower()
    if s in ("y", "yes", "true", "1"):
        return True
    if s in ("n", "no", "false", "0"):
        return False
    if "not" in s and ("admit" in s or "admission" in s):
        return False
    if "admit" in s or "admission" in s:
        return True
    return None

def slot(h):
    if h < 6:
        return "night"
    if h < 12:
        return "morning"
    if h < 18:
        return "afternoon"
    return "evening"

def main():
    df = pd.read_csv(RAW_PATH).rename(columns=RENAME_MAP)
    print("Raw admission flag values:", df["admitted"].astype(str).value_counts().head(10).to_dict())

    df["admission_datetime"] = df.apply(parse_dt, axis=1)
    if df["admission_datetime"].isna().any():
        raise ValueError(f"Datetime parsing failed: {int(df['admission_datetime'].isna().sum())} rows")

    df = df.drop(columns=["admission_date_raw", "admission_time_raw"])
    dt = df["admission_datetime"]
    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["day_of_week"] = dt.dt.day_name()
    df["hour"] = dt.dt.hour
    df["time_slot"] = df["hour"].apply(slot)
    df["is_weekend"] = df["day_of_week"].isin(["Saturday", "Sunday"])

    df["department"] = df["department"].fillna("No referral / Walk-in")
    df["admitted"] = df["admitted"].map(parse_admitted).astype("boolean")
    df["has_satisfaction"] = df["satisfaction"].notna()
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 17, 35, 55, 75, 120],
        labels=["0-17", "18-35", "36-55", "56-75", "76+"],
    ).astype(str)

    cols = [
        "patient_id", "admission_datetime", "year", "month", "day_of_week", "hour",
        "time_slot", "is_weekend", "department", "doctor_name", "admitted",
        "age", "age_group", "gender", "race", "wait_time", "satisfaction", "has_satisfaction",
    ]
    df = df[cols]
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)

    adm = df["admitted"].dropna()
    print("Cleaned:", df.shape, "->", CLEAN_PATH)
    print("Admitted values:", df["admitted"].value_counts(dropna=False).to_dict())
    print("Admission rate:", round(float(adm.mean()), 4) if len(adm) else None)
    print("Satisfaction coverage:", round(float(df["satisfaction"].notna().mean()), 4))
    print("Departments top 8:", df["department"].value_counts().head(8).to_dict())

if __name__ == "__main__":
    main()
