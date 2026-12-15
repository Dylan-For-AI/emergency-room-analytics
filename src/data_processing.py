from pathlib import Path
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "healthcare_analytics_patient_flow_data.csv"
CLEAN = Path(__file__).resolve().parents[1] / "data" / "clean" / "er_clean.csv"

RENAME = {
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

def slot(h):
    if h < 6: return "night"
    if h < 12: return "morning"
    if h < 18: return "afternoon"
    return "evening"

def clean():
    df = pd.read_csv(RAW).rename(columns=RENAME)
    df["admission_datetime"] = df.apply(parse_dt, axis=1)
    if df["admission_datetime"].isna().any():
        raise ValueError(f"Dates non parsees : {df['admission_datetime'].isna().sum()}")
    df = df.drop(columns=["admission_date_raw", "admission_time_raw"])
    dt = df["admission_datetime"]
    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["day_of_week"] = dt.dt.day_name()
    df["hour"] = dt.dt.hour
    df["time_slot"] = df["hour"].apply(slot)
    df["is_weekend"] = df["day_of_week"].isin(["Saturday", "Sunday"])
    df["department"] = df["department"].fillna("None / General Practice")
    m = {"Y": True, "Yes": True, "true": True, "True": True, "N": False, "No": False, "false": False, "False": False}
    df["admitted"] = df["admitted"].map(lambda v: m.get(str(v).strip())).astype("boolean")
    df["has_satisfaction"] = df["satisfaction"].notna()
    cols = ["patient_id","admission_datetime","year","month","day_of_week","hour","time_slot","is_weekend","department","doctor_name","admitted","age","gender","race","wait_time","satisfaction","has_satisfaction"]
    df = df[cols]
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN, index=False)
    print("OK:", df.shape, "->", CLEAN)
    print(df["time_slot"].value_counts().to_dict())
    print(df["department"].value_counts().head(5).to_dict())

if __name__ == "__main__":
    clean()
