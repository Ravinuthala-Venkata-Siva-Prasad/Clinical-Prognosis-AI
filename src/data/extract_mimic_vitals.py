from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ICU = ROOT / "data/raw/mimic-iv-demo/icu"
OUT = ROOT / "data/processed"

ITEMS = {
    220045: "heart_rate",
    220179: "systolic_bp",
    220180: "diastolic_bp",
    220181: "mean_bp",
    220210: "respiratory_rate",
    223762: "temperature_c",
    223761: "temperature_f",
    220277: "spo2",
}

def main():
    for name in ["icustays.csv.gz", "chartevents.csv.gz", "d_items.csv.gz"]:
        if not (ICU / name).exists():
            raise FileNotFoundError(f"Missing {ICU / name}")
    OUT.mkdir(parents=True, exist_ok=True)
    stays = pd.read_csv(ICU / "icustays.csv.gz")
    stays["intime"] = pd.to_datetime(stays["intime"])
    stay_times = stays[["subject_id", "hadm_id", "stay_id", "intime"]]

    chunks = []
    for i, chunk in enumerate(pd.read_csv(
        ICU / "chartevents.csv.gz", compression="gzip", chunksize=250_000
    ), start=1):
        print(f"Reading chart chunk {i}")
        chunk = chunk[chunk["itemid"].isin(ITEMS)].copy()
        if chunk.empty:
            continue
        chunk = chunk.merge(
            stay_times, on=["subject_id", "hadm_id", "stay_id"], how="inner"
        )
        if chunk.empty:
            continue
        chunk["charttime"] = pd.to_datetime(chunk["charttime"], errors="coerce")
        chunk["hour"] = (
            (chunk["charttime"] - chunk["intime"]).dt.total_seconds() // 3600
        )
        chunk = chunk[(chunk["hour"] >= 0) & (chunk["hour"] < 48)].copy()
        chunk["value"] = pd.to_numeric(chunk["valuenum"], errors="coerce")
        chunk = chunk.dropna(subset=["value", "hour"])
        chunk["variable"] = chunk["itemid"].map(ITEMS)
        chunks.append(chunk[[
            "subject_id", "hadm_id", "stay_id", "hour", "variable", "value"
        ]])
    if not chunks:
        raise RuntimeError("No selected numeric chart events found.")
    vitals = pd.concat(chunks, ignore_index=True)
    f = vitals["variable"].eq("temperature_f")
    vitals.loc[f, "value"] = (vitals.loc[f, "value"] - 32) * 5 / 9
    vitals.loc[f, "variable"] = "temperature_c"
    hourly = (
        vitals.groupby(
            ["subject_id", "hadm_id", "stay_id", "hour", "variable"]
        )["value"].median().unstack("variable").reset_index()
    )
    path = OUT / "mimic_hourly_vitals.csv"
    hourly.to_csv(path, index=False)
    print("Saved:", path)
    print("Rows:", len(hourly), "ICU stays:", hourly.stay_id.nunique())
    print("Observed non-null values:\n", hourly.notna().sum())

if __name__ == "__main__":
    main()
