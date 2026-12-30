from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HOSP = ROOT / "data/raw/mimic-iv-demo/hosp"
ICU = ROOT / "data/raw/mimic-iv-demo/icu"
PROC = ROOT / "data/processed"

FEATURES = [
    "heart_rate", "systolic_bp", "diastolic_bp", "mean_bp",
    "respiratory_rate", "spo2", "temperature_c"
]
SEQ_LEN = 24

def main():
    for p in [
        HOSP / "admissions.csv.gz", ICU / "icustays.csv.gz",
        PROC / "mimic_hourly_vitals.csv"
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Required input missing: {p}")

    stays = pd.read_csv(ICU / "icustays.csv.gz")
    admissions = pd.read_csv(HOSP / "admissions.csv.gz")
    vitals = pd.read_csv(PROC / "mimic_hourly_vitals.csv")

    stays["intime"] = pd.to_datetime(stays["intime"])
    admissions["dischtime"] = pd.to_datetime(admissions["dischtime"])
    admissions["deathtime"] = pd.to_datetime(admissions["deathtime"])
    stays = stays.sort_values("intime").drop_duplicates("hadm_id", keep="first")

    cohort = stays.merge(
        admissions[[
            "subject_id", "hadm_id", "dischtime", "deathtime",
            "hospital_expire_flag"
        ]],
        on=["subject_id", "hadm_id"], how="inner"
    )
    cohort["outcome_time"] = cohort["deathtime"].where(
        cohort["hospital_expire_flag"].eq(1), cohort["dischtime"]
    )
    cohort["followup_hours"] = (
        cohort["outcome_time"] - cohort["intime"]
    ).dt.total_seconds() / 3600
    cohort["event"] = cohort["hospital_expire_flag"].fillna(0).astype(int)
    cohort = cohort[
        cohort["followup_hours"].notna() & (cohort["followup_hours"] > SEQ_LEN)
    ].copy()
    # Landmark duration begins at hour 24, not ICU admission.
    cohort["duration_after_landmark_hours"] = cohort["followup_hours"] - SEQ_LEN

    merged = vitals.merge(
        cohort[[
            "subject_id", "hadm_id", "stay_id", "event",
            "duration_after_landmark_hours"
        ]],
        on=["subject_id", "hadm_id", "stay_id"], how="inner"
    )

    seqs, labels, meta = [], [], []
    for stay_id, g in merged.groupby("stay_id"):
        g = g[(g["hour"] >= 0) & (g["hour"] < SEQ_LEN)].sort_values("hour")
        if g.empty:
            continue
        frame = g.set_index("hour")[FEATURES].reindex(range(SEQ_LEN))
        mask = frame.isna().astype(np.float32)
        # Forward-fill only: no future-to-past leakage.
        frame = frame.ffill().fillna(0.0)
        seq = np.concatenate(
            [frame.to_numpy(np.float32), mask.to_numpy(np.float32)], axis=1
        )
        row = cohort.loc[cohort["stay_id"].eq(stay_id)].iloc[0]
        seqs.append(seq)
        labels.append({
            "event": int(row["event"]),
            "duration": float(row["duration_after_landmark_hours"])
        })
        meta.append({
            "stay_id": int(row["stay_id"]),
            "subject_id": int(row["subject_id"]),
            "hadm_id": int(row["hadm_id"]),
            "event": int(row["event"]),
            "duration_after_landmark_hours": float(row["duration_after_landmark_hours"])
        })

    if not seqs:
        raise RuntimeError("No eligible sequences were produced.")
    X = np.asarray(seqs, dtype=np.float32)
    y_event = np.asarray([x["event"] for x in labels], dtype=np.int64)
    y_duration = np.asarray([x["duration"] for x in labels], dtype=np.float32)
    PROC.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROC / "mimic_lstm_landmark.npz",
                        X=X, event=y_event, duration=y_duration)
    pd.DataFrame(meta).to_csv(PROC / "mimic_lstm_metadata.csv", index=False)
    print("Landmark cohort:", len(meta))
    print("X shape:", X.shape)
    print("Events:", int(y_event.sum()), "non-events:", int((1-y_event).sum()))
    print("Saved sequence and metadata files.")

if __name__ == "__main__":
    main()
