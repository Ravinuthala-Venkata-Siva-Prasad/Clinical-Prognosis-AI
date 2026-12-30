from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/raw/support2/support2.csv"
OUT = ROOT / "reports/support2_profile.json"

def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"SUPPORT2 CSV not found: {INPUT}")
    df = pd.read_csv(INPUT)
    summary = {
        "shape": list(df.shape),
        "columns": df.columns.tolist(),
        "missing_top20": df.isna().sum().sort_values(ascending=False).head(20).to_dict(),
        "death_counts": df["death"].value_counts(dropna=False).to_dict(),
        "duration_days": df["d.time"].describe().to_dict(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("SUPPORT2 shape:", df.shape)
    print("Death counts:\n", df["death"].value_counts(dropna=False))
    print("Duration (days):\n", df["d.time"].describe())
    print("Saved:", OUT)

if __name__ == "__main__":
    main()
