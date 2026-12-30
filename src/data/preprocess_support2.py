from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/raw/support2/support2.csv"
OUT = ROOT / "data/processed/support2"

EXCLUDE = {
    "death", "d.time", "hospdead", "surv2m", "surv6m",
    "prg2m", "prg6m", "slos", "dnrday"
}
CAT_HINTS = {"num.co", "diabetes", "dementia", "ca", "dnr"}

def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"SUPPORT2 CSV not found: {INPUT}")
    df = pd.read_csv(INPUT)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["death", "d.time"])
    df = df[df["d.time"] > 0].copy()
    y_event = df["death"].astype(int)
    y_duration = df["d.time"].astype(float)

    features = df.drop(columns=[c for c in EXCLUDE if c in df.columns])
    categorical = [
        c for c in features.columns
        if features[c].dtype == "object" or c in CAT_HINTS
    ]
    numeric = [c for c in features.columns if c not in categorical]

    idx = np.arange(len(df))
    train_idx, temp_idx = train_test_split(
        idx, test_size=0.30, random_state=42, stratify=y_event
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=42,
        stratify=y_event.iloc[temp_idx]
    )

    # Fit all preprocessing on training only.
    num_imp = SimpleImputer(strategy="median", add_indicator=True)
    cat_imp = SimpleImputer(strategy="most_frequent")
    scaler = StandardScaler()

    Xn_train = num_imp.fit_transform(features.iloc[train_idx][numeric])
    Xn_val = num_imp.transform(features.iloc[val_idx][numeric])
    Xn_test = num_imp.transform(features.iloc[test_idx][numeric])

    Xn_train = scaler.fit_transform(Xn_train)
    Xn_val = scaler.transform(Xn_val)
    Xn_test = scaler.transform(Xn_test)

    if categorical:
        Xc_train_raw = cat_imp.fit_transform(features.iloc[train_idx][categorical])
        Xc_val_raw = cat_imp.transform(features.iloc[val_idx][categorical])
        Xc_test_raw = cat_imp.transform(features.iloc[test_idx][categorical])

        train_cat = pd.get_dummies(
            pd.DataFrame(Xc_train_raw, columns=categorical).astype(str),
            dummy_na=False
        )
        val_cat = pd.get_dummies(
            pd.DataFrame(Xc_val_raw, columns=categorical).astype(str),
            dummy_na=False
        ).reindex(columns=train_cat.columns, fill_value=0)
        test_cat = pd.get_dummies(
            pd.DataFrame(Xc_test_raw, columns=categorical).astype(str),
            dummy_na=False
        ).reindex(columns=train_cat.columns, fill_value=0)

        X_train = np.column_stack([Xn_train, train_cat.to_numpy(dtype=float)])
        X_val = np.column_stack([Xn_val, val_cat.to_numpy(dtype=float)])
        X_test = np.column_stack([Xn_test, test_cat.to_numpy(dtype=float)])
    else:
        X_train, X_val, X_test = Xn_train, Xn_val, Xn_test

    OUT.mkdir(parents=True, exist_ok=True)
    for name, positions, X in [
        ("train", train_idx, X_train),
        ("validation", val_idx, X_val),
        ("test", test_idx, X_test),
    ]:
        out = pd.DataFrame(X, columns=[f"x{i:03d}" for i in range(X.shape[1])])
        out["duration"] = y_duration.iloc[positions].to_numpy()
        out["event"] = y_event.iloc[positions].to_numpy()
        out.to_csv(OUT / f"{name}.csv", index=False)

    print("SUPPORT2 preprocessing complete.")
    print("Splits:", len(train_idx), len(val_idx), len(test_idx))
    print("Features:", X_train.shape[1])
    print("Duration unit: days")

if __name__ == "__main__":
    main()
