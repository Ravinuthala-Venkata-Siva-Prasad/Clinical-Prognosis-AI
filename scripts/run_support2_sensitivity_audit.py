"""
Leakage/timing sensitivity audit for the SUPPORT2 CoxPH model.

Run from the project root:
    python scripts/run_support2_sensitivity_audit.py

This script creates three comparable models using the SAME deterministic
train/validation/test split:
  1. current_features: existing feature set (includes sfdm2 and dnr)
  2. no_sfdm2: excludes sfdm2 only
  3. no_sfdm2_no_dnr: excludes both sfdm2 and dnr

It reports C-index and horizon AUROC using complete-case labels. The AUROC
implementation excludes records censored before each horizon. This is a
descriptive sensitivity analysis, not IPCW-adjusted evaluation.

It does not overwrite the existing project model or predictions.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/raw/support2/support2.csv"
OUT = ROOT / "reports"
OUT.mkdir(parents=True, exist_ok=True)

BASE_EXCLUDE = {
    "death", "d.time", "hospdead", "surv2m", "surv6m",
    "prg2m", "prg6m", "slos", "dnrday"
}
CAT_HINTS = {"num.co", "diabetes", "dementia", "ca", "dnr"}
HORIZONS = [30, 90, 180, 365]

def make_splits(df):
    idx = np.arange(len(df))
    train_idx, temp_idx = train_test_split(
        idx, test_size=0.30, random_state=42,
        stratify=df["death"].astype(int)
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=42,
        stratify=df["death"].astype(int).iloc[temp_idx]
    )
    return train_idx, val_idx, test_idx

def preprocess_variant(df, train_idx, val_idx, test_idx, extra_exclude):
    excluded = BASE_EXCLUDE | set(extra_exclude)
    features = df.drop(columns=[c for c in excluded if c in df.columns])
    categorical = [
        c for c in features.columns
        if features[c].dtype == "object" or c in CAT_HINTS
    ]
    numeric = [c for c in features.columns if c not in categorical]

    num_imp = SimpleImputer(strategy="median", add_indicator=True)
    scaler = StandardScaler()
    Xn_train = scaler.fit_transform(num_imp.fit_transform(features.iloc[train_idx][numeric]))
    Xn_val = scaler.transform(num_imp.transform(features.iloc[val_idx][numeric]))
    Xn_test = scaler.transform(num_imp.transform(features.iloc[test_idx][numeric]))

    if categorical:
        cat_imp = SimpleImputer(strategy="most_frequent")
        a = cat_imp.fit_transform(features.iloc[train_idx][categorical])
        b = cat_imp.transform(features.iloc[val_idx][categorical])
        c = cat_imp.transform(features.iloc[test_idx][categorical])
        train_cat = pd.get_dummies(pd.DataFrame(a, columns=categorical).astype(str))
        val_cat = pd.get_dummies(pd.DataFrame(b, columns=categorical).astype(str)).reindex(columns=train_cat.columns, fill_value=0)
        test_cat = pd.get_dummies(pd.DataFrame(c, columns=categorical).astype(str)).reindex(columns=train_cat.columns, fill_value=0)
        X_train = np.column_stack([Xn_train, train_cat.to_numpy(float)])
        X_val = np.column_stack([Xn_val, val_cat.to_numpy(float)])
        X_test = np.column_stack([Xn_test, test_cat.to_numpy(float)])
    else:
        X_train, X_val, X_test = Xn_train, Xn_val, Xn_test

    names = [f"x{i:03d}" for i in range(X_train.shape[1])]
    train = pd.DataFrame(X_train, columns=names)
    val = pd.DataFrame(X_val, columns=names)
    test = pd.DataFrame(X_test, columns=names)
    for frame, positions in [(train, train_idx), (val, val_idx), (test, test_idx)]:
        frame["duration"] = df["d.time"].iloc[positions].to_numpy(float)
        frame["event"] = df["death"].iloc[positions].to_numpy(int)
    return train, val, test

def horizon_auc(test, risk, horizon):
    # At horizon: event by horizon = positive; observed beyond horizon = negative.
    # Censored before horizon are excluded because their status is unknown.
    duration = test["duration"].to_numpy()
    event = test["event"].to_numpy().astype(int)
    known = (event == 1) | (duration >= horizon)
    y = ((event == 1) & (duration <= horizon)).astype(int)
    if known.sum() == 0 or np.unique(y[known]).size < 2:
        return np.nan, int(known.sum()), int(y[known].sum())
    return float(roc_auc_score(y[known], risk[known])), int(known.sum()), int(y[known].sum())

def main():
    df = pd.read_csv(INPUT).replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["death", "d.time"])
    df = df[df["d.time"] > 0].copy()
    train_idx, val_idx, test_idx = make_splits(df)

    variants = [
        ("current_features", []),
        ("exclude_sfdm2", ["sfdm2"]),
        ("exclude_sfdm2_and_dnr", ["sfdm2", "dnr"]),
    ]
    rows = []
    for name, extra in variants:
        train, val, test = preprocess_variant(df, train_idx, val_idx, test_idx, extra)
        model = CoxPHFitter(penalizer=0.1)
        model.fit(train, duration_col="duration", event_col="event")
        val_risk = model.predict_partial_hazard(val.drop(columns=["duration", "event"])).to_numpy().ravel()
        test_risk = model.predict_partial_hazard(test.drop(columns=["duration", "event"])).to_numpy().ravel()
        val_ci = concordance_index(val["duration"], -val_risk, val["event"])
        test_ci = concordance_index(test["duration"], -test_risk, test["event"])
        row = {
            "variant": name,
            "excluded_extra_features": ",".join(extra) if extra else "none",
            "feature_count": train.shape[1] - 2,
            "validation_c_index": float(val_ci),
            "test_c_index": float(test_ci),
            "test_n": int(len(test)),
            "test_events": int(test["event"].sum()),
        }
        for h in HORIZONS:
            auc, n_eval, n_pos = horizon_auc(test, test_risk, h)
            row[f"auroc_{h}d"] = auc
            row[f"known_n_{h}d"] = n_eval
            row[f"events_by_{h}d"] = n_pos
        rows.append(row)
        print(f"{name}: validation C-index={val_ci:.4f}, test C-index={test_ci:.4f}")

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "support2_sensitivity_audit.csv", index=False)
    with open(OUT / "support2_sensitivity_audit.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, allow_nan=True)
    print("\nSaved reports/support2_sensitivity_audit.csv")
    print(result.to_string(index=False))
    print("\nNote: AUROC excludes records censored before each horizon; it is not IPCW-adjusted.")

if __name__ == "__main__":
    main()
