from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/support2"
MODEL_DIR = ROOT / "models/coxph"
PRED_DIR = ROOT / "data/predictions"

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "validation.csv")
    test = pd.read_csv(DATA / "test.csv")
    outcomes = ["duration", "event"]
    feature_cols = [c for c in train.columns if c not in outcomes]

    model_data = train[feature_cols + outcomes].copy()
    model = CoxPHFitter(penalizer=0.1)
    model.fit(model_data, duration_col="duration", event_col="event")

    def cindex(frame):
        risk = model.predict_partial_hazard(frame[feature_cols]).to_numpy().ravel()
        return concordance_index(
            frame["duration"].to_numpy(), -risk, frame["event"].to_numpy()
        ), risk

    val_ci, _ = cindex(val)
    test_ci, risk = cindex(test)
    print(f"Validation C-index: {val_ci:.4f}")
    print(f"Test C-index:       {test_ci:.4f}")

    # SUPPORT2 duration is days. Choose meaningful day horizons.
    horizons = [30, 90, 180, 365]
    surv = model.predict_survival_function(test[feature_cols], times=horizons)
    pred = pd.DataFrame({
        "duration_days": test["duration"].to_numpy(),
        "event": test["event"].to_numpy(),
        "predicted_risk_score": risk,
    })
    for h in horizons:
        pred[f"survival_probability_{h}d"] = surv.loc[h].to_numpy()
        pred[f"death_risk_{h}d"] = 1.0 - surv.loc[h].to_numpy()

    pred.to_csv(PRED_DIR / "coxph_test_predictions.csv", index=False)
    model.summary.to_csv(MODEL_DIR / "coxph_coefficients.csv")
    with open(MODEL_DIR / "coxph_model.pkl", "wb") as f:
        pickle.dump(model, f)
    metrics = pd.DataFrame([
        {"split": "validation", "metric": "c_index", "value": val_ci},
        {"split": "test", "metric": "c_index", "value": test_ci},
    ])
    metrics.to_csv(ROOT / "reports/coxph_metrics.csv", index=False)
    print("Saved CoxPH model, coefficients, predictions and metrics.")

if __name__ == "__main__":
    main()
