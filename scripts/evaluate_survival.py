from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "data" / "predictions"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

results = []

def evaluate_horizon(name, duration, event, predicted_risk, horizon, unit):
    duration = np.asarray(duration, dtype=float)
    event = np.asarray(event, dtype=int)
    predicted_risk = np.asarray(predicted_risk, dtype=float)

    # A case is known positive if the event occurred by the horizon.
    # A case is known negative if follow-up extends beyond the horizon.
    known = ((event == 1) & (duration <= horizon)) | (duration > horizon)

    y_true = ((event == 1) & (duration <= horizon))[known].astype(int)
    y_score = predicted_risk[known]

    if len(y_true) == 0:
        auc = None
        brier = None
    else:
        auc = (
            float(roc_auc_score(y_true, y_score))
            if len(np.unique(y_true)) == 2 else None
        )
        brier = float(np.mean((y_true - y_score) ** 2))

    results.append({
        "model": name,
        "horizon": f"{horizon} {unit}",
        "total_samples": int(len(duration)),
        "evaluated_samples": int(known.sum()),
        "events_by_horizon": int(y_true.sum()),
        "event_free_at_horizon": int((y_true == 0).sum()),
        "excluded_early_censored": int((~known).sum()),
        "AUROC": auc,
        "Brier_score_complete_case": brier,
        "prediction_method": "Observed horizon prediction"
    })


# ---------------- COXPH ----------------

cox = pd.read_csv(PRED / "coxph_test_predictions.csv")

cox_ci = concordance_index(
    cox["duration_days"],
    -cox["predicted_risk_score"],
    cox["event"]
)

for h in [30, 90, 180, 365]:
    evaluate_horizon(
        "CoxPH_SUPPORT2",
        cox["duration_days"],
        cox["event"],
        cox[f"death_risk_{h}d"],
        h,
        "days"
    )


# ---------------- LSTM ----------------

lstm = pd.read_csv(PRED / "lstm_test_predictions.csv")

lstm_ci = concordance_index(
    lstm["duration_after_landmark_hours"],
    -lstm["predicted_risk_score"],
    lstm["event"]
)

# Interpolate survival within the first discrete interval
# under a constant-hazard assumption.
first_bin_end = 131.78138732910156
first_bin_survival = lstm["survival_bin_1"].to_numpy()

for h in [24, 48]:
    survival = first_bin_survival ** (h / first_bin_end)
    risk = 1.0 - survival

    evaluate_horizon(
        "LSTM_MIMIC_IV_DEMO",
        lstm["duration_after_landmark_hours"],
        lstm["event"],
        risk,
        h,
        "hours"
    )

    results[-1]["prediction_method"] = (
        "Interpolated from first bin assuming constant hazard"
    )


# ---------------- SAVE REPORTS ----------------

df = pd.DataFrame(results)
df.to_csv(REPORTS / "survival_horizon_metrics.csv", index=False)

summary = {
    "CoxPH_SUPPORT2": {
        "test_samples": int(len(cox)),
        "test_events": int(cox["event"].sum()),
        "test_c_index": float(cox_ci)
    },
    "LSTM_MIMIC_IV_DEMO": {
        "test_samples": int(len(lstm)),
        "test_events": int(lstm["event"].sum()),
        "test_c_index": float(lstm_ci),
        "limitation": "Only 17 test samples and 3 events."
    },
    "methodology": {
        "AUROC": "Calculated only when both outcome classes are present.",
        "Brier_score": "Complete-case horizon Brier score; not IPCW-adjusted.",
        "IBS": "Not calculated because censoring-adjusted integration is not implemented.",
        "LSTM": "24h and 48h risks interpolated under a constant-hazard assumption.",
        "comparison": "CoxPH and LSTM use different datasets and outcomes."
    },
    "horizon_results": results
}

with open(REPORTS / "survival_evaluation_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n========== SURVIVAL EVALUATION ==========")
print(df.to_string(index=False))
print("\nCoxPH C-index:", round(cox_ci, 4))
print("LSTM C-index:", round(lstm_ci, 4))
print("\nSaved:")
print("reports/survival_horizon_metrics.csv")
print("reports/survival_evaluation_summary.json")
