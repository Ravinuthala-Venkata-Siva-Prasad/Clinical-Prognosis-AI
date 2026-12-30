import pickle
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

model = pickle.load(
    open(ROOT / "models/coxph/coxph_model.pkl", "rb")
)

test = pd.read_csv(
    ROOT / "data/processed/support2/test.csv"
)

cases = pd.read_csv(
    ROOT / "reports/ten_patient_case_studies.csv"
)

original = pd.read_csv(
    ROOT / "reports/support2_original_test_records.csv"
)

# Locate CASE_005
case = cases[cases["case_id"] == "CASE_005"].iloc[0]

matches = original[
    (original["age"].round(4) == round(case["age"], 4))
    & (original["d.time"] == case["d.time"])
    & (original["death"] == case["death"])
]

if len(matches) != 1:
    raise ValueError(
        f"Expected one matching patient, found {len(matches)}"
    )

test_index = matches.index[0]

print("CASE_005 original test index:", test_index)

# Retrieve the corresponding processed record
x = test.iloc[test_index].drop(["duration", "event"])

# Calculate contributions
coefficients = model.params_
contributions = x * coefficients

result = pd.DataFrame({
    "feature": x.index,
    "value": x.values,
    "coefficient": coefficients.values,
    "contribution": contributions.values
})

result["abs_contribution"] = result["contribution"].abs()

print("\nTOP 20 FEATURE CONTRIBUTIONS:")
print(
    result.sort_values(
        "abs_contribution",
        ascending=False
    ).head(20).to_string(index=False)
)

# Model prediction for the correctly matched patient
patient_features = test.iloc[[test_index]].drop(
    columns=["duration", "event"]
)

hazard = model.predict_partial_hazard(patient_features).iloc[0]

print("\nMODEL PARTIAL HAZARD:", hazard)

print("\nRECORDED CASE PREDICTION:")
print("Risk score:", case["predicted_risk_score"])
print("30-day death risk:", case["death_risk_30d"])