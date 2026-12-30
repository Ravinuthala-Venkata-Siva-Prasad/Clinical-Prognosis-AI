from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]

# =====================================
# 1. COXPH: SUPPORT2 TEST SAMPLE
# =====================================

support_path = ROOT / "data/processed/support2/test.csv"

support = pd.read_csv(support_path)

feature_columns = [
    c for c in support.columns
    if c.startswith("x")
]

if len(feature_columns) != 90:
    raise ValueError(
        f"Expected 90 CoxPH features, found {len(feature_columns)}: "
        f"{feature_columns}"
    )

cox_features = (
    support[feature_columns]
    .iloc[0]
    .astype(float)
    .to_dict()
)

cox_path = ROOT / "data/predictions/coxph_dashboard_sample.json"
cox_path.parent.mkdir(parents=True, exist_ok=True)

with open(cox_path, "w", encoding="utf-8") as f:
    json.dump(cox_features, f, indent=2)

print("COXPH sample created.")
print("Feature count:", len(cox_features))
print("Saved:", cox_path)


# =====================================
# 2. LSTM: MIMIC-IV TEST SEQUENCE
# =====================================

data_path = ROOT / "data/processed/mimic_lstm_landmark.npz"
meta_path = ROOT / "data/processed/mimic_lstm_metadata.csv"

data = np.load(data_path)

X = data["X"]
meta = pd.read_csv(meta_path)

subjects = meta["subject_id"].to_numpy()
unique_subjects = np.unique(subjects)

# Reproduce the exact patient-level split used during training.
train_sub, temp_sub = train_test_split(
    unique_subjects,
    test_size=0.30,
    random_state=42
)

val_sub, test_sub = train_test_split(
    temp_sub,
    test_size=0.50,
    random_state=42
)

test_indices = np.where(np.isin(subjects, test_sub))[0]
train_indices = np.where(np.isin(subjects, train_sub))[0]

if len(test_indices) == 0:
    raise ValueError("No LSTM test sequences found.")

# Select first held-out test sequence.
sample_index = test_indices[0]

sequence = X[sample_index].astype(float)

if sequence.shape != (24, 14):
    raise ValueError(f"Unexpected LSTM shape: {sequence.shape}")

lstm_path = ROOT / "data/predictions/lstm_dashboard_sample.json"

with open(lstm_path, "w", encoding="utf-8") as f:
    json.dump(sequence.tolist(), f, indent=2)

print("\nLSTM sample created.")
print("Sequence shape:", sequence.shape)
print("Test sample index:", sample_index)
print("Subject ID:", int(subjects[sample_index]))
print("Saved:", lstm_path)

print("\nBoth dashboard samples generated successfully.")