from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "data/raw/support2/support2.csv")
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["death", "d.time"])
df = df[df["d.time"] > 0].copy()

EXCLUDE = {
    "death", "d.time", "hospdead", "surv2m", "surv6m",
    "prg2m", "prg6m", "slos", "dnrday"
}

CAT_HINTS = {"num.co", "diabetes", "dementia", "ca", "dnr"}

features = df.drop(
    columns=[c for c in EXCLUDE if c in df.columns]
)

categorical = [
    c for c in features.columns
    if features[c].dtype == "object" or c in CAT_HINTS
]

numeric = [
    c for c in features.columns
    if c not in categorical
]

# Reproduce the exact original split
idx = np.arange(len(df))

train_idx, temp_idx = train_test_split(
    idx, test_size=0.30, random_state=42,
    stratify=df["death"].astype(int)
)

val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.50, random_state=42,
    stratify=df["death"].astype(int).iloc[temp_idx]
)

# Reproduce numerical imputation
num_imp = SimpleImputer(strategy="median", add_indicator=True)
num_imp.fit(features.iloc[train_idx][numeric])

numeric_names = num_imp.get_feature_names_out().tolist()

# Reproduce categorical imputation and encoding
cat_imp = SimpleImputer(strategy="most_frequent")

Xc = cat_imp.fit_transform(features.iloc[train_idx][categorical])

train_cat = pd.get_dummies(
    pd.DataFrame(Xc, columns=categorical).astype(str),
    dummy_na=False
)

categorical_names = train_cat.columns.tolist()

# Combine feature names in the original model order
all_names = numeric_names + categorical_names

mapping = pd.DataFrame({
    "model_feature": [
        f"x{i:03d}" for i in range(len(all_names))
    ],
    "original_feature": all_names
})

# Save feature mapping
mapping.to_csv(
    ROOT / "reports" / "support2_feature_mapping.csv",
    index=False
)

# Save original test records in the exact test order
test_raw = df.iloc[test_idx].copy().reset_index(drop=True)

test_raw.insert(
    0, "case_id",
    [f"CASE_{i:03d}" for i in range(1, len(test_raw) + 1)]
)

test_raw.to_csv(
    ROOT / "reports" / "support2_original_test_records.csv",
    index=False
)

print("\nFEATURE MAPPING:")
print(mapping.to_string(index=False))

print("\nTEST RECORD ALIGNMENT:")
print("Original test records:", len(test_raw))
print("Processed test records:",
      len(pd.read_csv(ROOT / "data/processed/support2/test.csv")))

print("\nFirst 3 original test records:")
print(test_raw.head(3).to_string(index=False))

print("\nSaved:")
print("reports/support2_feature_mapping.csv")
print("reports/support2_original_test_records.csv")