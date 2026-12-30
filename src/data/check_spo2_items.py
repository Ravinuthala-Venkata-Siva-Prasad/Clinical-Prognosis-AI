import pandas as pd
from pathlib import Path

path = Path("data/raw/mimic-iv-demo/icu/d_items.csv.gz")

items = pd.read_csv(path, compression="gzip")

mask = (
    items["label"].astype(str).str.contains(
        r"oxygen saturation|spo2|o2 sat|oxygen sat",
        case=False,
        regex=True
    )
)

columns = [
    col for col in
    ["itemid", "label", "abbreviation", "category", "unitname"]
    if col in items.columns
]

print("\nPossible SpO2 item IDs:\n")
print(items.loc[mask, columns].to_string(index=False))