from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

raw_path = ROOT / "reports/support2_original_test_records.csv"
pred_path = ROOT / "data/predictions/coxph_test_predictions.csv"

raw = pd.read_csv(raw_path)
pred = pd.read_csv(pred_path)

if len(raw) != len(pred):
    raise ValueError(
        f"Row mismatch: original={len(raw)}, predictions={len(pred)}"
    )

# Predictions and original test records have the same test-split order.
data = pd.concat(
    [raw.reset_index(drop=True), pred.reset_index(drop=True)],
    axis=1
)

# Remove duplicate columns if any.
data = data.loc[:, ~data.columns.duplicated()]

# Select 5 patients who experienced the event and 5 who did not.
# Within each group, select cases across the predicted 30-day risk range.
cases = []

for outcome, label in [(1, "Observed death"), (0, "No observed death")]:
    group = data[data["death"] == outcome].copy()

    if len(group) < 5:
        raise ValueError(f"Not enough records for {label}")

    group = group.sort_values("death_risk_30d")

    # Select five approximately evenly spaced risk levels.
    positions = [
        round(i * (len(group) - 1) / 4)
        for i in range(5)
    ]

    selected = group.iloc[positions].copy()
    cases.append(selected)

result = pd.concat(cases, ignore_index=True)

# Anonymised case identifiers.
result["case_id"] = [
    f"CASE_{i:03d}" for i in range(1, len(result) + 1)
]

# Select interpretable clinical variables and actual model predictions.
columns = [
    "case_id",
    "age",
    "sex",
    "dzgroup",
    "dzclass",
    "diabetes",
    "dementia",
    "meanbp",
    "hrt",
    "resp",
    "temp",
    "wblc",
    "alb",
    "bili",
    "crea",
    "sod",
    "scoma",
    "sps",
    "aps",
    "death",
    "d.time",
    "predicted_risk_score",
    "survival_probability_30d",
    "death_risk_30d",
    "death_risk_90d",
    "death_risk_180d",
    "death_risk_365d",
]

result = result[columns]

# Save CSV.
output_csv = ROOT / "reports/ten_patient_case_studies.csv"
result.to_csv(output_csv, index=False)

# Save readable Markdown report.
output_md = ROOT / "reports/ten_patient_case_studies.md"

with open(output_md, "w", encoding="utf-8") as f:
    f.write("# Ten SUPPORT2 Patient Case Studies\n\n")
    f.write(
        "These anonymised cases are drawn from the SUPPORT2 test split. "
        "Predictions are research outputs, not clinical advice.\n\n"
    )

    for _, row in result.iterrows():
        f.write(f"## {row['case_id']}\n\n")

        f.write("### Patient characteristics\n\n")

        for col in [
            "age", "sex", "dzgroup", "dzclass",
            "diabetes", "dementia", "meanbp", "hrt",
            "resp", "temp", "wblc", "alb", "bili",
            "crea", "sod", "scoma", "sps", "aps"
        ]:
            f.write(f"- **{col}:** {row[col]}\n")

        f.write("\n### Observed outcome\n\n")
        f.write(f"- Death event: {int(row['death'])}\n")
        f.write(f"- Follow-up duration: {row['d.time']} days\n")

        f.write("\n### CoxPH predictions\n\n")

        for horizon in [30, 90, 180, 365]:
            f.write(
                f"- **{horizon}-day death risk:** "
                f"{row[f'death_risk_{horizon}d']:.4f}\n"
            )

        f.write("\n---\n\n")

print("Generated 10 patient case studies.")
print(f"CSV: {output_csv}")
print(f"Markdown: {output_md}")

print("\nCASE SUMMARY:")
print(
    result[
        [
            "case_id",
            "age",
            "dzgroup",
            "death",
            "d.time",
            "death_risk_30d",
            "death_risk_90d",
        ]
    ].to_string(index=False)
)