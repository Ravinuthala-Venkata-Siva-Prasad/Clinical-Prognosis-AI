import pandas as pd
from pathlib import Path

path = Path("reports/ablation_benchmark.csv")
df = pd.read_csv(path)

# Add measurement columns if they do not exist.
new_columns = {
    "citation_traceability": "Not measured",
    "mean_retrieval_latency_ms": "Not measured"
}

for column, default in new_columns.items():
    if column not in df.columns:
        df[column] = default

# Update the RAG experiment only.
mask = df["experiment"] == "Multimodal Survival + RAG"

df.loc[mask, "citation_traceability"] = "5/5 queries (100%)"
df.loc[mask, "citation_faithfulness_precision"] = "Pending manual verification"
df.loc[mask, "end_to_end_latency_ms"] = 978.74
df.loc[mask, "mean_retrieval_latency_ms"] = 1072.09
df.loc[mask, "status"] = "RAG evaluated; semantic faithfulness pending"

df.to_csv(path, index=False)

print("Updated ablation benchmark:")
print(df.to_string(index=False))
