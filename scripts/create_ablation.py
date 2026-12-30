import pandas as pd
from pathlib import Path

rows = [
    {
        "experiment": "Static CoxPH",
        "dataset": "SUPPORT2",
        "test_samples": 1366,
        "c_index": 0.8284933746,
        "AUROC_24h": "N/A",
        "AUROC_48h": "N/A",
        "IBS": "Not calculated",
        "citation_faithfulness_precision": "N/A",
        "end_to_end_latency_ms": "Not measured",
        "status": "Implemented and evaluated"
    },
    {
        "experiment": "Sequential LSTM",
        "dataset": "MIMIC-IV Demo",
        "test_samples": 17,
        "c_index": 0.6296296296,
        "AUROC_24h": "Undefined: zero events",
        "AUROC_48h": "Undefined: zero events",
        "IBS": "Not calculated",
        "citation_faithfulness_precision": "N/A",
        "end_to_end_latency_ms": "Not measured",
        "status": "Implemented; exploratory evaluation"
    },
    {
        "experiment": "Multimodal Survival + RAG",
        "dataset": "Not jointly evaluated",
        "test_samples": "N/A",
        "c_index": "N/A",
        "AUROC_24h": "N/A",
        "AUROC_48h": "N/A",
        "IBS": "N/A",
        "citation_faithfulness_precision": "Not measured",
        "end_to_end_latency_ms": "Not measured",
        "status": "Components implemented; joint evaluation pending"
    }
]

output = Path("reports/ablation_benchmark.csv")
pd.DataFrame(rows).to_csv(output, index=False)

print("Ablation benchmark created:", output)
print(pd.DataFrame(rows).to_string(index=False))
