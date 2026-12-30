import pandas as pd
from pathlib import Path

rows = [
    ["RAG_001", 1, "Page 13", "Supports"],
    ["RAG_001", 2, "Page 15", "Supports"],
    ["RAG_001", 3, "Page 1", "Review"],
    ["RAG_002", 1, "Page 15", "Supports"],
    ["RAG_002", 2, "Page 15", "Supports"],
    ["RAG_002", 3, "Page 15", "Supports"],
    ["RAG_003", 1, "Page 15", "Supports"],
    ["RAG_003", 2, "Page 15", "Supports"],
    ["RAG_003", 3, "Page 15", "Supports"],
    ["RAG_004", 1, "Page 14", "Supports"],
    ["RAG_004", 2, "Page 14", "Supports"],
    ["RAG_004", 3, "Page 1", "Review"],
    ["RAG_005", 1, "Page 35", "Supports"],
    ["RAG_005", 2, "Page 40", "Supports"],
    ["RAG_005", 3, "Page 35", "Supports"]
]

df = pd.DataFrame(
    rows,
    columns=[
        "case_id",
        "citation_number",
        "source_page",
        "support_annotation"
    ]
)

df["reviewer_verified"] = "No"
df["review_notes"] = ""

path = Path("reports/rag_citation_manual_review.csv")
df.to_csv(path, index=False)

print("Created:", path)
print(df.to_string(index=False))
