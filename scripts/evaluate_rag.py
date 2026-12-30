from pathlib import Path
import sys
import json
import time
import statistics
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAG_DIR = ROOT / "src" / "rag"
sys.path.insert(0, str(RAG_DIR))

from explain import ClinicalExplanationGenerator

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

generator = ClinicalExplanationGenerator()

test_cases = [
    {
        "id": "RAG_001",
        "question": "What do the 2026 guidelines say about sepsis screening and early recognition?"
    },
    {
        "id": "RAG_002",
        "question": "What clinical screening tools are recommended for identifying sepsis?"
    },
    {
        "id": "RAG_003",
        "question": "What is the role of early warning scores in sepsis detection?"
    },
    {
        "id": "RAG_004",
        "question": "What are the recommendations for sepsis huddle protocols?"
    },
    {
        "id": "RAG_005",
        "question": "What patient monitoring factors are relevant in critically ill patients?"
    }
]

risk_factors = {
    "heart_rate": "108 bpm",
    "respiratory_rate": "24 breaths/min",
    "temperature": "38.5 C",
    "oxygen_saturation": "94%",
    "mean_blood_pressure": "70 mmHg"
}

rows = []

for case in test_cases:

    print(f"\nEvaluating {case['id']}...")

    # Measure retrieval latency
    start = time.perf_counter()

    retrieved = generator.retriever.search(
        query=case["question"],
        top_k=3,
        candidate_k=20
    )

    retrieval_ms = (time.perf_counter() - start) * 1000

    # Measure complete explanation generation latency
    start = time.perf_counter()

    result = generator.generate(
        patient_id=case["id"],
        risk_factors=risk_factors,
        clinical_question=case["question"],
        top_k=3
    )

    end_to_end_ms = (time.perf_counter() - start) * 1000

    citations = result.get("citations", [])
    evidence = result.get("evidence", [])

    citation_present = len(citations) > 0

    # Check citation traceability against retrieved evidence.
    traceable = all(
        citation in [item.get("citation") for item in retrieved]
        for citation in citations
    ) if citations else False

    rows.append({
        "case_id": case["id"],
        "question": case["question"],
        "status": result.get("status"),
        "retrieval_latency_ms": round(retrieval_ms, 2),
        "end_to_end_latency_ms": round(end_to_end_ms, 2),
        "retrieved_passages": len(retrieved),
        "evidence_passages_returned": len(evidence),
        "citation_count": len(citations),
        "citation_present": citation_present,
        "citation_traceable": traceable,
        "manual_support_annotation": "PENDING"
    })

    print("Status:", result.get("status"))
    print("Retrieved passages:", len(retrieved))
    print("Citations:", len(citations))
    print("Retrieval latency:", round(retrieval_ms, 2), "ms")
    print("End-to-end latency:", round(end_to_end_ms, 2), "ms")


df = pd.DataFrame(rows)

df.to_csv(
    REPORT_DIR / "rag_evaluation_cases.csv",
    index=False
)

successful = df[df["status"] == "SUCCESS"]

summary = {
    "total_queries": len(df),
    "successful_queries": int((df["status"] == "SUCCESS").sum()),
    "abstentions": int((df["status"] == "ABSTAIN").sum()),
    "mean_retrieval_latency_ms": (
        round(float(df["retrieval_latency_ms"].mean()), 2)
    ),
    "mean_end_to_end_latency_ms": (
        round(float(df["end_to_end_latency_ms"].mean()), 2)
    ),
    "total_citations": int(df["citation_count"].sum()),
    "queries_with_citations": int(df["citation_present"].sum()),
    "traceable_citation_queries": int(df["citation_traceable"].sum()),
    "citation_faithfulness_precision": "Pending manual evidence-support annotation",
    "methodology_note": (
        "Citation traceability verifies that returned citations match "
        "retrieved evidence. It does not establish semantic faithfulness. "
        "Manual evidence-support review is required."
    ),
    "generation_method": "Template-based, not LLM-generated",
    "results": rows
}

with open(
    REPORT_DIR / "rag_evaluation_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=2)

print("\n========== RAG EVALUATION SUMMARY ==========")
print(df.to_string(index=False))

print("\nMean retrieval latency:",
      summary["mean_retrieval_latency_ms"], "ms")

print("Mean end-to-end latency:",
      summary["mean_end_to_end_latency_ms"], "ms")

print("\nSaved:")
print("reports/rag_evaluation_cases.csv")
print("reports/rag_evaluation_summary.json")
