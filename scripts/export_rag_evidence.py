from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rag"))

from explain import ClinicalExplanationGenerator

generator = ClinicalExplanationGenerator()

questions = [
    "What do the 2026 guidelines say about sepsis screening and early recognition?",
    "What clinical screening tools are recommended for identifying sepsis?",
    "What is the role of early warning scores in sepsis detection?",
    "What are the recommendations for sepsis huddle protocols?",
    "What patient monitoring factors are relevant in critically ill patients?"
]

evidence_report = []

for i, question in enumerate(questions, 1):

    results = generator.retriever.search(
        query=question,
        top_k=3,
        candidate_k=20
    )

    evidence_report.append({
        "case_id": f"RAG_{i:03d}",
        "question": question,
        "evidence": [
            {
                "text": item["text"],
                "citation": item["citation"],
                "source": item["source"],
                "page": item["page"],
                "rerank_score": item["rerank_score"]
            }
            for item in results
        ]
    })

output = ROOT / "reports" / "rag_evidence_review.json"

with open(output, "w", encoding="utf-8") as f:
    json.dump(evidence_report, f, indent=2, ensure_ascii=False)

print("Evidence review saved:", output)

for case in evidence_report:
    print("\n", case["case_id"], "-", case["question"])

    for item in case["evidence"]:
        print("\nCitation:", item["citation"])
        print("Evidence:", item["text"][:500])
