from pathlib import Path
from retrieval import HybridClinicalRetriever

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INDEX_DIR = PROJECT_ROOT / "models" / "rag"


def main():

    print("=" * 60)
    print("HYBRID CLINICAL RAG TEST")
    print("=" * 60)

    retriever = HybridClinicalRetriever()

    retriever.load(INDEX_DIR)

    questions = [
        "How do the 2026 guidelines define sepsis?",
        "Which screening tools are recommended over qSOFA?",
        "When should blood cultures be collected?",
        "What does the guideline say about initial fluid resuscitation?",
        "What are the recommendations for sepsis quality improvement?"
    ]

    for question in questions:

        print("\n" + "=" * 60)
        print("QUESTION:", question)
        print("=" * 60)

        results = retriever.search(
            query=question,
            top_k=3,
            candidate_k=10
        )

        for i, result in enumerate(results, start=1):

            print(f"\nRESULT {i}")
            print("Source:", result["source"])
            print("Citation:", result["citation"])
            print("Rerank score:", round(result["rerank_score"], 4))
            print("Text:", result["text"][:700])


if __name__ == "__main__":
    main()