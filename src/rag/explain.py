from pathlib import Path
from retrieval import HybridClinicalRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INDEX_DIR = PROJECT_ROOT / "models" / "rag"


class ClinicalExplanationGenerator:

    def __init__(self):

        self.retriever = HybridClinicalRetriever()

        self.retriever.load(INDEX_DIR)

    def generate(
        self,
        patient_id,
        risk_factors,
        clinical_question,
        top_k=3,
        min_relevance_score=0.0
    ):

        print("\nGenerating clinical explanation...")

        # Retrieve relevant clinical evidence
        results = self.retriever.search(
            query=clinical_question,
            top_k=top_k,
            candidate_k=20
        )

        # Abstain if no evidence is retrieved
        if not results:

            return {
                "patient_id": patient_id,
                "status": "ABSTAIN",
                "message": (
                    "Insufficient retrieved clinical evidence "
                    "to generate an explanation."
                ),
                "citations": []
            }

        best_score = max(
            result["rerank_score"]
            for result in results
        )

        # Heuristic threshold, not a calibrated probability
        if best_score < min_relevance_score:

            return {
                "patient_id": patient_id,
                "status": "ABSTAIN",
                "message": (
                    "Retrieved evidence did not meet the "
                    "configured relevance threshold."
                ),
                "citations": []
            }

        # Prepare patient context
        patient_context = "\n".join(
            f"- {key}: {value}"
            for key, value in risk_factors.items()
        )

        # Prepare evidence with citations
        evidence = []

        for result in results:

            evidence.append({
                "text": result["text"],
                "source": result["source"],
                "page": result["page"],
                "citation": result["citation"],
                "relevance_score": result["rerank_score"]
            })

        # Generate transparent template-based explanation
        explanation = (
            f"Patient reference: {patient_id}\n\n"
            f"Provided patient factors:\n"
            f"{patient_context}\n\n"
            f"Clinical question:\n"
            f"{clinical_question}\n\n"
            f"Retrieved guideline evidence:\n"
        )

        for index, item in enumerate(evidence, start=1):

            explanation += (
                f"\n[{index}] {item['text']}\n"
                f"Source: {item['citation']}\n"
            )

        explanation += (
            "\nResearch interpretation:\n"
            "The passages above provide guideline context "
            "relevant to the question. Patient factors are "
            "displayed as supplied and have not been used "
            "to establish a diagnosis or treatment plan. "
            "The retrieved passages do not establish that "
            "a recommendation is appropriate for this "
            "individual patient. Clinical interpretation "
            "requires qualified healthcare professionals.\n"
        )

        return {
            "patient_id": patient_id,
            "status": "SUCCESS",
            "explanation": explanation,
            "evidence": evidence,
            "citations": [
                item["citation"]
                for item in evidence
            ]
        }


if __name__ == "__main__":

    generator = ClinicalExplanationGenerator()

    # Demonstration data only — not a real patient
    patient_factors = {
        "heart_rate": "108 bpm",
        "respiratory_rate": "24 breaths/min",
        "temperature": "38.5 C",
        "oxygen_saturation": "94%",
        "mean_blood_pressure": "70 mmHg"
    }

    result = generator.generate(
        patient_id="DEMO_001",
        risk_factors=patient_factors,
        clinical_question=(
            "What do the 2026 guidelines say about "
            "sepsis screening and early recognition?"
        )
    )

    print("\n" + "=" * 60)
    print("CLINICAL EXPLANATION RESULT")
    print("=" * 60)

    print(result["status"])

    if result["status"] == "SUCCESS":
        print(result["explanation"])

    else:
        print(result["message"])