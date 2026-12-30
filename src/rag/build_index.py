from pathlib import Path

from retrieval import HybridClinicalRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCUMENT_DIR = PROJECT_ROOT / "data" / "raw" / "clinical_documents"
INDEX_DIR = PROJECT_ROOT / "models" / "rag"


def main():

    print("=" * 60)
    print("BUILDING HYBRID CLINICAL RAG INDEX")
    print("=" * 60)

    retriever = HybridClinicalRetriever()

    # Load clinical documents
    retriever.load_documents(DOCUMENT_DIR)

    # Build FAISS and BM25 indexes
    retriever.build_index()

    # Save indexes
    retriever.save(INDEX_DIR)

    print("\nRAG indexing completed successfully.")


if __name__ == "__main__":
    main()