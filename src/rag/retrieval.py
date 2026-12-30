import pickle
import re
from pathlib import Path

import faiss
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


class HybridClinicalRetriever:

    def __init__(
        self,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):

        print("Loading embedding model...")

        self.embedder = SentenceTransformer(
            embedding_model,
            device="cpu"
        )

        print("Loading cross-encoder...")

        self.reranker = CrossEncoder(
            reranker_model,
            device="cpu"
        )

        self.documents = []
        self.metadata = []
        self.faiss_index = None
        self.bm25 = None

    @staticmethod
    def tokenize(text):
        return re.findall(r"\b\w+\b", text.lower())

    @staticmethod
    def clean_text(text):

        # Repair words split across PDF lines
        text = re.sub(r"-\s*\n\s*", "", text)

        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    @staticmethod
    def create_chunks(text, chunk_size=1200, overlap=200):

        chunks = []
        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            # Prefer ending at a sentence or word boundary
            if end < len(text):

                boundary = max(
                    text.rfind(". ", start, end),
                    text.rfind("; ", start, end)
                )

                if boundary > start + chunk_size // 2:
                    end = boundary + 1

            chunk = text[start:end].strip()

            if len(chunk) >= 100:
                chunks.append(chunk)

            if end >= len(text):
                break

            start = max(start + 1, end - overlap)

        return chunks

    def load_documents(self, directory):

        directory = Path(directory)

        if not directory.exists():
            raise FileNotFoundError(
                f"Clinical document directory not found: {directory}"
            )

        self.documents = []
        self.metadata = []

        files = sorted(directory.glob("*.txt"))

        if not files:
            raise ValueError(
                "No TXT clinical documents found."
            )

        for file_path in files:

            content = file_path.read_text(
                encoding="utf-8"
            )

            # Extract original PDF page number
            match = re.search(
                r"page_(\d+)",
                file_path.stem
            )

            page_number = (
                int(match.group(1))
                if match else None
            )

            # Remove extraction metadata
            lines = content.splitlines()

            content = "\n".join(
                line for line in lines
                if not line.startswith(
                    ("Source:", "Publication:", "PDF page:")
                )
            )

            content = self.clean_text(content)

            chunks = self.create_chunks(content)

            for chunk_number, chunk in enumerate(chunks, start=1):

                self.documents.append(chunk)

                self.metadata.append({
                    "source": file_path.name,
                    "page": page_number,
                    "chunk": chunk_number,
                    "citation": (
                        f"Surviving Sepsis Campaign 2026, "
                        f"PDF page {page_number}"
                    )
                })

        if not self.documents:
            raise ValueError(
                "No usable clinical text chunks found."
            )

        print("Clinical documents:", len(files))
        print("Loaded document chunks:", len(self.documents))

    def build_index(self):

        if not self.documents:
            raise ValueError(
                "Load clinical documents before building indexes."
            )

        print("\nGenerating document embeddings...")

        embeddings = self.embedder.encode(
            self.documents,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        embeddings = embeddings.astype("float32")

        dimension = embeddings.shape[1]

        self.faiss_index = faiss.IndexFlatIP(
            dimension
        )

        self.faiss_index.add(embeddings)

        print("FAISS index created.")

        print("Building BM25 index...")

        tokenized_documents = [
            self.tokenize(doc)
            for doc in self.documents
        ]

        self.bm25 = BM25Okapi(
            tokenized_documents
        )

        print("BM25 index created.")

    @staticmethod
    def reciprocal_rank_fusion(rankings, k=60):

        scores = {}

        for ranking in rankings:

            for rank, document_id in enumerate(ranking):

                scores[document_id] = (
                    scores.get(document_id, 0)
                    + 1 / (k + rank + 1)
                )

        return sorted(
            scores,
            key=scores.get,
            reverse=True
        )

    def search(
        self,
        query,
        top_k=5,
        candidate_k=20
    ):

        if self.faiss_index is None or self.bm25 is None:
            raise RuntimeError(
                "Load or build the retrieval index first."
            )

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        query_embedding = self.embedder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        dense_count = min(
            candidate_k,
            self.faiss_index.ntotal
        )

        # FAISS semantic retrieval
        _, dense_ids = self.faiss_index.search(
            query_embedding,
            dense_count
        )

        dense_ranking = [
            int(i)
            for i in dense_ids[0]
            if i >= 0
        ]

        # BM25 keyword retrieval
        bm25_scores = self.bm25.get_scores(
            self.tokenize(query)
        )

        sparse_ranking = np.argsort(
            bm25_scores
        )[::-1][:candidate_k].tolist()

        # Reciprocal Rank Fusion
        fused_ids = self.reciprocal_rank_fusion(
            [dense_ranking, sparse_ranking]
        )

        candidate_ids = fused_ids[:candidate_k]

        # Cross-Encoder reranking
        pairs = [
            [query, self.documents[i]]
            for i in candidate_ids
        ]

        rerank_scores = self.reranker.predict(
            pairs
        )

        reranked = sorted(
            zip(candidate_ids, rerank_scores),
            key=lambda x: float(x[1]),
            reverse=True
        )

        results = []

        for document_id, score in reranked[:top_k]:

            metadata = self.metadata[document_id]

            results.append({
                "text": self.documents[document_id],
                "source": metadata["source"],
                "page": metadata["page"],
                "chunk": metadata["chunk"],
                "citation": metadata["citation"],
                "rerank_score": float(score)
            })

        return results

    def save(self, directory):

        if self.faiss_index is None or self.bm25 is None:
            raise RuntimeError(
                "Build indexes before saving."
            )

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        faiss.write_index(
            self.faiss_index,
            str(directory / "clinical.faiss")
        )

        with open(
            directory / "documents.pkl",
            "wb"
        ) as f:

            pickle.dump(
                (self.documents, self.metadata),
                f
            )

        with open(
            directory / "bm25.pkl",
            "wb"
        ) as f:

            pickle.dump(
                self.bm25,
                f
            )

        print("RAG index saved:", directory)

    def load(self, directory):

        directory = Path(directory)

        required_files = [
            "clinical.faiss",
            "documents.pkl",
            "bm25.pkl"
        ]

        for filename in required_files:

            if not (directory / filename).exists():
                raise FileNotFoundError(
                    f"Missing index file: {filename}"
                )

        self.faiss_index = faiss.read_index(
            str(directory / "clinical.faiss")
        )

        with open(
            directory / "documents.pkl",
            "rb"
        ) as f:

            self.documents, self.metadata = pickle.load(f)

        with open(
            directory / "bm25.pkl",
            "rb"
        ) as f:

            self.bm25 = pickle.load(f)

        print("RAG index loaded successfully.")
        print("Indexed chunks:", len(self.documents))