from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from app.data.loaders import read_jsonl, write_json
from app.logging import log_progress
from app.schemas import CandidateMovie, RetrievalDocument


logger = logging.getLogger(__name__)


@dataclass
class ScoredDocument:
    doc: RetrievalDocument
    dense_score: float
    sparse_score: float
    final_score: float


class HybridRetriever:
    def __init__(
        self,
        docs_path: str | Path,
        embedding_model_name: str,
        index_dir: str | Path,
        dense_weight: float,
        sparse_weight: float,
    ) -> None:
        self.docs_path = Path(docs_path)
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model_name = embedding_model_name
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.docs = [RetrievalDocument(**row) for row in read_jsonl(self.docs_path)]
        self.doc_lookup = {doc.item_id: doc for doc in self.docs}

        self.model = SentenceTransformer(self.embedding_model_name)
        self.faiss_index: faiss.Index | None = None
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self._load_or_build()

    def _load_or_build(self) -> None:
        faiss_path = self.index_dir / "dense.faiss"
        vectorizer_path = self.index_dir / "sparse_vectorizer.pkl"
        tfidf_path = self.index_dir / "sparse_matrix.npy"
        manifest_path = self.index_dir / "manifest.json"

        if faiss_path.exists() and vectorizer_path.exists() and tfidf_path.exists():
            try:
                log_progress(
                    logger,
                    "loading_persisted_retrieval_indexes",
                    15,
                    faiss_path=str(faiss_path),
                    vectorizer_path=str(vectorizer_path),
                    tfidf_path=str(tfidf_path),
                )
                self.faiss_index = faiss.read_index(str(faiss_path))
                with vectorizer_path.open("rb") as file:
                    self.vectorizer = pickle.load(file)
                self.tfidf_matrix = np.load(tfidf_path)
                log_progress(logger, "retrieval_indexes_loaded", 100, documents=len(self.docs))
                return
            except Exception as exc:
                logger.warning("Persisted retrieval indexes are invalid, rebuilding them", exc_info=exc)

        log_progress(logger, "building_retrieval_indexes", 10, documents=len(self.docs))
        texts = [doc.text for doc in self.docs]
        log_progress(logger, "encoding_dense_embeddings", 30, documents=len(texts))
        dense_embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        self.faiss_index = faiss.IndexFlatIP(dense_embeddings.shape[1])
        self.faiss_index.add(dense_embeddings)
        faiss.write_index(self.faiss_index, str(faiss_path))

        log_progress(logger, "building_sparse_index", 70, documents=len(texts))
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self.tfidf_matrix = self.vectorizer.fit_transform(texts).astype(np.float32).toarray()
        with vectorizer_path.open("wb") as file:
            pickle.dump(self.vectorizer, file)
        np.save(tfidf_path, self.tfidf_matrix)

        write_json(
            manifest_path,
            {
                "docs_path": str(self.docs_path.resolve()),
                "documents": len(self.docs),
                "embedding_model_name": self.embedding_model_name,
            },
        )
        log_progress(logger, "retrieval_indexes_ready", 100, index_dir=str(self.index_dir))

    def search(self, query: str, top_k: int = 10) -> list[ScoredDocument]:
        if self.faiss_index is None or self.vectorizer is None or self.tfidf_matrix is None:
            raise RuntimeError("Retriever indexes are not initialized.")

        dense_query = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        dense_scores, dense_indices = self.faiss_index.search(dense_query, min(top_k * 3, len(self.docs)))

        sparse_query = self.vectorizer.transform([query]).astype(np.float32).toarray()
        sparse_scores = (self.tfidf_matrix @ sparse_query.T).ravel()

        candidates: dict[int, ScoredDocument] = {}
        for score, idx in zip(dense_scores[0], dense_indices[0], strict=False):
            if idx < 0:
                continue
            sparse_score = float(sparse_scores[idx])
            final_score = self.dense_weight * float(score) + self.sparse_weight * sparse_score
            candidates[idx] = ScoredDocument(
                doc=self.docs[idx],
                dense_score=float(score),
                sparse_score=sparse_score,
                final_score=final_score,
            )

        sparse_top_indices = np.argsort(sparse_scores)[::-1][: min(top_k * 3, len(self.docs))]
        for idx in sparse_top_indices:
            dense_score = candidates.get(idx).dense_score if idx in candidates else 0.0
            final_score = self.dense_weight * dense_score + self.sparse_weight * float(sparse_scores[idx])
            candidates[idx] = ScoredDocument(
                doc=self.docs[idx],
                dense_score=dense_score,
                sparse_score=float(sparse_scores[idx]),
                final_score=final_score,
            )

        merged = sorted(candidates.values(), key=lambda item: item.final_score, reverse=True)
        return merged[:top_k]

    def recommend_candidates(self, query: str, excluded_titles: set[str], top_k: int) -> list[CandidateMovie]:
        results = self.search(query=query, top_k=top_k * 2)
        candidates: list[CandidateMovie] = []
        seen_titles: set[str] = set()
        for item in results:
            normalized_title = item.doc.title.lower().strip()
            if normalized_title in excluded_titles or normalized_title in seen_titles:
                continue
            seen_titles.add(normalized_title)
            candidates.append(
                CandidateMovie(
                    item_id=item.doc.item_id,
                    title=item.doc.title,
                    text=item.doc.text,
                    score=item.final_score,
                    retrieval_score=item.final_score,
                    dense_score=item.dense_score,
                    sparse_score=item.sparse_score,
                    tags=item.doc.tags,
                    related_titles=item.doc.related_titles,
                    metadata=item.doc.metadata,
                )
            )
            if len(candidates) >= top_k:
                break
        return candidates
