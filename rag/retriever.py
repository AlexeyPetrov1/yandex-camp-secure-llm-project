"""
High level retrieval orchestration for FAISS and BM25.

This module defines a `CombinedRetriever` class that wraps a FAISS index
and a simple BM25 retriever. It performs the query against both
retrievers, filters out results below a configured relevance
threshold and merges the results by averaging their scores. It also
provides helper methods to compute aggregate statistics used to decide
whether to fall back to web search.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from langchain.schema import Document
from langchain.vectorstores import FAISS

from .bm25 import SimpleBM25Retriever

logger = logging.getLogger(__name__)


class CombinedRetriever:
    """Combine FAISS and BM25 retrieval for better recall.

    The retriever queries both the FAISS vector store and the BM25
    retriever. It keeps only those results whose individual scores are
    above a given threshold. Results from both retrievers are then
    merged by averaging their scores. Missing scores are treated as
    zero when averaging.
    """

    def __init__(self, faiss_index: FAISS, bm25_retriever: SimpleBM25Retriever) -> None:
        self.faiss_index = faiss_index
        self.bm25_retriever = bm25_retriever

    def query(self, query: str, *, top_k: int = 3, threshold: float = 0.7) -> List[Tuple[Document, float]]:
        """Retrieve documents matching `query` above `threshold`.

        Returns a list of `(Document, avg_score)` sorted by `avg_score`
        descending. If no document meets the threshold in either retriever
        the returned list will be empty.
        """
        results: Dict[str, Dict[str, Optional[float]]] = defaultdict(lambda: {"faiss": None, "bm25": None})

        # Query FAISS vector store
        try:
            faiss_hits = self.faiss_index.similarity_search_with_relevance_scores(query, k=top_k)
        except Exception as e:
            logger.exception("FAISS retrieval failed: %s", e)
            faiss_hits = []
        for doc, score in faiss_hits:
            if score >= threshold:
                key = doc.page_content[:1000]  # Use truncated text as dedup key
                results[key]["doc"] = doc
                results[key]["faiss"] = float(score)

        # Query BM25 retriever
        try:
            bm25_hits = self.bm25_retriever.query(query, top_k=top_k)
        except Exception as e:
            logger.exception("BM25 retrieval failed: %s", e)
            bm25_hits = []
        for doc, score in bm25_hits:
            if score >= threshold:
                key = doc.page_content[:1000]
                results[key]["doc"] = doc
                results[key]["bm25"] = float(score)

        # Compute averaged scores
        merged: List[Tuple[Document, float]] = []
        for key, entry in results.items():
            doc: Optional[Document] = entry.get("doc")  # type: ignore[assignment]
            if doc is None:
                continue
            faiss_score = entry.get("faiss") or 0.0
            bm25_score = entry.get("bm25") or 0.0
            avg_score = (faiss_score + bm25_score) / 2.0
            merged.append((doc, avg_score))

        # Sort by average score descending
        merged.sort(key=lambda t: t[1], reverse=True)
        return merged

    def average_score(self, query: str, *, top_k: int = 3) -> float:
        """Compute the mean of FAISS and BM25 scores for the top results.

        This method is used to decide whether to fall back to web search.
        It returns the average of the mean FAISS score and the mean
        BM25 score for the top k results. Missing results count as zero.
        """
        # Collect raw scores
        faiss_scores: List[float] = []
        try:
            for _, score in self.faiss_index.similarity_search_with_relevance_scores(query, k=top_k):
                faiss_scores.append(float(score))
        except Exception as e:
            logger.exception("FAISS retrieval failed during averaging: %s", e)

        bm25_scores: List[float] = []
        try:
            for _, score in self.bm25_retriever.query(query, top_k=top_k):
                bm25_scores.append(float(score))
        except Exception as e:
            logger.exception("BM25 retrieval failed during averaging: %s", e)

        # Compute means; treat empty list as zero
        faiss_mean = sum(faiss_scores) / len(faiss_scores) if faiss_scores else 0.0
        bm25_mean = sum(bm25_scores) / len(bm25_scores) if bm25_scores else 0.0
        return (faiss_mean + bm25_mean) / 2.0
