"""
Simple BM25 retrieval over a collection of documents.

This module wraps the `rank_bm25` implementation to build a BM25 index
for a set of LangChain `Document` instances. It provides a `query`
method that returns the top N documents along with their BM25 scores.
The underlying tokenisation is intentionally simple: tokens are
defined as sequences of alphanumeric characters. This strikes a
balance between performance and relevance without pulling in heavy
morphological analysers. If you require language specific
tokenisation consider extending the `_tokenise` function.
"""

from __future__ import annotations

import logging
import re
from typing import Iterable, List, Tuple

from langchain.schema import Document
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


def _tokenise(text: str) -> List[str]:
    """Split text into tokens for BM25.

    The tokeniser lowercases the input and extracts contiguous
    alphanumeric sequences. Hyphens and other punctuation are treated
    as delimiters. Feel free to adapt this function to your needs.
    """
    return re.findall(r"\w+", text.lower(), re.UNICODE)


class SimpleBM25Retriever:
    """A lightweight BM25 retriever using rank_bm25."""

    def __init__(self, documents: Iterable[Document]):
        self.documents: List[Document] = list(documents)
        self.corpus_tokens: List[List[str]] = [_tokenise(doc.page_content) for doc in self.documents]
        self.bm25 = BM25Okapi(self.corpus_tokens)
        logger.info("BM25 retriever initialised with %d documents", len(self.documents))

    def query(self, query: str, top_k: int = 3) -> List[Tuple[Document, float]]:
        """Return the top_k documents and their scores for a query.

        The scores are raw BM25 scores; they are not normalised. A
        higher score indicates a more relevant document. If fewer than
        `top_k` documents are available, all are returned.
        """
        q_tokens = _tokenise(query)
        scores = self.bm25.get_scores(q_tokens)
        if not scores:
            return []
        # Get indices of documents sorted by score descending
        indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self.documents[i], float(scores[i])) for i in indices]
