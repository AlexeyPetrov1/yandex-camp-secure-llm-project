"""
Vector store and embedding utilities for the RAG pipeline.

This module abstracts the loading and creation of a FAISS index for
document embeddings. It also exposes a function to obtain a shared
embedding model. By centralising these operations we avoid
initialising heavy models multiple times and make it easy to swap
embedding backends in the future.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List

from langchain.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain.vectorstores import FAISS

from ..core.config import settings

logger = logging.getLogger(__name__)


_embedding_model: HuggingFaceEmbeddings | None = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Lazily instantiate and return a HuggingFace embedding model.

    The model is created only once per process and reused for all
    subsequent calls. The `sentence-transformers/all-mpnet-base-v2` model
    offers good multilingual performance while remaining compact. If
    you need a different model, override this function accordingly.
    """
    global _embedding_model
    if _embedding_model is None:
        # Use a multilingual model to support Russian and English text.
        model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        _embedding_model = HuggingFaceEmbeddings(model_name=model_name)
        logger.info("Embedding model '%s' initialised", model_name)
    return _embedding_model


def load_faiss_index(path: str | Path) -> FAISS:
    """Load a FAISS index from disk.

    The index must have been saved using `FAISS.save_local()`. The
    embedding model used at saving time should match the one returned by
    `get_embedding_model()`. A RuntimeError is raised if loading
    fails.
    """
    embedder = get_embedding_model()
    try:
        index = FAISS.load_local(str(path), embedder)
        logger.info("Loaded FAISS index from %s", path)
        return index
    except Exception as e:
        logger.exception("Failed to load FAISS index from %s", path)
        raise RuntimeError(f"Failed to load FAISS index from {path}: {e}")


def build_faiss_index(docs: Iterable[Document], index_path: str | Path | None = None) -> FAISS:
    """Create a FAISS index from a collection of documents and optionally save it.

    If `index_path` is provided, the index is saved to that path using
    `FAISS.save_local()`. Returns the in‑memory index regardless of
    whether it was saved.
    """
    embedder = get_embedding_model()
    vectorstore = FAISS.from_documents(list(docs), embedder)
    logger.info("FAISS index built from %d documents", len(vectorstore.index_to_docstore_id))
    if index_path:
        vectorstore.save_local(str(index_path))
        logger.info("FAISS index saved to %s", index_path)
    return vectorstore
