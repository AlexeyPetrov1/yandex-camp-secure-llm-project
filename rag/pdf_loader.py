"""
Utilities for loading PDF documents into LangChain.

This module wraps the LangChain PyPDFLoader to extract text from PDF
files along with metadata about their source. Each page of a PDF is
returned as a separate `Document` with metadata specifying the file
name and page number. These documents can then be passed to a vector
store or BM25 retriever for indexing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from langchain.document_loaders import PyPDFLoader
from langchain.schema import Document


def load_pdf(path: str | Path) -> List[Document]:
    """Load a single PDF and return a list of page Documents.

    Each page is represented as its own `Document` instance. The
    metadata includes the source file name and the page number to
    facilitate citing sources in the final answer.
    """
    loader = PyPDFLoader(str(path))
    docs = loader.load()
    # Add custom source metadata for easier citation (file:page)
    file_name = Path(path).name
    for i, doc in enumerate(docs):
        doc.metadata.setdefault("source", f"{file_name}:{doc.metadata.get('page', i)}")
    return docs


def load_pdfs(paths: Iterable[str | Path]) -> List[Document]:
    """Load multiple PDFs and return a flat list of documents."""
    documents: List[Document] = []
    for path in paths:
        documents.extend(load_pdf(path))
    return documents
