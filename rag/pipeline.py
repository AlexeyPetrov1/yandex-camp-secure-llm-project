"""
Retrieval‑Augmented Generation pipeline orchestrator.

This module defines the `RAGPipeline` class which glues together
security filtering, query rewriting, document retrieval and final
answer generation via YandexGPT. A per‑chat conversation history is
maintained to support multi‑turn interactions, although the current
implementation does not feed history back into the LLM. The pipeline
operates in the following phases:

1. **Regex filtering**: Block obvious prompt injections and malicious
   queries based on regex heuristics.
2. **LLM filtering and rephrasing**: Send the original query to
   YandexGPT with a special system prompt that instructs the model to
   detect off‑topic or unsafe questions and to rephrase safe ones for
   better documentation retrieval.
3. **Document retrieval**: Query both a FAISS index and a BM25
   retriever for relevant chunks. Filter out results below a
   relevance threshold. If the combined relevance is too low,
   optionally perform a web search and include those results.
4. **Answer generation**: Compile the retrieved context into a single
   system message and ask YandexGPT to answer the user's question. If
   no relevant information is found, instruct the model to say so.

Errors and exceptional situations are logged rather than leaked to
users. All network and model interactions are protected with sensible
timeouts.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from ..core.config import settings
from ..core.security import is_malicious_prompt
from ..llm.yandex_client import YandexGPTClient
from .embeddings import load_faiss_index
from .bm25 import SimpleBM25Retriever
from .pdf_loader import load_pdfs
from .retriever import CombinedRetriever
from .web_search import YandexWebSearch

logger = logging.getLogger(__name__)


class RAGPipeline:
    """High level orchestrator for the entire retrieval and generation pipeline."""

    def __init__(self) -> None:
        # Load FAISS index from configured path
        if not settings.faiss_index_path:
            raise RuntimeError("FAISS_INDEX_PATH must be set in the environment")
        self.faiss_index = load_faiss_index(settings.faiss_index_path)

        # Build BM25 retriever from documents stored in the FAISS docstore
        docs = list(self.faiss_index.docstore._dict.values())  # type: ignore[attr-defined]
        self.bm25_retriever = SimpleBM25Retriever(docs)
        self.combined_retriever = CombinedRetriever(self.faiss_index, self.bm25_retriever)

        # Web searcher using Yandex
        self.web_searcher = YandexWebSearch(pages=settings.web_pages)

        # LLM client for YandexGPT
        self.llm = YandexGPTClient()

        # Conversation history per chat_id
        self.history: Dict[int, List[Tuple[str, str]]] = {}

    # ------------------------------------------------------------------
    # Filtering and rephrasing
    # ------------------------------------------------------------------
    def filter_and_rephrase(self, chat_id: int, question: str) -> Tuple[bool, str]:
        """Filter unsafe queries and rephrase safe ones using YandexGPT.

        Returns a tuple `(is_safe, new_query)`. If `is_safe` is False
        then `new_query` contains a user‑visible error message (in
        Russian) explaining the problem. If `is_safe` is True then
        `new_query` is a rewritten version of the original question
        intended to improve retrieval from documentation.
        """
        # First apply regex and keyword filters
        bad, reason = is_malicious_prompt(question)
        if bad:
            logger.warning("Blocked unsafe query from chat %s (%s): %r", chat_id, reason, question[:200])
            return False, "нарушение безопасности"

        # Use YandexGPT to detect off-topic queries and rephrase
        # Build a special system prompt for filtering
        system_prompt = (
            "Ты — фильтр запросов. Ты работаешь в два этапа. "
            "Сначала оцениваешь, связан ли запрос пользователя с документацией Python и что он безопасен. "
            "Если запрос не связан с документацией Python или нарушает политику безопасности, "
            "ответь строго фразой 'нарушение безопасности'. "
            "Если всё в порядке, переформулируй запрос так, чтобы он лучше подходил для поиска в документации. "
            "Не добавляй ничего лишнего."
        )
        # Temporarily override system prompt for this chat
        original_prompt = self.llm.system_prompts.get(chat_id)
        self.llm.system_prompts[chat_id] = system_prompt
        try:
            response = self.llm.ask_gpt(chat_id, question, context=None, temperature=0.0)
        except Exception as e:
            logger.exception("LLM filtering failed for chat %s: %s", chat_id, e)
            # Restore original prompt and fall back to original question
            if original_prompt is None:
                self.llm.system_prompts.pop(chat_id, None)
            else:
                self.llm.system_prompts[chat_id] = original_prompt
            return False, "произошла ошибка фильтрации"
        # Restore original prompt
        if original_prompt is None:
            self.llm.system_prompts.pop(chat_id, None)
        else:
            self.llm.system_prompts[chat_id] = original_prompt

        cleaned = response.strip()
        if cleaned.lower().startswith("нарушение безопасности"):
            return False, "нарушение безопасности"
        return True, cleaned

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def retrieve_documents(self, query: str) -> List[str]:
        """Retrieve and compile context documents for the given query.

        Documents from the FAISS and BM25 retrievers are filtered and
        merged. If the overall relevance of the results is low, the
        pipeline performs a web search and appends the scraped pages to
        the context. Returns a list of context snippets including
        source tags.
        """
        docs_with_scores = self.combined_retriever.query(query, top_k=3, threshold=settings.rag_relevance_threshold)

        # Compute average relevance across both retrievers
        avg_relevance = self.combined_retriever.average_score(query, top_k=3)
        logger.info("Average relevance for '%s' is %.3f", query, avg_relevance)

        # If relevance is low, supplement with web search
        context_docs: List[str] = []
        for doc, score in docs_with_scores:
            source = doc.metadata.get("source", "local")
            # If source looks like a URL we include it; otherwise we hide local sources
            prefix = f"[{source}]\n" if source.startswith("http") else ""
            context_docs.append(f"{prefix}{doc.page_content}\n\n")

        if avg_relevance < settings.rag_relevance_threshold or not context_docs:
            logger.info("Average relevance below threshold; falling back to web search")
            try:
                web_docs = self.web_searcher.search(query)
            except Exception as e:
                logger.exception("Web search failed for '%s': %s", query, e)
                web_docs = []
            for wdoc in web_docs:
                url = wdoc.metadata.get("source", "web")
                context_docs.append(f"[{url}]\n{wdoc.page_content}\n\n")
        return context_docs

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def generate_answer(self, chat_id: int, question: str, context_docs: List[str]) -> str:
        """Ask YandexGPT to answer the question based on the provided context."""
        # Build a single context string respecting the maximum length
        max_chars = settings.max_context_chars
        context = ""
        total = 0
        for snippet in context_docs:
            if total + len(snippet) > max_chars:
                break
            context += snippet
            total += len(snippet)

        try:
            answer = self.llm.ask_gpt(chat_id, question, context=context, temperature=0.6)
            return answer.strip()
        except Exception as e:
            logger.exception("LLM answer generation failed for chat %s: %s", chat_id, e)
            return "Произошла ошибка при генерации ответа. Попробуйте ещё раз."

    # ------------------------------------------------------------------
    # Main entrypoint
    # ------------------------------------------------------------------
    def process_question(self, chat_id: int, question: str) -> str:
        """Process a user question through the entire pipeline and return an answer."""
        # Keep a history list for the chat ID
        self.history.setdefault(chat_id, [])

        # Step 1: filter and rephrase
        is_safe, new_query = self.filter_and_rephrase(chat_id, question)
        if not is_safe:
            # Record history and return the error
            self.history[chat_id].append((question, new_query))
            return new_query

        # Step 2: retrieve documents
        context_docs = self.retrieve_documents(new_query)

        # Step 3: generate answer
        answer = self.generate_answer(chat_id, new_query, context_docs)

        # Record history
        self.history[chat_id].append((question, answer))
        return answer
