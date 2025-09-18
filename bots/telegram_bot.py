"""
Telegram bot entry point for the secure RAG bot.

This module defines a Telegram bot that delegates all heavy lifting to
the `RAGPipeline`. It supports basic commands and text messages. Each
incoming message is processed asynchronously to avoid blocking the
Telegram polling loop. File uploads are validated and uploaded to
object storage before being indexed on the fly. Conversation history
is preserved per chat.
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from datetime import datetime
from typing import Optional

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from ..core.config import settings
from ..core.logging import configure_logging
from ..core.security import verify_file_safe
from ..core.s3 import make_s3_client
from ..rag.pipeline import RAGPipeline
from ..rag.pdf_loader import load_pdfs
from ..rag.embeddings import get_embedding_model
from ..rag.bm25 import SimpleBM25Retriever

logger = logging.getLogger(__name__)


class TelegramRAGBot:
    """Encapsulates the Telegram bot and its handlers."""

    def __init__(self, pipeline: RAGPipeline) -> None:
        self.pipeline = pipeline
        configure_logging()
        # Trigger a test token refresh at startup to fail fast
        try:
            self.pipeline.llm._get_iam_token()
            logger.info("Initial IAM token acquired at %s", datetime.now().isoformat(timespec="seconds"))
        except Exception:
            logger.exception("Unable to obtain initial IAM token")

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle the /start command."""
        msg = update.effective_message
        if msg:
            await msg.reply_text(
                "Привет! Я бот для поиска информации в документации Python и генерации ответов. "
                "Просто отправьте мне вопрос."
            )

    async def handle_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle plain text messages (questions)."""
        msg = update.effective_message
        if not msg:
            return
        user_message = (msg.text or msg.caption or "").strip()
        if not user_message:
            await msg.reply_text("Пожалуйста, введите текст вопроса.")
            return

        try:
            await context.bot.send_chat_action(chat_id=msg.chat_id, action=ChatAction.TYPING)
            answer = await asyncio.to_thread(self.pipeline.process_question, msg.chat_id, user_message)
            await msg.reply_text(answer)
        except Exception as e:
            logger.exception("Failed to handle message: %s", e)
            await msg.reply_text("Произошла ошибка при обработке запроса. Попробуйте позже.")

    async def handle_document(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle uploaded documents (PDFs or text files)."""
        msg = update.effective_message
        if not msg or not msg.document:
            return
        doc = msg.document
        # Enforce size limit
        if doc.file_size and doc.file_size > settings.max_upload_mb * 1024 * 1024:
            await msg.reply_text(
                f"Файл {doc.file_name} слишком большой. Лимит {settings.max_upload_mb} МБ."
            )
            return
        await msg.reply_text(f"Получил файл {doc.file_name or ''}. Проверяю безопасность...")
        tg_file = await context.bot.get_file(doc.file_id)
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_path = tmp.name
        try:
            await tg_file.download_to_drive(tmp_path)
            ok, reason = verify_file_safe(tmp_path, doc.file_name or "", max_mb=settings.max_upload_mb)
            if not ok:
                os.remove(tmp_path)
                await msg.reply_text(f"Отклонено: {reason}")
                return
            # Upload to S3
            key_name = doc.file_name or os.path.basename(tmp_path)
            safe_key = f"{settings.s3_prefix}{key_name}"
            s3 = make_s3_client()
            try:
                s3.upload_file(tmp_path, settings.s3_bucket, safe_key)
            except Exception as e:
                await msg.reply_text(f"Не удалось загрузить в S3: {e}")
                return
            # Index the file locally: update BM25 and FAISS
            docs = load_pdfs([tmp_path])
            if docs:
                try:
                    # Rebuild BM25 retriever with the new documents appended
                    all_docs = self.pipeline.bm25_retriever.documents + docs
                    self.pipeline.bm25_retriever = SimpleBM25Retriever(all_docs)
                    # Add to FAISS index
                    embedder = get_embedding_model()
                    self.pipeline.faiss_index.add_documents(docs, embedder)
                    await msg.reply_text(f"Готово: s3://{settings.s3_bucket}/{safe_key}")
                except Exception as e:
                    logger.exception("Failed to index uploaded documents: %s", e)
                    await msg.reply_text("Файл загружен, но не удалось обновить индекс.")
            else:
                await msg.reply_text(f"Файл загружен как s3://{settings.s3_bucket}/{safe_key}, но текст извлечь не удалось.")
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    async def run(self) -> None:
        """Start the Telegram bot."""
        application = Application.builder().token(settings.telegram_token).build()
        application.add_handler(CommandHandler("start", self.start))
        # Accept document uploads
        application.add_handler(MessageHandler(filters.Document.ALL, self.handle_document))
        # All other text messages
        application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_text))
        logger.info("Запуск Telegram бота...")
        application.run_polling()


def main() -> None:
    pipeline = RAGPipeline()
    bot = TelegramRAGBot(pipeline)
    asyncio.run(bot.run())


if __name__ == "__main__":
    main()
