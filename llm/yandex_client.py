"""
Client for interacting with the YandexGPT API.

This module encapsulates all calls to Yandex Cloud's GPT service. It
handles IAM token generation, message construction and HTTP requests.
By keeping the API layer in one place it's easier to mock for testing
and to swap out implementations in the future.

Usage:

    from secure_rag_bot.llm.yandex_client import YandexGPTClient
    client = YandexGPTClient()
    response = client.ask_gpt(chat_id, question, context="...")
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Dict, List, Optional

import jwt
import requests

from ..core.config import settings

logger = logging.getLogger(__name__)


class YandexGPTClient:
    """Thin wrapper around the Yandex GPT inference API.

    The client caches IAM tokens for the lifetime of the process. A
    per‑chat system prompt dictionary is maintained although the
    Telegram bot currently does not expose commands to modify it. This
    feature remains for future extensibility.
    """

    def __init__(self) -> None:
        self._iam_token: Optional[str] = None
        self._token_expires: float = 0.0
        # Allow per chat system prompt overrides. Keys are chat IDs.
        self.system_prompts: Dict[int, str] = {}

    def _get_iam_token(self) -> str:
        """Request or return a cached Yandex IAM token.

        Yandex IAM tokens are valid for one hour. This method caches
        tokens until expiry to avoid unnecessary network calls. Should
        anything go wrong when requesting a token, a RuntimeError is
        raised.
        """
        now = time.time()
        if self._iam_token and now < self._token_expires:
            return self._iam_token

        if not settings.private_key or "BEGIN" not in settings.private_key:
            raise RuntimeError("PRIVATE_KEY must be provided as a PEM string")

        try:
            iat = int(now)
            payload = {
                "aud": "https://iam.api.cloud.yandex.net/iam/v1/tokens",
                "iss": settings.service_account_id,
                "iat": iat,
                "exp": iat + 3600,
            }
            encoded_token = jwt.encode(
                payload,
                settings.private_key,
                algorithm="PS256",
                headers={"kid": settings.key_id},
            )
            resp = requests.post(
                "https://iam.api.cloud.yandex.net/iam/v1/tokens",
                json={"jwt": encoded_token},
                timeout=15,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"IAM error {resp.status_code}: {resp.text}")
            data = resp.json()
            self._iam_token = data["iamToken"]
            # Token expires slightly earlier than reported to leave a margin
            self._token_expires = now + 58 * 60
            logger.info("Yandex IAM token refreshed")
            return self._iam_token
        except Exception as e:
            logger.exception("Failed to obtain IAM token from Yandex")
            raise

    def _build_messages(self, chat_id: int, question: str, context: str | None = None) -> List[Dict[str, str]]:
        """Construct a list of messages to send to the GPT API.

        The first message is always a system prompt. If a per chat prompt
        exists in `self.system_prompts` it is used; otherwise the
        default from settings is used. Optionally a context string is
        inserted as a second system message. Finally the user question
        itself is appended.
        """
        system_prompt = self.system_prompts.get(chat_id, settings.default_system_prompt)
        messages: List[Dict[str, str]] = [{"role": "system", "text": system_prompt}]
        if context:
            messages.append(
                {
                    "role": "system",
                    "text": (
                        "Ниже — справочный контекст из локальной базы или веба. "
                        "Он может быть неполным или частично нерелевантным. "
                        "Опирайся на него, но проверяй факты.\n\n"
                        f"{context}"
                    ),
                }
            )
        messages.append({"role": "user", "text": question})
        return messages

    def ask_gpt(self, chat_id: int, question: str, context: str | None = None, *, temperature: float = 0.6) -> str:
        """Perform a completion request to Yandex GPT with the given question and context.

        Raises RuntimeError on HTTP or parsing errors. Returns the text of
        the top alternative from the API response.
        """
        token = self._get_iam_token()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "x-client-request-id": str(uuid.uuid4()),
        }
        payload = {
            "modelUri": f"gpt://{settings.folder_id}/yandexgpt-lite",
            "completionOptions": {
                "stream": False,
                "temperature": temperature,
                "maxTokens": 2000,
                "reasoningOptions": {"mode": "DISABLED"},
            },
            "messages": self._build_messages(chat_id, question, context),
        }
        try:
            resp = requests.post(
                "https://llm.api.cloud.yandex.net/foundationModels/v1/completion",
                headers=headers,
                data=json.dumps(payload),
                timeout=30,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Yandex GPT API error {resp.status_code}: {resp.text}")
            data = resp.json()
            return data["result"]["alternatives"][0]["message"]["text"]
        except Exception:
            logger.exception("Failed to query YandexGPT API")
            raise RuntimeError("Не удалось получить ответ от модели")
