"""
Simple web search using Yandex and page scraping.

This module implements a naive interface over Yandex web search. It
submits a query to Yandex, extracts the URLs of the top search
results and fetches their contents. The fetched pages are stripped of
HTML tags and scripts to produce plain text suitable for inclusion
into the retrieval context. Because Yandex does not provide a free
HTML API, this implementation scrapes the standard search results page
and thus may break if Yandex changes its layout. Error handling is
liberal: failures to fetch or parse pages are logged and silently
skipped.
"""

from __future__ import annotations

import logging
import re
import time
from typing import List

import requests
from bs4 import BeautifulSoup
from langchain.schema import Document

logger = logging.getLogger(__name__)


class YandexWebSearch:
    """Perform a Yandex search and scrape the top results."""

    BASE_URL = "https://yandex.ru/search/"

    def __init__(self, pages: int = 3, timeout: int = 10) -> None:
        self.pages = pages
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:109.0) "
                    "Gecko/20100101 Firefox/117.0"
                )
            }
        )

    def search(self, query: str) -> List[Document]:
        """Search Yandex and return documents for the top results."""
        params = {"text": query, "numdoc": self.pages}
        try:
            resp = self.session.get(self.BASE_URL, params=params, timeout=self.timeout)
            resp.raise_for_status()
        except Exception as e:
            logger.warning("Yandex search request failed: %s", e)
            return []
        urls = self._extract_result_urls(resp.text)
        documents: List[Document] = []
        for url in urls[: self.pages]:
            try:
                text = self._fetch_page_text(url)
                if text:
                    documents.append(Document(page_content=text, metadata={"source": url}))
            except Exception as e:
                logger.info("Failed to fetch or parse %s: %s", url, e)
                continue
        return documents

    def _extract_result_urls(self, html: str) -> List[str]:
        """Parse search results HTML and return a list of result URLs."""
        soup = BeautifulSoup(html, "html.parser")
        urls: List[str] = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            # Filter out Yandex internal links and tracking parameters
            if href.startswith("https://") and "yandex" not in href:
                urls.append(href)
            if len(urls) >= self.pages:
                break
        return urls

    def _fetch_page_text(self, url: str) -> str:
        """Fetch the contents of a page and return visible text."""
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        # Remove scripts and styles
        for element in soup(["script", "style", "noscript"]):
            element.decompose()
        text = soup.get_text(separator="\n")
        # Condense multiple whitespace and drop very short lines
        lines = [re.sub("\s+", " ", line).strip() for line in text.splitlines()]
        lines = [line for line in lines if len(line) > 30]
        return "\n".join(lines[: 20])  # limit to first 20 meaningful lines to control size
