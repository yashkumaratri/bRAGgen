"""Curated web search over trusted medical domains (optional; off by default).

Uses the ``duckduckgo_search`` package when installed. Only results whose host matches
``cfg.web_domains`` are kept, and page text is extracted with BeautifulSoup.
"""
from __future__ import annotations

import logging
import re
from typing import List
from urllib.parse import urlparse

from .base import Document, extract_keywords

logger = logging.getLogger(__name__)


class WebRetriever:
    def __init__(self, cfg):
        self.cfg = cfg

    def _allowed(self, url: str) -> bool:
        host = urlparse(url).netloc.lower()
        return any(host == d or host.endswith("." + d) for d in self.cfg.web_domains)

    def search(self, query_text: str) -> List[Document]:
        try:
            from duckduckgo_search import DDGS
        except Exception:
            logger.warning("duckduckgo_search not installed; web retrieval skipped")
            return []
        sites = " OR ".join(f"site:{d}" for d in self.cfg.web_domains)
        q = f"bariatric surgery {query_text} ({sites})"
        try:
            with DDGS(proxy=self.cfg.web_proxy, timeout=self.cfg.web_timeout_sec) as ddgs:
                results = list(ddgs.text(q, max_results=self.cfg.web_max_results * 3,
                                         region="wt-wt", safesearch="moderate"))
        except Exception as e:
            logger.warning("Web search failed: %s", e)
            return []
        docs: List[Document] = []
        for r in results:
            url = r.get("href", "")
            if not url or not self._allowed(url):
                continue
            body = self._page_text(url) or r.get("body", "")
            if not body:
                continue
            title = r.get("title", "")
            docs.append(Document(text=f"{title}. {body}".strip(), source="web", title=title,
                                 url=url, keywords=extract_keywords(title + " " + body[:1000])))
            if len(docs) >= self.cfg.web_max_results:
                break
        return docs

    def _page_text(self, url: str, max_chars: int = 3000) -> str:
        try:
            import requests
            from bs4 import BeautifulSoup
            resp = requests.get(url, timeout=self.cfg.web_timeout_sec,
                                headers={"User-Agent": "Mozilla/5.0 (compatible; braggen/1.0)"})
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()
            root = soup.find("article") or soup.find("main") or soup.body or soup
            paras = [p.get_text(" ", strip=True) for p in root.find_all(["p", "li"])]
            text = "\n".join(p for p in paras if len(p) > 50)
            text = re.sub(r"\[\d+(?:[,–-]\d+)*\]", "", text)
            return text[:max_chars]
        except Exception as e:
            logger.info("Could not extract %s: %s", url, e)
            return ""
