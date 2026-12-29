"""Optional Tavily web search. Every failure degrades to 'no results'."""
from __future__ import annotations

import logging
import re

import httpx

from .cleaner import normalise_linkedin

log = logging.getLogger(__name__)


def _contains(text: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase.lower())}(?!\w)", text.lower()) is not None


class WebSearch:
    def __init__(self, api_key: str, url: str = "https://api.tavily.com/search") -> None:
        self._url = url
        self._client = httpx.AsyncClient(timeout=20, headers={"Authorization": f"Bearer {api_key}"})

    async def close(self) -> None:
        await self._client.aclose()

    async def search(self, query: str, domains: list[str] | None = None) -> list[dict[str, str]]:
        body: dict[str, object] = {"query": query, "max_results": 5}
        if domains:
            body["include_domains"] = domains
        try:
            response = await self._client.post(self._url, json=body)
            response.raise_for_status()
            return [{key: str(item.get(key) or "") for key in ("title", "url", "content")}
                    for item in response.json().get("results", [])]
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            log.warning("Search failed for %r: %s", query, exc)
            return []

    async def find_linkedin(self, name: str, company: str) -> str | None:
        """Accept a profile only if the result names both the person and the company."""
        for item in await self.search(f"{name} {company} LinkedIn", ["linkedin.com"]):
            url = normalise_linkedin(item["url"])
            # Some results have only a URL as title; the profile's name then heads the content.
            heading = item["content"].lstrip("# ")[:len(name)]
            if url and _contains(f"{item['title']} {heading}", name) and _contains(f"{item['title']} {item['content']}", company):
                return url
        return None
