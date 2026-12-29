"""Headless Chromium wrapper. `fetch` reports failures as data and never raises."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from playwright.async_api import Browser, BrowserContext, Error, Playwright, Route, async_playwright
from playwright.async_api import TimeoutError as PlaywrightTimeout

log = logging.getLogger(__name__)

BLOCKED_RESOURCES = {"image", "media", "font"}
BLOCK_TITLES = ("just a moment", "attention required", "access denied", "verify you are human",
                "security check", "are you a robot")
RETRY_STATUSES = {408, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 2


@dataclass
class FetchResult:
    url: str
    html: str = ""
    title: str = ""
    status_code: int | None = None
    error: str | None = None
    retryable: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None


class BrowserSession:
    """Async context manager that owns one Chromium instance for the whole run."""

    def __init__(self, timeout_ms: int, concurrency: int = 3) -> None:
        self._timeout = timeout_ms
        self._slots = asyncio.Semaphore(concurrency)
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None

    async def __aenter__(self) -> "BrowserSession":
        self._playwright = await async_playwright().start()
        try:
            await self._ensure_context()
        except BaseException:
            await self._playwright.stop()
            raise
        return self

    async def __aexit__(self, *_: object) -> None:
        try:
            if self._browser:
                await self._browser.close()
        finally:
            if self._playwright:
                await self._playwright.stop()

    async def _ensure_context(self) -> BrowserContext:
        """Return a live context, relaunching Chromium if it crashed."""
        assert self._playwright is not None
        if self._browser is None or not self._browser.is_connected() or self._context is None:
            self._browser = await self._playwright.chromium.launch(headless=True)
            self._context = await self._browser.new_context(
                locale="en-US", viewport={"width": 1366, "height": 900})
            await self._context.route("**/*", self._filter_request)
        return self._context

    @staticmethod
    async def _filter_request(route: Route) -> None:
        try:
            if route.request.resource_type in BLOCKED_RESOURCES:
                await route.abort()
            else:
                await route.continue_()
        except Error:
            pass  # the page closed while the request was in flight

    async def fetch(self, url: str) -> FetchResult:
        """Load a page, retrying once on timeouts and temporary server errors."""
        async with self._slots:
            for attempt in range(1, MAX_ATTEMPTS + 1):
                result = await self._load(url)
                if result.ok or not result.retryable or attempt == MAX_ATTEMPTS:
                    break
                log.info("Retrying %s after: %s", url, result.error)
                await asyncio.sleep(2 * attempt)
            return result

    async def _load(self, url: str) -> FetchResult:
        page = None
        try:
            page = await (await self._ensure_context()).new_page()
            response = await page.goto(url, wait_until="domcontentloaded", timeout=self._timeout)
            try:
                # Give client-side rendering time; analytics can keep the network busy forever.
                await page.wait_for_load_state("networkidle", timeout=6_000)
            except PlaywrightTimeout:
                pass
            await page.evaluate("window.scrollTo(0, document.documentElement.scrollHeight)")
            await page.wait_for_timeout(500)

            status = response.status if response else None
            result = FetchResult(url=page.url, html=await page.content(),
                                 title=await page.title(), status_code=status)
            if any(marker in result.title.lower() for marker in BLOCK_TITLES) or status in (401, 403):
                result.error = f"Blocked by the site (HTTP {status})"
            elif status is not None and status >= 400:
                result.error = f"HTTP {status}"
                result.retryable = status in RETRY_STATUSES
            return result
        except PlaywrightTimeout:
            return FetchResult(url=url, error=f"Timed out after {self._timeout} ms", retryable=True)
        except Error as exc:
            reason = exc.message.splitlines()[0]
            permanent = "ERR_NAME_NOT_RESOLVED" in reason or "ERR_CERT" in reason
            return FetchResult(url=url, error=reason, retryable=not permanent)
        finally:
            if page:
                try:
                    await page.close()
                except Error:
                    pass
