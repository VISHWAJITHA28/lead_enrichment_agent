"""Command-line entry point: python main.py postman.com supabase.com vapi.ai"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from playwright.async_api import Error as PlaywrightError

from enricher.browser import BrowserSession
from enricher.config import ConfigError, Settings
from enricher.llm import LLMExtractor
from enricher.models import CompanyProfile
from enricher.pipeline import EnrichmentPipeline
from enricher.search import WebSearch

DEFAULT_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]


def save(profiles: list[CompanyProfile], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([p.model_dump() for p in profiles], indent=2, ensure_ascii=False), encoding="utf-8")


def print_summary(p: CompanyProfile) -> None:
    cost = "n/a" if p.usage.estimated_cost_usd is None else f"${p.usage.estimated_cost_usd:.5f}"
    print(f"\n[{p.status.upper()}] {p.domain}  confidence={p.confidence_score}  time={p.duration_seconds}s\n"
          f"  pages: {sum(x.ok for x in p.pages)}/{len(p.pages)} ok   emails: {len(p.contact_emails)}   "
          f"leaders: {len(p.leadership)}\n"
          f"  tokens: {p.usage.input_tokens} in / {p.usage.output_tokens} out   cost: {cost}")
    for step in p.agent_trace:
        print(f"  agent: {step}")
    for error in p.errors:
        print(f"  ! {error}")


async def run(domains: list[str], output: Path, settings: Settings) -> list[CompanyProfile]:
    profiles: list[CompanyProfile] = []
    llm = LLMExtractor(settings)
    search = WebSearch(settings.tavily_api_key) if settings.tavily_api_key else None
    try:
        async with BrowserSession(settings.page_timeout_ms) as browser:
            pipeline = EnrichmentPipeline(settings, browser, llm, search)
            for domain in domains:  # one at a time, to stay inside LLM rate limits
                profiles.append(await pipeline.enrich(domain))
                save(profiles, output)  # after each domain, so an interrupted run keeps its results
                print_summary(profiles[-1])
    finally:
        await llm.close()
        if search:
            await search.close()
    return profiles


def main() -> int:
    parser = argparse.ArgumentParser(description="Enrich company domains into structured profiles.")
    parser.add_argument("domains", nargs="*", default=DEFAULT_DOMAINS, help="e.g. postman.com vapi.ai")
    parser.add_argument("-o", "--output", type=Path, default=Path("output.json"))
    parser.add_argument("-v", "--verbose", action="store_true", help="show progress logs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("enricher").setLevel(logging.INFO if args.verbose else logging.WARNING)

    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    try:
        profiles = asyncio.run(run(list(dict.fromkeys(args.domains)), args.output, settings))
    except PlaywrightError as exc:
        print(f"Browser failed to start. Did you run 'playwright install chromium'?\n{exc}", file=sys.stderr)
        return 2
    print(f"\nSaved {len(profiles)} profile(s) to {args.output}")
    return 0 if any(p.status != "failed" for p in profiles) else 1


if __name__ == "__main__":
    sys.exit(main())
