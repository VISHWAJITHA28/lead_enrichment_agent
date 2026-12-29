"""The agent: a LangGraph state machine that decides where to browse, then extracts.

    open_home -> plan <-> visit
                   |
                   v
                extract -> search -> END

The first `plan` round always opens the standard pages (team, about, contact, ...), so
repeated runs start from the same content. After that it is the agentic step: the LLM sees
what has been found so far and picks the next pages, or stops. If it fails, rule-based link
scoring takes over.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
import unicodedata
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .browser import BrowserSession, FetchResult
from .cleaner import CleanPage, build_context, clean_page, estimate_tokens, find_emails, normalise_linkedin
from .config import Settings
from .links import Link, canonical, collect_links, discover_links, normalise_target, same_site, site_of
from .llm import LLMError, LLMExtractor
from .models import CompanyProfile, ExtractedLeader, Leader, PageRecord
from .search import WebSearch

log = logging.getLogger(__name__)
MAX_LINKEDIN_LOOKUPS = 5
MAX_PLAN_ROUNDS = 3
MAX_PAGES_PER_ROUND = 3
STANDARD_PAGES = 4  # opened first, without asking the LLM
MAX_LINKS_SHOWN = 40
PREVIEW_CHARS = 300
TITLE_WINDOW = 200  # characters around a name in which a job title must appear
# The lookbehinds skip titles such as "Chief of Staff to the CEO" and "Former CEO".
QUOTE_END_RE = re.compile(r'["\u201d]\W{1,5}$')  # a closing quote mark, then a space or dash
FOUNDER_RE = re.compile(r"(?<!to the )(?<!of the )(?<!former )\b(co-?founder|founder|ceo|chief executive)\b", re.I)
MIN_TOKENS = 40  # less text than this means the site gave us nothing useful


class AgentState(TypedDict):
    """Data passed between graph nodes. `profile` is the output record, filled in as we go."""
    target: str
    home_url: str
    profile: CompanyProfile
    home: FetchResult | None
    pages: list[CleanPage]
    links: dict[str, Link]   # every link seen so far, by URL
    visited: set[str]
    queue: list[str]         # pages chosen by the last plan step
    rounds: int


def has_founder(leaders: list[Leader]) -> bool:
    return any(FOUNDER_RE.search(person.title or "") for person in leaders)


def tidy(text: str) -> str:
    """Collapse whitespace and unify Unicode variants such as non-breaking hyphens."""
    return " ".join(re.sub(r"[\u2010-\u2013]", "-", unicodedata.normalize("NFKC", text)).split())


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _title_near_name(title: str, name: str, text: str) -> bool:
    """True if every word of the title occurs close to some mention of the name."""
    words = _words(title) - {"and", "of", "the", "at"}
    for match in re.finditer(re.escape(name.lower()), text):
        window = text[max(0, match.start() - TITLE_WINDOW):match.end() + TITLE_WINDOW]
        nearby = _words(window)
        if all(word in nearby or f"{word}s" in nearby for word in words):  # "our founders" supports "Founder"
            return True
    return False


def _only_quoted(name: str, text: str) -> bool:
    """True if every mention of the name directly follows a closing quote, as in a testimonial."""
    mentions = [m.start() for m in re.finditer(re.escape(name.lower()), text)]
    return bool(mentions) and all(QUOTE_END_RE.search(text[max(0, i - 10):i]) for i in mentions)


def _same_company(employer: str, company: str, domain: str) -> bool:
    """Compare whole words, so "Vapi Inc." matches Vapi but "Netflix" does not match x.com."""
    label = site_of(normalise_target(domain)).split(".")[0]
    given, expected = _words(employer), _words(company)
    return (label in given or "".join(re.findall(r"\w+", employer.lower())) == label
            or bool(given and expected) and (expected <= given or given <= expected))


def score_confidence(profile: CompanyProfile) -> float:
    """Completeness score from what was actually found, not the LLM's opinion of itself."""
    score = 0.20 * bool(profile.company_overview) + 0.15 * bool(profile.target_audience)
    score += 0.15 * bool(profile.contact_emails)
    if profile.leadership:
        score += 0.10 + 0.15 * has_founder(profile.leadership)
        score += 0.15 * sum(bool(p.linkedin_url) for p in profile.leadership) / len(profile.leadership)
    score += 0.10 * min(sum(page.ok for page in profile.pages), 4) / 4
    if any(p.source == "web_search" for p in profile.leadership):
        score -= 0.05  # third-party sources are less certain than the company's own site
    return round(max(0.0, min(1.0, score)), 2)


def verify_leaders(found: list[ExtractedLeader], text: str, linkedin_urls: set[str],
                   company: str, domain: str, source: str = "website") -> list[Leader]:
    """Keep only people the source supports: the hallucination guard.

    Drops invented names and people from other companies (such as quoted customers), and
    clears job titles and LinkedIn URLs that the source does not contain.
    """
    haystack = tidy(text).lower()
    leaders: dict[str, Leader] = {}
    for person in found:
        name = tidy(person.name)
        if not name or name.lower() not in haystack:
            log.warning("Dropped a name not present in the source: %r", person.name)
            continue
        if person.relationship != "team_member" or (
                person.employer and not _same_company(person.employer, company, domain)):
            log.info("Dropped %s: not shown to work at %s", name, company)
            continue
        if _only_quoted(name, haystack):  # does not rely on the LLM's own label
            log.info("Dropped %s: only appears as the author of a quote", name)
            continue
        title = tidy(person.title) if person.title else None
        if title and not _title_near_name(title, name, haystack):
            log.info("Cleared unsupported title for %s: %r", name, title)
            title = None
        url = normalise_linkedin(person.linkedin_url)
        url = url if url in linkedin_urls else None
        leaders.setdefault(name.lower(), Leader(
            name=name, title=title, linkedin_url=url,
            source=source, linkedin_source=source if url else None))
    return list(leaders.values())


def merge_leaders(site: list[Leader], web: list[Leader], add_new: bool = True) -> list[Leader]:
    """Fill gaps for people the website already named; put new web-search leaders first."""
    known = {person.name.lower(): person for person in site}
    new: list[Leader] = []
    for person in web:
        match = known.get(person.name.lower())
        if match is None:
            new.append(person)
            continue
        if person.title and not match.title:
            match.title, match.source = person.title, person.source  # the role came from the web
        if person.linkedin_url and not match.linkedin_url:
            match.linkedin_url, match.linkedin_source = person.linkedin_url, person.linkedin_source
    return (new if add_new else []) + site


def company_name_or_label(name: str | None, domain: str) -> str | None:
    """Turn a name that is only the domain ("vapi.ai") into "Vapi", so searches can match it."""
    site = site_of(normalise_target(domain))
    return site.split(".")[0].capitalize() if name and name.lower().removeprefix("www.") == site else name


class EnrichmentPipeline:
    def __init__(self, settings: Settings, browser: BrowserSession, llm: LLMExtractor,
                 search: WebSearch | None = None) -> None:
        self._settings = settings
        self._browser = browser
        self._llm = llm
        self._search = search
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        graph = StateGraph(AgentState)
        graph.add_node("open_home", self._open_home)
        graph.add_node("plan", self._plan)
        graph.add_node("visit", self._visit)
        graph.add_node("extract", self._extract)
        graph.add_node("search", self._enrich_from_search)
        graph.add_edge(START, "open_home")
        graph.add_conditional_edges("open_home", self._after_home, ["plan", "extract"])
        graph.add_conditional_edges("plan", self._after_plan, ["visit", "extract"])
        graph.add_conditional_edges("visit", self._after_visit, ["plan", "extract"])
        graph.add_conditional_edges("extract", self._after_extract, ["search", END])
        graph.add_edge("search", END)
        return graph.compile()

    async def enrich(self, target: str) -> CompanyProfile:
        """Process one domain. Always returns a profile, whatever goes wrong."""
        started = time.monotonic()
        profile = CompanyProfile(domain=target, scraped_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        try:
            await self._run(target, profile)
        except Exception as exc:  # last line of defence: one site must never stop the batch
            log.exception("Unexpected error for %s", target)
            profile.errors.append(f"Unexpected {type(exc).__name__}: {exc}")
        profile.confidence_score = score_confidence(profile) if profile.status != "failed" else 0.0
        profile.duration_seconds = round(time.monotonic() - started, 1)
        return profile

    async def _run(self, target: str, profile: CompanyProfile) -> None:
        try:
            home_url = normalise_target(target)
        except ValueError as exc:
            profile.errors.append(str(exc))
            return
        await self._graph.ainvoke(AgentState(
            target=target, home_url=home_url, profile=profile, home=None,
            pages=[], links={}, visited=set(), queue=[], rounds=0))

    # --- Routing -----------------------------------------------------------------

    def _page_budget(self, state: AgentState) -> int:
        return self._settings.max_pages - len(state["profile"].pages)

    def _after_home(self, state: AgentState) -> str:
        # No HTTP status means the host is unreachable, so other pages would fail too.
        reachable = state["home"] is not None and state["home"].status_code is not None
        return "plan" if reachable and self._page_budget(state) > 0 else "extract"

    @staticmethod
    def _after_plan(state: AgentState) -> str:
        return "visit" if state["queue"] else "extract"

    def _after_visit(self, state: AgentState) -> str:
        can_continue = (state["pages"] and state["rounds"] < MAX_PLAN_ROUNDS
                        and self._page_budget(state) > 0)
        return "plan" if can_continue else "extract"

    def _after_extract(self, state: AgentState) -> str:
        extracted = state["profile"].company_overview is not None
        return "search" if self._search and extracted else END

    # --- Nodes -------------------------------------------------------------------

    async def _open_home(self, state: AgentState) -> dict[str, Any]:
        home = await self._browser.fetch(state["home_url"])
        if not home.ok:
            state["profile"].errors.append(f"Homepage: {home.error}")
        return {"home": home, **self._absorb(state, [home])}

    async def _plan(self, state: AgentState) -> dict[str, Any]:
        """Open standard pages first, then let the LLM choose; fall back to rules if it cannot."""
        profile, home = state["profile"], state["home"]
        assert home is not None
        limit = min(MAX_PAGES_PER_ROUND, self._page_budget(state))
        if state["rounds"] == 0 and home.ok:
            standard = discover_links(home.html, home.url, min(STANDARD_PAGES, self._page_budget(state)), guess=False)
            if standard:
                profile.agent_trace.append(f"Standard pages first -> {', '.join(standard)}")
                return {"queue": standard, "rounds": 1}
        options = [link for url, link in state["links"].items() if url not in state["visited"]]
        options = sorted(options, key=lambda link: -link.score)[:MAX_LINKS_SHOWN]
        queue: list[str] = []
        if options:
            try:
                choice = await self._llm.choose_pages(self._briefing(state, options), profile.usage)
                ids = dict.fromkeys(i for i in choice.link_ids if 0 <= i < len(options))
                queue = [options[i].url for i in ids][:limit]
                profile.agent_trace.append(f"{choice.reason} -> {', '.join(queue) or 'stop browsing'}")
                return {"queue": queue, "rounds": state["rounds"] + 1}
            except LLMError as exc:
                log.warning("Planner unavailable, using link rules: %s", exc)
        # Also reached when the homepage was blocked or has no links: try common paths.
        ruled = discover_links(home.html if home.ok else "", home.url, self._settings.max_pages)
        queue = [url for url in ruled if url not in state["visited"]][:self._page_budget(state)]
        profile.agent_trace.append(f"Rule-based choice -> {', '.join(queue) or 'stop browsing'}")
        return {"queue": queue, "rounds": MAX_PLAN_ROUNDS}

    @staticmethod
    def _briefing(state: AgentState, options: list[Link]) -> str:
        """What the planner sees: short previews of visited pages plus numbered links."""
        seen = [f"- {p.url} | emails: {len(p.emails)} | LinkedIn profiles: {len(p.linkedin_urls)}\n"
                f"  {' '.join(p.markdown[:PREVIEW_CHARS].split())}" for p in state["pages"]]
        seen += [f"- {p.url} | failed: {p.error}" for p in state["profile"].pages if not p.ok]
        links = [f"{i}: {link.url} | {link.text}" for i, link in enumerate(options)]
        return (f"Target company: {state['target']}\n\nAlready visited:\n" + "\n".join(seen)
                + "\n\nCandidate links:\n" + "\n".join(links))

    async def _visit(self, state: AgentState) -> dict[str, Any]:
        results = await asyncio.gather(*(self._browser.fetch(url) for url in state["queue"]))
        assert state["home"] is not None
        for url, result in zip(state["queue"], results):
            if not same_site(result.url, state["home"].url):
                result.error = f"Redirected to another website: {result.url}"
                result.url = url  # record the page we asked for
        update = self._absorb(state, results)
        return {**update, "visited": update["visited"] | set(state["queue"]), "queue": []}

    @staticmethod
    def _absorb(state: AgentState, results: list[FetchResult]) -> dict[str, Any]:
        """Record fetch results, clean the good ones and add their links to the pool."""
        pages, links, visited = list(state["pages"]), dict(state["links"]), set(state["visited"])
        for result in results:
            state["profile"].pages.append(PageRecord(
                url=result.url, ok=result.ok, status_code=result.status_code, error=result.error))
            url = canonical(result.url)
            if not result.ok:
                log.warning("%s: %s", result.url, result.error)
            elif url not in visited:  # two links can redirect to the same page
                pages.append(clean_page(result.html, result.url, result.title))
                for link in collect_links(result.html, result.url):
                    links.setdefault(link.url, link)
            visited.add(url)
        return {"pages": pages, "links": links, "visited": visited}

    async def _extract(self, state: AgentState) -> dict[str, Any]:
        """Extract structured data from all pages, then verify it against the source."""
        profile, pages = state["profile"], state["pages"]
        context = build_context(pages, self._settings.max_context_tokens)
        if estimate_tokens(context) < MIN_TOKENS:
            profile.errors.append("No usable content could be retrieved")
            return {}

        # Emails come from the DOM, so they survive even if the LLM is down.
        profile.contact_emails = sorted(set().union(*(p.emails for p in pages)))
        profile.status = "partial"
        log.info("%s: sending ~%d tokens from %d pages", state["target"], estimate_tokens(context), len(pages))
        try:
            data = await self._llm.extract_company(state["target"], context, profile.usage)
        except LLMError as exc:
            profile.errors.append(str(exc))
            return {}

        profile.company_name = company_name_or_label(data.company_name, state["target"])
        profile.company_overview = tidy(data.company_overview) if data.company_overview else None
        profile.target_audience = tidy(data.target_audience) if data.target_audience else None
        on_page = find_emails(context)
        profile.contact_emails = sorted(
            set(profile.contact_emails) | {e.lower() for e in data.contact_emails if e.lower() in on_page})
        # Checked against the full pages: the context drops repeated lines, such as a repeated
        # quote, which would hide that the name below it belongs to a testimonial.
        full_text = "\n".join(p.markdown for p in pages)
        profile.leadership = verify_leaders(
            data.leadership, full_text, set().union(*(p.linkedin_urls for p in pages)),
            profile.company_name or state["target"], state["target"])
        if data.company_overview and data.target_audience:
            profile.status = "success"
        return {}

    async def _enrich_from_search(self, state: AgentState) -> dict[str, Any]:
        """Use web search for founders, job titles and LinkedIn URLs that the website did not provide."""
        assert self._search is not None
        profile = state["profile"]
        company = profile.company_name or state["target"]
        need_founder = not has_founder(profile.leadership)
        if need_founder or any(not p.title for p in profile.leadership):
            hits = await self._search.search(f"{company} ({profile.domain}) founders CEO")
            text = "\n\n".join(f"{h['title']}\n{h['url']}\n{h['content'][:1200]}" for h in hits)
            if text:
                try:
                    data = await self._llm.extract_leadership(f"{company} ({profile.domain})", text, profile.usage)
                    urls = {url for h in hits if (url := normalise_linkedin(h["url"]))}
                    found = verify_leaders(data.leadership, text, urls, company, state["target"], "web_search")
                    profile.leadership = merge_leaders(profile.leadership, found, add_new=need_founder)
                except LLMError as exc:
                    profile.errors.append(f"Leadership search: {exc}")

        missing = [p for p in profile.leadership if not p.linkedin_url][:MAX_LINKEDIN_LOOKUPS]
        urls = await asyncio.gather(*(self._search.find_linkedin(p.name, company) for p in missing))
        for person, url in zip(missing, urls):
            if url:
                person.linkedin_url, person.linkedin_source = url, "web_search"
        return {}
