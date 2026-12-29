"""End-to-end tests: a real browser and the real OpenAI SDK against local fake servers."""
from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from enricher.browser import BrowserSession
from enricher.cleaner import CleanPage, build_context, clean_page, estimate_tokens, normalise_linkedin
from enricher.config import Settings
from enricher.links import discover_links, normalise_target, same_site
from enricher.llm import LLMExtractor
from enricher.models import CompanyProfile, ExtractedLeader, Leader, PageRecord
from enricher.pipeline import (EnrichmentPipeline, company_name_or_label, has_founder, merge_leaders,
                               score_confidence, verify_leaders)
from enricher.search import WebSearch

HOME = """<html><head><title>Acorn</title><style>.x{color:red}</style></head><body>
<nav><a href="/about">About</a><a href="/pricing">Pricing</a><a href="/contact">Contact</a></nav>
<div id="app"></div><footer>hello@acorn.dev</footer>
<script>document.getElementById('app').innerHTML =
 '<h1>Acorn stores data for backend developers</h1><p>' + 'Acorn is a hosted database. '.repeat(12) + '</p>'</script>
</body></html>"""
ABOUT = """<html><title>About</title><body><h1>Team</h1><p>Jane Roe, CEO
<a href="https://linkedin.com/in/jane-roe/?x=1"><svg></svg></a></p><p>Sam Poe, CTO</p><a href="/crew">Meet the crew</a></body></html>"""
# The same testimonial twice: the second quote is removed as a repeated line, its author is not.
CREW = """<h1>Crew</h1><p>Contact crew@acorn.dev</p><p>"Acorn is great."</p><p>Kim Day, Co-founder, Big Bank</p>
<p>Need help?</p><p>"Acorn is great."</p><p>Kim Day Co-founder</p>"""
ANSWER = {
    "company_name": "Acorn", "company_overview": "Acorn is a hosted database. It serves developers.",
    "target_audience": "Backend developers", "contact_emails": ["invented@acorn.dev"],
    "leadership": [
        {"name": "Jane Roe", "title": "CEO", "linkedin_url": "https://www.linkedin.com/in/jane-roe",
         "employer": "Acorn", "relationship": "team_member"},
        {"name": "Sam Poe", "title": "CTO", "linkedin_url": "https://www.linkedin.com/in/made-up",
         "employer": None, "relationship": "team_member"},
        {"name": "Ghost Person", "title": "CFO", "linkedin_url": None,
         "employer": None, "relationship": "team_member"},
        {"name": "Kim Day", "title": "Co-founder", "linkedin_url": None,  # a customer the LLM mislabels
         "employer": None, "relationship": "team_member"}]}


class Handler(BaseHTTPRequestHandler):
    llm_replies: list[tuple[int, str]] = []
    llm_requests: list[dict] = []
    planner_down = False
    crew_redirect: str | None = None  # when set, /crew redirects there

    def log_message(self, *_): ...

    def _send(self, code: int, body: str, kind: str = "text/html") -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Retry-After", "0")
            self.end_headers()
            self.wfile.write(body.encode())
        except OSError:
            pass

    def do_GET(self):
        if self.path == "/crew" and Handler.crew_redirect:
            self.send_response(302)
            self.send_header("Location", Handler.crew_redirect)
            return self.end_headers()
        if self.path == "/pricing":
            time.sleep(5)  # beyond the page timeout used in these tests
        pages = {"/": HOME, "/about": ABOUT, "/crew": CREW}
        if self.headers["Host"].startswith("localhost"):
            return self._send(403, "<title>Just a moment...</title>")
        self._send(200 if self.path in pages else 404, pages.get(self.path, "not found"))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/search" and "founders" in body["query"]:
            hit = {"title": "About Acorn", "url": "https://news.site/acorn", "content": "Jane Roe is founder and CEO of Acorn."}
            return self._send(200, json.dumps({"results": [hit]}), "application/json")
        if self.path == "/search":
            hits = [{"title": "Sam Poe - Other Corp", "url": "https://linkedin.com/in/wrong", "content": "Other Corp"},
                    {"title": "Sam Poe - CTO at Acorn", "url": "https://uk.linkedin.com/in/sam-poe", "content": ""}]
            return self._send(200, json.dumps({"results": hits}), "application/json")
        prompt = body["messages"][1]["content"]
        if "Candidate links:" in prompt:
            # Fake planner: open everything on offer, stop when nothing is left.
            ids = [int(i) for i in re.findall(r"^(\d+): ", prompt, re.M)]
            code = 401 if Handler.planner_down else 200
            content = json.dumps({"reason": "Need leadership", "link_ids": [99, *ids]})
            return self._reply(code, content)
        Handler.llm_requests.append(body)
        code, content = Handler.llm_replies.pop(0) if Handler.llm_replies else (200, json.dumps(ANSWER))
        self._reply(code, content)

    def _reply(self, code: int, content: str) -> None:
        reply = {"id": "1", "object": "chat.completion", "created": 1, "model": "m",
                 "choices": [{"index": 0, "finish_reason": "stop",
                              "message": {"role": "assistant", "content": content}}],
                 "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}}
        self._send(code, json.dumps(reply if code == 200 else {"error": {"message": content}}), "application/json")


@pytest.fixture
def port():
    Handler.llm_replies, Handler.llm_requests, Handler.planner_down = [], [], False
    Handler.crew_redirect = None
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_port
    server.shutdown()


def enrich(port: int, *targets: str, search: bool = False) -> list[CompanyProfile]:
    async def go():
        settings = Settings("key", f"http://127.0.0.1:{port}/v1", "m", 1.0, 2.0, page_timeout_ms=2_000)
        llm = LLMExtractor(settings)
        web = WebSearch("key", f"http://127.0.0.1:{port}/search") if search else None
        async with BrowserSession(settings.page_timeout_ms) as browser:
            pipeline = EnrichmentPipeline(settings, browser, llm, web)
            return [await pipeline.enrich(t) for t in targets]
    return asyncio.run(go())


def test_full_run_with_js_404_timeout_and_hallucinations(port):
    [p] = enrich(port, f"http://127.0.0.1:{port}")
    assert p.status == "success"
    assert p.contact_emails == ["crew@acorn.dev", "hello@acorn.dev"]  # invented one dropped
    assert [x.name for x in p.leadership] == ["Jane Roe", "Sam Poe"]  # Ghost Person and Kim Day dropped
    assert p.leadership[0].linkedin_url == "https://www.linkedin.com/in/jane-roe"
    assert p.leadership[1].linkedin_url is None  # URL was not on the site
    errors = {page.url.rsplit("/", 1)[1]: page.error for page in p.pages}
    assert errors["contact"] == "HTTP 404" and "Timed out" in errors["pricing"]
    assert p.usage.estimated_cost_usd == pytest.approx(0.0024)
    assert 0 < p.confidence_score < 1
    request = Handler.llm_requests[0]
    prompt = request["messages"][1]["content"]
    assert "Acorn stores data" in prompt  # JavaScript-rendered
    assert "<script" not in prompt and "color:red" not in prompt
    assert request["response_format"]["json_schema"]["strict"] is True


def test_bad_sites_do_not_stop_the_batch(port):
    blocked, dead, invalid, good = enrich(
        port, f"http://localhost:{port}", "http://127.0.0.1:1", "not a domain", f"http://127.0.0.1:{port}")
    assert blocked.status == dead.status == invalid.status == "failed"
    assert "Blocked" in blocked.errors[0] and dead.errors and invalid.errors
    assert blocked.confidence_score == 0
    assert good.status == "success"


def test_rate_limit_and_malformed_output_recover(port):
    Handler.llm_replies = [(429, "slow down"), (200, "{broken"), (200, json.dumps(ANSWER))]
    [p] = enrich(port, f"http://127.0.0.1:{port}")
    assert p.status == "success" and p.usage.llm_calls == 3
    assert Handler.llm_requests[-1]["response_format"] == {"type": "json_object"}


def test_agent_follows_links_found_on_subpages(port):
    [p] = enrich(port, f"http://127.0.0.1:{port}")
    assert any(page.url.endswith("/crew") and page.ok for page in p.pages)  # only linked from /about
    assert p.agent_trace[0].startswith("Standard pages first") and "/about" in p.agent_trace[0]
    assert "/crew" in p.agent_trace[1]  # chosen by the LLM
    assert p.agent_trace[2].endswith("/team")  # links ran out, so common paths were tried
    assert len(p.pages) == len({page.url for page in p.pages})


def test_planner_failure_falls_back_to_rules(port):
    Handler.planner_down = True
    [p] = enrich(port, f"http://127.0.0.1:{port}")
    assert p.status == "success" and p.agent_trace[1].startswith("Rule-based")
    assert [x.name for x in p.leadership] == ["Jane Roe", "Sam Poe"]


def test_llm_down_keeps_scraped_emails(port):
    Handler.planner_down = True
    Handler.llm_replies = [(401, "bad key")]
    [p] = enrich(port, f"http://127.0.0.1:{port}")
    assert p.status == "partial" and p.contact_emails == ["hello@acorn.dev"] and p.errors


def test_search_fills_missing_linkedin(port):
    [p] = enrich(port, f"http://127.0.0.1:{port}", search=True)
    sam = p.leadership[1]
    assert sam.linkedin_url == "https://www.linkedin.com/in/sam-poe"
    assert sam.linkedin_source == "web_search"


def person(name: str, title: str | None = None, employer: str | None = None,
           relationship: str = "team_member") -> ExtractedLeader:
    return ExtractedLeader(name=name, title=title, linkedin_url=None, employer=employer, relationship=relationship)


def test_founder_search_runs_when_only_other_leaders_are_found(port):
    sam, jane = ANSWER["leadership"][1], {**ANSWER["leadership"][0], "title": "Founder and CEO"}
    Handler.llm_replies = [(200, json.dumps({**ANSWER, "leadership": [sam]})),
                           (200, json.dumps({"leadership": [jane]}))]
    [p] = enrich(port, f"http://127.0.0.1:{port}", search=True)
    assert [(x.name, x.source) for x in p.leadership] == [("Jane Roe", "web_search"), ("Sam Poe", "website")]
    assert has_founder(p.leadership)


def test_subpage_redirecting_to_another_site_is_ignored(port):
    other = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    Handler.crew_redirect = f"http://127.0.0.1:{other.server_port}/about"
    try:
        [p] = enrich(port, f"http://127.0.0.1:{port}")
    finally:
        other.shutdown()
    [crew] = [page for page in p.pages if page.url.endswith("/crew")]
    assert not crew.ok and "another website" in crew.error
    assert str(other.server_port) not in Handler.llm_requests[0]["messages"][1]["content"]


def test_same_site_allows_subdomains_only():
    assert same_site("https://learning.acorn.dev/x", "https://www.acorn.dev/")
    assert not same_site("https://discord.com/invite/x", "https://acorn.dev/")
    assert not same_site("https://notacorn.dev/", "https://acorn.dev/")


def test_only_team_members_of_this_company_are_kept():
    text = "Ann Lee, CEO. Bob Ray, CTO. Cat Fox, VP. Dan Orr, Engineer."
    found = [person("Ann Lee", "CEO", "Acorn, Inc."), person("Bob Ray", "CTO", "Big Bank"),
             person("Cat Fox", "VP", None, "customer_or_partner"), person("Dan Orr", "Engineer", None, "unclear")]
    assert [x.name for x in verify_leaders(found, text, set(), "Acorn", "acorn.dev")] == ["Ann Lee"]
    # Short names must match as whole words: "x" is inside "Netflix".
    assert verify_leaders([person("Ann Lee", "CEO", "Netflix")], text, set(), "X", "x.com") == []


def test_testimonial_author_is_dropped_even_if_the_llm_says_team_member():
    text = '"Support is great." Ann Lee VP of Software. \u201cWow\u201d \u2014 Bob Ray, CTO. "We build tools." Cat Fox, CEO. Meet Cat Fox.'
    found = [person("Ann Lee", "VP of Software"), person("Bob Ray", "CTO"), person("Cat Fox", "CEO")]
    # Cat Fox is quoted too, but is also mentioned outside a quote.
    assert [x.name for x in verify_leaders(found, text, set(), "Acorn", "acorn.dev")] == ["Cat Fox"]


def test_title_must_appear_near_the_name():
    text = "Ann\u00a0Lee, Co\u2011founder &amp; CEO. " + "filler " * 60 + "Bob Ray. " + "filler " * 60 + "Treasurer"
    ann, bob = verify_leaders([person("Ann Lee", "CEO and Co-founder"), person("Bob Ray", "Treasurer")],
                              text, set(), "Acorn", "acorn.dev")
    assert ann.title == "CEO and Co-founder" and bob.title is None
    [kim] = verify_leaders([person("Kim Day", "Founder")], "Our founders Kim Day and Al Orr", set(), "Acorn", "acorn.dev")
    assert kim.title == "Founder"


def test_founder_titles():
    for title, expected in {"Co-founder": True, "Founder & CEO": True, "General Counsel": False,
                            "Chief of Staff to the CEO": False, None: False}.items():
        assert has_founder([Leader(name="A", title=title)]) is expected


def test_merge_fills_gaps_without_duplicates():
    site = [Leader(name="Jane Roe"), Leader(name="Sam Poe", title="CTO")]
    web = [Leader(name="jane roe", title="CEO", source="web_search"), Leader(name="Kim Day", source="web_search")]
    merged = merge_leaders(site, web)
    assert [x.name for x in merged] == ["Kim Day", "Jane Roe", "Sam Poe"]
    assert merged[1].title == "CEO" and merged[1].source == "web_search"
    assert [x.name for x in merge_leaders(site, web, add_new=False)] == ["Jane Roe", "Sam Poe"]


def test_company_name_is_never_just_the_domain():
    assert company_name_or_label("vapi.ai", "vapi.ai") == "Vapi"
    assert company_name_or_label("Acorn Labs", "acorn.dev") == "Acorn Labs"
    assert company_name_or_label(None, "acorn.dev") is None


def test_confidence_weights():
    p = CompanyProfile(domain="a.co", scraped_at="now", company_overview="x", target_audience="x",
                       contact_emails=["a@a.co"], pages=[PageRecord(url="u", ok=True)] * 4)
    assert score_confidence(p) == 0.6
    p.leadership = [Leader(name="A", title="General Counsel")]
    assert score_confidence(p) == 0.7
    p.leadership = [Leader(name="A", title="CEO", linkedin_url="u"), Leader(name="B")]
    assert score_confidence(p) == pytest.approx(0.925, abs=0.006)
    p.leadership = [Leader(name="A", title="CEO", linkedin_url="u", source="web_search")]
    assert score_confidence(p) == 0.95


def test_schema_requires_every_leader_field():
    schema = ExtractedLeader.model_json_schema()
    assert set(schema["required"]) == set(schema["properties"])


def test_linkedin_match_needs_the_profile_owner_and_company():
    class FakeSearch(WebSearch):
        async def search(self, query, domains=None):
            return [{"title": "Al Orr - Acorn", "url": "https://linkedin.com/in/al", "content": "# Al Orr ## Similar: Sam Poe"},
                    {"title": "https://linkedin.com/in/sam2", "url": "https://linkedin.com/in/sam2", "content": "# Sam Poe Baker"},
                    {"title": "https://linkedin.com/in/sam", "url": "https://linkedin.com/in/sam", "content": "# Sam Poe CTO at Acorn"}]
    assert asyncio.run(FakeSearch("key").find_linkedin("Sam Poe", "Acorn")) == "https://www.linkedin.com/in/sam"


def test_link_discovery():
    html = """<a href="/company/about-us?x=1">About</a><a href="/blog/team">x</a><a href="https://other.com/team">x</a>
    <a href="/pricing/">P</a><a href="mailto:a@b.co">m</a><a href="http://[bad">x</a>"""
    links = discover_links(html, "https://www.site.com/", 10)
    assert links == ["https://www.site.com/team", "https://www.site.com/company/about-us",
                     "https://www.site.com/contact", "https://www.site.com/pricing"]
    assert discover_links(html, "https://www.site.com/", 0) == []
    assert discover_links(html + '<a href="/brand">Brand</a>', "https://www.site.com/", 3, guess=False) == [
        "https://www.site.com/company/about-us", "https://www.site.com/brand", "https://www.site.com/pricing"]


def test_normalisers():
    assert normalise_target(" Postman.com ") == "https://postman.com/"
    with pytest.raises(ValueError):
        normalise_target("")
    assert normalise_linkedin("https://www.linkedin.com/company/x") is None
    assert normalise_linkedin("https://notlinkedin.com/in/x") is None


def test_context_respects_budget_and_deduplicates():
    pages = [CleanPage(f"https://a.co/{i}", "t", "same line\n" + f"page {i} " * 3000) for i in range(3)]
    context = build_context(pages, 1000)
    assert estimate_tokens(context) <= 1000
    assert context.count("same line") == 1 and "page 2" in context


def test_cleaner_ignores_placeholder_emails():
    page = clean_page("<p>you@example.com sales@real.io</p><a href='mailto:Hi@Real.io?subject=x'>m</a>", "u")
    assert page.emails == {"sales@real.io", "hi@real.io"}
