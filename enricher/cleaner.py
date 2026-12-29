"""Turn rendered HTML into compact markdown and collect verifiable facts from it."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup, Comment
from markdownify import markdownify

STRIP_TAGS = ["script", "style", "noscript", "svg", "img", "picture", "video", "audio", "canvas",
              "iframe", "form", "button", "input", "select", "nav", "footer", "template", "link", "meta"]
STRIP_SELECTORS = ('[role="navigation"], [role="dialog"], [aria-hidden="true"], '
                   '[id*="cookie" i], [class*="cookie" i]')
EMAIL_RE = re.compile(r"[a-z0-9][a-z0-9._%+-]*@(?:[a-z0-9-]+\.)+[a-z]{2,}", re.I)
PLACEHOLDER_DOMAINS = {"example.com", "example.org", "domain.com", "email.com", "yourcompany.com",
                       "company.com", "acme.com", "test.com"}
ASSET_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".js", ".css")
CHARS_PER_TOKEN = 4  # close enough for budgeting; real usage comes from the API response


@dataclass
class CleanPage:
    url: str
    title: str
    markdown: str
    emails: set[str] = field(default_factory=set)
    linkedin_urls: set[str] = field(default_factory=set)


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


def normalise_linkedin(url: str | None) -> str | None:
    """Canonical personal-profile URL, or None for anything else (company pages, share links)."""
    if not url:
        return None
    try:
        parts = urlsplit(url if "://" in url else f"https://{url}")
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    match = re.match(r"/in/([^/?#]+)", unquote(parts.path))
    if not match or not (host == "linkedin.com" or host.endswith(".linkedin.com")):
        return None
    return f"https://www.linkedin.com/in/{match.group(1).lower()}"


def find_emails(text: str) -> set[str]:
    emails = {match.lower() for match in EMAIL_RE.findall(text)}
    return {e for e in emails
            if e.split("@")[1] not in PLACEHOLDER_DOMAINS and not e.endswith(ASSET_SUFFIXES)}


def clean_page(html: str, url: str, title: str = "") -> CleanPage:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()

    # Collected before the footer is removed, since that is where emails usually live.
    emails = find_emails(soup.get_text(" "))
    linkedin: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if href.lower().startswith("mailto:"):
            emails |= find_emails(unquote(href[7:].split("?")[0]))
        profile = normalise_linkedin(href)
        if profile:
            linkedin.add(profile)

    description = soup.find("meta", attrs={"name": "description"})
    summary = (description.get("content") or "").strip() if description else ""

    for tag in soup(STRIP_TAGS):
        tag.decompose()
    for tag in soup.select(STRIP_SELECTORS):
        if tag.name not in ("html", "body", "main") and not tag.decomposed:
            tag.decompose()
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()
    # Keep profile links (icon-only links have no text) and drop every other URL.
    for anchor in soup.find_all("a"):
        profile = normalise_linkedin(anchor.get("href"))
        if profile:
            anchor.replace_with(f" {anchor.get_text(' ', strip=True)} ({profile}) ")
        else:
            anchor.unwrap()

    markdown = markdownify(str(soup.body or soup), heading_style="ATX",
                           escape_underscores=False, escape_asterisks=False, escape_misc=False)
    lines = (re.sub(r"[ \t\xa0]+", " ", line).strip() for line in markdown.splitlines())
    body = "\n".join(line for line in lines if line and line not in {"-", "*", "|", "---"})
    return CleanPage(url, title, f"{summary}\n{body}".strip(), emails, linkedin)


def build_context(pages: list[CleanPage], max_tokens: int) -> str:
    """Join pages under a token budget, dropping lines already seen on another page.

    Budget left over by short pages is passed on to the pages that need more.
    """
    seen: set[str] = set()
    blocks: list[tuple[str, str]] = []
    for page in pages:
        kept = []
        for line in page.markdown.splitlines():
            if line.lower() not in seen:
                seen.add(line.lower())
                kept.append(line)
        if kept:
            blocks.append((f"## PAGE: {page.url}\nTitle: {page.title}\n", "\n".join(kept)))

    remaining = max_tokens * CHARS_PER_TOKEN - sum(len(head) + 2 for head, _ in blocks)
    allowed: dict[int, int] = {}
    order = sorted(range(len(blocks)), key=lambda i: len(blocks[i][1]))
    for position, index in enumerate(order):
        share = max(0, remaining // (len(order) - position))
        allowed[index] = min(len(blocks[index][1]), share)
        remaining -= allowed[index]
    return "\n\n".join(head + body[:allowed[i]] for i, (head, body) in enumerate(blocks))
