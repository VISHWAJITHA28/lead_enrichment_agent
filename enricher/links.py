"""URL normalisation and discovery of the subpages worth visiting."""
from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup

# Page category -> (priority, keywords matched against path segments and link text).
CATEGORIES: dict[str, tuple[int, tuple[str, ...]]] = {
    "team": (5, ("team", "leadership", "founders", "people", "our-team", "management")),
    "about": (4, ("about", "about-us", "company", "who-we-are", "our-story", "mission")),
    "contact": (3, ("contact", "contact-us", "contact-sales", "get-in-touch", "imprint")),
    "brand": (3, ("brand", "media-kit", "press-kit")),  # often lists a press or team email
    "pricing": (2, ("pricing", "plans")),
    "customers": (1, ("customers", "use-cases", "solutions")),
}
# Tried when the homepage links to nothing in that category.
FALLBACK_PATHS = {"team": "/team", "about": "/about", "contact": "/contact", "pricing": "/pricing"}
SKIP_SEGMENTS = {"blog", "docs", "legal", "privacy", "terms", "login", "signin", "signup",
                 "jobs", "careers", "changelog", "events", "press", "news"}
# Never offered to the agent: account pages, and sections too large to be useful.
AGENT_SKIP_SEGMENTS = {"blog", "docs", "login", "signin", "sign-in", "signup", "sign-up", "logout", "changelog"}
SKIP_SUFFIXES = (".pdf", ".png", ".jpg", ".jpeg", ".svg", ".zip", ".xml", ".mp4", ".webp")


@dataclass(frozen=True)
class Link:
    url: str
    text: str
    score: int = 0


def normalise_target(target: str) -> str:
    """Turn 'postman.com' or a full URL into a homepage URL."""
    raw = target.strip()
    parts = urlsplit(raw if "://" in raw else f"https://{raw}")
    if parts.scheme not in ("http", "https") or not parts.hostname or " " in parts.netloc:
        raise ValueError(f"Not a valid domain: {target!r}")
    return urlunsplit((parts.scheme, parts.netloc.lower(), "/", "", ""))


def site_of(url: str) -> str:
    return urlsplit(url).netloc.lower().removeprefix("www.")


def same_site(url: str, other: str) -> bool:
    """True for the same host or a subdomain, e.g. learning.postman.com and postman.com."""
    a, b = site_of(url), site_of(other)
    return a == b or a.endswith(f".{b}") or b.endswith(f".{a}")


def canonical(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path.rstrip("/") or "/", "", ""))


def _classify(path: str, text: str) -> tuple[str, int] | None:
    """Return (category, score) for a link, or None if it is not useful."""
    segments = [s for s in path.lower().split("/") if s]
    if not segments or len(segments) > 3 or SKIP_SEGMENTS & set(segments):
        return None
    label = "-".join(text.lower().split())
    best: tuple[str, int] | None = None
    for category, (priority, keywords) in CATEGORIES.items():
        if segments[-1] in keywords:
            match = 30
        elif any(segments[-1].startswith(f"{k}-") for k in keywords):
            match = 20
        elif label in keywords:
            match = 15
        else:
            continue
        score = match + priority - 2 * len(segments)
        if best is None or score > best[1]:
            best = (category, score)
    return best


def _site_links(html: str, base_url: str) -> list[tuple[str, str]]:
    """Every same-site (url, link text) pair on a page, excluding the homepage and files."""
    found = []
    for anchor in BeautifulSoup(html, "lxml").find_all("a", href=True):
        try:
            url = canonical(urljoin(base_url, anchor["href"].strip()))
            parts = urlsplit(url)
        except ValueError:
            continue
        if (parts.scheme in ("http", "https") and site_of(url) == site_of(base_url)
                and parts.path != "/" and not parts.path.lower().endswith(SKIP_SUFFIXES)):
            found.append((url, anchor.get_text(" ", strip=True)))
    return found


def collect_links(html: str, base_url: str) -> list[Link]:
    """All links the agent may choose from, most promising first."""
    links: dict[str, Link] = {}
    for url, text in _site_links(html, base_url):
        path = urlsplit(url).path
        if AGENT_SKIP_SEGMENTS & set(path.lower().split("/")):
            continue
        match = _classify(path, text)
        links.setdefault(url, Link(url, text[:60], match[1] if match else 0))
    return sorted(links.values(), key=lambda link: -link.score)


def discover_links(html: str, base_url: str, limit: int, guess: bool = True) -> list[str]:
    """Pick up to `limit` subpages: the best of each category first, then runners-up.

    With `guess`, common paths such as /team are added for categories without a link.
    """
    if limit <= 0:
        return []
    ranked: dict[str, dict[str, int]] = {c: {} for c in CATEGORIES}
    for url, text in _site_links(html, base_url):
        found = _classify(urlsplit(url).path, text)
        if found:
            category, score = found
            ranked[category][url] = max(score, ranked[category].get(url, 0))

    first: list[str] = []
    rest: list[tuple[int, str]] = []
    for category in CATEGORIES:
        options = sorted(ranked[category].items(), key=lambda kv: (-kv[1], len(kv[0])))
        if options:
            first.append(options[0][0])
            rest += [(score, url) for url, score in options[1:]]
        elif guess and category in FALLBACK_PATHS:
            first.append(canonical(urljoin(base_url, FALLBACK_PATHS[category])))
    rest.sort(key=lambda item: -item[0])
    return list(dict.fromkeys(first + [url for _, url in rest]))[:limit]
