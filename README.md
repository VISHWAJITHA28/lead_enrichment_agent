# Lead Enrichment Agent

Takes company domains, uses a LangGraph agent to browse their public pages in a headless browser, and produces a verified, structured profile of each company.

## Setup

Requires Python 3.10+ and an API key for any OpenAI-compatible LLM provider. The default is [Groq](https://console.groq.com/keys).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium      # Linux may also need: playwright install-deps chromium
cp .env.example .env             # Windows: copy .env.example .env
```

Set `LLM_API_KEY` in `.env`. `TAVILY_API_KEY` is optional and turns on web search.

## Run

```bash
python main.py -v                            # postman.com, supabase.com, vapi.ai
python main.py stripe.com linear.app -o out.json
```

## How it works

```
open_home -> plan <-> visit
               |
               v
            extract -> search -> output.json
```

1. **open_home** loads the homepage and collects its links.
2. **plan** first opens up to 4 standard pages linked from the homepage (team, about, contact, brand, pricing), so repeated runs start from the same content. After that it shows the LLM what has been found so far and the available links. It picks up to 3 pages, or stops.
3. **visit** loads those pages, cleans them and adds any new links, then returns to **plan**.
4. **extract** sends the cleaned text to the LLM and verifies the answer against the source.
5. **search** (only with a Tavily key) looks for a founder or CEO if the website named none, and for missing job titles, merges the results, then looks up missing LinkedIn URLs.

The loop is limited to 3 planning rounds and `MAX_PAGES` pages. Each decision is saved in `agent_trace`.

| File | Responsibility |
|---|---|
| `enricher/browser.py` | Playwright session, JS rendering, timeouts, retries, block detection |
| `enricher/links.py` | Collects and scores links; rule-based page selection as a fallback |
| `enricher/cleaner.py` | HTML to markdown, email and LinkedIn collection, token budget |
| `enricher/llm.py` | Page planning and strict JSON Schema extraction, retries, token and cost tracking |
| `enricher/search.py` | Optional Tavily lookup for missing leaders and LinkedIn URLs |
| `enricher/pipeline.py` | LangGraph agent, verification, confidence score |
| `enricher/models.py` | Pydantic models, which also define the LLM schema |

## Design decisions

- **Safe navigation:** the planner picks links by ID from a same-site list, so it cannot invent URLs or be led to another site.
- **Token use:** scripts, styles, SVGs, navigation, footers and lines repeated across pages are removed. The remaining text is capped by `MAX_CONTEXT_TOKENS` and shared fairly between pages.
- **No trusted guesses:** names, emails and LinkedIn URLs returned by the LLM are discarded unless they appear in the source text or links. Job titles are cleared unless their words appear within 200 characters of the person's name. Missing values stay `null`.
- **Customers are not leaders:** the LLM labels each person's employer and relationship to the company. Only team members are kept, and anyone with a different stated employer is dropped. As a check that does not rely on the LLM, a person whose name only ever appears directly after a closing quote mark is treated as a testimonial author and dropped.
- **Same site only:** a subpage that redirects to another website (such as a Discord invite) is recorded as an error and its content is ignored. Redirects to the company's own subdomains, and homepage redirects, are allowed.
- **Emails without the LLM:** they are collected from the page before the footer is removed, so they survive an LLM outage.
- **Confidence score:** computed from what was found, because LLM self-ratings are unreliable. Weights: overview 0.20, audience 0.15, emails 0.15, any leader 0.10, a founder or CEO 0.15, share of leaders with a LinkedIn URL 0.15, page coverage 0.10. There is a 0.05 penalty if any leader came from web search. It measures completeness, not proof that every value is correct.
- **Bot blockers:** detected and reported, not bypassed.

## Failure handling

| Problem | Behaviour |
|---|---|
| 404 or missing page | Recorded in `pages`; other pages are still used |
| Subpage redirects to another website | Recorded as an error in `pages`; content ignored |
| Timeout, HTTP 429/5xx | Retried once, then recorded |
| Bot blocker, dead domain, invalid input | That domain is `failed`; the batch continues |
| LLM rate limit | Retried with backoff, respecting `Retry-After` |
| Planner fails | Rule-based link scoring chooses the pages |
| Malformed LLM output | Retried in JSON mode, then validated with Pydantic |
| LLM unavailable | `partial` result that keeps the scraped emails |

`output.json` is saved after every domain, so an interrupted run keeps its progress.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests run a real browser against a local website and a fake LLM API, so they need no API key.

## Limitations

- Results can still differ slightly between runs: websites and search results change, and LLM output is not fully repeatable even with temperature 0 and a fixed seed.
- Many companies do not publish leadership on their own site. Those need `TAVILY_API_KEY`.
- A real leader who appears on the site only as the author of a quote is dropped too. Web search can still find founders.
- The title check looks for nearby words, so on a dense team page it cannot always tell two neighbours' titles apart.
- Planning adds up to 2 small LLM calls per domain. On low rate limits this can add waiting time.
- "Next page" and "load more" lists are not paginated.
- Search matches need the person's name and the company in the same result, but should still be checked before outreach.
- Cost is an estimate based on the price table in `enricher/config.py`. Set `LLM_INPUT_PRICE` and `LLM_OUTPUT_PRICE` for other models.
