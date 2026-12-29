"""Data models.

The `Extracted*` models double as the strict JSON Schema sent to the LLM. Strict mode
needs every field listed as required and no extra keys, so "optional" values are
nullable instead of having defaults.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExtractedLeader(_Strict):
    name: str = Field(description="Full name exactly as written in the content")
    title: str | None = Field(description="Role at this company, or null if not stated")
    linkedin_url: str | None = Field(description="linkedin.com/in/... URL shown for this person, or null")
    employer: str | None = Field(description="Company the content says this person works for, or null if not stated")
    relationship: Literal["team_member", "customer_or_partner", "unclear"] = Field(
        description="team_member only if the content shows they work at the target company; "
                    "people quoted in testimonials or case studies are customer_or_partner")


class ExtractedCompany(_Strict):
    company_name: str | None = Field(description="Company name, or null")
    company_overview: str | None = Field(description="Exactly 2 concise, factual sentences on what the company does")
    target_audience: str | None = Field(description="Who the product is built for, in one specific sentence")
    contact_emails: list[str] = Field(description="Public company emails present in the content")
    leadership: list[ExtractedLeader] = Field(description="Founders, executives and team members of this company")


class ExtractedLeadership(_Strict):
    leadership: list[ExtractedLeader]


class NextPages(_Strict):
    reason: str = Field(description="One short sentence: what is still missing and why these pages may have it")
    link_ids: list[int] = Field(description="IDs of links to open next, best first; empty if nothing useful is left")


class Leader(BaseModel):
    name: str
    title: str | None = None
    linkedin_url: str | None = None
    source: Literal["website", "web_search"] = "website"
    linkedin_source: Literal["website", "web_search"] | None = None


class PageRecord(BaseModel):
    url: str
    ok: bool
    status_code: int | None = None
    error: str | None = None


class Usage(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None


class CompanyProfile(BaseModel):
    domain: str
    status: Literal["success", "partial", "failed"] = "failed"
    company_name: str | None = None
    company_overview: str | None = None
    target_audience: str | None = None
    contact_emails: list[str] = Field(default_factory=list)
    leadership: list[Leader] = Field(default_factory=list)
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    pages: list[PageRecord] = Field(default_factory=list)
    agent_trace: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    errors: list[str] = Field(default_factory=list)
    scraped_at: str
    duration_seconds: float = 0.0
