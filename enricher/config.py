"""Runtime settings, read from environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# USD per 1M tokens (input, output). Source: console.groq.com/docs/models, Dec 2026.
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
}


class ConfigError(ValueError):
    """Raised when required settings are missing or malformed."""


@dataclass(frozen=True)
class Settings:
    llm_api_key: str
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-120b"
    input_price: float | None = None
    output_price: float | None = None
    tavily_api_key: str | None = None
    max_pages: int = 7
    page_timeout_ms: int = 25_000
    # Input + max output must fit in one minute's allowance (8K on Groq's base tier).
    max_context_tokens: int = 4_500
    max_output_tokens: int = 2_000

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        key = os.getenv("LLM_API_KEY", "").strip()
        if not key:
            raise ConfigError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
        model = os.getenv("LLM_MODEL") or cls.llm_model
        default_in, default_out = MODEL_PRICES.get(model, (None, None))
        try:
            return cls(
                llm_api_key=key,
                llm_base_url=os.getenv("LLM_BASE_URL") or cls.llm_base_url,
                llm_model=model,
                input_price=float(os.environ["LLM_INPUT_PRICE"]) if os.getenv("LLM_INPUT_PRICE") else default_in,
                output_price=float(os.environ["LLM_OUTPUT_PRICE"]) if os.getenv("LLM_OUTPUT_PRICE") else default_out,
                tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
                max_pages=int(os.getenv("MAX_PAGES") or cls.max_pages),
                page_timeout_ms=int(os.getenv("PAGE_TIMEOUT_MS") or cls.page_timeout_ms),
                max_context_tokens=int(os.getenv("MAX_CONTEXT_TOKENS") or cls.max_context_tokens),
            )
        except ValueError as exc:
            raise ConfigError(f"Invalid number in environment settings: {exc}") from exc
