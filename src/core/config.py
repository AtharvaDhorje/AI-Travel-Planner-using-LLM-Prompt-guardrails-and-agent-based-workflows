"""
Shared configuration constants, provider aliases, FX rates, and provider readiness checks.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Any, Dict

from dotenv import load_dotenv

load_dotenv()

APP_VERSION = "3.1.0"

USER_AGENT = os.getenv(
    "USER_AGENT",
    "Mozilla/5.0 (compatible; RealTimeAgenticTravelPlanner/3.1; +https://vercel.com)",
)

VALID_PROFILES = ("Solo", "Couple", "Family", "Friends")
VALID_PACES = ("Relaxed", "Moderate", "Fast-Paced")
VALID_INTERESTS = (
    "Food",
    "Nature",
    "Nightlife",
    "History",
    "Relaxation",
    "Adventure",
    "Shopping",
    "Culture",
    "Art",
)

PROVIDER_AUTO = "Auto (Best Available)"
PROVIDER_ANTHROPIC = "Anthropic Claude"
PROVIDER_OPENAI = "OpenAI GPT"
PROVIDER_GEMINI = "Google Gemini"
PROVIDER_GROQ = "Groq Llama"
PROVIDER_WEB_RESEARCH = "Web Research Mode (No LLM)"
PROVIDER_EMERGENCY = "Emergency Demo Mode"

ALL_PROVIDERS = (
    PROVIDER_AUTO,
    PROVIDER_ANTHROPIC,
    PROVIDER_OPENAI,
    PROVIDER_GEMINI,
    PROVIDER_GROQ,
    PROVIDER_WEB_RESEARCH,
    PROVIDER_EMERGENCY,
)

PROVIDER_ALIASES = {
    "auto": PROVIDER_AUTO,
    "auto (best available)": PROVIDER_AUTO,
    "anthropic": PROVIDER_ANTHROPIC,
    "anthropic claude": PROVIDER_ANTHROPIC,
    "anthropic claude 3.5 sonnet": PROVIDER_ANTHROPIC,
    "claude": PROVIDER_ANTHROPIC,
    "openai": PROVIDER_OPENAI,
    "openai gpt": PROVIDER_OPENAI,
    "openai gpt-4o": PROVIDER_OPENAI,
    "gpt": PROVIDER_OPENAI,
    "gemini": PROVIDER_GEMINI,
    "google gemini": PROVIDER_GEMINI,
    "groq": PROVIDER_GROQ,
    "groq llama": PROVIDER_GROQ,
    "tavily ai": PROVIDER_WEB_RESEARCH,
    "web research": PROVIDER_WEB_RESEARCH,
    "web research mode (no llm)": PROVIDER_WEB_RESEARCH,
    "emergency": PROVIDER_EMERGENCY,
    "emergency demo mode": PROVIDER_EMERGENCY,
}

# Approximate FX rates to INR used for indicative price signal conversion.
FX_TO_INR = {
    "inr": 1.0,
    "₹": 1.0,
    "rs": 1.0,
    "usd": 84.0,
    "$": 84.0,
    "eur": 91.0,
    "€": 91.0,
    "gbp": 107.0,
    "£": 107.0,
    "jpy": 0.56,
    "¥": 0.56,
    "thb": 2.45,
    "aed": 22.9,
    "sgd": 63.0,
    "aud": 55.0,
    "cad": 61.0,
}


def normalize_provider_name(provider: str | None) -> str:
    """Normalize provider display names and aliases."""
    if not provider:
        return PROVIDER_AUTO
    return PROVIDER_ALIASES.get(provider.strip().lower(), PROVIDER_AUTO)


def get_provider_status() -> Dict[str, Any]:
    """Return boolean availability of external providers (never exposes secrets)."""
    return {
        "anthropic": bool(os.getenv("ANTHROPIC_API_KEY", "").strip()),
        "openai": bool(os.getenv("OPENAI_API_KEY", "").strip()),
        "gemini": bool(
            os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_AI_API_KEY", "").strip()
        ),
        "groq": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "tavily": bool(os.getenv("TAVILY_API_KEY", "").strip()),
        "bing": bool(os.getenv("BING_SEARCH_V7_SUBSCRIPTION_KEY", "").strip()),
        "google_cse": bool(
            os.getenv("GOOGLE_API_KEY", "").strip()
            and os.getenv("GOOGLE_CSE_ID", "").strip()
        ),
        "duckduckgo": importlib.util.find_spec("ddgs") is not None,
        "wikivoyage": True,
    }
