"""
Input, SSRF, JSON, currency, placeholder, and output reconciliation guardrails.
"""

from __future__ import annotations

import ipaddress
import json
import math
import re
import socket
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from src.core.config import (
    PROVIDER_AUTO,
    VALID_PACES,
    VALID_PROFILES,
    normalize_provider_name,
)

PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+)?prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an)\s+", re.IGNORECASE),
    re.compile(r"\bjailbreak\b|\bDAN\s+mode\b", re.IGNORECASE),
    re.compile(r"<\s*script\b|javascript\s*:", re.IGNORECASE),
]

BANNED_PLACEHOLDERS = [
    "popular local restaurant",
    "top-rated landmark",
    "top-rated lunch spot",
    "city museum",
    "local restaurant",
    "famous attraction",
    "not specified",
    "real attraction from web context",
    "real restaurant near",
    "real attraction name from context",
    "real clustered afternoon activity",
]


def strip_html(text: Any) -> str:
    """Remove HTML tags, control chars, and normalize whitespace."""
    if text is None:
        return ""
    s = str(text)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def has_prompt_injection(text: str) -> bool:
    return any(p.search(text) for p in PROMPT_INJECTION_PATTERNS)


def parse_inr_number(value: Any, default: float = 0.0) -> float:
    """Safely parse numeric values from numbers or formatted currency strings like '₹45,000'."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        if math.isnan(value) or math.isinf(value):
            return default
        return float(value)
    text = str(value).strip()
    if not text:
        return default
    if re.match(r"^-\s*[^\d]*\d", text):
        neg_match = re.search(r"\d+(?:,\d+)*(?:\.\d+)?", text)
        return -float(neg_match.group(0).replace(",", "")) if neg_match else default
    range_match = re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", text)
    if not range_match:
        return default
    nums = [float(n.replace(",", "")) for n in range_match[:2]]
    if len(nums) == 2 and ("-" in text or "to" in text.lower()):
        return round((nums[0] + nums[1]) / 2.0, 2)
    return nums[0]


def validate_trip_request(
    origin: str,
    destination: str,
    duration_days: int = 3,
    budget_target_inr: float = 120000.0,
    interests: Optional[List[str]] = None,
    traveler_profile: str = "Solo",
    travel_pace: str = "Moderate",
    top_k: int = 4,
    provider: str = PROVIDER_AUTO,
) -> Dict[str, Any]:
    """Validate, sanitize, and bound all trip request inputs before tool or LLM execution."""
    raw_origin = str(origin or "")
    raw_destination = str(destination or "")

    if has_prompt_injection(raw_origin) or has_prompt_injection(raw_destination):
        raise ValueError(
            "Input blocked by prompt-injection guardrail. Please enter valid city/country names."
        )

    clean_origin = strip_html(raw_origin)
    clean_destination = strip_html(raw_destination)

    if len(clean_origin) < 2:
        raise ValueError("Please enter a valid origin city (at least 2 characters).")
    if len(clean_origin) > 120:
        raise ValueError("Origin location is too long (maximum 120 characters).")

    if len(clean_destination) < 2:
        raise ValueError("Please enter a valid destination (at least 2 characters).")
    if len(clean_destination) > 120:
        raise ValueError("Destination is too long (maximum 120 characters).")

    try:
        safe_days = int(duration_days)
    except (TypeError, ValueError) as exc:
        raise ValueError("Duration must be a whole number of days.") from exc
    if safe_days < 1 or safe_days > 21:
        raise ValueError("Duration must be between 1 and 21 days.")

    safe_budget = parse_inr_number(budget_target_inr, default=-1.0)
    if safe_budget < 1000 or safe_budget > 100_000_000:
        raise ValueError("Budget target must be between ₹1,000 and ₹10,00,00,000 INR.")

    try:
        safe_top_k = int(top_k)
    except (TypeError, ValueError):
        safe_top_k = 4
    safe_top_k = max(1, min(safe_top_k, 10))

    clean_interests: List[str] = []
    if interests:
        for item in interests:
            if has_prompt_injection(str(item)):
                raise ValueError("Input blocked by prompt-injection guardrail in interests.")
            cleaned = strip_html(item)[:40]
            if cleaned and cleaned not in clean_interests:
                clean_interests.append(cleaned)
    clean_interests = clean_interests[:8]

    profile = traveler_profile if traveler_profile in VALID_PROFILES else "Solo"
    pace = travel_pace if travel_pace in VALID_PACES else "Moderate"

    return {
        "origin": clean_origin,
        "destination": clean_destination,
        "duration_days": safe_days,
        "budget_target_inr": round(safe_budget, 2),
        "interests": clean_interests,
        "traveler_profile": profile,
        "travel_pace": pace,
        "top_k": safe_top_k,
        "provider": normalize_provider_name(provider),
    }


def validate_refinement_instruction(instruction: str) -> str:
    """Guardrail validator for itinerary refinement instructions."""
    raw = str(instruction or "")
    if has_prompt_injection(raw):
        raise ValueError("Refinement instruction blocked by prompt-injection guardrail.")
    cleaned = strip_html(raw)
    if len(cleaned) < 4:
        raise ValueError("Please enter a refinement instruction (at least 4 characters).")
    if len(cleaned) > 400:
        raise ValueError("Refinement instruction is too long (maximum 400 characters).")
    return cleaned


def extract_text_from_llm_content(content: Any) -> str:
    """Normalize string or Anthropic/Gemini content block lists to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return str(content)


def parse_json_safely(raw_output: Any) -> Dict[str, Any]:
    """
    Safely parse a JSON object from LLM text.
    Handles markdown code fences, prose wrappers, and extra braces.
    Always returns a dict (empty dict on failure).
    """
    text = extract_text_from_llm_content(raw_output).strip()
    if not text:
        return {}

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_matches = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    for block in fence_matches:
        try:
            parsed = json.loads(block.strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start():])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    return {}


def sanitize_itinerary_fields(payload: Any) -> Any:
    """Return a deep-sanitized copy with plain text fields only (no HTML/Markdown)."""
    if isinstance(payload, dict):
        return {k: sanitize_itinerary_fields(v) for k, v in payload.items()}
    if isinstance(payload, list):
        return [sanitize_itinerary_fields(item) for item in payload]
    if isinstance(payload, str):
        return strip_html(payload).replace("**", "").replace("__", "").strip()
    return payload


def has_generic_placeholders(payload: Dict[str, Any]) -> bool:
    """Detect banned placeholder phrases in generated itinerary."""
    text = json.dumps(payload, ensure_ascii=False).lower()
    return any(term in text for term in BANNED_PLACEHOLDERS)


def is_low_quality_field(text: Any) -> bool:
    """Return True if a generated field is empty, placeholder-like, or uninformative."""
    if text is None:
        return True
    t = str(text).strip().lower()
    if len(t) < 4:
        return True
    if re.search(r"\b(n/a|tbd|none|unknown)\b", t):
        return True
    bad = BANNED_PLACEHOLDERS + [
        "top-rated", "things to do", "places to visit",
        "travel guides", "read more",
    ]
    return any(b in t for b in bad)


def is_safe_public_url(url: str) -> bool:
    """
    SSRF guardrail: allow only public HTTP/HTTPS URLs; block localhost,
    loopback, link-local (169.254.169.254), and private network hosts.
    """
    try:
        parsed = urlparse(url.strip())
        if parsed.scheme not in ("http", "https"):
            return False
        host = (parsed.hostname or "").strip().lower()
        if not host or host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
            return False
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
            return True
        except ValueError:
            pass
        if host in ("metadata.google.internal", "metadata", "169.254.169.254"):
            return False
        try:
            infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
            for info in infos[:4]:
                ip = ipaddress.ip_address(info[4][0])
                if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                    return False
        except OSError:
            pass
        return True
    except Exception:
        return False


def compute_day_budget_split(day_budget: float, day_index: int) -> Dict[str, float]:
    """Compute realistic slightly-varied INR cost breakdown summing cleanly to day_budget."""
    factors = (0.96, 1.04, 0.98, 1.03, 0.99, 1.02, 0.97)
    adj = day_budget * factors[day_index % len(factors)]
    stay = round(adj * 0.42, 2)
    food_transport = round(adj * 0.33, 2)
    activities = round(max(0.0, adj - stay - food_transport), 2)
    return {
        "stay": stay,
        "food_local_transport": food_transport,
        "activities": activities,
        "total": round(stay + food_transport + activities, 2),
    }
