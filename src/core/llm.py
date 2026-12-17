"""
Multi-LLM prompt builder and lightweight REST synthesis providers:
Anthropic Claude, OpenAI (or OpenAI-compatible/AI Gateway), Google Gemini, Groq Llama.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from src.core.config import (
    PROVIDER_ANTHROPIC,
    PROVIDER_EMERGENCY,
    PROVIDER_GEMINI,
    PROVIDER_GROQ,
    PROVIDER_OPENAI,
    PROVIDER_WEB_RESEARCH,
    normalize_provider_name,
)
from src.core.guardrails import parse_json_safely


def profile_guidance(traveler_profile: str, travel_pace: str) -> str:
    profile_tips = {
        "Solo": "Prioritize walkable central transit hubs, counter seating/cafes, and well-lit evening routes.",
        "Couple": "Include scenic sunset viewpoints, intimate dining spots, and unhurried neighborhood strolls.",
        "Family": "Keep transit hops short, include rest-friendly parks/museums, and pick spacious family stays.",
        "Friends": "Blend iconic sights with lively food markets, group-friendly eateries, and vibrant evening streets.",
    }
    pace_tips = {
        "Relaxed": "2 major sights per day with generous cafe/rest buffers.",
        "Moderate": "Balanced morning and afternoon landmarks with a midday recharge window.",
        "Fast-Paced": "Maximize nearby clustered landmarks per block with tight transit transitions.",
    }
    return f"{profile_tips.get(traveler_profile, '')} {pace_tips.get(travel_pace, '')}".strip()


def build_llm_prompt(
    origin_location: str,
    destination: str,
    duration_days: int,
    budget_target_inr: float,
    interests: List[str],
    traveler_profile: str,
    travel_pace: str,
    weather_summary: str,
    retrieved_chunks: List[Dict[str, Any]],
    extracted_entities: Optional[Dict[str, List[str]]] = None,
    price_signals: Optional[List[Dict[str, Any]]] = None,
) -> str:
    context_text = "\n\n".join(
        [f"Source: {c.get('source_url', 'web')}\n{c.get('content', '')}" for c in retrieved_chunks]
    )[:10500]
    entities = extracted_entities or {}
    entity_brief = (
        f"- Verified Zones/Districts: {', '.join(entities.get('zones', [])[:8])}\n"
        f"- Verified Landmarks/Attractions: {', '.join(entities.get('attractions', [])[:14])}\n"
        f"- Verified Dining/Cafes: {', '.join(entities.get('restaurants', [])[:10])}\n"
        f"- Verified Stays/Hotels: {', '.join(entities.get('hotels', [])[:6])}\n"
        f"- Verified Evening Spots: {', '.join(entities.get('evening_spots', [])[:8])}"
    )
    price_brief = ""
    if price_signals:
        price_brief = "\nObserved price anchors from live context (indicative INR): " + "; ".join(
            f"{p['original']} (~₹{int(p['approx_inr'])})" for p in price_signals[:5]
        )

    return f"""You are an expert AI travel architect operating under strict grounding and budget guardrails.
Use ONLY verified places from the entity brief and live web context below.

CRITICAL GUARDRAILS:
1. NEVER use generic placeholders like "local restaurant", "city museum", "top-rated landmark", or "famous attraction".
2. NEVER repeat the same attraction in any slot across any day. Return EXACTLY {duration_days} days numbered 1 through {duration_days}.
3. Plain text only in every JSON string field (no HTML tags, no Markdown asterisks).
4. Geographic Clustering: group each day's activities within one neighborhood/zone.
5. Time-Blocking: every day must include Morning, Lunch nearby, Afternoon, Buffer, and Evening.
6. All monetary values must be plain numbers in Indian Rupees (INR), with realistic day-to-day variation, staying close to the soft target budget of ₹{budget_target_inr:,.0f}.
7. Each day's estimated_total_day_cost MUST equal stay + food_local_transport + activities, and estimated_total_cost MUST equal the sum of all days.

Trip request:
- Origin: {origin_location}
- Destination: {destination}
- Duration: {duration_days} days
- Target Budget (INR): {budget_target_inr:.0f}
- Interests: {", ".join(interests) if interests else "General sightseeing"}
- Traveler Profile: {traveler_profile} ({profile_guidance(traveler_profile, travel_pace)})
- Travel Pace: {travel_pace}
- Weather / Conditions: {weather_summary}

Verified Entity Grounding Brief:
{entity_brief}{price_brief}

Live retrieved web context:
{context_text}

Return ONLY valid JSON matching this exact schema:
{{
  "current_conditions_summary": "string",
  "estimated_total_cost": 0,
  "days": [
    {{
      "day": 1,
      "zone": "string",
      "place": "{destination}",
      "accommodation": "string",
      "morning_activity": "string",
      "morning_description": "string",
      "lunch": "string",
      "afternoon_activity": "string",
      "buffer_plan": "string",
      "evening_activity": "string",
      "transit_times": {{
        "accommodation_to_morning": "string",
        "morning_to_lunch": "string",
        "lunch_to_afternoon": "string",
        "afternoon_to_evening": "string"
      }},
      "pro_tip": "string",
      "estimated_cost_breakdown": {{
        "stay": 0,
        "food_local_transport": 0,
        "activities": 0
      }},
      "estimated_total_day_cost": 0
    }}
  ],
  "notes": ["string"]
}}"""


def _post_with_retry(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout: int = 35,
    max_attempts: int = 2,
) -> requests.Response:
    """POST helper with single automatic retry on transient 429/5xx network errors."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 429:
                body_lower = (resp.text or "").lower()
                if any(
                    k in body_lower
                    for k in ("insufficient_quota", "billing", "credit", "exceeded your current quota")
                ):
                    return resp
            if resp.status_code not in (429, 500, 502, 503, 504) or attempt == max_attempts - 1:
                return resp
            time.sleep(0.8 * (attempt + 1))
        except requests.RequestException as exc:
            last_exc = exc
            if attempt == max_attempts - 1:
                raise
            time.sleep(0.5)
    if last_exc:
        raise last_exc
    raise RuntimeError("HTTP request failed unexpectedly.")


def synthesize_with_openai(prompt: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Call OpenAI (or OpenAI-compatible / AI Gateway) Chat Completions API with JSON mode."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    t0 = time.monotonic()

    resp = _post_with_retry(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        payload={
            "model": model,
            "temperature": 0.25,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "You are a strict JSON travel itinerary architect. Output only valid JSON."},
                {"role": "user", "content": prompt},
            ],
        },
    )
    if resp.status_code != 200:
        raise RuntimeError(f"OpenAI API error ({resp.status_code}): {resp.text[:240]}")

    data = resp.json()
    choices = data.get("choices") or []
    content = choices[0].get("message", {}).get("content", "") if choices else ""
    parsed = parse_json_safely(content)
    if not parsed:
        raise RuntimeError("OpenAI returned invalid or empty JSON.")
    usage = data.get("usage") or {}
    return parsed, {
        "model": model,
        "latency_ms": round((time.monotonic() - t0) * 1000, 1),
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
    }


def synthesize_with_anthropic(prompt: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Call Anthropic Messages API with model fallback and content-block handling."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not configured.")

    configured = os.getenv("ANTHROPIC_MODEL", "").strip()
    candidate_models = [m for m in [configured, "claude-sonnet-4-20250514", "claude-3-5-sonnet-latest"] if m]

    last_err = "Anthropic request failed."
    for model in candidate_models:
        t0 = time.monotonic()
        resp = _post_with_retry(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            payload={
                "model": model,
                "max_tokens": 3500,
                "temperature": 0.25,
                "system": "You are a strict JSON travel itinerary architect. Output only valid JSON with no prose.",
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        if resp.status_code == 200:
            data = resp.json()
            parsed = parse_json_safely(data.get("content"))
            if not parsed:
                raise RuntimeError("Anthropic returned invalid or empty JSON.")
            usage = data.get("usage") or {}
            return parsed, {
                "model": model,
                "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
            }
        last_err = f"Anthropic API error ({resp.status_code}, {model}): {resp.text[:240]}"
        if resp.status_code not in (400, 404):
            break

    raise RuntimeError(last_err)


def synthesize_with_gemini(prompt: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Call Google Gemini generateContent REST API with native JSON MIME enforcement."""
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_AI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    configured = os.getenv("GEMINI_MODEL", "").strip()
    candidate_models = list(
        dict.fromkeys(
            m
            for m in [
                configured,
                "gemini-3.1-flash-lite",
                "gemini-flash-lite-latest",
                "gemini-2.5-flash",
                "gemini-3-flash-preview",
            ]
            if m
        )
    )

    last_err = "Gemini request failed."
    for model in candidate_models:
        t0 = time.monotonic()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        resp = _post_with_retry(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            payload={
                "systemInstruction": {
                    "parts": [{"text": "You are a strict JSON travel itinerary architect. Output only valid JSON."}]
                },
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.25, "responseMimeType": "application/json"},
            },
        )
        if resp.status_code == 200:
            data = resp.json()
            candidates = data.get("candidates") or []
            parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            parsed = parse_json_safely(parts)
            if not parsed:
                raise RuntimeError("Gemini returned invalid or empty JSON.")
            usage = data.get("usageMetadata") or {}
            return parsed, {
                "model": model,
                "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                "input_tokens": usage.get("promptTokenCount"),
                "output_tokens": usage.get("candidatesTokenCount"),
            }
        last_err = f"Gemini API error ({resp.status_code}, {model}): {resp.text[:240]}"
        if resp.status_code not in (400, 404):
            break

    raise RuntimeError(last_err)


def synthesize_with_groq(prompt: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Call Groq OpenAI-compatible API with automatic model fallback."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    configured = os.getenv("GROQ_MODEL", "").strip()
    candidate_models = list(
        dict.fromkeys(
            m
            for m in [
                configured,
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "qwen/qwen3.8-27b",
                "llama-3.3-70b-versatile",
            ]
            if m
        )
    )

    last_err = "Groq request failed."
    for model in candidate_models:
        t0 = time.monotonic()
        resp = _post_with_retry(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            payload={
                "model": model,
                "temperature": 0.25,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a strict JSON travel itinerary architect. Output only valid JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
            },
        )
        if resp.status_code == 200:
            data = resp.json()
            choices = data.get("choices") or []
            content = choices[0].get("message", {}).get("content", "") if choices else ""
            parsed = parse_json_safely(content)
            if not parsed:
                raise RuntimeError("Groq returned invalid or empty JSON.")
            usage = data.get("usage") or {}
            return parsed, {
                "model": model,
                "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
            }
        last_err = f"Groq API error ({resp.status_code}, {model}): {resp.text[:240]}"
        if resp.status_code not in (400, 404):
            break

    raise RuntimeError(last_err)


def build_provider_chain(selected_provider: str, status: Dict[str, Any]) -> List[str]:
    """Build deterministic failover chain honoring user selection and configured keys."""
    canonical = normalize_provider_name(selected_provider)

    if canonical == PROVIDER_EMERGENCY:
        return [PROVIDER_EMERGENCY]
    if canonical == PROVIDER_WEB_RESEARCH:
        return [PROVIDER_WEB_RESEARCH, PROVIDER_EMERGENCY]

    available_llms = [
        p
        for p, flag in (
            (PROVIDER_ANTHROPIC, status["anthropic"]),
            (PROVIDER_OPENAI, status["openai"]),
            (PROVIDER_GEMINI, status["gemini"]),
            (PROVIDER_GROQ, status["groq"]),
        )
        if flag
    ]

    chain: List[str] = []
    if canonical in available_llms:
        chain.append(canonical)
    for llm in available_llms:
        if llm not in chain:
            chain.append(llm)

    chain.append(PROVIDER_WEB_RESEARCH)
    return chain


def call_llm_provider(provider_id: str, prompt: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if provider_id == PROVIDER_ANTHROPIC:
        return synthesize_with_anthropic(prompt)
    if provider_id == PROVIDER_OPENAI:
        return synthesize_with_openai(prompt)
    if provider_id == PROVIDER_GEMINI:
        return synthesize_with_gemini(prompt)
    if provider_id == PROVIDER_GROQ:
        return synthesize_with_groq(prompt)
    raise RuntimeError(f"Unsupported LLM provider: {provider_id}")
