"""System, health, recommendations, weather, and guardrail validation routes."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query

from api.schemas import PlanRequest
from src.core.cache import get_cache_stats
from src.core.config import (
    ALL_PROVIDERS,
    APP_VERSION,
    VALID_INTERESTS,
    VALID_PACES,
    VALID_PROFILES,
    get_provider_status,
)
from src.core.extraction import get_current_conditions
from src.core.guardrails import validate_trip_request
from src.core.orchestrator import get_recommended_trips

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health() -> Dict[str, Any]:
    """Return service health, provider availability, cache metrics, and UI options."""
    return {
        "status": "ok",
        "version": APP_VERSION,
        "providers": get_provider_status(),
        "default_models": {
            "anthropic": os.getenv("ANTHROPIC_MODEL", "").strip() or "claude-sonnet-4-20250514",
            "openai": os.getenv("OPENAI_MODEL", "").strip() or "gpt-4o-mini",
            "gemini": os.getenv("GEMINI_MODEL", "").strip() or "gemini-3.1-flash-lite",
            "groq": os.getenv("GROQ_MODEL", "").strip() or "openai/gpt-oss-120b",
        },
        "cache": get_cache_stats(),
        "options": {
            "providers": list(ALL_PROVIDERS),
            "interests": list(VALID_INTERESTS),
            "profiles": list(VALID_PROFILES),
            "paces": list(VALID_PACES),
        },
    }


@router.get("/recommendations")
def recommendations(origin: Optional[str] = Query(default="", max_length=120)) -> Dict[str, Any]:
    """Return curated quick-start trip recommendations."""
    return {"recommendations": get_recommended_trips(origin or "")}


@router.get("/weather")
def weather(destination: str = Query(..., min_length=2, max_length=120)) -> Dict[str, Any]:
    """Return cached live weather summary for a validated destination."""
    try:
        req = validate_trip_request(origin="India", destination=destination)
        return {
            "destination": req["destination"],
            "weather_summary": get_current_conditions(req["destination"]),
        }
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err)) from val_err


@router.post("/validate")
def validate_request_endpoint(payload: PlanRequest) -> Dict[str, Any]:
    """Run input & prompt-injection guardrails without triggering external calls."""
    try:
        normalized = validate_trip_request(
            origin=payload.origin,
            destination=payload.destination,
            duration_days=payload.duration_days,
            budget_target_inr=payload.budget_target_inr,
            interests=payload.interests,
            traveler_profile=payload.traveler_profile,
            travel_pace=payload.travel_pace,
            top_k=payload.top_k,
            provider=payload.provider,
        )
        return {"valid": True, "normalized": normalized}
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err)) from val_err
