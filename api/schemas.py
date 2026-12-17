"""Pydantic request schemas for the AI Travel Architect API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from src.core.config import PROVIDER_AUTO


class PlanRequest(BaseModel):
    origin: str = Field(..., min_length=2, max_length=120, description="Trip starting city")
    destination: str = Field(..., min_length=2, max_length=120, description="Trip destination")
    duration_days: int = Field(default=3, ge=1, le=21, description="Number of days")
    budget_target_inr: float = Field(
        default=120000.0, ge=1000.0, le=100_000_000.0, description="Soft budget target in INR"
    )
    interests: List[str] = Field(default_factory=lambda: ["Food", "History"])
    traveler_profile: str = Field(default="Solo")
    travel_pace: str = Field(default="Moderate")
    top_k: int = Field(default=4, ge=1, le=10)
    provider: str = Field(default=PROVIDER_AUTO)


class ExtractRequest(BaseModel):
    destination: str = Field(..., min_length=2, max_length=120)
    origin: str = Field(default="India", min_length=2, max_length=120)
    interests: List[str] = Field(default_factory=lambda: ["Food", "History"])
    top_k: int = Field(default=5, ge=1, le=10)


class RefineRequest(BaseModel):
    itinerary: Dict[str, Any] = Field(..., description="Existing generated itinerary object")
    instruction: str = Field(..., min_length=4, max_length=400, description="Refinement request")
    origin: str = Field(..., min_length=2, max_length=120)
    destination: str = Field(..., min_length=2, max_length=120)
    duration_days: int = Field(default=3, ge=1, le=21)
    budget_target_inr: float = Field(default=120000.0, ge=1000.0, le=100_000_000.0)
    interests: List[str] = Field(default_factory=lambda: ["Food", "History"])
    traveler_profile: str = Field(default="Solo")
    travel_pace: str = Field(default="Moderate")
    provider: str = Field(default=PROVIDER_AUTO)
    extracted_entities: Optional[Dict[str, List[str]]] = None
