"""Destination extraction, itinerary generation, and refinement routes."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from api.schemas import ExtractRequest, PlanRequest, RefineRequest
from src.core.extraction import extract_destination_intelligence
from src.core.orchestrator import generate_travel_plan, refine_travel_plan

logger = logging.getLogger("ai_travel_planner.api.planner")

router = APIRouter(prefix="/api", tags=["planner"])


@router.post("/extract")
def extract_endpoint(payload: ExtractRequest, request: Request) -> JSONResponse:
    """Extract live destination intelligence: zones, landmarks, dining, hotels, weather, INR signals."""
    req_id = getattr(request.state, "request_id", "")
    try:
        data = extract_destination_intelligence(
            destination=payload.destination,
            origin=payload.origin,
            interests=payload.interests,
            top_k=payload.top_k,
        )
        data["request_id"] = req_id
        logger.info(
            "extract request_id=%s dest=%s mode=%s latency_ms=%s",
            req_id,
            data["destination"],
            data["context_mode"],
            data["latency_ms"],
        )
        return JSONResponse(content=data, status_code=200)
    except ValueError as val_err:
        logger.warning("extract guardrail rejected request_id=%s: %s", req_id, val_err)
        raise HTTPException(status_code=400, detail=str(val_err)) from val_err
    except Exception as exc:
        logger.exception("Unhandled error in /api/extract request_id=%s", req_id)
        raise HTTPException(
            status_code=500, detail="Destination extraction failed. Please try again."
        ) from exc


@router.post("/plan")
def create_plan(payload: PlanRequest, request: Request) -> JSONResponse:
    """Run the full Guardrail + Extraction + Web RAG + Multi-LLM synthesis pipeline."""
    req_id = getattr(request.state, "request_id", "")
    try:
        result = generate_travel_plan(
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
        result["request_id"] = req_id
        logger.info(
            "plan request_id=%s dest=%s provider=%s latency_ms=%s",
            req_id,
            result["request"]["destination"],
            result["provider_used"],
            result["latency_ms"],
        )
        return JSONResponse(content=result, status_code=200)
    except ValueError as val_err:
        logger.warning("plan guardrail rejected request_id=%s: %s", req_id, val_err)
        raise HTTPException(status_code=400, detail=str(val_err)) from val_err
    except Exception as exc:
        logger.exception("Unhandled error in /api/plan request_id=%s", req_id)
        raise HTTPException(
            status_code=500,
            detail="Failed to generate travel itinerary. Please retry in a moment.",
        ) from exc


@router.post("/plan/refine")
def refine_plan_endpoint(payload: RefineRequest, request: Request) -> JSONResponse:
    """Refine an existing itinerary via LLM or deterministic agent with guardrail re-verification."""
    req_id = getattr(request.state, "request_id", "")
    try:
        result = refine_travel_plan(
            current_itinerary=payload.itinerary,
            instruction=payload.instruction,
            origin=payload.origin,
            destination=payload.destination,
            duration_days=payload.duration_days,
            budget_target_inr=payload.budget_target_inr,
            interests=payload.interests,
            traveler_profile=payload.traveler_profile,
            travel_pace=payload.travel_pace,
            provider=payload.provider,
            extracted_entities=payload.extracted_entities,
        )
        result["request_id"] = req_id
        logger.info(
            "refine request_id=%s dest=%s provider=%s latency_ms=%s",
            req_id,
            result["request"]["destination"],
            result["provider_used"],
            result["latency_ms"],
        )
        return JSONResponse(content=result, status_code=200)
    except ValueError as val_err:
        logger.warning("refine guardrail rejected request_id=%s: %s", req_id, val_err)
        raise HTTPException(status_code=400, detail=str(val_err)) from val_err
    except Exception as exc:
        logger.exception("Unhandled error in /api/plan/refine request_id=%s", req_id)
        raise HTTPException(
            status_code=500,
            detail="Failed to refine itinerary. Please retry in a moment.",
        ) from exc
