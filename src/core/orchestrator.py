"""
Multi-agent travel planner orchestrator and interactive refinement workflow.
Re-exports recommendation, synthesis, and normalization helpers.
"""

from __future__ import annotations

import copy
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from src.core.config import (
    PROVIDER_ANTHROPIC,
    PROVIDER_AUTO,
    PROVIDER_EMERGENCY,
    PROVIDER_GEMINI,
    PROVIDER_GROQ,
    PROVIDER_OPENAI,
    PROVIDER_WEB_RESEARCH,
    get_provider_status,
)
from src.core.extraction import (
    extract_activity_candidates_from_context,
    get_current_conditions,
    retrieve_dynamic_context,
)
from src.core.guardrails import (
    has_generic_placeholders,
    parse_inr_number,
    strip_html,
    validate_refinement_instruction,
    validate_trip_request,
)
from src.core.llm import (
    build_llm_prompt,
    build_provider_chain,
    call_llm_provider,
    profile_guidance,
)
from src.core.synthesizer import (
    get_recommended_trips,
    normalize_and_validate_itinerary,
    synthesize_itinerary_deterministic,
)


def generate_travel_plan(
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
    """Run the full 5-agent Guardrail -> Extraction -> Weather -> Synthesis -> Verification pipeline."""
    t_start = time.monotonic()
    agents_trace: List[Dict[str, Any]] = []

    req = validate_trip_request(
        origin=origin,
        destination=destination,
        duration_days=duration_days,
        budget_target_inr=budget_target_inr,
        interests=interests,
        traveler_profile=traveler_profile,
        travel_pace=travel_pace,
        top_k=top_k,
        provider=provider,
    )
    agents_trace.append(
        {
            "agent": "Guardrail Agent",
            "status": "passed",
            "detail": f"Validated {req['duration_days']}-day trip from {req['origin']} to {req['destination']}.",
        }
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        rag_future = pool.submit(
            retrieve_dynamic_context,
            req["origin"],
            req["destination"],
            req["duration_days"],
            req["budget_target_inr"],
            req["interests"],
            req["top_k"],
        )
        weather_future = pool.submit(get_current_conditions, req["destination"])
        rag_result = rag_future.result()
        weather_summary = weather_future.result()

    entities = rag_result["extracted_entities"]
    agents_trace.append(
        {
            "agent": "Research & Extraction Agent",
            "status": "completed",
            "detail": (
                f"Indexed {rag_result['total_chunks_indexed']} chunks ({rag_result['context_mode']}); "
                f"extracted {len(entities['attractions'])} landmarks, {len(entities['restaurants'])} dining spots, "
                f"and {len(rag_result['price_signals'])} INR price signals."
            ),
        }
    )
    agents_trace.append(
        {"agent": "Weather & Logistics Agent", "status": "completed", "detail": weather_summary}
    )

    status = get_provider_status()
    chain = build_provider_chain(req["provider"], status)
    prompt = build_llm_prompt(
        origin_location=req["origin"],
        destination=req["destination"],
        duration_days=req["duration_days"],
        budget_target_inr=req["budget_target_inr"],
        interests=req["interests"],
        traveler_profile=req["traveler_profile"],
        travel_pace=req["travel_pace"],
        weather_summary=weather_summary,
        retrieved_chunks=rag_result["retrieved_chunks"],
        extracted_entities=entities,
        price_signals=rag_result["price_signals"],
    )

    raw_itinerary: Optional[Dict[str, Any]] = None
    provider_used = PROVIDER_WEB_RESEARCH
    llm_meta: Dict[str, Any] = {}
    failover_errors: List[str] = []

    def _redact_err(msg: str) -> str:
        cleaned = re.sub(r"key=[^&\s'\"]+", "key=REDACTED", msg)
        return re.sub(r"(sk-|gsk_|AIza|tvly-)[A-Za-z0-9_\-]{6,}", r"\1REDACTED", cleaned)

    llm_providers = (PROVIDER_ANTHROPIC, PROVIDER_OPENAI, PROVIDER_GEMINI, PROVIDER_GROQ)
    if req["provider"] in llm_providers and req["provider"] not in chain:
        failover_errors.append(
            f"{req['provider']}: API key not configured; automatically failed over."
        )

    for candidate in chain:
        try:
            if candidate in llm_providers:
                raw_itinerary, llm_meta = call_llm_provider(candidate, prompt)
                provider_used = candidate
                break
            if candidate in (PROVIDER_WEB_RESEARCH, PROVIDER_EMERGENCY):
                label = (
                    "Emergency Demo Mode"
                    if candidate == PROVIDER_EMERGENCY or rag_result["context_mode"] == "offline_fallback"
                    else "Web Research Mode"
                )
                raw_itinerary = synthesize_itinerary_deterministic(
                    origin_location=req["origin"],
                    destination=req["destination"],
                    duration_days=req["duration_days"],
                    budget_target_inr=req["budget_target_inr"],
                    interests=req["interests"],
                    traveler_profile=req["traveler_profile"],
                    travel_pace=req["travel_pace"],
                    weather_summary=weather_summary,
                    retrieved_chunks=rag_result["retrieved_chunks"],
                    mode_label=label,
                    extracted_entities=entities,
                )
                provider_used = label
                break
        except Exception as exc:
            failover_errors.append(f"{candidate}: {_redact_err(str(exc))}")

    if raw_itinerary is None:
        raw_itinerary = synthesize_itinerary_deterministic(
            origin_location=req["origin"],
            destination=req["destination"],
            duration_days=req["duration_days"],
            budget_target_inr=req["budget_target_inr"],
            interests=req["interests"],
            traveler_profile=req["traveler_profile"],
            travel_pace=req["travel_pace"],
            weather_summary=weather_summary,
            retrieved_chunks=rag_result["retrieved_chunks"],
            mode_label="Emergency Demo Mode",
            extracted_entities=entities,
        )
        provider_used = "Emergency Demo Mode"

    model_suffix = f" ({llm_meta['model']}, {llm_meta['latency_ms']} ms)" if llm_meta.get("model") else ""
    agents_trace.append(
        {
            "agent": "Itinerary Synthesis Agent",
            "status": "completed",
            "detail": f"Synthesized via {provider_used}{model_suffix}."
            + (f" Failovers: {len(failover_errors)}." if failover_errors else ""),
        }
    )

    itinerary, guardrail_report = normalize_and_validate_itinerary(
        raw_itinerary=raw_itinerary,
        origin_location=req["origin"],
        destination=req["destination"],
        duration_days=req["duration_days"],
        budget_target_inr=req["budget_target_inr"],
        interests=req["interests"],
        traveler_profile=req["traveler_profile"],
        travel_pace=req["travel_pace"],
        weather_summary=weather_summary,
        retrieved_chunks=rag_result["retrieved_chunks"],
        extracted_entities=entities,
    )

    agents_trace.append(
        {
            "agent": "Budget & Quality Verification Agent",
            "status": "passed",
            "detail": (
                f"Reconciled {len(itinerary['days'])} unique days; "
                f"estimated total ₹{itinerary['estimated_total_cost']:,.0f} vs "
                f"target ₹{req['budget_target_inr']:,.0f}."
            ),
        }
    )

    return {
        "request": req,
        "provider_used": provider_used,
        "llm_meta": llm_meta,
        "latency_ms": round((time.monotonic() - t_start) * 1000, 1),
        "failover_errors": failover_errors,
        "weather_summary": weather_summary,
        "extracted_entities": entities,
        "price_signals": rag_result["price_signals"],
        "rag": {
            "context_mode": rag_result["context_mode"],
            "sources": rag_result["sources"],
            "urls": rag_result["urls"],
            "retrieved_chunks": rag_result["retrieved_chunks"],
            "total_chunks_indexed": rag_result["total_chunks_indexed"],
        },
        "itinerary": itinerary,
        "guardrails": guardrail_report,
        "agents_trace": agents_trace,
    }


def _apply_deterministic_refinement(
    itinerary: Dict[str, Any],
    instruction: str,
    entities: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """Deterministic fallback refinement when no LLM key is configured."""
    refined = copy.deepcopy(itinerary)
    inst_lower = instruction.lower()
    days = refined.get("days", [])
    if not isinstance(days, list) or not days:
        return refined

    day_match = re.search(r"\bday\s*(\d+)\b", inst_lower)
    target_indices = (
        [int(day_match.group(1)) - 1]
        if day_match and 1 <= int(day_match.group(1)) <= len(days)
        else list(range(len(days)))
    )

    pct_match = re.search(r"(\d{1,2})\s*%", inst_lower)
    scale = 1.0
    if any(k in inst_lower for k in ("cheaper", "budget", "reduce", "lower", "save", "affordable", "cut")):
        pct = float(pct_match.group(1)) / 100.0 if pct_match else 0.20
        scale = max(0.5, 1.0 - min(pct, 0.5))
    elif any(k in inst_lower for k in ("luxury", "upgrade", "premium", "splurge")):
        pct = float(pct_match.group(1)) / 100.0 if pct_match else 0.25
        scale = 1.0 + min(pct, 0.6)

    pools = entities or {}
    restaurants = pools.get("restaurants") or []
    attractions = pools.get("attractions") or []

    for idx in target_indices:
        day = days[idx]
        if not isinstance(day, dict):
            continue
        if scale != 1.0 and isinstance(day.get("estimated_cost_breakdown"), dict):
            for k in ("stay", "food_local_transport", "activities"):
                val = parse_inr_number(day["estimated_cost_breakdown"].get(k), 0.0)
                day["estimated_cost_breakdown"][k] = round(val * scale, 2)
        if any(k in inst_lower for k in ("relaxed", "slower", "rest", "chill", "buffer")):
            day["buffer_plan"] = "Extended 2-hour leisurely cafe rest and hotel recharge window."
            day["morning_description"] = "Unrushed 10:00 AM start with generous time for sightseeing."
        if any(k in inst_lower for k in ("food", "culinary", "dining", "cafe", "street")) and restaurants:
            day["lunch"] = f"{restaurants[(idx + 2) % len(restaurants)]} — culinary highlight stop"
        if any(k in inst_lower for k in ("swap", "different", "replace", "new")) and attractions:
            day["afternoon_activity"] = f"{attractions[(idx * 2 + 3) % len(attractions)]} — swapped per request"

    notes = refined.get("notes") if isinstance(refined.get("notes"), list) else []
    notes.append(f"Refined via deterministic agent: {instruction}")
    refined["notes"] = notes
    return refined


def refine_travel_plan(
    current_itinerary: Dict[str, Any],
    instruction: str,
    origin: str,
    destination: str,
    duration_days: int,
    budget_target_inr: float,
    interests: Optional[List[str]] = None,
    traveler_profile: str = "Solo",
    travel_pace: str = "Moderate",
    provider: str = PROVIDER_AUTO,
    extracted_entities: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """Refine an existing itinerary with guardrails and full INR cost re-verification."""
    t_start = time.monotonic()
    clean_instruction = validate_refinement_instruction(instruction)
    req = validate_trip_request(
        origin=origin,
        destination=destination,
        duration_days=duration_days,
        budget_target_inr=budget_target_inr,
        interests=interests,
        traveler_profile=traveler_profile,
        travel_pace=travel_pace,
        provider=provider,
    )

    status = get_provider_status()
    chain = build_provider_chain(req["provider"], status)
    weather_summary = str(
        current_itinerary.get("current_conditions_summary") or get_current_conditions(req["destination"])
    )

    refine_prompt = f"""You are an AI travel itinerary refinement agent.
Apply the user's requested modification to the existing JSON itinerary below while preserving strict guardrails:
1. Keep EXACTLY {req['duration_days']} days numbered 1..{req['duration_days']}.
2. Keep all places real, plain-text only (no HTML/Markdown), and unique across all days.
3. Reconcile INR costs accurately (stay + food_local_transport + activities == estimated_total_day_cost).

User refinement instruction: {clean_instruction}
Target budget (INR): {req['budget_target_inr']:.0f}
Destination: {req['destination']}

Existing itinerary JSON:
{json.dumps(current_itinerary, ensure_ascii=False)[:10000]}

Return ONLY the updated complete JSON itinerary."""

    raw_refined: Optional[Dict[str, Any]] = None
    provider_used = "Deterministic Refinement Agent"
    llm_meta: Dict[str, Any] = {}
    failover_errors: List[str] = []

    for candidate in chain:
        if candidate in (PROVIDER_ANTHROPIC, PROVIDER_OPENAI, PROVIDER_GEMINI, PROVIDER_GROQ):
            try:
                raw_refined, llm_meta = call_llm_provider(candidate, refine_prompt)
                provider_used = candidate
                break
            except Exception as exc:
                failover_errors.append(f"{candidate}: {exc}")

    if raw_refined is None:
        raw_refined = _apply_deterministic_refinement(
            current_itinerary, clean_instruction, entities=extracted_entities
        )

    itinerary, guardrail_report = normalize_and_validate_itinerary(
        raw_itinerary=raw_refined,
        origin_location=req["origin"],
        destination=req["destination"],
        duration_days=req["duration_days"],
        budget_target_inr=req["budget_target_inr"],
        interests=req["interests"],
        traveler_profile=req["traveler_profile"],
        travel_pace=req["travel_pace"],
        weather_summary=weather_summary,
        retrieved_chunks=[],
        extracted_entities=extracted_entities,
    )

    return {
        "request": req,
        "instruction": clean_instruction,
        "provider_used": provider_used,
        "llm_meta": llm_meta,
        "latency_ms": round((time.monotonic() - t_start) * 1000, 1),
        "failover_errors": failover_errors,
        "itinerary": itinerary,
        "guardrails": guardrail_report,
        "agents_trace": [
            {"agent": "Guardrail Agent", "status": "passed", "detail": f"Validated refinement: {clean_instruction}"},
            {"agent": "Refinement Agent", "status": "completed", "detail": f"Applied via {provider_used}."},
            {
                "agent": "Budget & Quality Verification Agent",
                "status": "passed",
                "detail": f"Reconciled {len(itinerary['days'])} days; new total ₹{itinerary['estimated_total_cost']:,.0f}.",
            },
        ],
    }
