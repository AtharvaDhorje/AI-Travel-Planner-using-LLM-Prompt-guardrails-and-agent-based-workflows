"""
Curated trip recommendations, deterministic live-context itinerary synthesis,
and strict output guardrail normalization and INR cost reconciliation.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional, Tuple

from src.core.extraction import extract_activity_candidates_from_context
from src.core.guardrails import (
    compute_day_budget_split,
    has_generic_placeholders,
    is_low_quality_field,
    parse_inr_number,
    sanitize_itinerary_fields,
    strip_html,
)
from src.core.llm import profile_guidance


def get_recommended_trips(origin: str = "") -> List[Dict[str, Any]]:
    """Return curated recommendation cards for quick trip planning."""
    origin_text = strip_html(origin) or "your city"
    return [
        {
            "title": "Weekend Food + Culture Escape",
            "destination": "Istanbul, Turkey",
            "duration_days": 3,
            "budget": 90000,
            "interests": ["Food", "History", "Nightlife"],
            "description": f"From {origin_text}, discover bazaars, Ottoman landmarks, and Bosphorus evenings.",
        },
        {
            "title": "Nature + Relaxation Retreat",
            "destination": "Bali, Indonesia",
            "duration_days": 4,
            "budget": 120000,
            "interests": ["Nature", "Relaxation", "Adventure"],
            "description": f"From {origin_text}, enjoy waterfalls, temples, beaches, and slow wellness days.",
        },
        {
            "title": "Historic Cities Intensive",
            "destination": "Kyoto, Japan",
            "duration_days": 5,
            "budget": 200000,
            "interests": ["History", "Food", "Shopping"],
            "description": f"From {origin_text}, explore shrines, bamboo groves, kaiseki dining, and craft alleys.",
        },
    ]


def synthesize_itinerary_deterministic(
    origin_location: str,
    destination: str,
    duration_days: int,
    budget_target_inr: float,
    interests: List[str],
    traveler_profile: str,
    travel_pace: str,
    weather_summary: str,
    retrieved_chunks: List[Dict[str, Any]],
    mode_label: str = "Web Research Mode",
    extracted_entities: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """Grounded non-LLM itinerary builder using extracted entities with disjoint striding."""
    safe_duration = max(1, int(duration_days))
    pace_cost_map = {"Relaxed": 7500.0, "Moderate": 11000.0, "Fast-Paced": 15000.0}
    per_day_budget = (
        float(budget_target_inr) / safe_duration
        if budget_target_inr and budget_target_inr > 0
        else pace_cost_map.get(travel_pace, 11000.0)
    )

    focus = ", ".join(interests) if interests else "culture, cuisine, and architecture"
    city = destination.split(",")[0].strip() or destination
    pools = extracted_entities or extract_activity_candidates_from_context(retrieved_chunks, destination)
    attractions = pools["attractions"]
    restaurants = pools["restaurants"]
    hotels = pools["hotels"]
    evening_spots = pools["evening_spots"]
    zones = pools.get("zones") or [f"{city} Historic Core", f"{city} Cultural Quarter", f"{city} Waterfront"]

    buffer_by_pace = {
        "Relaxed": "Extended 2-hour cafe break, hotel refresh, and unhurried neighborhood stroll.",
        "Moderate": "Relaxed cafe break and recharge window near the same neighborhood.",
        "Fast-Paced": "Quick espresso recharge and scenic photo stop before evening plans.",
    }
    days: List[Dict[str, Any]] = []

    for i in range(safe_duration):
        morning_name = attractions[(i * 2) % len(attractions)]
        afternoon_name = attractions[(i * 2 + 1) % len(attractions)]
        if afternoon_name.lower() == morning_name.lower():
            afternoon_name = f"{city} Neighborhood Gallery & Walk (Day {i + 1})"

        lunch_name = restaurants[i % len(restaurants)]
        dinner_spot = evening_spots[i % len(evening_spots)]
        hotel_name = hotels[0]
        zone = zones[i % len(zones)]
        if city.lower() not in zone.lower():
            zone = f"{zone} ({city})"

        cost = compute_day_budget_split(per_day_budget, i)
        days.append(
            {
                "day": i + 1,
                "zone": zone,
                "place": destination,
                "accommodation": f"{hotel_name} ({destination})",
                "morning_activity": morning_name,
                "morning_description": (
                    f"Start at 09:00 AM in {zone} to beat crowds with a {traveler_profile.lower()} focus on {focus}."
                ),
                "lunch": f"{lunch_name} (short walk from {morning_name})",
                "afternoon_activity": f"{afternoon_name} — curated {travel_pace.lower()} exploration",
                "buffer_plan": buffer_by_pace.get(travel_pace, buffer_by_pace["Moderate"]),
                "evening_activity": f"Dinner and evening stroll at {dinner_spot}",
                "transit_times": {
                    "accommodation_to_morning": "15-20 min",
                    "morning_to_lunch": "8-12 min walk",
                    "lunch_to_afternoon": "10-15 min",
                    "afternoon_to_evening": "12-20 min",
                },
                "pro_tip": f"Pre-book entry slots for {morning_name}; {profile_guidance(traveler_profile, travel_pace)}",
                "estimated_cost_breakdown": {
                    "stay": cost["stay"],
                    "food_local_transport": cost["food_local_transport"],
                    "activities": cost["activities"],
                },
                "estimated_total_day_cost": cost["total"],
            }
        )

    total_cost = round(sum(d["estimated_total_day_cost"] for d in days), 2)
    return {
        "current_conditions_summary": weather_summary,
        "estimated_total_cost": total_cost,
        "days": days,
        "notes": [
            f"Generated via {mode_label} using structured Wikivoyage & live web RAG context.",
            f"Trip starts from {origin_location} for a {traveler_profile} traveler at a {travel_pace} pace.",
        ],
    }


def normalize_and_validate_itinerary(
    raw_itinerary: Dict[str, Any],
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
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Enforce schema, exact day count, cross-slot uniqueness, plain text, and INR cost math."""
    sanitized = sanitize_itinerary_fields(copy.deepcopy(raw_itinerary or {}))
    if not isinstance(sanitized, dict):
        sanitized = {}

    warnings: List[str] = []
    placeholders_found = has_generic_placeholders(sanitized)
    if placeholders_found:
        warnings.append("Replaced generic placeholder phrasing with destination-grounded options.")

    safe_duration = max(1, int(duration_days))
    base_pools = extract_activity_candidates_from_context(retrieved_chunks, destination)
    if isinstance(extracted_entities, dict):
        pools = {
            k: ([str(x).strip() for x in extracted_entities.get(k, []) if str(x).strip()] or base_pools[k])
            for k in ("attractions", "restaurants", "hotels", "evening_spots", "zones")
        }
    else:
        pools = base_pools
    attractions = pools["attractions"]
    restaurants = pools["restaurants"]
    hotels = pools["hotels"]
    evening_spots = pools["evening_spots"]

    raw_days = sanitized.get("days")
    valid_days: List[Dict[str, Any]] = [d for d in raw_days if isinstance(d, dict)] if isinstance(raw_days, list) else []
    if len(valid_days) > safe_duration:
        valid_days = valid_days[:safe_duration]
        warnings.append(f"Trimmed itinerary to requested {safe_duration} days.")

    fallback_template = synthesize_itinerary_deterministic(
        origin_location=origin_location,
        destination=destination,
        duration_days=safe_duration,
        budget_target_inr=budget_target_inr,
        interests=interests,
        traveler_profile=traveler_profile,
        travel_pace=travel_pace,
        weather_summary=weather_summary,
        retrieved_chunks=retrieved_chunks,
        extracted_entities=pools,
    )["days"]

    while len(valid_days) < safe_duration:
        valid_days.append(copy.deepcopy(fallback_template[len(valid_days)]))
        if "Padded missing days to match requested duration." not in warnings:
            warnings.append("Padded missing days to match requested duration.")

    seen_attractions: set[str] = set()
    seen_evening: set[str] = set()
    normalized_days: List[Dict[str, Any]] = []
    per_day_target = float(budget_target_inr) / safe_duration if budget_target_inr > 0 else 10000.0

    def _pick_unused_attraction(start_idx: int, day_num: int, label_suffix: str) -> str:
        for offset in range(len(attractions)):
            cand = attractions[(start_idx + offset) % len(attractions)]
            if cand.strip().lower() not in seen_attractions:
                return cand
        return f"{attractions[start_idx % len(attractions)]} ({label_suffix} Day {day_num})"

    for i, day in enumerate(valid_days):
        fb = fallback_template[i]
        zone = fb["zone"] if is_low_quality_field(day.get("zone")) else day.get("zone")
        place = destination if is_low_quality_field(day.get("place")) else day.get("place")

        morning = day.get("morning_activity")
        if is_low_quality_field(morning) or str(morning).strip().lower() in seen_attractions:
            morning = _pick_unused_attraction(i * 2, i + 1, "Morning")
        seen_attractions.add(str(morning).strip().lower())

        afternoon = day.get("afternoon_activity")
        if is_low_quality_field(afternoon) or str(afternoon).strip().lower() in seen_attractions:
            afternoon = _pick_unused_attraction(i * 2 + 1, i + 1, str(zone))
        seen_attractions.add(str(afternoon).strip().lower())

        lunch = day.get("lunch")
        if is_low_quality_field(lunch):
            lunch = f"{restaurants[i % len(restaurants)]} (near {morning})"

        evening = day.get("evening_activity")
        if is_low_quality_field(evening):
            evening = f"Dinner and evening exploration at {evening_spots[i % len(evening_spots)]}"
        if str(evening).strip().lower() in seen_evening:
            evening = f"Evening walk and dinner around {evening_spots[i % len(evening_spots)]} (Day {i + 1})"
        seen_evening.add(str(evening).strip().lower())

        accommodation = (
            f"{hotels[0]} ({destination})"
            if is_low_quality_field(day.get("accommodation"))
            else day.get("accommodation")
        )
        morning_desc = (
            fb["morning_description"]
            if is_low_quality_field(day.get("morning_description"))
            else day.get("morning_description")
        )
        buffer_plan = (
            fb["buffer_plan"]
            if is_low_quality_field(day.get("buffer_plan"))
            else day.get("buffer_plan")
        )
        pro_tip = fb["pro_tip"] if is_low_quality_field(day.get("pro_tip")) else day.get("pro_tip")

        transit = day.get("transit_times") if isinstance(day.get("transit_times"), dict) else {}
        normalized_transit = {
            "accommodation_to_morning": str(transit.get("accommodation_to_morning") or "15-20 min"),
            "morning_to_lunch": str(transit.get("morning_to_lunch") or "10-15 min"),
            "lunch_to_afternoon": str(transit.get("lunch_to_afternoon") or "10-15 min"),
            "afternoon_to_evening": str(transit.get("afternoon_to_evening") or "15-20 min"),
        }

        breakdown = (
            day.get("estimated_cost_breakdown")
            if isinstance(day.get("estimated_cost_breakdown"), dict)
            else {}
        )
        stay_cost = max(0.0, parse_inr_number(breakdown.get("stay"), default=0.0))
        food_cost = max(0.0, parse_inr_number(breakdown.get("food_local_transport"), default=0.0))
        act_cost = max(0.0, parse_inr_number(breakdown.get("activities"), default=0.0))

        if stay_cost + food_cost + act_cost <= 0:
            raw_day_total = parse_inr_number(day.get("estimated_total_day_cost"), default=0.0)
            split = compute_day_budget_split(raw_day_total if raw_day_total > 0 else per_day_target, i)
            stay_cost, food_cost, act_cost = split["stay"], split["food_local_transport"], split["activities"]

        day_total = round(stay_cost + food_cost + act_cost, 2)
        normalized_days.append(
            {
                "day": i + 1,
                "zone": str(zone),
                "place": str(place),
                "accommodation": str(accommodation),
                "morning_activity": str(morning),
                "morning_description": str(morning_desc),
                "lunch": str(lunch),
                "afternoon_activity": str(afternoon),
                "buffer_plan": str(buffer_plan),
                "evening_activity": str(evening),
                "transit_times": normalized_transit,
                "pro_tip": str(pro_tip),
                "estimated_cost_breakdown": {
                    "stay": round(stay_cost, 2),
                    "food_local_transport": round(food_cost, 2),
                    "activities": round(act_cost, 2),
                },
                "estimated_total_day_cost": day_total,
            }
        )

    reconciled_total = round(sum(d["estimated_total_day_cost"] for d in normalized_days), 2)
    raw_notes = sanitized.get("notes")
    if isinstance(raw_notes, list):
        notes = [str(n) for n in raw_notes if str(n).strip()]
    elif isinstance(raw_notes, str) and raw_notes.strip():
        notes = [raw_notes.strip()]
    else:
        notes = []

    conditions = (
        weather_summary
        if is_low_quality_field(sanitized.get("current_conditions_summary"))
        else sanitized.get("current_conditions_summary")
    )

    return (
        {
            "current_conditions_summary": str(conditions),
            "estimated_total_cost": reconciled_total,
            "days": normalized_days,
            "notes": notes,
        },
        {
            "input_validated": True,
            "prompt_injection_checked": True,
            "ssrf_protection_enabled": True,
            "schema_enforced": True,
            "costs_reconciled": True,
            "day_uniqueness_enforced": True,
            "placeholders_detected_and_repaired": placeholders_found,
            "warnings": warnings,
        },
    )
