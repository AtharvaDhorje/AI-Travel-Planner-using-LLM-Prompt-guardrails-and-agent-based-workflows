"""
CLI runner for the Real-Time Agentic AI Travel Planner (no GUI).

Usage:
  python cli_app.py --origin "Pune, India" --destination "Kyoto, Japan" --days 3 --budget 120000 --interests Food History --pace Moderate --profile Solo
"""

from __future__ import annotations

import argparse
import json
import sys

from src.planner import (
    ALL_PROVIDERS,
    PROVIDER_AUTO,
    VALID_PACES,
    VALID_PROFILES,
    extract_destination_intelligence,
    generate_travel_plan,
)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Real-Time Agentic AI Travel Planner (CLI)")
    parser.add_argument("--origin", required=True, help="Trip starts from (e.g., Pune, India)")
    parser.add_argument("--destination", required=True, help="Destination (e.g., Kyoto, Japan)")
    parser.add_argument("--days", type=int, default=3, help="Trip duration in days (1-21)")
    parser.add_argument("--budget", type=float, default=120000.0, help="Target budget in INR")
    parser.add_argument("--interests", nargs="*", default=["Food", "History"], help="Interests list")
    parser.add_argument(
        "--profile", default="Solo", choices=list(VALID_PROFILES), help="Traveler profile"
    )
    parser.add_argument("--pace", default="Moderate", choices=list(VALID_PACES), help="Travel pace")
    parser.add_argument("--top_k", type=int, default=4, help="Retriever top-k (1-10)")
    parser.add_argument(
        "--provider",
        default=PROVIDER_AUTO,
        choices=list(ALL_PROVIDERS) + [
            "Tavily AI",
            "Anthropic Claude 3.5 Sonnet",
            "OpenAI GPT-4o",
        ],
        help="Primary provider",
    )
    parser.add_argument("--extract-only", action="store_true", help="Run destination extraction only")
    parser.add_argument("--json", action="store_true", help="Print raw JSON only")
    args = parser.parse_args()

    try:
        if args.extract_only:
            intel = extract_destination_intelligence(
                destination=args.destination,
                origin=args.origin,
                interests=args.interests,
                top_k=args.top_k,
            )
            print(json.dumps(intel, ensure_ascii=False, indent=2))
            return

        result = generate_travel_plan(
            origin=args.origin,
            destination=args.destination,
            duration_days=args.days,
            budget_target_inr=args.budget,
            interests=args.interests,
            traveler_profile=args.profile,
            travel_pace=args.pace,
            top_k=args.top_k,
            provider=args.provider,
        )
    except ValueError as err:
        print(f"Input validation error: {err}", file=sys.stderr)
        sys.exit(2)
    except Exception as err:
        print(f"Generation failed: {err}", file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    itinerary = result["itinerary"]
    req = result["request"]

    print("\n" + "=" * 78)
    print("REAL-TIME AGENTIC AI TRAVEL PLANNER (CLI)")
    print("=" * 78)
    print(f"Origin      : {req['origin']}")
    print(f"Destination : {req['destination']}")
    print(f"Duration    : {req['duration_days']} days")
    print(f"Budget      : ₹{req['budget_target_inr']:,.0f} INR")
    print(f"Profile     : {req['traveler_profile']}")
    print(f"Pace        : {req['travel_pace']}")
    print(f"Provider    : {result['provider_used']}")
    print(f"Conditions  : {itinerary.get('current_conditions_summary', '')}")
    print(f"Total Cost  : ₹{itinerary.get('estimated_total_cost', 0):,.0f}")
    print("=" * 78 + "\n")

    for day in itinerary.get("days", []):
        transit = day.get("transit_times", {}) or {}
        costs = day.get("estimated_cost_breakdown", {}) or {}
        print("-" * 78)
        print(f"DAY {day.get('day')}  |  Zone: {day.get('zone', 'N/A')}")
        print("-" * 78)
        print(f"Accommodation : {day.get('accommodation', 'N/A')}\n")
        print("[09:00 AM - 12:30 PM] Morning")
        print(f"  * {day.get('morning_activity', 'N/A')}")
        print(f"    {day.get('morning_description', '')}")
        print("[12:30 PM - 02:00 PM] Lunch")
        print(f"  * {day.get('lunch', 'N/A')}")
        print("[02:00 PM - 05:00 PM] Afternoon")
        print(f"  * {day.get('afternoon_activity', 'N/A')}")
        print("[05:00 PM - 07:00 PM] Downtime / Buffer")
        print(f"  * {day.get('buffer_plan', 'N/A')}")
        print("[07:00 PM onwards] Evening")
        print(f"  * {day.get('evening_activity', 'N/A')}\n")
        print("Transit (estimated):")
        print(f"  Stay -> Morning     : {transit.get('accommodation_to_morning', 'N/A')}")
        print(f"  Morning -> Lunch    : {transit.get('morning_to_lunch', 'N/A')}")
        print(f"  Lunch -> Afternoon  : {transit.get('lunch_to_afternoon', 'N/A')}")
        print(f"  Afternoon -> Evening: {transit.get('afternoon_to_evening', 'N/A')}")
        print("Cost Breakdown (INR):")
        print(f"  Stay                : ₹{costs.get('stay', 0):,.0f}")
        print(f"  Food+Transport      : ₹{costs.get('food_local_transport', 0):,.0f}")
        print(f"  Activities          : ₹{costs.get('activities', 0):,.0f}")
        print(f"  Day Total           : ₹{day.get('estimated_total_day_cost', 0):,.0f}")
        print(f"Pro-tip: {day.get('pro_tip', 'N/A')}\n")

    notes = itinerary.get("notes", [])
    if notes:
        print("-" * 78)
        print("NOTES")
        print("-" * 78)
        for n in notes:
            print(f"- {n}")


if __name__ == "__main__":
    main()
