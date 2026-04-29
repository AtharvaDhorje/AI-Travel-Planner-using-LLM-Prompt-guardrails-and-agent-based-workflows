"""
CLI runner for the Real-Time Agentic AI Travel Planner (no Streamlit GUI).

Usage (PowerShell):
  cd travel_planner
  python cli_app.py --origin "Pune, India" --destination "Kyoto, Japan" --days 3 --interests Food History --pace Moderate --profile Solo --provider "Tavily AI"

Notes:
- Reads API keys from .env via python-dotenv.
- Uses the same Web RAG pipeline (search -> scrape -> chunk -> embed -> FAISS -> retrieve).
- Provider fallbacks:
    Tavily AI (research mode) -> Anthropic -> OpenAI -> Emergency Demo Mode
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any, Dict, List, Tuple

# Set user-agent early (before LangChain tool initialization) to avoid warnings.
os.environ.setdefault("USER_AGENT", "RealTimeAgenticTravelPlanner/1.0")
os.environ.setdefault("LANGCHAIN_USER_AGENT", "RealTimeAgenticTravelPlanner/1.0")

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.tools import TavilySearchResults
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from tavily import TavilyClient

try:
    from langchain_tavily import TavilySearch
    TAVILY_LANGCHAIN_TOOL_AVAILABLE = True
except Exception:
    TavilySearch = None
    TAVILY_LANGCHAIN_TOOL_AVAILABLE = False

try:
    from langchain_openai import ChatOpenAI
except Exception:
    ChatOpenAI = None

try:
    from langchain_anthropic import ChatAnthropic
except Exception:
    ChatAnthropic = None

try:
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
except Exception:
    ChatPromptTemplate = None
    MessagesPlaceholder = None

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore

try:
    from langchain_core.tools import tool
except Exception:
    tool = None

try:
    from langchain.agents import AgentExecutor, create_tool_calling_agent
    TOOL_CALLING_AGENT_AVAILABLE = True
except Exception:
    TOOL_CALLING_AGENT_AVAILABLE = False
    AgentExecutor = None
    create_tool_calling_agent = None


load_dotenv()


def _strip_html(text: str) -> str:
    if not isinstance(text, str):
        return str(text)
    cleaned = re.sub(r"<[^>]+>", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def sanitize_itinerary_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return payload
    for key, value in list(payload.items()):
        if isinstance(value, str):
            payload[key] = _strip_html(value).replace("**", "").replace("__", "")
        elif isinstance(value, list):
            new_list = []
            for item in value:
                if isinstance(item, dict):
                    new_list.append(sanitize_itinerary_fields(item))
                elif isinstance(item, str):
                    new_list.append(_strip_html(item).replace("**", "").replace("__", ""))
                else:
                    new_list.append(item)
            payload[key] = new_list
        elif isinstance(value, dict):
            payload[key] = sanitize_itinerary_fields(value)
    return payload


def parse_json_safely(text: str) -> Dict[str, Any]:
    if not text:
        return {}
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return {}
    return {}


def verify_tavily_key() -> Tuple[bool, str]:
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return False, "Missing TAVILY_API_KEY"
    try:
        client = TavilyClient(api_key=key)
        result = client.search(query="travel planning test", max_results=1)
        ok = bool(result and result.get("results") is not None)
        return ok, "Tavily key verified" if ok else "Tavily key test failed"
    except Exception as exc:
        return False, f"Tavily key invalid/unusable: {exc}"


def get_current_conditions(destination: str) -> str:
    try:
        url = f"https://wttr.in/{destination}?format=j1"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        payload = response.json()
        current = payload.get("current_condition", [{}])[0]
        nearest = payload.get("nearest_area", [{}])[0]
        area_name = nearest.get("areaName", [{"value": destination}])[0].get("value", destination)
        temp_c = current.get("temp_C", "N/A")
        description = current.get("weatherDesc", [{"value": "N/A"}])[0].get("value", "N/A")
        humidity = current.get("humidity", "N/A")
        return f"{area_name}: {description}, {temp_c}C, humidity {humidity}%."
    except Exception as exc:
        return f"Weather data unavailable: {exc}"


def run_live_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    tavily_key = os.getenv("TAVILY_API_KEY")
    if tavily_key:
        if TAVILY_LANGCHAIN_TOOL_AVAILABLE and TavilySearch is not None:
            tool_obj = TavilySearch(max_results=max_results)
            raw = tool_obj.invoke({"query": query})
        else:
            tool_obj = TavilySearchResults(max_results=max_results)
            raw = tool_obj.invoke({"query": query})
        if isinstance(raw, dict) and "results" in raw and isinstance(raw["results"], list):
            raw = raw["results"]
        if isinstance(raw, list):
            for item in raw:
                results.append(
                    {
                        "title": str(item.get("title", "Untitled")),
                        "url": str(item.get("url", "")),
                        "snippet": str(item.get("content", "")),
                    }
                )
            return [r for r in results if r["url"]]

    # 2) Bing fallback
    bing_key = os.getenv("BING_SEARCH_V7_SUBSCRIPTION_KEY")
    if bing_key:
        endpoint = os.getenv("BING_SEARCH_V7_ENDPOINT", "https://api.bing.microsoft.com/v7.0/search")
        try:
            headers = {"Ocp-Apim-Subscription-Key": bing_key}
            params = {"q": query, "count": max_results, "mkt": "en-US", "textDecorations": False, "textFormat": "Raw"}
            resp = requests.get(endpoint, headers=headers, params=params, timeout=20)
            if resp.status_code == 200:
                data = resp.json()
                for item in data.get("webPages", {}).get("value", []):
                    results.append(
                        {
                            "title": str(item.get("name", "Untitled")),
                            "url": str(item.get("url", "")),
                            "snippet": str(item.get("snippet", "")),
                        }
                    )
                if results:
                    return [r for r in results if r["url"]]
        except Exception:
            pass

    # 3) Google Custom Search fallback
    google_key = os.getenv("GOOGLE_API_KEY")
    google_cse_id = os.getenv("GOOGLE_CSE_ID")
    if google_key and google_cse_id:
        try:
            params = {"key": google_key, "cx": google_cse_id, "q": query, "num": min(max_results, 10)}
            resp = requests.get("https://www.googleapis.com/customsearch/v1", params=params, timeout=20)
            if resp.status_code == 200:
                data = resp.json()
                for item in data.get("items", []):
                    results.append(
                        {
                            "title": str(item.get("title", "Untitled")),
                            "url": str(item.get("link", "")),
                            "snippet": str(item.get("snippet", "")),
                        }
                    )
                if results:
                    return [r for r in results if r["url"]]
        except Exception:
            pass
    return results


def extract_named_entities_from_context(retrieved_chunks: List[Dict[str, str]]) -> List[str]:
    raw = " ".join([c.get("content", "")[:1400] for c in retrieved_chunks[:4]])
    candidates = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-zA-Z\-']+){1,4})\b", raw)
    blocked = {
        "Indian Rupees",
        "Current Conditions",
        "Morning Activity",
        "Afternoon Activity",
        "Buffer Rest",
        "Evening Dinner",
        "Trip Starts",
        "Live Retrieved",
    }
    unique: List[str] = []
    for cand in candidates:
        cand = cand.strip()
        cand_lower = cand.lower()
        if "places to visit" in cand_lower or "things to do" in cand_lower:
            continue
        if "thrillophilia" in cand_lower:
            continue
        if cand in blocked:
            continue
        if len(cand) < 6:
            continue
        if cand not in unique:
            unique.append(cand)
    return unique[:12]


def clean_scraped_text(raw_html_or_text: str) -> str:
    """Extract article-like text and remove boilerplate/nav junk."""
    if not raw_html_or_text:
        return ""

    text = raw_html_or_text
    if "<html" in raw_html_or_text.lower() or "<body" in raw_html_or_text.lower():
        soup = BeautifulSoup(raw_html_or_text, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside", "form"]):
            tag.decompose()
        for selector in [
            ".menu", ".navbar", ".nav", ".header", ".footer", ".breadcrumb", ".sidebar", ".cookie",
            "#header", "#footer", "#nav", "#navbar", "#menu", "#sidebar",
        ]:
            for el in soup.select(selector):
                el.decompose()
        text = soup.get_text(separator="\n")

    lines = [ln.strip() for ln in text.splitlines()]
    bad_fragments = [
        "why choose", "travel guides", "things to do", "places to visit",
        "cookies", "privacy policy", "terms", "subscribe", "sign up",
        "related articles", "popular searches", "read more", "thrillophilia",
    ]
    cleaned_lines: List[str] = []
    seen = set()
    for ln in lines:
        if not ln:
            continue
        lnl = ln.lower()
        if any(b in lnl for b in bad_fragments):
            continue
        if len(ln) < 40:
            continue
        key = re.sub(r"\s+", " ", ln).strip()
        if key in seen:
            continue
        seen.add(key)
        cleaned_lines.append(key)

    final = "\n".join(cleaned_lines)
    final = re.sub(r"\n{3,}", "\n\n", final).strip()
    return final[:40000]


def scrape_urls(urls: List[str]) -> List[str]:
    cleaned_urls = [u for u in urls if u.startswith("http")]
    if not cleaned_urls:
        return []
    try:
        docs = WebBaseLoader(cleaned_urls).load()
        out: List[str] = []
        for doc in docs:
            raw = doc.page_content or ""
            cleaned = clean_scraped_text(raw)
            if cleaned and len(cleaned) > 400:
                out.append(cleaned)
        return out
    except Exception:
        return []


def retrieve_dynamic_context(origin: str, destination: str, days: int, interests: List[str], top_k: int) -> Dict[str, Any]:
    interest_text = ", ".join(interests) if interests else "general sightseeing"
    queries = [
        f"Current events in {destination} this month for travelers from {origin}",
        f"Best {interest_text} activities in {destination}",
        f"Best ways to travel from {origin} to {destination} and typical costs",
        f"Attractions near each other in {destination} with transit times and opening hours",
        f"Restaurants near top attractions in {destination} currently open",
        f"Average daily travel cost in Indian Rupees for {destination} including food transport and entry tickets",
    ]

    search_results: List[Dict[str, str]] = []
    for q in queries:
        search_results += run_live_search(q, max_results=3)

    unique_urls: List[str] = []
    for item in search_results:
        url = item.get("url", "").strip()
        if url and url not in unique_urls:
            unique_urls.append(url)
    selected_urls = unique_urls[:3]

    scraped_pages = scrape_urls(selected_urls)
    if not scraped_pages:
        # Fallback: use search snippets as temporary documents when scraping is blocked.
        snippet_docs = []
        for item in search_results[:12]:
            snippet = (item.get("snippet") or "").strip()
            url = (item.get("url") or "").strip() or "search_snippet"
            if len(snippet) > 80:
                snippet_docs.append(f"Source: {url}\n{snippet}")
        scraped_pages = snippet_docs
        if not scraped_pages:
            return {"sources": search_results[:5], "urls": selected_urls, "retrieved_chunks": [], "error": "Scrape failed and no usable snippets found."}

    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=180)
    chunks: List[Dict[str, str]] = []
    for idx, content in enumerate(scraped_pages):
        source_url = selected_urls[idx] if idx < len(selected_urls) else "unknown"
        for chunk in splitter.split_text(content):
            chunks.append({"text": chunk, "source_url": source_url})

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(
        [c["text"] for c in chunks],
        embedding=embeddings,
        metadatas=[{"source_url": c["source_url"]} for c in chunks],
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    retrieval_query = f"{destination} itinerary for {days} days with interests: {interest_text}. Use nearby places."
    relevant_docs = retriever.invoke(retrieval_query)
    retrieved_chunks = [{"content": d.page_content[:1100], "source_url": d.metadata.get("source_url", "unknown")} for d in relevant_docs]

    return {"sources": search_results[:5], "urls": selected_urls, "retrieved_chunks": retrieved_chunks}


def synthesize_itinerary_emergency(
    origin: str,
    destination: str,
    days: int,
    interests: List[str],
    traveler_profile: str,
    travel_pace: str,
    weather_summary: str,
    retrieved_chunks: List[Dict[str, str]],
    mode_label: str,
) -> Dict[str, Any]:
    pace_cost_map = {"Relaxed": 5500.0, "Moderate": 7000.0, "Fast-Paced": 9000.0}
    per_day = pace_cost_map.get(travel_pace, 7000.0)
    focus = ", ".join(interests) if interests else "general"
    entities = extract_named_entities_from_context(retrieved_chunks)
    days_out = []
    for i in range(max(1, int(days))):
        morning = entities[i % len(entities)] if entities else f"{destination} Heritage Quarter"
        lunch = entities[(i + 1) % len(entities)] if len(entities) > 1 else f"{destination} Cafe District"
        afternoon = entities[(i + 2) % len(entities)] if len(entities) > 2 else f"{destination} Museum Precinct"
        evening = entities[(i + 3) % len(entities)] if len(entities) > 3 else f"{destination} Riverside Walk"
        stay = round(per_day * 0.4, 2)
        ft = round(per_day * 0.35, 2)
        act = round(per_day * 0.25, 2)
        total = round(stay + ft + act, 2)
        days_out.append(
            {
                "day": i + 1,
                "zone": f"Central {destination} Zone {i + 1}",
                "place": destination,
                "accommodation": f"Hotel near {morning} in {destination}",
                "morning_activity": morning,
                "morning_description": "Start early to beat crowds.",
                "lunch": f"{lunch} (near {morning})",
                "afternoon_activity": f"{afternoon} (same zone; focus: {focus})",
                "buffer_plan": "Rest + local cafe break.",
                "evening_activity": f"Dinner + evening walk around {evening}",
                "transit_times": {
                    "accommodation_to_morning": "15-20 min",
                    "morning_to_lunch": "10-15 min",
                    "lunch_to_afternoon": "10-20 min",
                    "afternoon_to_evening": "15-25 min",
                },
                "pro_tip": "Book popular tickets in advance; keep one indoor Plan B.",
                "estimated_cost_breakdown": {"stay": stay, "food_local_transport": ft, "activities": act},
                "estimated_total_day_cost": total,
            }
        )
    return {
        "current_conditions_summary": weather_summary,
        "estimated_total_cost": round(per_day * max(1, int(days)), 2),
        "days": days_out,
        "notes": [f"Generated via {mode_label}.", f"Trip starts from {origin}. Profile: {traveler_profile}."],
    }


def synthesize_with_llm(
    provider: str,
    origin: str,
    destination: str,
    days: int,
    interests: List[str],
    traveler_profile: str,
    travel_pace: str,
    weather_summary: str,
    retrieved_chunks: List[Dict[str, str]],
) -> Dict[str, Any]:
    if provider == "OpenAI GPT-4o":
        if ChatOpenAI is None:
            raise RuntimeError("langchain-openai not available")
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    else:
        if ChatAnthropic is None:
            raise RuntimeError("langchain-anthropic not available")
        llm = ChatAnthropic(model="claude-3-5-sonnet-latest", temperature=0.2)

    context_text = "\n\n".join([f"Source: {c['source_url']}\n{c['content']}" for c in retrieved_chunks])[:12000]
    prompt = f"""
You are an expert travel planner. Use ONLY the live context below.
CRITICAL: You must NEVER use generic placeholders like "local restaurant", "city museum",
"top-rated landmark", or "popular attraction".
Always provide EXACT REAL NAMES from the retrieved context.
All field values must be plain text only. Do NOT output HTML tags or Markdown formatting in any field.

Rules:
- Geographic clustering: one zone/neighborhood per day.
- Time-blocking: Morning, Lunch nearby, Afternoon, Buffer, Evening.
- Logistics: include estimated transit times.
- Costs: realistic INR itemized costs.

Trip:
- Origin: {origin}
- Destination: {destination}
- Duration: {days} days
- Interests: {", ".join(interests) if interests else "General"}
- Profile: {traveler_profile}
- Pace: {travel_pace}
- Weather: {weather_summary}

Context:
{context_text}

Return ONLY valid JSON with keys:
current_conditions_summary, estimated_total_cost, days[], notes[].
Each day must include:
day, zone, place, accommodation, morning_activity, morning_description, lunch, afternoon_activity,
buffer_plan, evening_activity, transit_times{{...}}, pro_tip, estimated_cost_breakdown{{stay,food_local_transport,activities}}, estimated_total_day_cost.
"""
    raw = llm.invoke(prompt).content
    parsed = sanitize_itinerary_fields(parse_json_safely(raw))
    if not parsed:
        raise RuntimeError("Failed to parse JSON from LLM")
    return parsed


def run_cli(
    provider: str,
    origin: str,
    destination: str,
    days: int,
    interests: List[str],
    traveler_profile: str,
    travel_pace: str,
    top_k: int,
) -> Dict[str, Any]:
    rag = retrieve_dynamic_context(origin, destination, days, interests, top_k=top_k)
    if "error" in rag:
        raise RuntimeError(rag["error"])

    weather = get_current_conditions(destination)

    # Provider fallbacks (CLI).
    tav_ok, _ = verify_tavily_key()
    openai_ok = bool(os.getenv("OPENAI_API_KEY"))
    anthropic_ok = bool(os.getenv("ANTHROPIC_API_KEY"))

    preferred = [provider]
    if provider == "Tavily AI":
        preferred += ["Anthropic Claude 3.5 Sonnet", "OpenAI GPT-4o"]
    elif provider == "Anthropic Claude 3.5 Sonnet":
        preferred += ["OpenAI GPT-4o", "Tavily AI"]
    else:
        preferred += ["Anthropic Claude 3.5 Sonnet", "Tavily AI"]

    for p in preferred:
        if p == "Tavily AI" and tav_ok:
            return synthesize_itinerary_emergency(
                origin, destination, days, interests, traveler_profile, travel_pace, weather, rag["retrieved_chunks"], "Tavily AI Research Mode"
            )
        if p == "Anthropic Claude 3.5 Sonnet" and anthropic_ok:
            try:
                return synthesize_with_llm(p, origin, destination, days, interests, traveler_profile, travel_pace, weather, rag["retrieved_chunks"])
            except Exception:
                pass
        if p == "OpenAI GPT-4o" and openai_ok:
            try:
                return synthesize_with_llm(p, origin, destination, days, interests, traveler_profile, travel_pace, weather, rag["retrieved_chunks"])
            except Exception:
                pass

    return synthesize_itinerary_emergency(
        origin, destination, days, interests, traveler_profile, travel_pace, weather, rag["retrieved_chunks"], "Emergency Demo Mode"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-Time Agentic AI Travel Planner (CLI)")
    parser.add_argument("--origin", required=True, help="Trip starts from (e.g., Pune, India)")
    parser.add_argument("--destination", required=True, help="Destination (e.g., Kyoto, Japan)")
    parser.add_argument("--days", type=int, default=3, help="Trip duration in days")
    parser.add_argument("--interests", nargs="*", default=["Food", "History"], help="Interests list")
    parser.add_argument("--profile", default="Solo", choices=["Solo", "Couple", "Family", "Friends"], help="Traveler profile")
    parser.add_argument("--pace", default="Moderate", choices=["Relaxed", "Moderate", "Fast-Paced"], help="Travel pace")
    parser.add_argument("--top_k", type=int, default=3, help="Retriever top-k")
    parser.add_argument(
        "--provider",
        default="Tavily AI",
        choices=["Tavily AI", "Anthropic Claude 3.5 Sonnet", "OpenAI GPT-4o"],
        help="Primary provider",
    )
    parser.add_argument("--json", action="store_true", help="Print raw JSON only")
    args = parser.parse_args()

    itinerary = run_cli(
        provider=args.provider,
        origin=args.origin,
        destination=args.destination,
        days=args.days,
        interests=args.interests,
        traveler_profile=args.profile,
        travel_pace=args.pace,
        top_k=args.top_k,
    )

    if args.json:
        print(json.dumps(itinerary, ensure_ascii=False, indent=2))
        return

    print("\n" + "=" * 78)
    print("REAL-TIME AGENTIC AI TRAVEL PLANNER (CLI)")
    print("=" * 78)
    print(f"Origin      : {args.origin}")
    print(f"Destination : {args.destination}")
    print(f"Duration    : {args.days} days")
    print(f"Profile     : {args.profile}")
    print(f"Pace        : {args.pace}")
    print(f"Conditions  : {itinerary.get('current_conditions_summary','')}")
    print(f"Total Cost  : ₹{itinerary.get('estimated_total_cost','N/A')}")
    print("=" * 78 + "\n")

    for day in itinerary.get("days", []):
        transit = day.get("transit_times", {}) or {}
        costs = day.get("estimated_cost_breakdown", {}) or {}
        print("-" * 78)
        print(f"DAY {day.get('day')}  |  Zone: {day.get('zone','N/A')}")
        print("-" * 78)
        print(f"Accommodation : {day.get('accommodation', 'N/A')}\n")
        print("[09:00 AM - 12:30 PM] Morning")
        print(f"  • {day.get('morning_activity', 'N/A')}")
        print(f"    {day.get('morning_description', '')}")
        print("[12:30 PM - 02:00 PM] Lunch")
        print(f"  • {day.get('lunch', 'N/A')}")
        print("[02:00 PM - 05:00 PM] Afternoon")
        print(f"  • {day.get('afternoon_activity', 'N/A')}")
        print("[05:00 PM - 07:00 PM] Downtime / Buffer")
        print(f"  • {day.get('buffer_plan', 'N/A')}")
        print("[07:00 PM onwards] Evening")
        print(f"  • {day.get('evening_activity', 'N/A')}\n")
        print("Transit (estimated):")
        print(f"  Stay → Morning    : {transit.get('accommodation_to_morning', 'N/A')}")
        print(f"  Morning → Lunch   : {transit.get('morning_to_lunch', 'N/A')}")
        print(f"  Lunch → Afternoon : {transit.get('lunch_to_afternoon', 'N/A')}")
        print(f"  Afternoon → Evening: {transit.get('afternoon_to_evening', 'N/A')}")
        print("Cost Breakdown (INR):")
        print(f"  Stay              : ₹{costs.get('stay', 'N/A')}")
        print(f"  Food+Transport    : ₹{costs.get('food_local_transport', 'N/A')}")
        print(f"  Activities        : ₹{costs.get('activities', 'N/A')}")
        print(f"  Day Total         : ₹{day.get('estimated_total_day_cost', 'N/A')}")
        print(f"💡 Pro-tip: {day.get('pro_tip', 'N/A')}\n")

    notes = itinerary.get("notes", [])
    if notes:
        print("-" * 78)
        print("NOTES")
        print("-" * 78)
        for n in notes:
            print(f"- {n}")


if __name__ == "__main__":
    main()

