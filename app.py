"""
Live AI Travel Planner using Agentic Web RAG (LangChain + Streamlit).

This app intentionally contains NO legacy CSV loading, NO local static datasets,
and NO prebuilt static vector DB. All context is fetched live from the web.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

# Set user-agent early to avoid tool warnings.
os.environ.setdefault("USER_AGENT", "RealTimeAgenticTravelPlanner/1.0")
os.environ.setdefault("LANGCHAIN_USER_AGENT", "RealTimeAgenticTravelPlanner/1.0")

import requests
import streamlit as st
from dotenv import load_dotenv
from bs4 import BeautifulSoup

# LangChain compatibility layer:
# - Newer versions may expose create_tool_calling_agent
# - Some versions move classic agents to langchain_classic
TOOL_CALLING_AGENT_AVAILABLE = False
CLASSIC_AGENT_AVAILABLE = False
AgentExecutor = None
create_tool_calling_agent = None
AgentType = None
initialize_agent = None

try:
    from langchain.agents import AgentExecutor, create_tool_calling_agent
    TOOL_CALLING_AGENT_AVAILABLE = True
except ImportError:
    try:
        from langchain_classic.agents import AgentExecutor, AgentType, initialize_agent
        CLASSIC_AGENT_AVAILABLE = True
    except ImportError:
        pass
try:
    from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
except ImportError:
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except ImportError:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.tools import TavilySearchResults
from langchain_community.vectorstores import FAISS
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from tavily import TavilyClient

# Reduce avoidable warnings in search tools.
os.environ.setdefault("USER_AGENT", "RealTimeAgenticTravelPlanner/1.0")

try:
    from langchain_tavily import TavilySearch
    TAVILY_LANGCHAIN_TOOL_AVAILABLE = True
except Exception:
    TavilySearch = None
    TAVILY_LANGCHAIN_TOOL_AVAILABLE = False
# Load .env keys from project root.
load_dotenv()


def inject_dark_css() -> None:
    """Inject sleek dark-mode styling."""
    st.markdown(
        """
        <style>
            .stApp {
                background: linear-gradient(180deg, #0f121b 0%, #161b2b 100%);
                color: #e8ecff;
            }
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            /* Keep header visible so sidebar toggle button remains accessible. */
            header {visibility: visible;}
            section[data-testid="stSidebar"] {
                width: 410px !important;
                min-width: 410px !important;
            }
            @media (max-width: 1200px) {
                section[data-testid="stSidebar"] {
                    width: 340px !important;
                    min-width: 340px !important;
                }
            }
            .hero {
                background: linear-gradient(140deg, #10182c 0%, #243b6a 100%);
                border: 1px solid #304a85;
                border-radius: 16px;
                padding: 1.2rem 1.4rem;
                margin-bottom: 1rem;
                box-shadow: 0 6px 22px rgba(0, 0, 0, 0.28);
            }
            .hero-center {
                text-align: center;
                padding: 1.5rem 1rem;
            }
            .hero-title {
                font-size: 2.2rem;
                font-weight: 800;
                color: #f3f7ff;
                margin: 0;
                letter-spacing: 0.3px;
            }
            .hero-subtitle {
                margin-top: 0.45rem;
                color: #b8c8ef;
                font-size: 1rem;
            }
            .card {
                background: #141a2a;
                border: 1px solid #2f3e66;
                border-radius: 12px;
                padding: 0.9rem 1rem;
                margin-bottom: 0.8rem;
            }
            .card-title {
                color: #a6c4ff;
                font-weight: 700;
                margin-bottom: 0.3rem;
            }
            .card-body {
                color: #d4defd;
                font-size: 0.95rem;
            }
            .rec-card {
                background: linear-gradient(160deg, #16213a 0%, #1e2f55 100%);
                border: 1px solid #35508f;
                border-radius: 14px;
                padding: 0.9rem 1rem;
                margin-bottom: 0.8rem;
                min-height: 160px;
            }
            .rec-title {
                color: #d8e6ff;
                font-size: 1rem;
                font-weight: 700;
                margin-bottom: 0.3rem;
            }
            .rec-body {
                color: #b7cbff;
                font-size: 0.9rem;
            }
            .timeline-card {
                background: linear-gradient(150deg, #121c33 0%, #1a2a4f 100%);
                border: 1px solid #36599f;
                border-radius: 12px;
                padding: 0.85rem 0.95rem;
                margin-bottom: 0.75rem;
            }
            .time-chip {
                display: inline-block;
                background: #264885;
                color: #eaf1ff;
                border-radius: 999px;
                padding: 0.2rem 0.55rem;
                font-size: 0.78rem;
                font-weight: 700;
                margin-bottom: 0.45rem;
            }
            .timeline-title {
                color: #f2f6ff;
                font-weight: 700;
                margin-bottom: 0.25rem;
            }
            .timeline-body {
                color: #c8d8ff;
                font-size: 0.9rem;
                line-height: 1.35rem;
            }
            .stButton > button, .stFormSubmitButton > button {
                border-radius: 10px !important;
                border: 1px solid #3f64bb !important;
                background: linear-gradient(135deg, #2d6df8 0%, #2260db 100%) !important;
                color: #ffffff !important;
                font-weight: 700 !important;
                transition: transform 0.15s ease, box-shadow 0.15s ease;
            }
            .stButton > button:hover, .stFormSubmitButton > button:hover {
                transform: translateY(-1px);
                box-shadow: 0 8px 18px rgba(45,109,248,0.35);
            }
            div[data-testid="stMetric"] {
                background: #15203a;
                border: 1px solid #3d5ea7;
                border-radius: 12px;
                padding: 0.65rem 0.8rem;
            }
            div[data-testid="stMetric"] label,
            div[data-testid="stMetric"] p {
                color: #c8dcff !important;
            }
            div[data-testid="stMetricValue"] {
                color: #ffffff !important;
                font-weight: 800 !important;
            }
            .budget-pill {
                background: linear-gradient(140deg, #0f5132 0%, #1c7a52 100%);
                border: 1px solid #58c792;
                border-radius: 12px;
                color: #ecfff5;
                padding: 0.8rem 1rem;
                margin-top: 0.5rem;
                font-weight: 700;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def parse_json_safely(text: str) -> Dict[str, Any]:
    """Safely parse JSON from model output."""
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


def _strip_html(text: str) -> str:
    """Remove HTML tags and normalize whitespace."""
    if not isinstance(text, str):
        return text
    cleaned = re.sub(r"<[^>]+>", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def clean_scraped_text(raw_html_or_text: str) -> str:
    """
    Extract article-like text and remove boilerplate/nav junk.
    This prevents copying menu headings like "10 Places To Visit..." repeatedly.
    """
    if not raw_html_or_text:
        return ""

    text = raw_html_or_text
    # If it's HTML, parse and remove common boilerplate containers.
    if "<html" in raw_html_or_text.lower() or "<body" in raw_html_or_text.lower():
        soup = BeautifulSoup(raw_html_or_text, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside", "form"]):
            tag.decompose()
        # Drop common class/id boilerplate containers.
        for selector in [
            ".menu", ".navbar", ".nav", ".header", ".footer", ".breadcrumb", ".sidebar", ".cookie",
            "#header", "#footer", "#nav", "#navbar", "#menu", "#sidebar",
        ]:
            for el in soup.select(selector):
                el.decompose()
        text = soup.get_text(separator="\n")

    # Line-level filtering.
    lines = [ln.strip() for ln in text.splitlines()]
    bad_fragments = [
        "why choose", "travel guides", "things to do", "places to visit",
        "cookies", "privacy policy", "terms", "subscribe", "sign up",
        "related articles", "popular searches", "read more",
    ]
    cleaned_lines: List[str] = []
    seen = set()
    for ln in lines:
        if not ln:
            continue
        lnl = ln.lower()
        if any(b in lnl for b in bad_fragments):
            continue
        # Remove very short menu-like entries.
        if len(ln) < 40:
            continue
        # Remove lines that are mostly Title Case headings lists.
        words = ln.split()
        if len(words) >= 6:
            titleish = sum(1 for w in words if w[:1].isupper()) / max(1, len(words))
            if titleish > 0.8 and len(ln) < 120:
                continue
        # De-duplicate.
        key = re.sub(r"\s+", " ", ln).strip()
        if key in seen:
            continue
        seen.add(key)
        cleaned_lines.append(key)

    # Join and clamp.
    final = "\n".join(cleaned_lines)
    final = re.sub(r"\n{3,}", "\n\n", final).strip()
    return final[:40000]


def sanitize_itinerary_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure output fields are plain text only (no HTML/Markdown artifacts)."""
    if not isinstance(payload, dict):
        return payload
    for key, value in payload.items():
        if isinstance(value, str):
            payload[key] = _strip_html(value).replace("**", "").replace("__", "")
        elif isinstance(value, list):
            cleaned_list = []
            for item in value:
                if isinstance(item, dict):
                    cleaned_list.append(sanitize_itinerary_fields(item))
                elif isinstance(item, str):
                    cleaned_list.append(_strip_html(item).replace("**", "").replace("__", ""))
                else:
                    cleaned_list.append(item)
            payload[key] = cleaned_list
        elif isinstance(value, dict):
            payload[key] = sanitize_itinerary_fields(value)
    return payload


def has_generic_placeholders(payload: Dict[str, Any]) -> bool:
    """Detect placeholder-like generic text that should be avoided."""
    text = json.dumps(payload, ensure_ascii=False).lower()
    banned = [
        "popular local restaurant",
        "top-rated landmark",
        "city museum",
        "local restaurant",
        "famous attraction",
        "not specified",
    ]
    return any(term in text for term in banned)


def extract_named_entities_from_context(retrieved_chunks: List[Dict[str, str]]) -> List[str]:
    """Best-effort extraction of real place/entity names from live web context."""
    raw = " ".join([c.get("content", "")[:1400] for c in retrieved_chunks[:4]])
    # Capture multi-word proper nouns, e.g., "Kiyomizu Dera", "Ichiran Ramen Shibuya".
    candidates = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-zA-Z\-']+){1,4})\b", raw)
    blocked = {
        "Indian Rupees", "Current Conditions", "Morning Activity", "Afternoon Activity",
        "Buffer Rest", "Evening Dinner", "Trip Starts", "Live Retrieved",
    }
    unique = []
    for cand in candidates:
        cand = cand.strip()
        if cand in blocked:
            continue
        if len(cand) < 6:
            continue
        if cand not in unique:
            unique.append(cand)
    return unique[:12]


def extract_activity_candidates_from_context(retrieved_chunks: List[Dict[str, str]], destination: str) -> Dict[str, List[str]]:
    """
    Build candidate pools (attractions, restaurants, hotels) from retrieved context.
    This helps replace low-quality generic strings in final itinerary fields.
    """
    raw = "\n".join([c.get("content", "")[:1800] for c in retrieved_chunks[:6]])
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]

    # Generic/boilerplate fragments to reject.
    reject_terms = [
        "things to do", "places to visit", "travel guides", "why choose", "read more",
        "privacy", "cookie", "newsletter", "nav", "menu", "breadcrumb", "subscribe",
        "what's", "secondary", "discover", "travel inspiration", "festivals", "areas",
    ]

    def is_valid_name(name: str) -> bool:
        n = re.sub(r"\s+", " ", name).strip()
        if len(n) < 5 or len(n) > 70:
            return False
        nl = n.lower()
        if any(t in nl for t in reject_terms):
            return False
        if destination.lower() in nl and len(n.split()) <= 2:
            return False
        # Reject lines that look like concatenated headings.
        if n.count(",") > 3 or n.count("|") > 0:
            return False
        return True

    # Extract title-like candidates.
    title_candidates = re.findall(r"\b([A-Z][A-Za-z0-9&'’\-\s]{4,60})\b", raw)
    title_candidates = [re.sub(r"\s+", " ", c).strip() for c in title_candidates]
    title_candidates = [c for c in title_candidates if is_valid_name(c)]

    attractions: List[str] = []
    restaurants: List[str] = []
    hotels: List[str] = []
    for line in lines:
        line_clean = re.sub(r"\s+", " ", line).strip()
        if not is_valid_name(line_clean):
            continue
        ll = line_clean.lower()
        if any(k in ll for k in ["hotel", "resort", "inn", "hostel", "suite"]):
            hotels.append(line_clean)
        elif any(k in ll for k in ["restaurant", "cafe", "bar", "bistro", "ramen", "kitchen"]):
            restaurants.append(line_clean)
        elif any(k in ll for k in ["temple", "museum", "park", "market", "gallery", "square", "tower", "beach"]):
            attractions.append(line_clean)

    # Backfill from generic title candidates to ensure non-empty pools.
    def uniq_keep(seq: List[str]) -> List[str]:
        out: List[str] = []
        for x in seq:
            if x not in out:
                out.append(x)
        return out[:20]

    attractions = uniq_keep(attractions + title_candidates)
    restaurants = uniq_keep(restaurants + [c for c in title_candidates if len(c.split()) <= 5])
    hotels = uniq_keep(hotels + [f"{destination} City Hotel", f"{destination} Central Stay"])
    return {"attractions": attractions, "restaurants": restaurants, "hotels": hotels}


def _is_low_quality_field(text: str) -> bool:
    if not text:
        return True
    t = str(text).strip().lower()
    bad = [
        "not specified", "real attraction from web context", "real restaurant near",
        "top-rated", "local restaurant", "things to do", "places to visit",
        "secondary", "travel guides", "read more",
    ]
    return any(b in t for b in bad) or len(t) < 4


def enforce_itinerary_quality(
    itinerary: Dict[str, Any],
    destination: str,
    retrieved_chunks: List[Dict[str, str]],
) -> Dict[str, Any]:
    """
    Replace garbage/generic activity strings with cleaner candidates from retrieved context.
    """
    if not isinstance(itinerary, dict):
        return itinerary
    days = itinerary.get("days", [])
    if not isinstance(days, list) or not days:
        return itinerary

    pools = extract_activity_candidates_from_context(retrieved_chunks, destination)
    attractions = pools["attractions"] or [f"{destination} Heritage Precinct"]
    restaurants = pools["restaurants"] or [f"{destination} Local Bistro"]
    hotels = pools["hotels"] or [f"{destination} City Hotel"]

    for i, day in enumerate(days):
        if not isinstance(day, dict):
            continue
        a1 = attractions[i % len(attractions)]
        a2 = attractions[(i + 1) % len(attractions)]
        r1 = restaurants[i % len(restaurants)]
        h1 = hotels[i % len(hotels)]

        if _is_low_quality_field(day.get("morning_activity", "")):
            day["morning_activity"] = a1
        if _is_low_quality_field(day.get("afternoon_activity", "")):
            day["afternoon_activity"] = a2
        if _is_low_quality_field(day.get("evening_activity", "")):
            day["evening_activity"] = f"Dinner near {r1} and nearby evening walk"
        if _is_low_quality_field(day.get("lunch", "")):
            day["lunch"] = f"{r1} (near {day.get('morning_activity', a1)})"
        if _is_low_quality_field(day.get("accommodation", "")):
            day["accommodation"] = f"{h1} in {destination}"
        if _is_low_quality_field(day.get("morning_description", "")):
            day["morning_description"] = "Start early to beat crowds and reduce transit time."
        if _is_low_quality_field(day.get("buffer_plan", "")):
            day["buffer_plan"] = "Short break at a cafe before evening activities."
        if _is_low_quality_field(day.get("pro_tip", "")):
            day["pro_tip"] = "Book high-demand attractions 1-2 weeks in advance and keep one indoor backup option."

    itinerary["days"] = days
    return itinerary


def enforce_unique_daywise_itinerary(itinerary: Dict[str, Any], destination: str) -> Dict[str, Any]:
    """
    Ensure each day has unique core activities to avoid repeated plans.
    """
    if not isinstance(itinerary, dict):
        return itinerary
    days = itinerary.get("days", [])
    if not isinstance(days, list):
        return itinerary

    seen_morning = set()
    seen_afternoon = set()
    seen_evening = set()

    for idx, day in enumerate(days, start=1):
        if not isinstance(day, dict):
            continue
        suffix = f"Day {idx}"
        zone = day.get("zone", f"Central {destination} Zone {idx}")
        day["zone"] = zone

        m = str(day.get("morning_activity", "")).strip()
        a = str(day.get("afternoon_activity", "")).strip()
        e = str(day.get("evening_activity", "")).strip()

        if m in seen_morning or not m:
            day["morning_activity"] = f"{zone} Heritage Walk ({suffix})"
        seen_morning.add(day["morning_activity"])

        if a in seen_afternoon or not a:
            day["afternoon_activity"] = f"{zone} Cultural & Local Experience ({suffix})"
        seen_afternoon.add(day["afternoon_activity"])

        if e in seen_evening or not e:
            day["evening_activity"] = f"Dinner and evening exploration in {zone} ({suffix})"
        seen_evening.add(day["evening_activity"])

    itinerary["days"] = days
    return itinerary


@st.cache_resource(show_spinner=False)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Shared embedding model for in-session dynamic RAG."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def get_llm(provider: str):
    """Instantiate selected chat model using environment variables."""
    if provider == "OpenAI GPT-4o":
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    return ChatAnthropic(model="claude-3-5-sonnet-latest", temperature=0.2)


@st.cache_data(show_spinner=False, ttl=600)
def verify_tavily_key() -> Dict[str, Any]:
    """Verify that Tavily key exists and is usable."""
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return {"ok": False, "message": "Missing TAVILY_API_KEY"}
    try:
        client = TavilyClient(api_key=key)
        result = client.search(query="travel planning test", max_results=1)
        ok = bool(result and result.get("results") is not None)
        return {"ok": ok, "message": "Tavily key verified" if ok else "Tavily key test failed"}
    except Exception as exc:
        return {"ok": False, "message": f"Tavily key invalid/unusable: {exc}"}


def _is_quota_error(exc: Exception) -> bool:
    """Detect provider quota/billing style errors from exception text."""
    text = str(exc).lower()
    quota_markers = [
        "insufficient_quota",
        "exceeded your current quota",
        "billing",
        "rate limit",
        "429",
    ]
    return any(marker in text for marker in quota_markers)


def get_recommended_trips(origin: str) -> List[Dict[str, Any]]:
    """Return curated recommendation cards for quick trip planning."""
    origin_text = origin if origin else "your city"
    return [
        {
            "title": "Weekend Food + Culture Escape",
            "destination": "Istanbul, Turkey",
            "duration_days": 3,
            "budget": 90000,
            "interests": ["Food", "History", "Nightlife"],
            "description": f"From {origin_text}, discover markets, Ottoman sites, and Bosphorus evenings.",
        },
        {
            "title": "Nature + Relaxation Retreat",
            "destination": "Bali, Indonesia",
            "duration_days": 4,
            "budget": 120000,
            "interests": ["Nature", "Relaxation", "Adventure"],
            "description": f"From {origin_text}, enjoy waterfalls, beaches, and slow wellness-focused days.",
        },
        {
            "title": "Historic Cities Intensive",
            "destination": "Rome, Italy",
            "duration_days": 5,
            "budget": 220000,
            "interests": ["History", "Food", "Shopping"],
            "description": f"From {origin_text}, get a high-density itinerary of heritage, cuisine, and neighborhoods.",
        },
    ]


@st.cache_data(show_spinner=False, ttl=900)
def run_live_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """
    Run live web search with Tavily when available.
    Falls back to Bing or Google Custom Search when Tavily is unavailable.
    """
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


@st.cache_data(show_spinner=False, ttl=900)
def scrape_urls(urls: List[str]) -> List[str]:
    """Scrape page content for selected URLs and clean boilerplate."""
    if not urls:
        return []
    cleaned_urls = [u for u in urls if u.startswith("http")]
    if not cleaned_urls:
        return []
    try:
        # Use WebBaseLoader but post-clean the content to avoid nav/title spam.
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


@st.cache_data(show_spinner=False, ttl=1800)
def get_current_conditions(destination: str) -> str:
    """Simple weather/season summary tool using wttr.in endpoint."""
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
        return (
            f"{area_name}: {description}, {temp_c}C, humidity {humidity}%. "
            "Verify local advisories before travel."
        )
    except Exception as exc:
        return f"Weather data unavailable right now ({exc})."


def build_agent(llm):
    """Create LangChain tool-calling agent for planning search strategy."""

    @tool
    def web_search_tool(query: str) -> str:
        """Search the live web for travel information and return JSON list of results."""
        return json.dumps(run_live_search(query, max_results=5))

    @tool
    def weather_tool(destination: str) -> str:
        """Fetch current weather and basic conditions for a destination."""
        return get_current_conditions(destination)

    tools = [web_search_tool, weather_tool]
    if TOOL_CALLING_AGENT_AVAILABLE:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert travel research agent.\n"
                    "Use tools to gather live travel signals and verify logistics.\n"
                    "CRITICAL: You must NEVER use generic placeholders like 'local restaurant' or 'city museum'. "
                    "Search and capture exact real entity names (restaurants, attractions, hotels) from web results.\n"
                    "Strict rules:\n"
                    "Rule 1: Geographic Clustering. Never suggest bouncing across town. Group one-day activities in the same zone.\n"
                    "Rule 2: Time-Blocking. Day flow must support Morning, Lunch nearby, Afternoon, Buffer, Evening.\n"
                    "Rule 3: Logistics. Collect hints for transit times between planned points.\n"
                    "Always prioritize currently open attractions/restaurants when possible.\n"
                    "Return only compact JSON with keys: search_queries, candidate_urls, weather_summary.",
                ),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )
        agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
        return AgentExecutor(agent=agent, tools=tools, verbose=False, handle_parsing_errors=True)

    # Backward-compatible fallback for older/classic langchain versions.
    if CLASSIC_AGENT_AVAILABLE and initialize_agent and AgentType:
        return initialize_agent(
            tools=tools,
            llm=llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=False,
            handle_parsing_errors=True,
        )

    # Final fallback: no agent factory available in installed version.
    return None


def retrieve_dynamic_context(
    origin_location: str,
    destination: str,
    duration_days: int,
    budget_target_inr: float,
    interests: List[str],
    top_k: int,
) -> Dict[str, Any]:
    """Search, scrape, chunk, embed, and retrieve top context chunks."""
    interest_text = ", ".join(interests) if interests else "general sightseeing"
    q1 = f"Current events in {destination} this month for travelers from {origin_location}"
    q2 = f"Best {interest_text} activities in {destination}"
    q3 = f"Best ways to travel from {origin_location} to {destination} and typical costs"
    q4 = f"Attractions near each other in {destination} with transit times and opening hours"
    q5 = f"Restaurants near top attractions in {destination} currently open"
    q6 = f"Average daily travel cost in Indian Rupees for {destination} including food transport and entry tickets"
    q7 = f"Best hotels near major attractions in {destination} with price range in INR"
    q8 = f"Entry ticket prices in INR for top attractions in {destination}"

    # Primary search queries requested in requirement.
    search_results = (
        run_live_search(q1, max_results=4)
        + run_live_search(q2, max_results=4)
        + run_live_search(q3, max_results=3)
        + run_live_search(q4, max_results=3)
        + run_live_search(q5, max_results=3)
        + run_live_search(q6, max_results=3)
        + run_live_search(q7, max_results=3)
        + run_live_search(q8, max_results=3)
    )
    unique_urls: List[str] = []
    for item in search_results:
        url = item.get("url", "").strip()
        if url and url not in unique_urls:
            unique_urls.append(url)
    selected_urls = unique_urls[:3]

    scraped_pages = scrape_urls(selected_urls)
    if not scraped_pages:
        return {
            "sources": search_results[:5],
            "urls": selected_urls,
            "retrieved_chunks": [],
            "error": "Could not scrape enough live web pages. Try again or adjust destination/interests.",
        }

    docs = []
    for idx, content in enumerate(scraped_pages):
        docs.append(
            {
                "source_url": selected_urls[idx] if idx < len(selected_urls) else "unknown",
                "content": content,
            }
        )

    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=180)
    chunks = []
    for doc in docs:
        split_text = splitter.split_text(doc["content"])
        for chunk in split_text:
            chunks.append({"text": chunk, "source_url": doc["source_url"]})

    if not chunks:
        return {
            "sources": search_results[:5],
            "urls": selected_urls,
            "retrieved_chunks": [],
            "error": "Web pages were fetched but no usable text chunks were generated.",
        }

    embeddings = get_embeddings()
    vector_store = FAISS.from_texts(
        [c["text"] for c in chunks],
        embedding=embeddings,
        metadatas=[{"source_url": c["source_url"]} for c in chunks],
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    retrieval_query = (
        f"{destination} itinerary for {duration_days} days with interests: {interest_text}. "
        f"Budget target INR: {budget_target_inr}. "
        "Find real attractions/restaurants/hotels with prices and keep each day geographically clustered."
    )
    relevant_docs = retriever.invoke(retrieval_query)
    retrieved_chunks = [
        {
            "content": doc.page_content[:1100],
            "source_url": doc.metadata.get("source_url", "unknown"),
        }
        for doc in relevant_docs
    ]
    return {"sources": search_results[:5], "urls": selected_urls, "retrieved_chunks": retrieved_chunks}


def synthesize_itinerary(
    llm,
    origin_location: str,
    destination: str,
    duration_days: int,
    budget_target_inr: float,
    interests: List[str],
    traveler_profile: str,
    travel_pace: str,
    weather_summary: str,
    retrieved_chunks: List[Dict[str, str]],
) -> Dict[str, Any]:
    """Use LLM to synthesize final day-wise travel plan from live context."""
    context_text = "\n\n".join(
        [f"Source: {c['source_url']}\n{c['content']}" for c in retrieved_chunks]
    )[:12000]
    prompt = f"""
You are an expert travel planner. Use ONLY the live context below.
Do not invent events, attractions, or prices not supported by context.
CRITICAL: You must NEVER use generic placeholders like "local restaurant", "city museum",
"top-rated landmark", or "popular attraction".
Always provide EXACT REAL NAMES from the retrieved context (example style: "Kiyomizu-dera", "Ichiran Ramen").
All field values must be plain text only. Do NOT output HTML tags or Markdown formatting in any field.
CRITICAL: Do NOT copy/paste website headings, category lists, or table-of-contents text.
You must extract real entities from context and rewrite descriptions in your own words.
Costs must be realistic and vary across days/activities (no repetitive numbers).

Strict itinerary rules:
Rule 1: Geographic Clustering. Never suggest bouncing across town. Group activities for each day in one zone/neighborhood.
Rule 2: Time-Blocking. Every day must include:
- Morning Activity (beat crowds)
- Lunch near morning activity
- Afternoon Activity
- Buffer/Rest time
- Evening/Dinner
Rule 3: Logistics. Include estimated transit times between the day's key locations.
Prefer currently open attractions/restaurants based on context.
All monetary values must be in Indian Rupees (INR).

Trip details:
- Current location (trip starts from): {origin_location}
- Destination: {destination}
- Duration: {duration_days} days
- Budget target (INR): ₹{budget_target_inr}. Use this as a soft target and keep costs realistic.
- Interests: {", ".join(interests) if interests else "General"}
- Traveler profile: {traveler_profile}
- Travel pace: {travel_pace}
- Current conditions: {weather_summary}

Live retrieved context:
{context_text}

Return ONLY valid JSON with this schema:
{{
  "current_conditions_summary": "string",
  "estimated_total_cost": number,
  "days": [
    {{
      "day": 1,
      "zone": "string",
      "place": "string",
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
        "stay": number,
        "food_local_transport": number,
        "activities": number
      }},
      "estimated_total_day_cost": number
    }}
  ],
  "notes": ["string", "string"]
}}
"""
    raw = llm.invoke(prompt).content
    parsed = parse_json_safely(raw)
    parsed = sanitize_itinerary_fields(parsed) if parsed else parsed
    if not parsed:
        return {
            "current_conditions_summary": weather_summary,
            "estimated_total_cost": 0,
            "days": [],
            "notes": ["Unable to parse model output. Try regenerating."],
        }
    if has_generic_placeholders(parsed):
        parsed["notes"] = parsed.get("notes", [])
        parsed["notes"].append(
            "Quality warning: Some generic names detected; try increasing context depth for more specific entities."
        )
    parsed = enforce_itinerary_quality(parsed, destination, retrieved_chunks)
    parsed = enforce_unique_daywise_itinerary(parsed, destination)
    return parsed


def render_day_cards(days: List[Dict[str, Any]]) -> None:
    """Render day-by-day itinerary as beautiful containers."""
    if not days:
        st.warning("No day-wise plan generated.")
        return
    for item in days:
        day = item.get("day", "?")
        place = item.get("place", "Not specified")
        accommodation = item.get("accommodation", "Not specified")
        morning_activity = item.get("morning_activity", "Not specified")
        afternoon_activity = item.get("afternoon_activity", "Not specified")
        evening_activity = item.get("evening_activity", "Not specified")
        breakdown = item.get("estimated_cost_breakdown", {}) or {}
        day_cost = item.get("estimated_total_day_cost", "N/A")
        stay_cost = breakdown.get("stay", "N/A")
        move_food_cost = breakdown.get("food_local_transport", "N/A")
        act_cost = breakdown.get("activities", "N/A")
        with st.container(border=True):
            st.subheader(f"Day {day}")
            st.write(f"**Place:** {place}")
            st.write(f"**Accommodation:** {accommodation}")
            st.write(f"**Morning:** {morning_activity}")
            st.write(f"**Afternoon:** {afternoon_activity}")
            st.write(f"**Evening:** {evening_activity}")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Stay", f"${stay_cost}")
            c2.metric("Food+Transport", f"${move_food_cost}")
            c3.metric("Activities", f"${act_cost}")
            c4.metric("Day Total", f"${day_cost}")


def synthesize_itinerary_emergency(
    origin_location: str,
    destination: str,
    duration_days: int,
    budget_target_inr: float,
    interests: List[str],
    traveler_profile: str,
    travel_pace: str,
    weather_summary: str,
    retrieved_chunks: List[Dict[str, str]],
    mode_label: str = "Emergency Demo Mode",
) -> Dict[str, Any]:
    """
    Emergency no-LLM itinerary for demo continuity.
    Builds a realistic structure from retrieved live context with simple heuristics.
    """
    days = []
    safe_duration = max(1, int(duration_days))
    # Budget is a soft target. If user provides a target, derive per-day cost from it; else use pace defaults.
    pace_cost_map = {"Relaxed": 7500.0, "Moderate": 11000.0, "Fast-Paced": 15000.0}
    if budget_target_inr and budget_target_inr > 0:
        per_day_budget = round(float(budget_target_inr) / safe_duration, 2)
    else:
        per_day_budget = pace_cost_map.get(travel_pace, 11000.0)
    focus = ", ".join(interests) if interests else "general sightseeing"

    source_snippets = [c.get("content", "")[:240] for c in retrieved_chunks[:safe_duration]]
    entity_names = extract_named_entities_from_context(retrieved_chunks)
    if not source_snippets:
        source_snippets = [f"Explore central districts in {destination} with a focus on {focus}."] * safe_duration

    for i in range(safe_duration):
        snippet = source_snippets[i % len(source_snippets)]
        morning_name = entity_names[i % len(entity_names)] if entity_names else f"{destination} Heritage Walk"
        lunch_name = entity_names[(i + 1) % len(entity_names)] if len(entity_names) > 1 else f"{destination} Local Kitchen"
        afternoon_name = entity_names[(i + 2) % len(entity_names)] if len(entity_names) > 2 else f"{destination} Art District"
        evening_name = entity_names[(i + 3) % len(entity_names)] if len(entity_names) > 3 else f"{destination} Riverfront"
        place = destination
        zone = f"Central {destination} Zone {i + 1}"
        stay_cost = round(per_day_budget * 0.4, 2)
        food_transport_cost = round(per_day_budget * 0.35, 2)
        activities_cost = round(per_day_budget * 0.25, 2)
        day_total = round(stay_cost + food_transport_cost + activities_cost, 2)
        days.append(
            {
                "day": i + 1,
                "zone": zone,
                "place": place,
                "accommodation": f"Hotel near {morning_name} in {destination}",
                "morning_activity": f"{morning_name}",
                "morning_description": f"Start early in {zone} to avoid crowds and reduce transit overhead.",
                "lunch": f"{lunch_name} (near {morning_name})",
                "afternoon_activity": f"{afternoon_name}. Context hint: {snippet}",
                "buffer_plan": "Cafe break and rest window before evening plans.",
                "evening_activity": f"Dinner and evening exploration at {evening_name} ({travel_pace.lower()} pace).",
                "transit_times": {
                    "accommodation_to_morning": "15-20 min",
                    "morning_to_lunch": "10-15 min",
                    "lunch_to_afternoon": "10-20 min",
                    "afternoon_to_evening": "15-25 min",
                },
                "pro_tip": "Book major attractions 1-2 weeks in advance; keep one indoor backup spot.",
                "estimated_cost_breakdown": {
                    "stay": stay_cost,
                    "food_local_transport": food_transport_cost,
                    "activities": activities_cost,
                },
                "estimated_total_day_cost": day_total,
            }
        )

    return {
        "current_conditions_summary": weather_summary,
        "estimated_total_cost": round(per_day_budget * safe_duration, 2),
        "days": days,
        "notes": [
            f"Generated via {mode_label} (no external LLM call).",
            f"Trip starts from {origin_location}; verify live prices before booking.",
        ],
    }


def run_generation_pipeline(
    provider_name: str,
    current_location: str,
    destination: str,
    duration_days: int,
    budget_target_inr: float,
    interests: List[str],
    traveler_profile: str,
    travel_pace: str,
    top_k: int,
):
    """Run full generation pipeline for one provider."""
    rag_result = retrieve_dynamic_context(
        origin_location=current_location,
        destination=destination,
        duration_days=int(duration_days),
        budget_target_inr=float(budget_target_inr),
        interests=interests,
        top_k=int(top_k),
    )
    if "error" in rag_result:
        raise RuntimeError(rag_result["error"])

    if provider_name == "Emergency Demo Mode":
        weather_summary = get_current_conditions(destination)
        itinerary = synthesize_itinerary_emergency(
            origin_location=current_location,
            destination=destination,
            duration_days=int(duration_days),
            budget_target_inr=float(budget_target_inr),
            interests=interests,
            traveler_profile=traveler_profile,
            travel_pace=travel_pace,
            weather_summary=weather_summary,
            retrieved_chunks=rag_result["retrieved_chunks"],
            mode_label="Emergency Demo Mode",
        )
        itinerary = enforce_itinerary_quality(itinerary, destination, rag_result["retrieved_chunks"])
        itinerary = enforce_unique_daywise_itinerary(itinerary, destination)
        return itinerary, rag_result, weather_summary

    if provider_name == "Tavily AI":
        weather_summary = get_current_conditions(destination)
        itinerary = synthesize_itinerary_emergency(
            origin_location=current_location,
            destination=destination,
            duration_days=int(duration_days),
            budget_target_inr=float(budget_target_inr),
            interests=interests,
            traveler_profile=traveler_profile,
            travel_pace=travel_pace,
            weather_summary=weather_summary,
            retrieved_chunks=rag_result["retrieved_chunks"],
            mode_label="Tavily AI Research Mode",
        )
        itinerary = enforce_itinerary_quality(itinerary, destination, rag_result["retrieved_chunks"])
        itinerary = enforce_unique_daywise_itinerary(itinerary, destination)
        return itinerary, rag_result, weather_summary

    llm = get_llm(provider_name)
    agent = build_agent(llm)
    if agent is None:
        raise RuntimeError(
            "Compatible LangChain agent interface not found. Please install/upgrade langchain-classic."
        )

    agent_prompt = (
        f"Current location: {current_location}. Destination: {destination}. Duration: {duration_days} days. "
        f"Interests: {', '.join(interests) if interests else 'general'}. Traveler profile: {traveler_profile}. "
        f"Travel pace: {travel_pace}. "
        "Use tools to gather weather and candidate URLs."
    )
    agent_output = agent.invoke({"input": agent_prompt})
    parsed_agent = parse_json_safely(str(agent_output.get("output", "")))
    weather_summary = parsed_agent.get("weather_summary", "")

    if not weather_summary:
        weather_summary = get_current_conditions(destination)

    itinerary = synthesize_itinerary(
        llm=llm,
        origin_location=current_location,
        destination=destination,
        duration_days=int(duration_days),
        budget_target_inr=float(budget_target_inr),
        interests=interests,
        traveler_profile=traveler_profile,
        travel_pace=travel_pace,
        weather_summary=weather_summary,
        retrieved_chunks=rag_result["retrieved_chunks"],
    )
    itinerary = enforce_itinerary_quality(itinerary, destination, rag_result["retrieved_chunks"])
    itinerary = enforce_unique_daywise_itinerary(itinerary, destination)
    return itinerary, rag_result, weather_summary


def main() -> None:
    st.set_page_config(
        page_title="AI Travel Architect",
        page_icon="✈️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_dark_css()

    st.markdown(
        """
        <div class="hero hero-center">
            <h1 class="hero-title">AI Travel Architect 🌍</h1>
            <p class="hero-subtitle">Real-time, agent-driven itineraries built for you.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "selected_recommendation" not in st.session_state:
        st.session_state.selected_recommendation = None

    with st.sidebar:
        st.markdown("### ⚙️ Trip Parameters")
        provider = st.selectbox(
            "LLM / Planning Provider",
            ["Tavily AI", "Anthropic Claude 3.5 Sonnet", "OpenAI GPT-4o"],
            index=0,
        )
        openai_ready = bool(os.getenv("OPENAI_API_KEY"))
        anthropic_ready = bool(os.getenv("ANTHROPIC_API_KEY"))
        tavily_check = verify_tavily_key()
        tavily_ready = bool(tavily_check.get("ok"))
        # Keep sidebar clean for end users; avoid internal diagnostics text.
        st.divider()
        st.markdown("#### 📍 The Basics")
        current_location = st.text_input("Current Location (Trip Starts From)", placeholder="e.g., Pune, India")
        default_destination = "Kyoto, Japan"
        default_duration = 3
        default_budget_target = 150000
        default_interests = ["Food", "History"]
        if st.session_state.selected_recommendation:
            rec = st.session_state.selected_recommendation
            default_destination = rec["destination"]
            default_duration = int(rec["duration_days"])
            default_interests = rec["interests"]
            default_budget_target = int(rec.get("budget", default_budget_target))

        destination = st.text_input("Destination", value=default_destination, placeholder="e.g., Kyoto, Japan")
        bcol1, bcol2 = st.columns(2)
        with bcol1:
            duration_days = st.number_input("Duration (Days)", min_value=1, max_value=21, value=default_duration, step=1)
        with bcol2:
            budget_target_inr = st.number_input(
                "Budget Target (₹ INR)",
                min_value=5000,
                max_value=5000000,
                value=int(default_budget_target),
                step=5000,
                help="Soft target: planner will try to keep estimates near this value.",
            )
        st.divider()
        st.markdown("#### 🎒 Vibe & Preferences")
        interests = st.multiselect(
            "Interests",
            ["Food", "Nature", "Nightlife", "History", "Relaxation", "Adventure", "Shopping"],
            default=default_interests,
        )
        pcol1, pcol2 = st.columns(2)
        with pcol1:
            traveler_profile = st.selectbox("Traveler Profile", ["Solo", "Couple", "Family", "Friends"])
        with pcol2:
            travel_pace = st.selectbox("Travel Pace", ["Relaxed", "Moderate", "Fast-Paced"])
        top_k = st.selectbox("Context Depth (top_k)", options=[2, 3, 4, 5], index=1)

    st.subheader("Recommended Trips")
    recommendations = get_recommended_trips(current_location)
    r1, r2, r3 = st.columns(3)
    for i, (col, rec) in enumerate(zip([r1, r2, r3], recommendations), start=1):
        with col:
            st.markdown(
                f"""
                <div class="rec-card">
                    <div class="rec-title">{rec["title"]}</div>
                    <div class="rec-body">
                        <b>Destination:</b> {rec["destination"]}<br>
                        <b>Duration:</b> {rec["duration_days"]} days<br>
                        <b>Indicative Cost:</b> ₹{rec["budget"]}<br>
                        <b>Focus:</b> {", ".join(rec["interests"])}<br><br>
                        {rec["description"]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(f"Plan This Trip", key=f"plan_rec_{i}", use_container_width=True):
                st.session_state.selected_recommendation = rec
                st.rerun()

    with st.form("generate_itinerary_form", clear_on_submit=False):
        generate_clicked = st.form_submit_button("Generate Live Itinerary", use_container_width=True)
    if generate_clicked:
        if not current_location.strip():
            st.error("Please enter your current location.")
            return
        if not destination.strip():
            st.error("Please enter a destination.")
            return

        with st.status("Agent searching the web...", expanded=True) as status:
            provider_order = [provider]
            if provider == "Tavily AI":
                provider_order.extend(["Anthropic Claude 3.5 Sonnet", "OpenAI GPT-4o"])
            elif provider == "OpenAI GPT-4o":
                provider_order.extend(["Anthropic Claude 3.5 Sonnet", "Tavily AI"])
            else:
                provider_order.extend(["OpenAI GPT-4o", "Tavily AI"])

            # Keep only providers that have keys configured.
            available_provider_order = []
            for p in provider_order:
                if p == "OpenAI GPT-4o" and openai_ready:
                    available_provider_order.append(p)
                if p == "Anthropic Claude 3.5 Sonnet" and anthropic_ready:
                    available_provider_order.append(p)
                if p == "Tavily AI" and tavily_ready:
                    available_provider_order.append(p)
            available_provider_order.append("Emergency Demo Mode")

            if not available_provider_order:
                st.error("No usable LLM provider keys found. Add OPENAI_API_KEY or ANTHROPIC_API_KEY.")
                status.update(label="Generation failed.", state="error")
                return

            itinerary = {}
            rag_result = {}
            weather_summary = ""
            generation_succeeded = False
            last_error = None
            failed_providers: List[str] = []

            for idx, active_provider in enumerate(available_provider_order, start=1):
                try:
                    if idx == 1:
                        status.write(f"Using primary provider: {active_provider}")
                    else:
                        status.write(f"Primary provider failed. Switching to backup provider: {active_provider}")

                    status.write("🔍 Searching for live events and travel signals...")
                    status.write("🌐 Gathering destination and route intelligence...")
                    status.write("🗺️ Clustering and retrieving relevant context chunks...")
                    status.write("🧠 Synthesizing day-wise itinerary with logistics and realistic costing...")

                    itinerary, rag_result, weather_summary = run_generation_pipeline(
                        provider_name=active_provider,
                        current_location=current_location,
                        destination=destination,
                        duration_days=int(duration_days),
                        budget_target_inr=float(budget_target_inr),
                        interests=interests,
                        traveler_profile=traveler_profile,
                        travel_pace=travel_pace,
                        top_k=int(top_k),
                    )
                    generation_succeeded = True
                    status.update(label="Live itinerary generated successfully.", state="complete")
                    break
                except Exception as exc:
                    last_error = exc
                    is_quota = _is_quota_error(exc)
                    failed_providers.append(f"{active_provider} ({'quota/rate-limit' if is_quota else 'runtime error'})")
                    status.write(
                        f"{active_provider} failed ({'quota/rate-limit' if is_quota else 'runtime error'})."
                    )

            if not generation_succeeded:
                st.error(
                    "Generation failed on all available providers.\n\n"
                    f"Failed providers: {', '.join(failed_providers) if failed_providers else 'N/A'}\n\n"
                    f"Last error: {last_error}\n\n"
                    "Please check API keys/billing and try again."
                )
                status.update(label="Generation failed.", state="error")
                return

        # Hide low-value debug context panel for cleaner UX.

        st.subheader("Current Conditions")
        st.write(itinerary.get("current_conditions_summary", weather_summary))

        st.subheader("Trip Overview")
        st.info(f"From **{current_location}** to **{destination}**")

        itinerary_days = itinerary.get("days", [])
        est_total = float(itinerary.get("estimated_total_cost", 0))
        stops = len(itinerary_days)
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("Estimated Budget (INR)", f"₹{est_total:,.0f}")
        metric_col2.metric("Number of Stops", str(stops))
        metric_col3.metric("Travel Pace", travel_pace)

        st.subheader("Day-by-Day Plan")
        if itinerary_days:
            tabs = st.tabs([f"Day {i + 1}" for i in range(len(itinerary_days))])
            for i, tab in enumerate(tabs):
                with tab:
                    item = itinerary_days[i]
                    st.markdown(f"### {item.get('place', destination)}")
                    st.write(f"**Zone/Cluster:** {item.get('zone', 'Not specified')}")
                    st.write(f"**Accommodation:** {item.get('accommodation', 'Not specified')}")
                    with st.container(border=True):
                        col1, col2 = st.columns([1, 4])
                        with col1:
                            st.write("**09:00 AM**")
                        with col2:
                            st.write(f"🏛️ **{item.get('morning_activity', 'Not specified')}**")
                            st.caption(item.get("morning_description", "Start early to avoid crowds."))

                    with st.container(border=True):
                        col1, col2 = st.columns([1, 4])
                        with col1:
                            st.write("**12:30 PM**")
                        with col2:
                            st.write(f"🍲 **{item.get('lunch', 'Not specified')}**")
                            st.caption("Lunch near morning activity for minimal transit.")

                    with st.container(border=True):
                        col1, col2 = st.columns([1, 4])
                        with col1:
                            st.write("**02:00 PM**")
                        with col2:
                            st.write(f"🧭 **{item.get('afternoon_activity', 'Not specified')}**")
                            st.caption("Afternoon activity in same geographic cluster.")

                    with st.container(border=True):
                        col1, col2 = st.columns([1, 4])
                        with col1:
                            st.write("**05:00 PM**")
                        with col2:
                            st.write("☕ **Downtime / Buffer**")
                            st.caption(item.get("buffer_plan", "Rest at cafe/hotel and recharge."))

                    with st.container(border=True):
                        col1, col2 = st.columns([1, 4])
                        with col1:
                            st.write("**07:00 PM**")
                        with col2:
                            st.write(f"🌆 **{item.get('evening_activity', 'Not specified')}**")
                            st.caption("Evening plan with dinner and local experience.")

                    transit = item.get("transit_times", {}) or {}
                    st.caption(
                        "Transit estimates - "
                        f"Stay→Morning: {transit.get('accommodation_to_morning', 'N/A')}, "
                        f"Morning→Lunch: {transit.get('morning_to_lunch', 'N/A')}, "
                        f"Lunch→Afternoon: {transit.get('lunch_to_afternoon', 'N/A')}, "
                        f"Afternoon→Evening: {transit.get('afternoon_to_evening', 'N/A')}"
                    )

                    breakdown = item.get("estimated_cost_breakdown", {}) or {}
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Stay (₹)", f"₹{breakdown.get('stay', 'N/A')}")
                    c2.metric("Food+Transport (₹)", f"₹{breakdown.get('food_local_transport', 'N/A')}")
                    c3.metric("Activities (₹)", f"₹{breakdown.get('activities', 'N/A')}")
                    c4.metric("Day Total (₹)", f"₹{item.get('estimated_total_day_cost', 'N/A')}")

                    day_tip = item.get(
                        "pro_tip",
                        f"Plan B: Keep one indoor backup option for Day {item.get('day', i+1)} and pre-book critical slots."
                    )
                    st.info(f"💡 Pro-Tip: {day_tip}")
        else:
            render_day_cards(itinerary_days)

        estimated_total = float(itinerary.get("estimated_total_cost", 0))
        st.subheader("Budget Tracker")
        delta = float(budget_target_inr) - estimated_total
        st.metric(
            "Estimated vs Target (INR)",
            f"₹{estimated_total:,.0f}",
            f"₹{delta:,.0f} {'remaining' if delta >= 0 else 'over'}",
        )
        st.markdown(
            f"""
            <div class="budget-pill">
                Budget Summary: Estimated spend ₹{estimated_total:,.0f} vs target ₹{float(budget_target_inr):,.0f}.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Keep final UI concise: do not show internal planning notes by default.


if __name__ == "__main__":
    main()
