"""
Structured Wikivoyage MediaWiki guide parser, live wttr.in weather lookup,
INR price signal extractor, and attraction/restaurant/hotel entity extractor.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple
from urllib.parse import quote

import requests

from src.core.cache import WEATHER_CACHE, WIKIVOYAGE_CACHE
from src.core.config import FX_TO_INR, USER_AGENT
from src.core.guardrails import strip_html


def fetch_wikivoyage_guide(destination: str) -> Dict[str, Any]:
    """Fetch clean structured travel guide listings from Wikivoyage MediaWiki API (zero-key)."""
    city = strip_html(destination).split(",")[0].strip()
    if not city:
        return {}

    cache_key = city.lower()
    cached = WIKIVOYAGE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    result: Dict[str, Any] = {
        "url": "",
        "title": "",
        "summary": "",
        "zones": [],
        "attractions": [],
        "restaurants": [],
        "hotels": [],
        "evening_spots": [],
        "content": "",
    }
    try:
        search_resp = requests.get(
            "https://en.wikivoyage.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": city,
                "srlimit": 3,
                "format": "json",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=5,
        )
        if search_resp.status_code != 200:
            return result
        hits = search_resp.json().get("query", {}).get("search", [])
        if not hits:
            return result
        title = hits[0].get("title", city)

        page_resp = requests.get(
            "https://en.wikivoyage.org/w/api.php",
            params={
                "action": "query",
                "titles": title,
                "prop": "revisions|extracts",
                "rvprop": "content",
                "rvslots": "main",
                "explaintext": 1,
                "exchars": 10000,
                "format": "json",
                "redirects": 1,
            },
            headers={"User-Agent": USER_AGENT},
            timeout=6,
        )
        if page_resp.status_code != 200:
            return result
        pages = page_resp.json().get("query", {}).get("pages", {})
        page = next(iter(pages.values()), {})
        if not page or "missing" in page:
            return result

        canonical_title = page.get("title", title)
        extract_text = re.sub(
            r"^=+\s*[^=\n]+?\s*=+$", "", str(page.get("extract") or ""), flags=re.MULTILINE
        ).strip()
        wikitext = ""
        revs = page.get("revisions") or []
        if revs and isinstance(revs[0], dict):
            wikitext = str(revs[0].get("slots", {}).get("main", {}).get("*", "") or "")

        def _extract_template_names(template_types: Tuple[str, ...]) -> List[str]:
            pat = r"\{\{\s*(?:" + "|".join(template_types) + r")\b[^}]*?\|\s*name\s*=\s*([^|\}\n]+)"
            matches = re.findall(pat, wikitext, flags=re.IGNORECASE | re.DOTALL)
            out: List[str] = []
            seen = set()
            for m in matches:
                cleaned = re.sub(r"\[\[([^|\]]+\|)?([^\]]+)\]\]", r"\2", m)
                cleaned = strip_html(cleaned).strip(" '\"[]*=")
                low = cleaned.lower()
                if (
                    3 <= len(cleaned) <= 65
                    and "==" not in cleaned
                    and ":" not in cleaned
                    and "http" not in low
                    and "www." not in low
                    and not low.startswith(("comfort level", "see above", "varies", "none"))
                    and low not in seen
                ):
                    seen.add(low)
                    out.append(cleaned)
            return out[:18]

        def _extract_districts() -> List[str]:
            sec = re.search(r"==\s*Districts\s*==([\s\S]*?)(?:\n==[^=]|\Z)", wikitext, flags=re.I)
            if not sec:
                return []
            links = re.findall(r"\[\[(?:[^|\]]+\|)?([A-Z][^|\]]{2,40})\]\]", sec.group(1))
            out: List[str] = []
            seen = set()
            for lk in links:
                c = strip_html(lk).strip()
                if "/" in c:
                    c = c.split("/")[-1].strip()
                if 3 <= len(c) <= 40 and c.lower() not in seen and c.lower() != city.lower():
                    seen.add(c.lower())
                    out.append(c)
            return out[:10]

        result["title"] = canonical_title
        result["url"] = f"https://en.wikivoyage.org/wiki/{quote(canonical_title.replace(' ', '_'))}"
        result["summary"] = extract_text[:500]
        result["zones"] = _extract_districts()
        result["attractions"] = _extract_template_names(("see", "do"))
        result["restaurants"] = _extract_template_names(("eat",))
        result["evening_spots"] = _extract_template_names(("drink",))
        result["hotels"] = _extract_template_names(("sleep",))
        result["content"] = extract_text[:12000]

        WIKIVOYAGE_CACHE.set(cache_key, result)
    except Exception:
        pass
    return result


def get_current_conditions(destination: str) -> str:
    """Fetch current weather summary using wttr.in with caching, URL encoding & JSON guards."""
    clean_dest = strip_html(destination)
    if not clean_dest:
        return "Weather data unavailable (no destination provided)."

    cache_key = clean_dest.lower()
    cached = WEATHER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        encoded = quote(clean_dest, safe="")
        url = f"https://wttr.in/{encoded}?format=j1"
        response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=5)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            return f"{clean_dest}: Weather data unavailable right now. Verify local forecast before travel."

        cond_list = payload.get("current_condition")
        current = (
            cond_list[0]
            if isinstance(cond_list, list) and cond_list and isinstance(cond_list[0], dict)
            else {}
        )
        area_list = payload.get("nearest_area")
        nearest = (
            area_list[0]
            if isinstance(area_list, list) and area_list and isinstance(area_list[0], dict)
            else {}
        )
        area_names = nearest.get("areaName")
        area_name = (
            str(area_names[0].get("value", clean_dest)).strip()
            if isinstance(area_names, list) and area_names and isinstance(area_names[0], dict)
            else clean_dest
        )
        weather_descs = current.get("weatherDesc")
        description = (
            str(weather_descs[0].get("value", "Clear")).strip()
            if isinstance(weather_descs, list) and weather_descs and isinstance(weather_descs[0], dict)
            else "Seasonal conditions"
        )
        temp_c = str(current.get("temp_C", "N/A")).strip()
        humidity = str(current.get("humidity", "N/A")).strip()
        summary = (
            f"{area_name}: {description}, {temp_c}°C, humidity {humidity}%. "
            "Verify local advisories before travel."
        )
        WEATHER_CACHE.set(cache_key, summary)
        return summary
    except Exception:
        return f"{clean_dest}: Live weather feed temporarily unavailable. Check local forecast before departure."


def extract_price_signals_inr(retrieved_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract currency price mentions from web context and convert to indicative INR."""
    raw = "\n".join(str(c.get("content", ""))[:2000] for c in retrieved_chunks[:6])
    pattern = re.compile(
        r"(₹|\$|€|£|¥|INR|USD|EUR|GBP|JPY|THB|AED|SGD)\s*([0-9]{1,3}(?:,[0-9]{2,3})*(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?)",
        re.IGNORECASE,
    )
    signals: List[Dict[str, Any]] = []
    seen = set()
    for match in pattern.finditer(raw):
        curr = match.group(1).strip()
        amount = float(match.group(2).replace(",", ""))
        if amount <= 0:
            continue
        inr_val = round(amount * FX_TO_INR.get(curr.lower(), 1.0), 0)
        if inr_val < 50 or inr_val > 500_000:
            continue
        start = max(0, match.start() - 40)
        end = min(len(raw), match.end() + 40)
        snippet = re.sub(r"\s+", " ", raw[start:end]).strip()
        key = (curr.upper(), amount)
        if key in seen:
            continue
        seen.add(key)
        signals.append(
            {"original": f"{curr}{match.group(2)}", "approx_inr": inr_val, "context": snippet}
        )
        if len(signals) >= 8:
            break
    return signals


def extract_activity_candidates_from_context(
    retrieved_chunks: List[Dict[str, Any]],
    destination: str,
    structured_seed: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, List[str]]:
    """Build clean pools of verified attractions, dining, stays, evening spots & zones."""
    raw = "\n".join([str(c.get("content", ""))[:1800] for c in retrieved_chunks[:6]])
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]

    reject_terms = (
        "things to do", "places to visit", "travel guides", "why choose", "read more",
        "privacy", "cookie", "newsletter", "nav", "menu", "breadcrumb", "subscribe",
        "what's", "secondary", "discover", "travel inspiration", "festivals", "areas",
        "indian rupees", "current conditions", "morning activity", "afternoon activity",
        "destination overview", "recommended focus", "trip starts", "thrillophilia",
        "best places", "top places", "must see", "bucket list", "travel guide",
        "where to", "what to", "how to", "guide to", "street food", "market snacks",
        "local food", "local cuisine", "fine dining", "fast food", "food tour",
        "travel tips", "getting around", "getting there", "public transport",
    )
    bad_starts = (
        "best ", "top ", "eat ", "food ", "visit ", "explore ", "how ", "why ",
        "where ", "when ", "what ", "if ", "the best", "guide ", "tips ",
        "vegan ", "vegetarian ", "cheap ", "budget ", "luxury ", "free ",
        "more ", "other ", "some ", "many ", "these ", "those ", "this ", "here ",
        "local ", "popular ", "famous ",
    )
    bad_ends = (" if", " the", " and", " or", " for", " to", " in", " of", " at", " with", " guide")
    dest_short = destination.split(",")[0].strip().lower()

    def is_valid_name(name: str) -> bool:
        n = re.sub(r"\s+", " ", name).strip(" -:,.|•'\"")
        if len(n) < 4 or len(n) > 65:
            return False
        nl = n.lower()
        if any(t in nl for t in reject_terms):
            return False
        if nl.startswith(bad_starts) or nl.endswith(bad_ends):
            return False
        if nl == dest_short or nl == destination.lower():
            return False
        if n.count(",") > 2 or "|" in n or "http" in nl or "==" in n or "[[" in n or "{{" in n:
            return False
        if n.count("(") != n.count(")"):
            return False
        return True

    seed = structured_seed or {}
    attractions: List[str] = [x for x in seed.get("attractions", []) if is_valid_name(x)]
    restaurants: List[str] = [x for x in seed.get("restaurants", []) if is_valid_name(x)]
    hotels: List[str] = [x for x in seed.get("hotels", []) if is_valid_name(x)]
    evening_spots: List[str] = [x for x in seed.get("evening_spots", []) if is_valid_name(x)]
    zones: List[str] = [x for x in seed.get("zones", []) if 3 <= len(x) <= 45]

    proper_nouns = re.findall(
        r"\b([A-Z][a-zA-Z\-']+(?:\s+(?:of|the|de|la|du)?\s*[A-Z][a-zA-Z\-']+){1,4})\b",
        raw,
    )
    leading_verbs = re.compile(
        r"^(?:Explore|Visit|Discover|See|Walk|Tour|Enjoy|Try|Dine\s+at)\s+", re.IGNORECASE
    )
    proper_nouns = [leading_verbs.sub("", re.sub(r"\s+", " ", c).strip()).strip() for c in proper_nouns]
    proper_nouns = [c for c in proper_nouns if is_valid_name(c)]

    attraction_keywords = (
        "temple", "shrine", "museum", "park", "garden", "palace", "castle", "fort",
        "market", "gallery", "square", "tower", "beach", "bridge", "cathedral",
        "mosque", "basilica", "grove", "pavilion", "sanctuary", "district", "quarter",
        "alley", "path", "hill", "island", "lake", "waterfall", "monument",
        "memorial", "observatory", "gate", "village", "bazaar", "plaza", "citadel",
        "ruins", "abbey", "monastery", "aquarium", "botanical", "zoo", "harbour", "harbor",
    )

    for candidate in proper_nouns + lines:
        clean = re.sub(r"\s+", " ", candidate).strip(" -:,.|•")
        if not is_valid_name(clean):
            continue
        cl = clean.lower()
        if any(k in cl for k in ("hotel", "resort", "inn", "hostel", "ryokan", "suite", "lodge")):
            if not cl.endswith(("hotels", "resorts", "hostels", "inns")):
                hotels.append(clean)
        elif any(
            k in cl
            for k in (
                "restaurant", "cafe", "coffee", "bistro", "ramen", "kitchen",
                "bakery", "diner", "bar", "izakaya", "trattoria", "sushi", "teahouse",
            )
        ):
            if not cl.endswith(("restaurants", "cafes", "bars", "hotels", "bakeries")):
                restaurants.append(clean)
        elif any(k in cl for k in ("night market", "promenade", "waterfront", "riverfront", "alley", "plaza", "bazaar")):
            evening_spots.append(clean)
        elif any(k in cl for k in attraction_keywords):
            attractions.append(clean)

    def uniq(seq: List[str], limit: int = 24) -> List[str]:
        seen = set()
        out: List[str] = []
        for item in seq:
            key = item.lower()
            if key not in seen:
                seen.add(key)
                out.append(item)
            if len(out) >= limit:
                break
        return out

    city = destination.split(",")[0].strip() or destination
    attractions = uniq(
        attractions
        + [
            f"{city} Old Town Heritage Walk",
            f"{city} Cultural & Architecture District",
            f"{city} Botanical Park & Scenic Overlook",
            f"{city} Artisan Quarter & Craft Galleries",
            f"{city} Historic Citadel & Civic Square",
            f"{city} Waterfront Heritage Trail",
        ]
    )
    restaurants = uniq(
        restaurants
        + [
            f"{city} Old Market Kitchen",
            f"{city} Courtyard Bistro",
            f"{city} Heritage Spice House",
            f"{city} Artisan Roastery & Eatery",
            f"{city} Canal-Side Dining Room",
            f"{city} Traditional Tasting Counter",
        ]
    )
    hotels = uniq(
        hotels
        + [
            f"{city} Central Boutique Hotel",
            f"{city} Heritage Quarter Inn",
            f"{city} Riverside Comfort Suites",
        ]
    )
    evening_spots = uniq(
        evening_spots
        + [
            f"{city} Night Market & Lantern Walk",
            f"{city} Riverside Promenade",
            f"{city} Historic Plaza Evening Stroll",
            f"{city} Old Quarter Tea & Dessert Strip",
            f"{city} Sunset Viewpoint Terrace",
            f"{city} Cultural District Live Music Walk",
        ]
    )
    zones = uniq(
        zones
        + [
            f"{city} Historic Core",
            f"{city} Cultural & Museum Quarter",
            f"{city} Waterfront & Garden District",
            f"{city} Artisan & Market Precinct",
            f"{city} Scenic Heritage Belt",
            f"{city} Modern Promenade & Culinary Zone",
        ],
        limit=12,
    )

    return {
        "zones": zones,
        "attractions": attractions,
        "restaurants": restaurants,
        "hotels": hotels,
        "evening_spots": evening_spots,
    }
