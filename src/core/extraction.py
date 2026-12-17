"""
High-level dynamic context retrieval and destination intelligence extraction.
Re-exports scraping, search, Wikivoyage, weather, and entity helpers.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from src.core.guardrails import strip_html, validate_trip_request
from src.core.rag import InMemoryVectorRAG, chunk_text
from src.core.scraping import (
    _scrape_single_url,
    clean_scraped_text,
    extract_json_ld_entities,
    run_live_search,
    scrape_urls,
)
from src.core.wikivoyage import (
    extract_activity_candidates_from_context,
    extract_price_signals_inr,
    fetch_wikivoyage_guide,
    get_current_conditions,
)


def retrieve_dynamic_context(
    origin_location: str,
    destination: str,
    duration_days: int,
    budget_target_inr: float,
    interests: List[str],
    top_k: int = 4,
) -> Dict[str, Any]:
    """Run live search + Wikivoyage + SSRF-safe scraping + BM25/TF-IDF RAG + entity extraction."""
    interest_text = ", ".join(interests) if interests else "sightseeing, culture, and food"
    queries = [
        f"Best {interest_text} landmarks and neighborhoods in {destination} itinerary",
        f"Best restaurants cafes and local dining near attractions in {destination}",
        f"Travel from {origin_location} to {destination} hotels daily budget cost INR",
        f"{destination} transit tips opening hours entry tickets {duration_days} day trip",
    ]

    search_results: List[Dict[str, str]] = []
    wikivoyage_data: Dict[str, Any] = {}

    with ThreadPoolExecutor(max_workers=len(queries) + 1) as pool:
        wv_future = pool.submit(fetch_wikivoyage_guide, destination)
        search_futures = [pool.submit(run_live_search, q, 4) for q in queries]
        for fut in as_completed(search_futures):
            try:
                search_results.extend(fut.result() or [])
            except Exception:
                continue
        try:
            wikivoyage_data = wv_future.result() or {}
        except Exception:
            wikivoyage_data = {}

    dedup_sources: List[Dict[str, str]] = []
    seen_urls = set()

    if wikivoyage_data.get("url"):
        seen_urls.add(wikivoyage_data["url"])
        dedup_sources.append(
            {
                "title": f"{wikivoyage_data.get('title', destination)} — Wikivoyage Travel Guide",
                "url": wikivoyage_data["url"],
                "snippet": (wikivoyage_data.get("summary") or "")[:300],
            }
        )

    for item in search_results:
        url = (item.get("url") or "").strip()
        if url and url not in seen_urls:
            seen_urls.add(url)
            dedup_sources.append(item)

    web_candidate_urls = [s["url"] for s in dedup_sources if "wikivoyage.org" not in s["url"]][:5]
    scraped_docs = scrape_urls(web_candidate_urls, max_pages=3)

    structured_seed: Dict[str, List[str]] = {
        "zones": list(wikivoyage_data.get("zones", [])),
        "attractions": list(wikivoyage_data.get("attractions", [])),
        "restaurants": list(wikivoyage_data.get("restaurants", [])),
        "hotels": list(wikivoyage_data.get("hotels", [])),
        "evening_spots": list(wikivoyage_data.get("evening_spots", [])),
    }
    for sdoc in scraped_docs:
        jld = sdoc.get("json_ld") or {}
        for key in ("attractions", "restaurants", "hotels"):
            structured_seed[key].extend(jld.get(key, []))

    docs_for_rag: List[Dict[str, str]] = []
    if wikivoyage_data.get("content"):
        docs_for_rag.append({"url": wikivoyage_data["url"], "content": wikivoyage_data["content"]})
    for sdoc in scraped_docs:
        docs_for_rag.append({"url": sdoc["url"], "content": sdoc["content"]})

    if docs_for_rag and scraped_docs and wikivoyage_data.get("content"):
        context_mode = "wikivoyage_and_live_web"
    elif wikivoyage_data.get("content"):
        context_mode = "wikivoyage_structured"
    elif scraped_docs:
        context_mode = "live_web_scrape"
    else:
        context_mode = "live_search_snippets"
        for item in dedup_sources[:12]:
            snippet = (item.get("snippet") or "").strip()
            title = (item.get("title") or "").strip()
            url = item.get("url", "search_snippet")
            combined = f"{title}. {snippet}".strip()
            if len(combined) >= 50:
                docs_for_rag.append({"url": url, "content": combined})

    if not docs_for_rag:
        context_mode = "offline_fallback"
        docs_for_rag = [
            {
                "url": "offline://travel-knowledge-seed",
                "content": (
                    f"Destination overview for {destination} starting from {origin_location}. "
                    f"Recommended focus areas: {interest_text}. "
                    f"Plan {duration_days} geographically clustered days around historic districts, "
                    f"central markets, cultural landmarks, scenic parks, and neighborhood dining hubs "
                    f"within a target budget of INR {budget_target_inr:,.0f}."
                ),
            }
        ]

    chunks: List[Dict[str, str]] = []
    for doc in docs_for_rag:
        for ch in chunk_text(doc["content"], chunk_size=900, chunk_overlap=180):
            chunks.append({"text": ch, "source_url": doc["url"]})

    rag = InMemoryVectorRAG()
    rag.fit(chunks)
    retrieval_query = (
        f"{destination} {duration_days} day itinerary {interest_text} "
        f"attractions landmarks restaurants hotels transit cost INR"
    )
    retrieved_chunks = rag.retrieve(retrieval_query, top_k=top_k)

    entities = extract_activity_candidates_from_context(
        retrieved_chunks, destination, structured_seed=structured_seed
    )
    price_signals = extract_price_signals_inr(retrieved_chunks)

    return {
        "context_mode": context_mode,
        "sources": dedup_sources[:10],
        "urls": [d["url"] for d in docs_for_rag if d["url"].startswith("http")][:6],
        "retrieved_chunks": retrieved_chunks,
        "total_chunks_indexed": len(chunks),
        "extracted_entities": entities,
        "price_signals": price_signals,
    }


def extract_destination_intelligence(
    destination: str,
    origin: str = "India",
    interests: Optional[List[str]] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Standalone Destination Extraction pipeline backing POST /api/extract."""
    t0 = time.monotonic()
    req = validate_trip_request(
        origin=origin or "India",
        destination=destination,
        duration_days=3,
        budget_target_inr=100000.0,
        interests=interests or ["Food", "History"],
        top_k=top_k,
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

    return {
        "destination": req["destination"],
        "origin": req["origin"],
        "weather_summary": weather_summary,
        "context_mode": rag_result["context_mode"],
        "total_chunks_indexed": rag_result["total_chunks_indexed"],
        "entities": rag_result["extracted_entities"],
        "price_signals": rag_result["price_signals"],
        "sources": rag_result["sources"],
        "retrieved_chunks": rag_result["retrieved_chunks"],
        "latency_ms": round((time.monotonic() - t0) * 1000, 1),
    }
