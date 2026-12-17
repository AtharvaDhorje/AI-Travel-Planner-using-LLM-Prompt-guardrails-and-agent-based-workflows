"""
Live web search providers (Tavily, Bing, Google CSE, DuckDuckGo),
HTML/JSON-LD extraction, and SSRF-protected parallel URL scraping.
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

import requests
from bs4 import BeautifulSoup

from src.core.cache import SEARCH_CACHE
from src.core.config import USER_AGENT
from src.core.guardrails import is_safe_public_url, strip_html


def extract_json_ld_entities(raw_html: str) -> Dict[str, List[str]]:
    """Extract structured TouristAttraction, Restaurant, Hotel, and Place names from JSON-LD."""
    out: Dict[str, List[str]] = {"attractions": [], "restaurants": [], "hotels": []}
    if not raw_html or "ld+json" not in raw_html.lower():
        return out
    try:
        soup = BeautifulSoup(raw_html, "html.parser")
        for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
            raw = (script.string or script.get_text() or "").strip()
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            nodes = data if isinstance(data, list) else [data]
            queue: List[Any] = list(nodes)
            visited = 0
            while queue and visited < 120:
                node = queue.pop(0)
                visited += 1
                if not isinstance(node, dict):
                    continue
                if isinstance(node.get("@graph"), list):
                    queue.extend(node["@graph"])
                if isinstance(node.get("itemListElement"), list):
                    queue.extend(node["itemListElement"])
                if isinstance(node.get("item"), dict):
                    queue.append(node["item"])

                node_type = node.get("@type", "")
                type_str = (
                    " ".join(str(t).lower() for t in node_type)
                    if isinstance(node_type, list)
                    else str(node_type).lower()
                )
                name = strip_html(node.get("name", ""))
                if not name or len(name) < 4 or len(name) > 65:
                    continue
                if any(k in type_str for k in ("hotel", "lodging", "hostel", "resort")):
                    out["hotels"].append(name)
                elif any(
                    k in type_str
                    for k in ("restaurant", "cafe", "bakery", "barorpub", "foodestablishment")
                ):
                    out["restaurants"].append(name)
                elif any(
                    k in type_str
                    for k in ("touristattraction", "landmark", "museum", "park", "place", "civicstructure")
                ):
                    out["attractions"].append(name)
    except Exception:
        pass
    return out


def clean_scraped_text(raw_html_or_text: str) -> str:
    """
    Extract readable article text prioritizing <main>/<article> containers
    and stripping navigation/script/boilerplate noise.
    """
    if not raw_html_or_text:
        return ""

    text = raw_html_or_text
    lower_sample = raw_html_or_text[:2000].lower()
    if "<html" in lower_sample or "<body" in lower_sample or "<div" in lower_sample:
        soup = BeautifulSoup(raw_html_or_text, "html.parser")
        for tag in soup(
            ["script", "style", "noscript", "header", "footer", "nav", "aside", "form", "svg", "iframe"]
        ):
            tag.decompose()
        for selector in [
            ".menu", ".navbar", ".nav", ".header", ".footer", ".breadcrumb", ".sidebar", ".cookie",
            "#header", "#footer", "#nav", "#navbar", "#menu", "#sidebar", ".comments", ".newsletter",
        ]:
            for el in soup.select(selector):
                el.decompose()
        root = (
            soup.find("main")
            or soup.find("article")
            or soup.find(attrs={"role": "main"})
            or soup.body
            or soup
        )
        text = root.get_text(separator="\n")

    lines = [ln.strip() for ln in text.splitlines()]
    bad_fragments = (
        "why choose", "travel guides", "things to do", "places to visit",
        "cookies", "privacy policy", "terms of service", "subscribe", "sign up",
        "related articles", "popular searches", "read more", "thrillophilia",
        "all rights reserved", "accept all", "cookie settings",
    )
    cleaned_lines: List[str] = []
    seen = set()
    for ln in lines:
        if not ln or len(ln) < 35:
            continue
        lnl = ln.lower()
        if any(b in lnl for b in bad_fragments):
            continue
        words = ln.split()
        if len(words) >= 6:
            titleish = sum(1 for w in words if w[:1].isupper()) / len(words)
            if titleish > 0.85 and len(ln) < 110:
                continue
        key = re.sub(r"\s+", " ", ln).strip()
        if key in seen:
            continue
        seen.add(key)
        cleaned_lines.append(key)

    final = "\n".join(cleaned_lines)
    final = re.sub(r"\n{3,}", "\n\n", final).strip()
    return final[:30000]


def run_live_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Resilient multi-provider live web search with TTL caching."""
    safe_max = max(1, min(int(max_results), 10))
    cache_key = f"{query.strip().lower()}::{safe_max}"
    cached = SEARCH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    results: List[Dict[str, str]] = []

    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        try:
            resp = requests.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": tavily_key,
                    "query": query,
                    "max_results": safe_max,
                    "search_depth": "basic",
                },
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                for item in (data.get("results", []) if isinstance(data, dict) else []):
                    if not isinstance(item, dict):
                        continue
                    url = str(item.get("url", "")).strip()
                    if url.startswith("http"):
                        results.append(
                            {
                                "title": strip_html(item.get("title", "Untitled"))[:160],
                                "url": url,
                                "snippet": strip_html(item.get("content", ""))[:600],
                            }
                        )
                if results:
                    SEARCH_CACHE.set(cache_key, results)
                    return results
        except Exception:
            pass

    bing_key = os.getenv("BING_SEARCH_V7_SUBSCRIPTION_KEY", "").strip()
    if bing_key:
        endpoint = os.getenv(
            "BING_SEARCH_V7_ENDPOINT", "https://api.bing.microsoft.com/v7.0/search"
        )
        try:
            resp = requests.get(
                endpoint,
                headers={"Ocp-Apim-Subscription-Key": bing_key},
                params={
                    "q": query,
                    "count": safe_max,
                    "mkt": "en-US",
                    "textDecorations": False,
                    "textFormat": "Raw",
                },
                timeout=10,
            )
            if resp.status_code == 200:
                for item in resp.json().get("webPages", {}).get("value", []):
                    url = str(item.get("url", "")).strip()
                    if url.startswith("http"):
                        results.append(
                            {
                                "title": strip_html(item.get("name", "Untitled"))[:160],
                                "url": url,
                                "snippet": strip_html(item.get("snippet", ""))[:600],
                            }
                        )
                if results:
                    SEARCH_CACHE.set(cache_key, results)
                    return results
        except Exception:
            pass

    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    google_cse_id = os.getenv("GOOGLE_CSE_ID", "").strip()
    if google_key and google_cse_id:
        try:
            resp = requests.get(
                "https://www.googleapis.com/customsearch/v1",
                params={"key": google_key, "cx": google_cse_id, "q": query, "num": safe_max},
                timeout=10,
            )
            if resp.status_code == 200:
                for item in resp.json().get("items", []):
                    url = str(item.get("link", "")).strip()
                    if url.startswith("http"):
                        results.append(
                            {
                                "title": strip_html(item.get("title", "Untitled"))[:160],
                                "url": url,
                                "snippet": strip_html(item.get("snippet", ""))[:600],
                            }
                        )
                if results:
                    SEARCH_CACHE.set(cache_key, results)
                    return results
        except Exception:
            pass

    try:
        from ddgs import DDGS  # type: ignore

        with DDGS() as ddgs:
            ddg_items = list(ddgs.text(query, max_results=safe_max))
        for item in ddg_items:
            if not isinstance(item, dict):
                continue
            url = str(item.get("href") or item.get("url") or "").strip()
            if url.startswith("http"):
                results.append(
                    {
                        "title": strip_html(item.get("title", "Untitled"))[:160],
                        "url": url,
                        "snippet": strip_html(item.get("body") or item.get("snippet") or "")[:600],
                    }
                )
        if results:
            SEARCH_CACHE.set(cache_key, results)
            return results
    except Exception:
        pass

    return results


def _scrape_single_url(url: str, timeout: int = 6) -> Optional[Dict[str, Any]]:
    """Scrape a single public URL safely with SSRF, size, content-type & JSON-LD checks."""
    if not is_safe_public_url(url):
        return None
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
            timeout=timeout,
            stream=True,
        )
        if resp.status_code != 200:
            return None
        ctype = resp.headers.get("content-type", "").lower()
        if ctype and not any(t in ctype for t in ("text/html", "text/plain", "application/xhtml")):
            return None

        chunks: List[bytes] = []
        total = 0
        max_bytes = 1_200_000
        for chunk in resp.iter_content(chunk_size=16384):
            if not chunk:
                continue
            chunks.append(chunk)
            total += len(chunk)
            if total >= max_bytes:
                break
        raw_html = b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
        json_ld = extract_json_ld_entities(raw_html)
        cleaned = clean_scraped_text(raw_html)
        if cleaned and len(cleaned) >= 250:
            return {"url": url, "content": cleaned, "json_ld": json_ld}
    except Exception:
        return None
    return None


def scrape_urls(urls: List[str], max_pages: int = 3) -> List[Dict[str, Any]]:
    """Scrape candidate public URLs concurrently while preserving exact URL alignment."""
    cleaned_urls: List[str] = []
    for u in urls:
        u_clean = str(u).strip()
        if u_clean.startswith(("http://", "https://")) and u_clean not in cleaned_urls:
            cleaned_urls.append(u_clean)

    if not cleaned_urls:
        return []

    scraped: List[Dict[str, Any]] = []
    primary_batch = cleaned_urls[:max_pages]
    backup_batch = cleaned_urls[max_pages : max_pages + 3]

    with ThreadPoolExecutor(max_workers=min(4, len(primary_batch))) as pool:
        futures = [pool.submit(_scrape_single_url, url) for url in primary_batch]
        for future in as_completed(futures):
            item = future.result()
            if item:
                scraped.append(item)

    if len(scraped) < max_pages and backup_batch:
        needed = max_pages - len(scraped)
        with ThreadPoolExecutor(max_workers=min(3, len(backup_batch))) as pool:
            futures = [pool.submit(_scrape_single_url, url) for url in backup_batch[:needed]]
            for future in as_completed(futures):
                item = future.result()
                if item:
                    scraped.append(item)
                    if len(scraped) >= max_pages:
                        break

    return scraped[:max_pages]
