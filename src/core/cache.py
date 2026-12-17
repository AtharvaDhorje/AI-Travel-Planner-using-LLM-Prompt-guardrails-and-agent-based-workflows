"""
Thread-safe bounded LRU TTL cache for serverless and local runtimes.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple


class TTLCache:
    """Thread-safe bounded LRU cache with per-entry TTL."""

    def __init__(self, maxsize: int = 128, ttl_seconds: int = 600) -> None:
        self.maxsize = maxsize
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, Tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, val = entry
            if now > expires_at:
                self._store.pop(key, None)
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return copy.deepcopy(val)

    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        ttl = self.ttl_seconds if ttl_seconds is None else ttl_seconds
        expires_at = time.monotonic() + ttl
        with self._lock:
            self._store[key] = (expires_at, copy.deepcopy(value))
            self._store.move_to_end(key)
            while len(self._store) > self.maxsize:
                self._store.popitem(last=False)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"size": len(self._store), "hits": self.hits, "misses": self.misses}


WEATHER_CACHE = TTLCache(maxsize=128, ttl_seconds=1800)
SEARCH_CACHE = TTLCache(maxsize=256, ttl_seconds=900)
WIKIVOYAGE_CACHE = TTLCache(maxsize=128, ttl_seconds=3600)


def get_cache_stats() -> Dict[str, Dict[str, int]]:
    return {
        "weather": WEATHER_CACHE.stats(),
        "search": SEARCH_CACHE.stats(),
        "wikivoyage": WIKIVOYAGE_CACHE.stats(),
    }
