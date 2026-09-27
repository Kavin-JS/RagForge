"""MD5-keyed in-memory TTL cache — injectable clock, bounded size, stats reset on clear."""

import hashlib
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, Optional


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class RAGCache:
    """
    Args:
        ttl_hours: Time-to-live per entry. Default 24.
        max_size:  Maximum number of cached entries. Oldest entry evicted when full.
                   None = unbounded (default for backward compat; set a limit in prod).
        clock:     Injectable clock (timezone-aware datetime) — for testing expiry logic.
    """

    def __init__(
        self,
        ttl_hours: int = 24,
        max_size:  Optional[int] = None,
        clock:     Optional[Callable[[], datetime]] = None,
    ) -> None:
        self._clock    = clock or _utcnow
        self.cache:    Dict[str, Dict] = {}
        self.ttl       = timedelta(hours=ttl_hours)
        self.max_size  = max_size
        self.stats:    Dict[str, int] = {"hits": 0, "misses": 0}

    def _hash_query(self, query: str) -> str:
        return hashlib.md5(query.lower().encode()).hexdigest()

    def _evict_oldest(self) -> None:
        """Remove the entry with the earliest created_at timestamp."""
        if not self.cache:
            return
        oldest = min(self.cache, key=lambda k: self.cache[k]["created_at"])
        del self.cache[oldest]

    def get(self, query: str) -> Optional[Dict]:
        key   = self._hash_query(query)
        entry = self.cache.get(key)
        if entry is None:
            self.stats["misses"] += 1
            return None
        if self._clock() > entry["expires_at"]:
            del self.cache[key]
            self.stats["misses"] += 1
            return None
        self.stats["hits"] += 1
        return entry["response"]

    def set(self, query: str, response: Dict) -> None:
        key = self._hash_query(query)
        if self.max_size and len(self.cache) >= self.max_size and key not in self.cache:
            self._evict_oldest()
        now = self._clock()
        self.cache[key] = {
            "response":   response,
            "expires_at": now + self.ttl,
            "created_at": now,
        }

    def get_stats(self) -> Dict:
        total    = self.stats["hits"] + self.stats["misses"]
        hit_rate = (self.stats["hits"] / total * 100.0) if total > 0 else 0.0
        return {
            "hits":         self.stats["hits"],
            "misses":       self.stats["misses"],
            "hit_rate":     hit_rate,
            "cached_items": len(self.cache),
        }

    def clear(self) -> None:
        """Evict all entries and reset hit/miss statistics."""
        self.cache.clear()
        self.stats = {"hits": 0, "misses": 0}
