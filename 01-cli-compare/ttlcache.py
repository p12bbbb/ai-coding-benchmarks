"""A small in-memory LRU cache with per-entry time-to-live (TTL).

See README.md for the full specification.
"""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Optional

_MISSING = object()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0


class TTLCache:
    """LRU cache whose entries may expire after a TTL (seconds)."""

    def __init__(
        self,
        maxsize: int,
        ttl: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(maxsize, int) or maxsize <= 0:
            raise ValueError("maxsize must be a positive int")
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl must be positive or None")
        self.maxsize = maxsize
        self.ttl = ttl
        self._clock = clock
        # key -> (value, expires_at or None); order = LRU (first) .. MRU (last)
        self._data: "OrderedDict[Hashable, tuple[Any, Optional[float]]]" = OrderedDict()
        self.stats = CacheStats()

    # ------------------------------------------------------------------ helpers
    def _is_expired(self, expires_at: Optional[float], now: float) -> bool:
        if expires_at is None:
            return False
        return now > expires_at

    def _expiry_for(self, ttl: Optional[float], now: float) -> Optional[float]:
        if ttl is None:
            ttl = self.ttl
        elif ttl <= 0:
            raise ValueError("ttl must be positive or None")
        return None if ttl is None else now + ttl

    def _purge_expired(self, now: float) -> int:
        dead = [k for k, (_, exp) in self._data.items() if self._is_expired(exp, now)]
        for k in dead:
            del self._data[k]
        return len(dead)

    # --------------------------------------------------------------- public API
    def get(self, key: Hashable, default: Any = None) -> Any:
        now = self._clock()
        entry = self._data.get(key)
        if entry is None:
            self.stats.misses += 1
            return default
        value, expires_at = entry
        if self._is_expired(expires_at, now):
            del self._data[key]
            self.stats.misses += 1
            return default
        self.stats.hits += 1
        return value

    def set(self, key: Hashable, value: Any, ttl: Optional[float] = None) -> None:
        now = self._clock()
        expires_at = self._expiry_for(ttl, now)
        if len(self._data) >= self.maxsize:
            self._purge_expired(now)
        if len(self._data) >= self.maxsize:
            self._data.popitem(last=False)
            self.stats.evictions += 1
        self._data[key] = (value, expires_at)
        self._data.move_to_end(key)

    def delete(self, key: Hashable) -> bool:
        return self._data.pop(key, _MISSING) is not _MISSING

    def clear(self) -> None:
        self._data.clear()

    def __contains__(self, key: Hashable) -> bool:
        entry = self._data.get(key)
        if entry is None:
            return False
        return not self._is_expired(entry[1], self._clock())

    def __len__(self) -> int:
        now = self._clock()
        return sum(1 for _, exp in self._data.values() if not self._is_expired(exp, now))

    def keys(self) -> list:
        """Live keys in LRU -> MRU order (does not change recency)."""
        now = self._clock()
        return [k for k, (_, exp) in self._data.items() if not self._is_expired(exp, now)]

    def get_or_set(
        self,
        key: Hashable,
        factory: Callable[[], Any],
        ttl: Optional[float] = None,
    ) -> Any:
        raise NotImplementedError("get_or_set is not implemented yet")
