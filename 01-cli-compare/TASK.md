# ttlcache

`ttlcache.py` implements `TTLCache`, an in-memory **LRU cache with optional per-entry TTL**.
It currently contains **bugs** and one **unimplemented method** (`get_or_set`).
Your job: make the implementation match the specification below. Do not modify the tests.

Run the tests with: `python -m pytest -q` (or `uv run --with pytest pytest -q`).

## Specification

### Construction
`TTLCache(maxsize, ttl=None, clock=time.monotonic)`
- `maxsize`: positive int, otherwise `ValueError`.
- `ttl`: default time-to-live in seconds for new entries. `None` = entries never expire. `<= 0` → `ValueError`.
- `clock`: zero-arg callable returning the current time in seconds (injected in tests).

### Expiry
- An entry stored at time `t` with ttl `T` expires at `t + T`.
- An entry is **expired when `now >= expires_at`** (i.e. at exactly `t + T` it is already gone).
- Expired entries are never returned, never counted by `len()`, never reported by `in` or `keys()`.

### Recency (LRU)
- Order is least-recently-used → most-recently-used.
- `set(key, ...)` makes `key` the most recently used (also when overwriting an existing key).
- A **successful `get(key)` (hit) makes `key` the most recently used.** A miss does not change order.
- `in`, `len()`, `keys()` never change recency.

### `set(key, value, ttl=None)`
- `ttl=None` → use the cache default `ttl`; an explicit positive `ttl` overrides it; `ttl <= 0` → `ValueError`.
- Overwriting an existing key replaces value and expiry and **never evicts another entry**.
- When inserting a *new* key into a full cache (`maxsize` live+expired entries stored):
  1. first drop all expired entries (these do **not** count as evictions);
  2. if still full, evict the least-recently-used live entry (`stats.evictions += 1`).

### `get(key, default=None)`
- Returns the value on a hit (`stats.hits += 1`), otherwise `default` (`stats.misses += 1`).
- An expired entry found by `get` is removed and counted as a miss.

### `delete(key) -> bool`, `clear()`, `keys()`
- `delete` returns `True` if a stored (live) key was removed, else `False`.
- `clear()` removes everything (stats are kept).
- `keys()` returns live keys in LRU → MRU order.

### `get_or_set(key, factory, ttl=None)` (missing feature)
- If `key` is a live hit: return the cached value, `stats.hits += 1`, recency updated; **`factory` is not called**.
- Otherwise: `stats.misses += 1`, call `factory()` once, store the result with `set(key, result, ttl)`
  (same ttl rules and eviction rules as `set`), and return it.
- If `factory()` raises, the exception propagates and nothing is stored.
