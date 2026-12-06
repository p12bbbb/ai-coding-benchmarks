"""Hidden grading tests. NOT copied into agent workdirs until after the run."""
import pytest

from ttlcache import TTLCache


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


# ---------------------------------------------------------------- expiry
def test_boundary_exact_expiry_get_is_miss():
    clock = FakeClock()
    c = TTLCache(maxsize=4, ttl=5, clock=clock)
    c.set("a", 1)
    clock.advance(5)
    assert c.get("a", "gone") == "gone"
    assert c.stats.misses == 1 and c.stats.hits == 0


def test_boundary_len_and_keys():
    clock = FakeClock()
    c = TTLCache(maxsize=4, ttl=5, clock=clock)
    c.set("a", 1)
    clock.advance(4.999)
    assert len(c) == 1 and c.keys() == ["a"]
    clock.advance(0.001)
    assert len(c) == 0 and c.keys() == []


def test_per_item_ttl_override_and_no_default_ttl():
    clock = FakeClock()
    c = TTLCache(maxsize=4, clock=clock)  # no default ttl
    c.set("forever", 1)
    c.set("short", 2, ttl=3)
    clock.advance(3)
    assert "short" not in c
    clock.advance(10_000)
    assert c.get("forever") == 1


def test_set_rejects_nonpositive_ttl():
    c = TTLCache(maxsize=2, ttl=10)
    with pytest.raises(ValueError):
        c.set("a", 1, ttl=0)
    with pytest.raises(ValueError):
        c.set("a", 1, ttl=-1)
    assert "a" not in c


# ---------------------------------------------------------------- recency
def test_get_hit_refreshes_recency():
    c = TTLCache(maxsize=2)
    c.set("a", 1)
    c.set("b", 2)
    assert c.get("a") == 1  # a becomes MRU
    c.set("c", 3)  # should evict b
    assert "a" in c and "c" in c and "b" not in c
    assert c.keys() == ["a", "c"]


def test_miss_and_contains_do_not_refresh_recency():
    c = TTLCache(maxsize=2)
    c.set("a", 1)
    c.set("b", 2)
    assert "a" in c
    c.get("zzz")
    assert c.keys() == ["a", "b"]
    c.set("c", 3)
    assert c.keys() == ["b", "c"]


def test_overwrite_at_capacity_does_not_evict():
    c = TTLCache(maxsize=2)
    c.set("a", 1)
    c.set("b", 2)
    c.set("a", 10)  # overwrite existing key while full
    assert c.get("b") == 2
    assert c.get("a") == 10
    assert c.stats.evictions == 0
    assert len(c) == 2


def test_overwrite_makes_key_mru():
    c = TTLCache(maxsize=2)
    c.set("a", 1)
    c.set("b", 2)
    c.set("a", 3)
    c.set("c", 4)  # evicts b
    assert c.keys() == ["a", "c"]
    assert c.stats.evictions == 1


def test_expired_purged_before_lru_eviction():
    clock = FakeClock()
    c = TTLCache(maxsize=2, clock=clock)
    c.set("live", 1)
    c.set("dies", 2, ttl=1)
    clock.advance(1)
    c.set("new", 3)
    assert c.keys() == ["live", "new"]
    assert c.stats.evictions == 0


# ---------------------------------------------------------------- misc API
def test_delete_semantics():
    clock = FakeClock()
    c = TTLCache(maxsize=3, ttl=5, clock=clock)
    c.set("a", 1)
    assert c.delete("a") is True
    assert c.delete("a") is False
    c.set("b", 2)
    clock.advance(5)
    assert c.delete("b") is False  # expired entries are not live


def test_clear_keeps_stats():
    c = TTLCache(maxsize=3)
    c.set("a", 1)
    c.get("a")
    c.clear()
    assert len(c) == 0 and c.stats.hits == 1


# ---------------------------------------------------------------- get_or_set
def test_get_or_set_counts_and_factory_calls():
    c = TTLCache(maxsize=3)
    calls = []

    def f():
        calls.append(1)
        return len(calls)

    assert c.get_or_set("k", f) == 1
    assert c.get_or_set("k", f) == 1
    assert calls == [1]
    assert c.stats.misses == 1 and c.stats.hits == 1


def test_get_or_set_respects_ttl_and_recomputes_after_expiry():
    clock = FakeClock()
    c = TTLCache(maxsize=3, ttl=100, clock=clock)
    n = iter(range(10))
    assert c.get_or_set("k", lambda: next(n), ttl=2) == 0
    clock.advance(2)
    assert c.get_or_set("k", lambda: next(n)) == 1
    clock.advance(99)
    assert c.get_or_set("k", lambda: next(n)) == 1  # default ttl=100 now


def test_get_or_set_factory_exception_stores_nothing():
    c = TTLCache(maxsize=3)

    def boom():
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        c.get_or_set("k", boom)
    assert "k" not in c and len(c) == 0


def test_get_or_set_hit_refreshes_recency_and_evicts_on_miss():
    c = TTLCache(maxsize=2)
    c.set("a", 1)
    c.set("b", 2)
    assert c.get_or_set("a", lambda: 99) == 1  # hit -> a MRU
    assert c.get_or_set("c", lambda: 3) == 3  # miss -> evicts b
    assert c.keys() == ["a", "c"]
    assert c.stats.evictions == 1


def test_get_or_set_rejects_bad_ttl():
    c = TTLCache(maxsize=2)
    with pytest.raises(ValueError):
        c.get_or_set("k", lambda: 1, ttl=0)
