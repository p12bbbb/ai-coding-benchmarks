import pytest

from ttlcache import TTLCache


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def test_basic_set_get():
    c = TTLCache(maxsize=3)
    c.set("a", 1)
    assert c.get("a") == 1
    assert c.get("missing", "dflt") == "dflt"
    assert c.stats.hits == 1 and c.stats.misses == 1


def test_invalid_args():
    with pytest.raises(ValueError):
        TTLCache(maxsize=0)
    with pytest.raises(ValueError):
        TTLCache(maxsize=2, ttl=0)


def test_lru_eviction_by_insertion_order():
    c = TTLCache(maxsize=2)
    c.set("a", 1)
    c.set("b", 2)
    c.set("c", 3)
    assert "a" not in c
    assert c.keys() == ["b", "c"]
    assert c.stats.evictions == 1


def test_ttl_expiry():
    clock = FakeClock()
    c = TTLCache(maxsize=4, ttl=10, clock=clock)
    c.set("a", 1)
    clock.advance(5)
    assert c.get("a") == 1
    clock.advance(6)
    assert c.get("a") is None
    assert len(c) == 0


def test_expiry_boundary_is_inclusive():
    clock = FakeClock()
    c = TTLCache(maxsize=4, ttl=10, clock=clock)
    c.set("a", 1)
    clock.advance(10)
    assert "a" not in c


def test_get_or_set_basic():
    c = TTLCache(maxsize=4)
    calls = []

    def factory():
        calls.append(1)
        return "v"

    assert c.get_or_set("k", factory) == "v"
    assert c.get_or_set("k", factory) == "v"
    assert len(calls) == 1
