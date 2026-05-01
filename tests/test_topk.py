from __future__ import annotations

import math

from src.solver.topk import TopK


def test_initial_state():
    t = TopK(3)
    assert len(t) == 0
    assert not t.is_full
    assert math.isinf(t.floor) and t.floor < 0


def test_offer_until_full_always_accepts():
    t = TopK(3)
    assert t.offer(1.0, "a")
    assert t.offer(2.0, "b")
    assert math.isinf(t.floor)
    assert t.offer(0.5, "c")
    assert t.is_full
    assert t.floor == 0.5


def test_offer_when_full_rejects_smaller():
    t = TopK(3)
    for k, v in [(1.0, "a"), (2.0, "b"), (3.0, "c")]:
        t.offer(k, v)
    assert not t.offer(0.5, "x")
    assert t.floor == 1.0


def test_offer_when_full_replaces_larger():
    t = TopK(3)
    for k, v in [(1.0, "a"), (2.0, "b"), (3.0, "c")]:
        t.offer(k, v)
    assert t.offer(2.5, "x")
    assert t.floor == 2.0
    assert "a" not in [item for item in t.sorted_desc()]


def test_sorted_desc_order():
    t = TopK(5)
    for k, v in [(1.0, "a"), (3.0, "c"), (2.0, "b"), (5.0, "e"), (4.0, "d")]:
        t.offer(k, v)
    assert t.sorted_desc() == ["e", "d", "c", "b", "a"]


def test_equal_key_does_not_replace():
    t = TopK(2)
    t.offer(1.0, "a")
    t.offer(2.0, "b")
    assert t.floor == 1.0
    assert not t.offer(1.0, "x")  # equal to floor, not greater
    assert t.sorted_desc() == ["b", "a"]
