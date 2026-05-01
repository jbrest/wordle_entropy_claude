"""Bounded min-heap for tracking top-K largest values."""
from __future__ import annotations

import heapq
import math


class TopK[T]:
    """Min-heap holding at most `k` largest items by `key` (a float).

    Floor (smallest kept key) is `float('-inf')` until the heap is full.
    Payloads must be hashable: a duplicate-payload offer is a no-op (used to make
    resume-with-overlap safe in MT).
    """

    def __init__(self, k: int):
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        self.k = k
        self._heap: list[tuple[float, int, T]] = []
        self._payload_set: set = set()
        self._counter = 0

    def __len__(self) -> int:
        return len(self._heap)

    @property
    def is_full(self) -> bool:
        return len(self._heap) >= self.k

    @property
    def floor(self) -> float:
        if not self._heap or not self.is_full:
            return -math.inf
        return self._heap[0][0]

    def offer(self, key: float, payload: T) -> bool:
        if payload in self._payload_set:
            return False
        if not self.is_full:
            heapq.heappush(self._heap, (key, self._counter, payload))
            self._payload_set.add(payload)
            self._counter += 1
            return True
        if key > self._heap[0][0]:
            _, _, evicted = heapq.heapreplace(self._heap, (key, self._counter, payload))
            self._payload_set.discard(evicted)
            self._payload_set.add(payload)
            self._counter += 1
            return True
        return False

    def sorted_desc(self) -> list[T]:
        return [item[2] for item in sorted(self._heap, key=lambda x: (-x[0], x[1]))]

    def items_desc(self) -> list[tuple[float, T]]:
        return [(item[0], item[2]) for item in sorted(self._heap, key=lambda x: (-x[0], x[1]))]
