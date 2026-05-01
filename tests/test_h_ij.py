from __future__ import annotations

import math

import numpy as np

from src.solver.h_ij import joint_pair_entropy


def _h_ij_oracle(row_i: np.ndarray, row_j: np.ndarray) -> float:
    """Reference H_ij implementation: dict-based, no shortcuts."""
    counts: dict[tuple[int, int], int] = {}
    for a, b in zip(row_i.tolist(), row_j.tolist(), strict=True):
        counts[(a, b)] = counts.get((a, b), 0) + 1
    total = sum(counts.values())
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h


def test_uniform_partition_two_buckets():
    row_i = np.array([0, 0, 1, 1], dtype=np.uint8)
    row_j = np.zeros(4, dtype=np.uint8)
    scaled = row_i.astype(np.uint16) * 243
    assert math.isclose(joint_pair_entropy(scaled, row_j), 1.0, rel_tol=1e-9)


def test_constant_pair_zero_entropy():
    row_i = np.zeros(10, dtype=np.uint8)
    row_j = np.zeros(10, dtype=np.uint8)
    scaled = row_i.astype(np.uint16) * 243
    assert joint_pair_entropy(scaled, row_j) == 0.0


def test_random_matches_oracle():
    rng = np.random.default_rng(42)
    for _ in range(20):
        n = int(rng.integers(5, 100))
        row_i = rng.integers(0, 243, size=n, dtype=np.uint8)
        row_j = rng.integers(0, 243, size=n, dtype=np.uint8)
        scaled = row_i.astype(np.uint16) * 243
        got = joint_pair_entropy(scaled, row_j)
        want = _h_ij_oracle(row_i, row_j)
        assert math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-12)
