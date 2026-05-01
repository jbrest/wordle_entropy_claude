"""End-to-end correctness: ST row-major solver vs brute-force oracle on a small set."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.preprocess import preprocess
from src.solver.backends.cpu_st import solve_rowmajor_st
from src.solver.h_ij import joint_pair_entropy


@pytest.fixture
def small_preprocessed(tmp_path):
    allowed = ["crane", "slate", "audio", "trump", "abide", "cribs"]
    answers = ["crane", "slate", "audio", "trump", "abide", "abate"]
    a_path = tmp_path / "allowed.txt"
    s_path = tmp_path / "answers.txt"
    a_path.write_text("\n".join(allowed) + "\n")
    s_path.write_text("\n".join(answers) + "\n")
    return preprocess(allowed_path=a_path, answers_path=s_path, cache_dir=tmp_path / "cache")


def _oracle_top_n(pp, top_n: int) -> list[tuple[float, int, int]]:
    n = pp.n_allowed
    matrix = np.asarray(pp.patterns)
    scaled = matrix.astype(np.uint16) * 243
    rows: list[tuple[float, int, int]] = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            h = joint_pair_entropy(scaled[i], matrix[j])
            rows.append((h, i, j))
    rows.sort(key=lambda x: (-x[0], x[1], x[2]))
    return rows[:top_n]


def test_st_rowmajor_matches_oracle_full(small_preprocessed):
    top_n = 5
    result = solve_rowmajor_st(small_preprocessed, top_n=top_n, show_progress=False)
    oracle = _oracle_top_n(small_preprocessed, top_n)

    assert len(result.top_k) == top_n

    # H_ij values, sorted desc, must match the oracle's exactly (set of values may collide on ties).
    got_hs = sorted((r.h_ij for r in result.top_k), reverse=True)
    want_hs = sorted((h for h, _, _ in oracle), reverse=True)
    for g, w in zip(got_hs, want_hs, strict=True):
        assert math.isclose(g, w, rel_tol=1e-9, abs_tol=1e-12)

    # Each result pair must reproduce its claimed h_ij when recomputed against the matrix
    matrix = np.asarray(small_preprocessed.patterns)
    scaled = matrix.astype(np.uint16) * 243
    for r in result.top_k:
        recomputed = joint_pair_entropy(scaled[r.i], matrix[r.j])
        assert math.isclose(r.h_ij, recomputed, rel_tol=1e-9, abs_tol=1e-12)


def test_st_rowmajor_top_k_floor_equals_kth_best(small_preprocessed):
    top_n = 3
    result = solve_rowmajor_st(small_preprocessed, top_n=top_n, show_progress=False)
    assert result.stats.exit_reason in {"exhausted", "outer_break"}
    assert result.stats.final_floor == pytest.approx(result.top_k[-1].h_ij)


def test_pruning_does_not_lose_top_k_with_full_real_data():
    """On the full real word lists, with limit_allowed=200 (manageable), top_n=20 is exact."""
    repo_root = Path(__file__).resolve().parent.parent
    pp = preprocess(
        allowed_path=repo_root / "data" / "allowed.txt",
        answers_path=repo_root / "data" / "answers.txt",
    )
    result = solve_rowmajor_st(pp, top_n=20, show_progress=False, limit_allowed=200)

    # Build oracle on the same restricted set
    n = 200
    matrix = np.asarray(pp.patterns)
    scaled = matrix.astype(np.uint16) * 243
    sub_idx = pp.sorted_idx[:n]
    oracle: list[tuple[float, int, int]] = []
    for a in range(n):
        for b in range(a + 1, n):
            i_orig = int(sub_idx[a])
            j_orig = int(sub_idx[b])
            h = joint_pair_entropy(scaled[i_orig], matrix[j_orig])
            oracle.append((h, i_orig, j_orig))
    oracle.sort(key=lambda x: (-x[0], x[1], x[2]))
    oracle_top = oracle[:20]

    got_keys = sorted([(r.h_ij, frozenset((r.i, r.j))) for r in result.top_k], key=lambda x: -x[0])
    want_keys = sorted([(h, frozenset((i, j))) for h, i, j in oracle_top], key=lambda x: -x[0])

    for g, w in zip(got_keys, want_keys, strict=True):
        assert math.isclose(g[0], w[0], rel_tol=1e-9)
        assert g[1] == w[1]
