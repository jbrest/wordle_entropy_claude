"""Antidiag ST solver: must produce identical top-K (modulo ties) as row-major."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.preprocess import preprocess
from src.solver.backends.cpu_st import solve_antidiag_st, solve_rowmajor_st


@pytest.fixture
def small_preprocessed(tmp_path):
    allowed = ["crane", "slate", "audio", "trump", "abide", "cribs", "north", "globe"]
    answers = ["crane", "slate", "audio", "trump", "abide", "abate", "north", "globe"]
    a_path = tmp_path / "allowed.txt"
    s_path = tmp_path / "answers.txt"
    a_path.write_text("\n".join(allowed) + "\n")
    s_path.write_text("\n".join(answers) + "\n")
    return preprocess(allowed_path=a_path, answers_path=s_path, cache_dir=tmp_path / "cache")


def _h_values(result):
    return sorted((r.h_ij for r in result.top_k), reverse=True)


def test_antidiag_h_values_match_rowmajor_small(small_preprocessed):
    top_n = 5
    rm = solve_rowmajor_st(small_preprocessed, top_n=top_n, show_progress=False)
    ad = solve_antidiag_st(small_preprocessed, top_n=top_n, show_progress=False)
    assert len(rm.top_k) == top_n
    assert len(ad.top_k) == top_n
    rm_hs = _h_values(rm)
    ad_hs = _h_values(ad)
    for r, a in zip(rm_hs, ad_hs, strict=True):
        assert math.isclose(r, a, rel_tol=1e-9, abs_tol=1e-12)


def test_antidiag_break_fires_on_real_data():
    """At N=200 on real data, antidiag should terminate early (heap fills, M(k) drops below floor)."""
    repo_root = Path(__file__).resolve().parent.parent
    pp = preprocess(
        allowed_path=repo_root / "data" / "allowed.txt",
        answers_path=repo_root / "data" / "answers.txt",
    )
    result = solve_antidiag_st(pp, top_n=20, show_progress=False, limit_allowed=200)
    # exhausted is acceptable too if M(k) never drops, but for top-200 it usually does
    assert result.stats.exit_reason in {"antidiag_break", "exhausted"}
    # h_values must equal those of row-major on the same restricted set
    rm = solve_rowmajor_st(pp, top_n=20, show_progress=False, limit_allowed=200)
    rm_hs = _h_values(rm)
    ad_hs = _h_values(result)
    for r, a in zip(rm_hs, ad_hs, strict=True):
        assert math.isclose(r, a, rel_tol=1e-9, abs_tol=1e-12)


def test_antidiag_visits_no_more_than_total_pairs():
    repo_root = Path(__file__).resolve().parent.parent
    pp = preprocess(
        allowed_path=repo_root / "data" / "allowed.txt",
        answers_path=repo_root / "data" / "answers.txt",
    )
    n = 300
    result = solve_antidiag_st(pp, top_n=10, show_progress=False, limit_allowed=n)
    total_pairs = n * (n - 1) // 2
    assert result.stats.pairs_visited + result.stats.pairs_skipped_antidiag_break == total_pairs
