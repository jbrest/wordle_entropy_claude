"""MT solvers must produce the same top-K (modulo ties) as ST on the same problem."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.preprocess import preprocess
from src.solver.backends.cpu_mt import solve_antidiag_mt, solve_rowmajor_mt
from src.solver.backends.cpu_st import (  # noqa: F401 (used in tests below via fixtures)
    solve_antidiag_st,
    solve_rowmajor_st,
)


@pytest.fixture
def real_pp():
    repo_root = Path(__file__).resolve().parent.parent
    return preprocess(
        allowed_path=repo_root / "data" / "allowed.txt",
        answers_path=repo_root / "data" / "answers.txt",
    )


def _h_set(result):
    return sorted((r.h_ij for r in result.top_k), reverse=True)


def _pair_set(result):
    return {frozenset((r.i, r.j)) for r in result.top_k}


def _restrict_pp(pp, n: int, tmp_path: Path):
    """Build a small Preprocessed by writing top-N H1 words to a temp dir."""
    sub_allowed = [pp.allowed[int(pp.sorted_idx[i])] for i in range(n)]
    sub_answers = [w for w in pp.answers if w in set(sub_allowed)]
    if len(sub_answers) < 50:  # ensure enough for entropy
        sub_answers = sub_allowed[: min(50, len(sub_allowed))]
    a_path = tmp_path / "allowed.txt"
    s_path = tmp_path / "answers.txt"
    a_path.write_text("\n".join(sub_allowed) + "\n")
    s_path.write_text("\n".join(sub_answers) + "\n")
    return preprocess(allowed_path=a_path, answers_path=s_path, cache_dir=tmp_path / "cache")


def test_mt_rowmajor_matches_st_top_k_small(real_pp, tmp_path):
    sub = _restrict_pp(real_pp, n=200, tmp_path=tmp_path)
    st = solve_rowmajor_st(sub, top_n=20, show_progress=False, runs_root=None)
    mt = solve_rowmajor_mt(sub, top_n=20, show_progress=False, runs_root=None, workers=4)
    sh, mh = _h_set(st), _h_set(mt)
    assert len(sh) == len(mh) == 20
    for s, m in zip(sh, mh, strict=True):
        assert math.isclose(s, m, rel_tol=1e-9, abs_tol=1e-12)


def test_mt_antidiag_matches_st_top_k_small(real_pp, tmp_path):
    sub = _restrict_pp(real_pp, n=200, tmp_path=tmp_path)
    st = solve_antidiag_st(sub, top_n=20, show_progress=False, runs_root=None)
    mt = solve_antidiag_mt(sub, top_n=20, show_progress=False, runs_root=None, workers=4)
    sh, mh = _h_set(st), _h_set(mt)
    assert len(sh) == len(mh) == 20
    for s, m in zip(sh, mh, strict=True):
        assert math.isclose(s, m, rel_tol=1e-9, abs_tol=1e-12)


def test_mt_rowmajor_and_antidiag_agree_small(real_pp, tmp_path):
    sub = _restrict_pp(real_pp, n=200, tmp_path=tmp_path)
    rm = solve_rowmajor_mt(sub, top_n=20, show_progress=False, runs_root=None, workers=4)
    ad = solve_antidiag_mt(sub, top_n=20, show_progress=False, runs_root=None, workers=4)
    rh, ah = _h_set(rm), _h_set(ad)
    for r, a in zip(rh, ah, strict=True):
        assert math.isclose(r, a, rel_tol=1e-9, abs_tol=1e-12)


def test_mt_writes_run_dir_and_summary(real_pp, tmp_path):
    sub = _restrict_pp(real_pp, n=150, tmp_path=tmp_path)
    runs_root = tmp_path / "runs"
    result = solve_rowmajor_mt(
        sub, top_n=10, show_progress=False, runs_root=runs_root, restart=False, workers=2,
    )
    from src.solver.checkpoint import make_tuple_key
    key = make_tuple_key(
        wordlist_sha256=sub.sha256, backend="cpu_mt", geometry="rowmajor", top_n=10,
    )
    run_dir = runs_root / key
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "checkpoint.json").exists()
    assert any(run_dir.glob("checkpoint_final_*.json"))
    assert result.stats.exit_reason in {"exhausted", "outer_break"}
    assert result.stats.pairs_h_ij_computed > 0
