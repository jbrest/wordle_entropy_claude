from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from src.preprocess import preprocess
from src.solver.backends.cpu_st import solve_rowmajor_st
from src.solver.checkpoint import (
    SCHEMA_VERSION,
    Checkpoint,
    atomic_write_json,
    dequantize,
    load_checkpoint,
    make_tuple_key,
    quantize,
)


def test_quantize_roundtrip():
    for h in [0.0, 1.234567, 5.9467, 9.5689, 11.1768]:
        q = quantize(h)
        assert isinstance(q, int)
        assert abs(dequantize(q) - h) < 1e-6


def test_atomic_write_json_creates_file_and_no_tmp(tmp_path):
    target = tmp_path / "checkpoint.json"
    atomic_write_json(target, {"a": 1, "b": [2, 3]})
    assert target.exists()
    assert not (tmp_path / "checkpoint.json.tmp").exists()
    assert json.loads(target.read_text()) == {"a": 1, "b": [2, 3]}


def test_atomic_write_overwrites_existing(tmp_path):
    target = tmp_path / "checkpoint.json"
    atomic_write_json(target, {"v": 1})
    atomic_write_json(target, {"v": 2})
    assert json.loads(target.read_text()) == {"v": 2}


def test_make_tuple_key_format():
    sha = "abcdef0123456789" + "0" * 48
    assert make_tuple_key(
        wordlist_sha256=sha, backend="cpu_st", geometry="rowmajor", top_n=50
    ) == "abcdef01_cpu_st_rowmajor_top50"
    assert make_tuple_key(
        wordlist_sha256=sha, backend="cpu_st", geometry="antidiag",
        top_n=20, limit_allowed=2000,
    ) == "abcdef01_cpu_st_antidiag_top20_n2000"


def test_load_checkpoint_returns_none_when_missing(tmp_path):
    assert load_checkpoint(tmp_path) is None


def test_checkpoint_compatibility_check():
    ckpt = Checkpoint(
        schema_version=SCHEMA_VERSION,
        tuple_key="x",
        wordlist_sha256="sha",
        backend="cpu_st",
        geometry="rowmajor",
        top_n=50,
        limit_allowed=None,
        n_allowed=14855,
        n_answers=2315,
        cursor={"next_pos_i": 100},
        completed=False,
        exit_reason="in_progress",
        heap=[],
        stats_snapshot={},
    )
    assert ckpt.is_compatible(
        wordlist_sha256="sha", backend="cpu_st", geometry="rowmajor",
        top_n=50, limit_allowed=None, n_allowed=14855, n_answers=2315,
    )
    assert not ckpt.is_compatible(
        wordlist_sha256="other", backend="cpu_st", geometry="rowmajor",
        top_n=50, limit_allowed=None, n_allowed=14855, n_answers=2315,
    )
    assert not ckpt.is_compatible(
        wordlist_sha256="sha", backend="cpu_mt", geometry="rowmajor",
        top_n=50, limit_allowed=None, n_allowed=14855, n_answers=2315,
    )


@pytest.fixture
def real_pp():
    repo_root = Path(__file__).resolve().parent.parent
    return preprocess(
        allowed_path=repo_root / "data" / "allowed.txt",
        answers_path=repo_root / "data" / "answers.txt",
    )


def test_solve_writes_summary_and_terminal_snapshot(real_pp, tmp_path):
    runs_root = tmp_path / "runs"
    result = solve_rowmajor_st(
        real_pp, top_n=10, show_progress=False, limit_allowed=200,
        runs_root=runs_root, restart=False,
    )
    key = make_tuple_key(
        wordlist_sha256=real_pp.sha256, backend="cpu_st", geometry="rowmajor",
        top_n=10, limit_allowed=200,
    )
    run_dir = runs_root / key
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "checkpoint.json").exists()
    finals = list(run_dir.glob("checkpoint_final_*.json"))
    assert len(finals) == 1

    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["completed"] is True
    assert summary["exit_reason"] in {"exhausted", "outer_break"}
    assert len(summary["top_k"]) == 10
    assert summary["top_k"][0]["h_ij"] == result.top_k[0].h_ij


def test_rerun_completed_refuses_without_restart(real_pp, tmp_path):
    runs_root = tmp_path / "runs"
    solve_rowmajor_st(
        real_pp, top_n=10, show_progress=False, limit_allowed=200,
        runs_root=runs_root, restart=False,
    )
    with pytest.raises(RuntimeError, match="already completed"):
        solve_rowmajor_st(
            real_pp, top_n=10, show_progress=False, limit_allowed=200,
            runs_root=runs_root, restart=False,
        )


def test_restart_archives_and_starts_fresh(real_pp, tmp_path):
    runs_root = tmp_path / "runs"
    solve_rowmajor_st(
        real_pp, top_n=10, show_progress=False, limit_allowed=200,
        runs_root=runs_root, restart=False,
    )
    result = solve_rowmajor_st(
        real_pp, top_n=10, show_progress=False, limit_allowed=200,
        runs_root=runs_root, restart=True,
    )
    assert result.stats.exit_reason in {"exhausted", "outer_break"}
    archives = list(runs_root.glob("*.archive_*"))
    assert len(archives) == 1


def test_resume_from_partial_checkpoint(real_pp, tmp_path):
    """Hand-craft a partial checkpoint (cursor mid-run with empty heap), resume, expect identical result."""
    n = 200
    runs_root = tmp_path / "runs"
    key = make_tuple_key(
        wordlist_sha256=real_pp.sha256, backend="cpu_st", geometry="rowmajor",
        top_n=10, limit_allowed=n,
    )
    run_dir = runs_root / key
    run_dir.mkdir(parents=True)

    # Forge a checkpoint at pos_i=0 with empty heap → equivalent to a fresh run
    ckpt_data = asdict(Checkpoint(
        schema_version=SCHEMA_VERSION,
        tuple_key=key,
        wordlist_sha256=real_pp.sha256,
        backend="cpu_st",
        geometry="rowmajor",
        top_n=10,
        limit_allowed=n,
        n_allowed=n,
        n_answers=real_pp.n_answers,
        cursor={"next_pos_i": 0},
        completed=False,
        exit_reason="in_progress",
        heap=[],
        stats_snapshot={
            "wall_seconds_at_save": 0.0,
            "cpu_seconds_at_save": 0.0,
        },
    ))
    (run_dir / "checkpoint.json").write_text(json.dumps(ckpt_data))

    resumed = solve_rowmajor_st(
        real_pp, top_n=10, show_progress=False, limit_allowed=n,
        runs_root=runs_root, restart=False,
    )
    fresh = solve_rowmajor_st(
        real_pp, top_n=10, show_progress=False, limit_allowed=n,
        runs_root=None,
    )
    rh = sorted((r.h_ij for r in resumed.top_k), reverse=True)
    fh = sorted((r.h_ij for r in fresh.top_k), reverse=True)
    for r, f in zip(rh, fh, strict=True):
        assert abs(r - f) < 1e-9
