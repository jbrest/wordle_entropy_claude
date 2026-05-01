"""Shared solver runtime helpers: live-diagnostics postfix + top-K materialization."""
from __future__ import annotations

import os
import time

import numpy as np

from src.solver.topk import TopK
from src.solver.types import PairResult, RunStats


def cpu_time_total() -> float:
    """Total CPU time (user + system) consumed by this process and all reaped children.

    Includes multiprocessing pool workers automatically once they exit. For pure-ST
    runs this is essentially time.process_time(); for MT it picks up children. GPU
    kernel time is measured separately via CUDA events (RunStats.gpu_kernel_seconds).
    """
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


def make_postfix(
    stats: RunStats,
    topk: TopK,
    t0: float,
    extra: dict | None = None,
) -> dict:
    """Build a tqdm postfix dict. Position-cursor extras come first so they survive
    terminal-width truncation."""
    elapsed = max(time.time() - t0, 1e-9)
    skipped_total = (
        stats.pairs_skipped_inner_break
        + stats.pairs_skipped_outer_break
        + stats.pairs_skipped_antidiag_break
    )
    visited_or_skipped = stats.pairs_visited + skipped_total
    out: dict[str, str] = {}
    if extra:
        out.update({k: str(v) for k, v in extra.items()})
    out["floor"] = f"{topk.floor:.4f}" if topk.is_full else "—"
    out["fill"] = f"{len(topk)}/{topk.k}"
    out["h_ij/s"] = f"{stats.pairs_h_ij_computed / elapsed / 1000:.1f}k"
    if visited_or_skipped > 0:
        out["skip%"] = f"{100 * skipped_total / visited_or_skipped:.1f}"
    return out


def materialize_top_k(topk: TopK, h1_sorted: np.ndarray) -> list[PairResult]:
    """Convert opaque (i, j, pos_i, pos_j) tuples in TopK into ranked PairResults."""
    return [
        PairResult(
            h_ij=h_ij,
            i=tup[0],
            j=tup[1],
            h_i=float(h1_sorted[tup[2]]),
            h_j=float(h1_sorted[tup[3]]),
            sorted_pos_i=tup[2],
            sorted_pos_j=tup[3],
        )
        for h_ij, tup in topk.items_desc()
    ]
