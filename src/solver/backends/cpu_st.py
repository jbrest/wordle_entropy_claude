"""Single-thread CPU solver: row-major and antidiag geometries with checkpoint/resume."""
from __future__ import annotations

import math
import signal
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.preprocess import Preprocessed
from src.solver.checkpoint import (
    SCHEMA_VERSION,
    Checkpoint,
    CheckpointWriter,
    archive_run_dir,
    load_checkpoint,
    make_tuple_key,
    quantize,
    restore_topk_from_heap,
)
from src.solver.h_ij import joint_pair_entropy
from src.solver.runtime import cpu_time_total, make_postfix, materialize_top_k
from src.solver.topk import TopK
from src.solver.types import RunStats, SolverEvents, SolverResult


def _setup(
    pp: Preprocessed, top_n: int, geometry: str, limit_allowed: int | None
) -> tuple:
    n_full = pp.n_allowed
    n = n_full if limit_allowed is None else min(limit_allowed, n_full)
    matrix = np.asarray(pp.patterns)
    matrix_scaled = matrix.astype(np.uint16) * 243
    sorted_idx = pp.sorted_idx[:n]
    h1_sorted = pp.h1[sorted_idx]
    topk: TopK = TopK(top_n)
    stats = RunStats(
        backend="cpu_st",
        geometry=geometry,
        n_allowed=n,
        n_answers=pp.n_answers,
        top_n=top_n,
    )
    events = SolverEvents()
    total_pairs = n * (n - 1) // 2
    return n, matrix, matrix_scaled, sorted_idx, h1_sorted, topk, stats, events, total_pairs


def _heap_payload(topk: TopK) -> list:
    return [[quantize(h), tup[0], tup[1], tup[2], tup[3]] for h, tup in topk.items_desc()]


def _build_checkpoint(
    *,
    pp: Preprocessed,
    tuple_key: str,
    geometry: str,
    top_n: int,
    limit_allowed: int | None,
    n_allowed_used: int,
    cursor: dict,
    completed: bool,
    exit_reason: str,
    topk: TopK,
    stats: RunStats,
    wall_at_save: float,
    cpu_at_save: float,
) -> Checkpoint:
    snap = asdict(stats) | {
        "wall_seconds_at_save": wall_at_save,
        "cpu_seconds_at_save": cpu_at_save,
    }
    return Checkpoint(
        schema_version=SCHEMA_VERSION,
        tuple_key=tuple_key,
        wordlist_sha256=pp.sha256,
        backend="cpu_st",
        geometry=geometry,
        top_n=top_n,
        limit_allowed=limit_allowed,
        n_allowed=n_allowed_used,
        n_answers=pp.n_answers,
        cursor=cursor,
        completed=completed,
        exit_reason=exit_reason,
        heap=_heap_payload(topk),
        stats_snapshot=snap,
    )


def _try_resume(
    *,
    runs_root: Path | None,
    restart: bool,
    pp: Preprocessed,
    geometry: str,
    top_n: int,
    limit_allowed: int | None,
    n_allowed_used: int,
) -> tuple[Path | None, str, Checkpoint | None]:
    if runs_root is None:
        return None, "", None
    tuple_key = make_tuple_key(
        wordlist_sha256=pp.sha256,
        backend="cpu_st",
        geometry=geometry,
        top_n=top_n,
        limit_allowed=limit_allowed,
    )
    run_dir = runs_root / tuple_key
    if restart and run_dir.exists():
        archived = archive_run_dir(run_dir)
        print(f"Archived prior run dir to: {archived}")
    if restart:
        return run_dir, tuple_key, None
    ckpt = load_checkpoint(run_dir)
    if ckpt is None:
        return run_dir, tuple_key, None
    if ckpt.completed:
        raise RuntimeError(
            f"Run already completed at {run_dir}. Pass --restart to redo, "
            f"or inspect {run_dir / 'summary.json'}."
        )
    if not ckpt.is_compatible(
        wordlist_sha256=pp.sha256,
        backend="cpu_st",
        geometry=geometry,
        top_n=top_n,
        limit_allowed=limit_allowed,
        n_allowed=n_allowed_used,
        n_answers=pp.n_answers,
    ):
        raise RuntimeError(
            f"Incompatible checkpoint at {run_dir}. Pass --restart to discard."
        )
    return run_dir, tuple_key, ckpt


def _restore_stats(stats: RunStats, snap: dict) -> tuple[float, float]:
    for fname in (
        "pairs_visited",
        "pairs_h_ij_computed",
        "pairs_skipped_inner_break",
        "pairs_skipped_outer_break",
        "pairs_skipped_antidiag_break",
        "final_floor",
    ):
        if fname in snap:
            setattr(stats, fname, snap[fname])
    return float(snap.get("wall_seconds_at_save", 0.0)), float(snap.get("cpu_seconds_at_save", 0.0))


def _pairs_done_after_pos_i(start_pos_i: int, n: int) -> int:
    """Total pairs visited+skipped through completion of row indices [0, start_pos_i)."""
    if start_pos_i <= 0:
        return 0
    return start_pos_i * (n - 1) - start_pos_i * (start_pos_i - 1) // 2


def _pairs_done_through_diag_k(next_k: int, n: int) -> int:
    """Total pairs in diagonals k' < next_k."""
    if next_k <= 1:
        return 0
    total = 0
    for k in range(1, next_k):
        a_min = max(0, k - (n - 1))
        a_max = (k - 1) // 2
        if a_min <= a_max:
            total += a_max - a_min + 1
    return total


def solve_rowmajor_st(
    pp: Preprocessed,
    top_n: int = 50,
    show_progress: bool = True,
    limit_allowed: int | None = None,
    runs_root: Path | None = None,
    restart: bool = False,
) -> SolverResult:
    """Row-major ST. If runs_root is set, supports checkpoint/resume + Ctrl-C graceful pause."""
    n, matrix, matrix_scaled, sorted_idx, h1_sorted, topk, stats, events, total_pairs = _setup(
        pp, top_n, "rowmajor", limit_allowed
    )

    run_dir, tuple_key, ckpt = _try_resume(
        runs_root=runs_root,
        restart=restart,
        pp=pp,
        geometry="rowmajor",
        top_n=top_n,
        limit_allowed=limit_allowed,
        n_allowed_used=n,
    )

    start_pos_i = 0
    wall_offset = 0.0
    cpu_offset = 0.0
    if ckpt is not None:
        topk = restore_topk_from_heap(top_n, ckpt.heap)
        wall_offset, cpu_offset = _restore_stats(stats, ckpt.stats_snapshot)
        start_pos_i = int(ckpt.cursor.get("next_pos_i", 0))
        print(
            f"Resumed: pos_i={start_pos_i}/{n - 1}, fill={len(topk)}/{top_n}, "
            f"floor={topk.floor:.4f}, wall_already={wall_offset:.1f}s"
        )

    writer = CheckpointWriter(run_dir, tuple_key) if run_dir is not None else None

    stop_requested = [False]
    def _sig_handler(_sig, _frame):
        stop_requested[0] = True
        print("\nCtrl-C received; finishing current row and saving checkpoint...", flush=True)
    old_handler = signal.signal(signal.SIGINT, _sig_handler)

    try:
        wall_t0 = time.time() - wall_offset
        cpu_t0 = cpu_time_total() - cpu_offset
        bar = tqdm(total=total_pairs, desc="pairs", unit="pair", disable=not show_progress)
        bar.update(_pairs_done_after_pos_i(start_pos_i, n))

        exit_reason = "exhausted"
        last_pos_i = start_pos_i

        for pos_i in range(start_pos_i, n - 1):
            last_pos_i = pos_i
            i_orig = int(sorted_idx[pos_i])
            h_i = float(h1_sorted[pos_i])

            if topk.is_full:
                next_h_j = float(h1_sorted[pos_i + 1])
                if h_i + next_h_j <= topk.floor:
                    exit_reason = "outer_break"
                    pairs_skipped = (n - 1 - pos_i) * (n - pos_i) // 2
                    stats.pairs_skipped_outer_break += pairs_skipped
                    bar.update(pairs_skipped)
                    break

            row_i_scaled = matrix_scaled[i_orig]
            row_pairs_visited = 0
            row_pairs_computed = 0
            row_pairs_beat = 0
            j_break_pos = n

            for pos_j in range(pos_i + 1, n):
                row_pairs_visited += 1
                h_j = float(h1_sorted[pos_j])

                if topk.is_full and (h_i + h_j) <= topk.floor:
                    inner_skipped = n - pos_j - 1
                    stats.pairs_skipped_inner_break += inner_skipped
                    j_break_pos = pos_j
                    bar.update(1 + inner_skipped)
                    break

                j_orig = int(sorted_idx[pos_j])
                h_ij = joint_pair_entropy(row_i_scaled, matrix[j_orig])
                row_pairs_computed += 1

                prior_floor = topk.floor
                if topk.offer(h_ij, (i_orig, j_orig, pos_i, pos_j)):
                    row_pairs_beat += 1
                    new_floor = topk.floor
                    if new_floor != prior_floor:
                        events.floor_lifts.append(
                            {
                                "t": time.time() - wall_t0,
                                "prior_floor": None if math.isinf(prior_floor) else prior_floor,
                                "new_floor": new_floor,
                                "h_ij": h_ij,
                                "i": i_orig,
                                "j": j_orig,
                            }
                        )
                bar.update(1)

            stats.pairs_visited += row_pairs_visited
            stats.pairs_h_ij_computed += row_pairs_computed
            events.row_events.append(
                {
                    "t": time.time() - wall_t0,
                    "pos_i": pos_i,
                    "i": i_orig,
                    "h_i": h_i,
                    "j_break_pos": j_break_pos,
                    "pairs_visited": row_pairs_visited,
                    "pairs_h_ij_computed": row_pairs_computed,
                    "pairs_beat_floor": row_pairs_beat,
                }
            )
            bar.set_postfix(make_postfix(stats, topk, wall_t0, extra={"i": pos_i}), refresh=False)

            if writer is not None:
                ckpt_now = _build_checkpoint(
                    pp=pp,
                    tuple_key=tuple_key,
                    geometry="rowmajor",
                    top_n=top_n,
                    limit_allowed=limit_allowed,
                    n_allowed_used=n,
                    cursor={"next_pos_i": pos_i + 1},
                    completed=False,
                    exit_reason="in_progress",
                    topk=topk,
                    stats=stats,
                    wall_at_save=time.time() - wall_t0,
                    cpu_at_save=cpu_time_total() - cpu_t0,
                )
                writer.save(ckpt_now, events)

            if stop_requested[0]:
                exit_reason = "interrupted"
                break

        bar.close()
        stats.final_floor = topk.floor if topk.is_full else 0.0
        stats.exit_reason = exit_reason
        stats.wall_seconds = time.time() - wall_t0
        stats.cpu_seconds = cpu_time_total() - cpu_t0

        top_k = materialize_top_k(topk, h1_sorted)

        if writer is not None:
            next_pos_i = (n - 1) if exit_reason in {"exhausted", "outer_break"} else last_pos_i + 1
            ckpt_final = _build_checkpoint(
                pp=pp,
                tuple_key=tuple_key,
                geometry="rowmajor",
                top_n=top_n,
                limit_allowed=limit_allowed,
                n_allowed_used=n,
                cursor={"next_pos_i": next_pos_i},
                completed=(exit_reason != "interrupted"),
                exit_reason=exit_reason,
                topk=topk,
                stats=stats,
                wall_at_save=stats.wall_seconds,
                cpu_at_save=stats.cpu_seconds,
            )
            writer.finalize(ckpt_final, events, [asdict(r) for r in top_k])

        return SolverResult(top_k=top_k, stats=stats, events=events)
    finally:
        signal.signal(signal.SIGINT, old_handler)


def solve_antidiag_st(
    pp: Preprocessed,
    top_n: int = 50,
    show_progress: bool = True,
    limit_allowed: int | None = None,
    runs_root: Path | None = None,
    restart: bool = False,
) -> SolverResult:
    """Antidiag ST. Same checkpoint contract as row-major; cursor stores next_k."""
    n, matrix, matrix_scaled, sorted_idx, h1_sorted, topk, stats, events, total_pairs = _setup(
        pp, top_n, "antidiag", limit_allowed
    )

    run_dir, tuple_key, ckpt = _try_resume(
        runs_root=runs_root,
        restart=restart,
        pp=pp,
        geometry="antidiag",
        top_n=top_n,
        limit_allowed=limit_allowed,
        n_allowed_used=n,
    )

    start_k = 1
    wall_offset = 0.0
    cpu_offset = 0.0
    if ckpt is not None:
        topk = restore_topk_from_heap(top_n, ckpt.heap)
        wall_offset, cpu_offset = _restore_stats(stats, ckpt.stats_snapshot)
        start_k = int(ckpt.cursor.get("next_k", 1))
        print(
            f"Resumed: k={start_k}/{2 * n - 3}, fill={len(topk)}/{top_n}, "
            f"floor={topk.floor:.4f}, wall_already={wall_offset:.1f}s"
        )

    writer = CheckpointWriter(run_dir, tuple_key) if run_dir is not None else None

    stop_requested = [False]
    def _sig_handler(_sig, _frame):
        stop_requested[0] = True
        print("\nCtrl-C received; finishing current diagonal and saving checkpoint...", flush=True)
    old_handler = signal.signal(signal.SIGINT, _sig_handler)

    try:
        wall_t0 = time.time() - wall_offset
        cpu_t0 = cpu_time_total() - cpu_offset
        bar = tqdm(total=total_pairs, desc="pairs", unit="pair", disable=not show_progress)
        bar.update(_pairs_done_through_diag_k(start_k, n))

        exit_reason = "exhausted"
        last_k = start_k

        for k in range(start_k, 2 * n - 2):
            last_k = k
            a_min = max(0, k - (n - 1))
            a_max = (k - 1) // 2
            if a_min > a_max:
                continue

            diag_visited = 0
            diag_computed = 0
            diag_beat = 0
            max_h_sum_observed = -math.inf

            for a in range(a_min, a_max + 1):
                b = k - a
                diag_visited += 1
                h_a = float(h1_sorted[a])
                h_b = float(h1_sorted[b])
                h_sum = h_a + h_b
                if h_sum > max_h_sum_observed:
                    max_h_sum_observed = h_sum

                if topk.is_full and h_sum <= topk.floor:
                    bar.update(1)
                    continue

                i_orig = int(sorted_idx[a])
                j_orig = int(sorted_idx[b])
                h_ij = joint_pair_entropy(matrix_scaled[i_orig], matrix[j_orig])
                diag_computed += 1

                prior_floor = topk.floor
                if topk.offer(h_ij, (i_orig, j_orig, a, b)):
                    diag_beat += 1
                    new_floor = topk.floor
                    if new_floor != prior_floor:
                        events.floor_lifts.append(
                            {
                                "t": time.time() - wall_t0,
                                "prior_floor": None if math.isinf(prior_floor) else prior_floor,
                                "new_floor": new_floor,
                                "h_ij": h_ij,
                                "i": i_orig,
                                "j": j_orig,
                            }
                        )
                bar.update(1)

            diag_length = a_max - a_min + 1
            stats.pairs_visited += diag_visited
            stats.pairs_h_ij_computed += diag_computed
            events.diagonal_events.append(
                {
                    "t": time.time() - wall_t0,
                    "k": k,
                    "length": diag_length,
                    "max_h_sum_observed": max_h_sum_observed,
                    "pairs_visited": diag_visited,
                    "pairs_h_ij_computed": diag_computed,
                    "pairs_beat_floor": diag_beat,
                }
            )
            bar.set_postfix(
                make_postfix(
                    stats, topk, wall_t0,
                    extra={"k": k, "M(k)": f"{max_h_sum_observed:.3f}"},
                ),
                refresh=False,
            )

            if writer is not None:
                ckpt_now = _build_checkpoint(
                    pp=pp,
                    tuple_key=tuple_key,
                    geometry="antidiag",
                    top_n=top_n,
                    limit_allowed=limit_allowed,
                    n_allowed_used=n,
                    cursor={"next_k": k + 1},
                    completed=False,
                    exit_reason="in_progress",
                    topk=topk,
                    stats=stats,
                    wall_at_save=time.time() - wall_t0,
                    cpu_at_save=cpu_time_total() - cpu_t0,
                )
                writer.save(ckpt_now, events)

            if topk.is_full and max_h_sum_observed <= topk.floor:
                exit_reason = "antidiag_break"
                pairs_skipped = total_pairs - stats.pairs_visited - sum(
                    max(0, ((kk - 1) // 2) - max(0, kk - (n - 1)) + 1)
                    for kk in range(1, start_k)
                )
                stats.pairs_skipped_antidiag_break = max(0, pairs_skipped)
                bar.update(pairs_skipped)
                break

            if stop_requested[0]:
                exit_reason = "interrupted"
                break

        bar.close()
        stats.final_floor = topk.floor if topk.is_full else 0.0
        stats.exit_reason = exit_reason
        stats.wall_seconds = time.time() - wall_t0
        stats.cpu_seconds = cpu_time_total() - cpu_t0

        top_k = materialize_top_k(topk, h1_sorted)

        if writer is not None:
            next_k = (2 * n - 2) if exit_reason in {"exhausted", "antidiag_break"} else last_k + 1
            ckpt_final = _build_checkpoint(
                pp=pp,
                tuple_key=tuple_key,
                geometry="antidiag",
                top_n=top_n,
                limit_allowed=limit_allowed,
                n_allowed_used=n,
                cursor={"next_k": next_k},
                completed=(exit_reason != "interrupted"),
                exit_reason=exit_reason,
                topk=topk,
                stats=stats,
                wall_at_save=stats.wall_seconds,
                cpu_at_save=stats.cpu_seconds,
            )
            writer.finalize(ckpt_final, events, [asdict(r) for r in top_k])

        return SolverResult(top_k=top_k, stats=stats, events=events)
    finally:
        signal.signal(signal.SIGINT, old_handler)
