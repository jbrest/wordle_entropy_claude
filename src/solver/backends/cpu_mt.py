"""Multi-thread CPU solver: row-major and antidiag with fork-based worker pool.

Workers inherit the pattern matrix and ancillary arrays via fork (no per-task pickling).
Floor is passed as a snapshot per task; main process re-validates on merge. Out-of-order
completion is reconciled via a done-below cursor (smallest contiguous-completed
position + 1), which is what gets persisted in the checkpoint for clean resume.
"""
from __future__ import annotations

import concurrent.futures
import math
import multiprocessing as mp
import os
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

# Worker-side state, set in main and inherited via fork.
_MATRIX: np.ndarray | None = None
_MATRIX_SCALED: np.ndarray | None = None
_SORTED_IDX: np.ndarray | None = None
_H1_SORTED: np.ndarray | None = None


def _set_worker_globals(
    matrix: np.ndarray,
    matrix_scaled: np.ndarray,
    sorted_idx: np.ndarray,
    h1_sorted: np.ndarray,
) -> None:
    global _MATRIX, _MATRIX_SCALED, _SORTED_IDX, _H1_SORTED
    _MATRIX = matrix
    _MATRIX_SCALED = matrix_scaled
    _SORTED_IDX = sorted_idx
    _H1_SORTED = h1_sorted


def _row_task(pos_i: int, floor_snapshot: float) -> dict:
    """Process one outer row; return candidates + per-row stats. Inner break on snapshot."""
    n = len(_SORTED_IDX)
    h_i = float(_H1_SORTED[pos_i])
    candidates: list[tuple] = []
    pairs_visited = 0
    pairs_computed = 0
    j_break_pos = n
    i_orig = int(_SORTED_IDX[pos_i])
    row_i_scaled = _MATRIX_SCALED[i_orig]
    use_floor = not math.isinf(floor_snapshot)

    for pos_j in range(pos_i + 1, n):
        pairs_visited += 1
        h_j = float(_H1_SORTED[pos_j])
        if use_floor and (h_i + h_j) <= floor_snapshot:
            j_break_pos = pos_j
            break
        j_orig = int(_SORTED_IDX[pos_j])
        h_ij = joint_pair_entropy(row_i_scaled, _MATRIX[j_orig])
        pairs_computed += 1
        candidates.append((h_ij, i_orig, j_orig, pos_i, pos_j))

    return {
        "pos_i": pos_i,
        "h_i": h_i,
        "candidates": candidates,
        "j_break_pos": j_break_pos,
        "pairs_visited": pairs_visited,
        "pairs_computed": pairs_computed,
    }


def _diag_task(k: int, floor_snapshot: float) -> dict:
    """Process one antidiag (k = pos_i + pos_j); returns candidates + per-diag stats."""
    n = len(_SORTED_IDX)
    a_min = max(0, k - (n - 1))
    a_max = (k - 1) // 2
    candidates: list[tuple] = []
    diag_visited = 0
    diag_computed = 0
    max_h_sum_observed = -math.inf
    use_floor = not math.isinf(floor_snapshot)
    for a in range(a_min, a_max + 1):
        b = k - a
        diag_visited += 1
        h_a = float(_H1_SORTED[a])
        h_b = float(_H1_SORTED[b])
        h_sum = h_a + h_b
        if h_sum > max_h_sum_observed:
            max_h_sum_observed = h_sum
        if use_floor and h_sum <= floor_snapshot:
            continue
        i_orig = int(_SORTED_IDX[a])
        j_orig = int(_SORTED_IDX[b])
        h_ij = joint_pair_entropy(_MATRIX_SCALED[i_orig], _MATRIX[j_orig])
        diag_computed += 1
        candidates.append((h_ij, i_orig, j_orig, a, b))
    return {
        "k": k,
        "length": (a_max - a_min + 1) if a_min <= a_max else 0,
        "candidates": candidates,
        "max_h_sum_observed": max_h_sum_observed,
        "pairs_visited": diag_visited,
        "pairs_computed": diag_computed,
    }


def _setup(
    pp: Preprocessed, top_n: int, geometry: str
) -> tuple:
    n = pp.n_allowed
    matrix = np.asarray(pp.patterns)
    matrix_scaled = matrix.astype(np.uint16) * 243
    sorted_idx = pp.sorted_idx[:n]
    h1_sorted = pp.h1[sorted_idx]
    _set_worker_globals(matrix, matrix_scaled, sorted_idx, h1_sorted)
    topk: TopK = TopK(top_n)
    stats = RunStats(
        backend="cpu_mt",
        geometry=geometry,
        n_allowed=n,
        n_answers=pp.n_answers,
        top_n=top_n,
    )
    events = SolverEvents()
    total_pairs = n * (n - 1) // 2
    return n, sorted_idx, h1_sorted, topk, stats, events, total_pairs


def _heap_payload(topk: TopK) -> list:
    return [[quantize(h), tup[0], tup[1], tup[2], tup[3]] for h, tup in topk.items_desc()]


def _build_checkpoint(
    *,
    pp: Preprocessed,
    tuple_key: str,
    geometry: str,
    top_n: int,
    n_allowed: int,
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
        backend="cpu_mt",
        geometry=geometry,
        top_n=top_n,
        limit_allowed=None,
        n_allowed=n_allowed,
        n_answers=pp.n_answers,
        cursor=cursor,
        completed=completed,
        exit_reason=exit_reason,
        heap=_heap_payload(topk),
        stats_snapshot=snap,
    )


def _try_resume(
    runs_root: Path | None,
    restart: bool,
    pp: Preprocessed,
    geometry: str,
    top_n: int,
    n_allowed: int,
) -> tuple[Path | None, str, Checkpoint | None]:
    if runs_root is None:
        return None, "", None
    tuple_key = make_tuple_key(
        wordlist_sha256=pp.sha256,
        backend="cpu_mt",
        geometry=geometry,
        top_n=top_n,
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
            f"Run already completed at {run_dir}. Pass --restart to redo."
        )
    if not ckpt.is_compatible(
        wordlist_sha256=pp.sha256,
        backend="cpu_mt",
        geometry=geometry,
        top_n=top_n,
        limit_allowed=None,
        n_allowed=n_allowed,
        n_answers=pp.n_answers,
    ):
        raise RuntimeError(f"Incompatible checkpoint at {run_dir}. Pass --restart to discard.")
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
    if start_pos_i <= 0:
        return 0
    return start_pos_i * (n - 1) - start_pos_i * (start_pos_i - 1) // 2


def _pairs_done_through_diag_k(next_k: int, n: int) -> int:
    if next_k <= 1:
        return 0
    total = 0
    for k in range(1, next_k):
        a_min = max(0, k - (n - 1))
        a_max = (k - 1) // 2
        if a_min <= a_max:
            total += a_max - a_min + 1
    return total


def _merge_candidates_and_log_lifts(
    candidates: list,
    topk: TopK,
    events: SolverEvents,
    wall_t0: float,
) -> int:
    beats = 0
    for h_ij, i_orig, j_orig, posi, posj in candidates:
        prior = topk.floor
        if topk.offer(h_ij, (i_orig, j_orig, posi, posj)):
            beats += 1
            new_floor = topk.floor
            if new_floor != prior:
                events.floor_lifts.append(
                    {
                        "t": time.time() - wall_t0,
                        "prior_floor": None if math.isinf(prior) else prior,
                        "new_floor": new_floor,
                        "h_ij": h_ij,
                        "i": i_orig,
                        "j": j_orig,
                    }
                )
    return beats


def solve_rowmajor_mt(
    pp: Preprocessed,
    top_n: int = 50,
    show_progress: bool = True,
    runs_root: Path | None = None,
    restart: bool = False,
    workers: int | None = None,
) -> SolverResult:
    """Multi-thread row-major. Outer break is enforced in the main thread post-merge."""
    workers = workers or os.cpu_count() or 1
    n, sorted_idx, h1_sorted, topk, stats, events, total_pairs = _setup(pp, top_n, "rowmajor")

    run_dir, tuple_key, ckpt = _try_resume(runs_root, restart, pp, "rowmajor", top_n, n)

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
        print(
            "\nCtrl-C received; finishing in-flight tasks and saving checkpoint...",
            flush=True,
        )

    old_handler = signal.signal(signal.SIGINT, _sig_handler)
    ctx = mp.get_context("fork")

    try:
        wall_t0 = time.time() - wall_offset
        cpu_t0 = cpu_time_total() - cpu_offset
        bar = tqdm(total=total_pairs, desc="pairs", unit="pair", disable=not show_progress)
        bar.update(_pairs_done_after_pos_i(start_pos_i, n))

        exit_reason = "exhausted"
        completed_set: set[int] = set()
        done_below = start_pos_i
        outer_break_at: int | None = None

        with concurrent.futures.ProcessPoolExecutor(workers, mp_context=ctx) as exe:
            in_flight: dict[concurrent.futures.Future, int] = {}
            pos_i_next = start_pos_i
            target_in_flight = workers * 2

            def _try_submit():
                nonlocal pos_i_next
                if outer_break_at is not None or stop_requested[0]:
                    return
                if pos_i_next >= n - 1:
                    return
                f = exe.submit(_row_task, pos_i_next, topk.floor)
                in_flight[f] = pos_i_next
                pos_i_next += 1

            while len(in_flight) < target_in_flight:
                before = len(in_flight)
                _try_submit()
                if len(in_flight) == before:
                    break

            while in_flight:
                done, _ = concurrent.futures.wait(
                    list(in_flight.keys()),
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for f in done:
                    pos_i = in_flight.pop(f)
                    result = f.result()
                    completed_set.add(pos_i)

                    _merge_candidates_and_log_lifts(result["candidates"], topk, events, wall_t0)
                    stats.pairs_visited += result["pairs_visited"]
                    stats.pairs_h_ij_computed += result["pairs_computed"]
                    inner_skipped = max(0, (n - 1) - result["j_break_pos"])
                    stats.pairs_skipped_inner_break += inner_skipped
                    bar.update(n - 1 - pos_i)
                    events.row_events.append(
                        {
                            "t": time.time() - wall_t0,
                            "pos_i": pos_i,
                            "i": int(sorted_idx[pos_i]),
                            "h_i": result["h_i"],
                            "j_break_pos": result["j_break_pos"],
                            "pairs_visited": result["pairs_visited"],
                            "pairs_h_ij_computed": result["pairs_computed"],
                            "pairs_skipped_inner_break": inner_skipped,
                        }
                    )

                    while done_below in completed_set:
                        completed_set.discard(done_below)
                        done_below += 1

                    if (
                        outer_break_at is None
                        and topk.is_full
                        and done_below + 1 < n
                        and float(h1_sorted[done_below]) + float(h1_sorted[done_below + 1])
                        <= topk.floor
                    ):
                        outer_break_at = done_below

                    bar.set_postfix(
                        make_postfix(
                            stats, topk, wall_t0,
                            extra={"i": done_below, "in_flight": len(in_flight)},
                        ),
                        refresh=False,
                    )
                    if writer is not None:
                        ckpt_now = _build_checkpoint(
                            pp=pp, tuple_key=tuple_key, geometry="rowmajor",
                            top_n=top_n, n_allowed=n,
                            cursor={"next_pos_i": done_below},
                            completed=False, exit_reason="in_progress",
                            topk=topk, stats=stats,
                            wall_at_save=time.time() - wall_t0,
                            cpu_at_save=cpu_time_total() - cpu_t0,
                        )
                        writer.save(ckpt_now, events)

                    _try_submit()

                if stop_requested[0]:
                    break

            if outer_break_at is not None:
                exit_reason = "outer_break"
                pairs_already = stats.pairs_visited
                bulk_skipped = (n * (n - 1) // 2) - pairs_already
                stats.pairs_skipped_outer_break = max(0, bulk_skipped)
                bar.update(max(0, bulk_skipped))
            elif stop_requested[0]:
                exit_reason = "interrupted"

        bar.close()
        stats.final_floor = topk.floor if topk.is_full else 0.0
        stats.exit_reason = exit_reason
        stats.wall_seconds = time.time() - wall_t0
        stats.cpu_seconds = cpu_time_total() - cpu_t0
        top_k = materialize_top_k(topk, h1_sorted)

        if writer is not None:
            next_pos_i = (
                (n - 1)
                if exit_reason in {"exhausted", "outer_break"}
                else done_below
            )
            ckpt_final = _build_checkpoint(
                pp=pp, tuple_key=tuple_key, geometry="rowmajor",
                top_n=top_n, n_allowed=n,
                cursor={"next_pos_i": next_pos_i},
                completed=(exit_reason != "interrupted"),
                exit_reason=exit_reason,
                topk=topk, stats=stats,
                wall_at_save=stats.wall_seconds,
                cpu_at_save=stats.cpu_seconds,
            )
            writer.finalize(ckpt_final, events, [asdict(r) for r in top_k])

        return SolverResult(top_k=top_k, stats=stats, events=events)
    finally:
        signal.signal(signal.SIGINT, old_handler)


def solve_antidiag_mt(
    pp: Preprocessed,
    top_n: int = 50,
    show_progress: bool = True,
    runs_root: Path | None = None,
    restart: bool = False,
    workers: int | None = None,
) -> SolverResult:
    """Multi-thread antidiag. Global break enforced in main: stop dispatching when M(k) ≤ floor."""
    workers = workers or os.cpu_count() or 1
    n, sorted_idx, h1_sorted, topk, stats, events, total_pairs = _setup(pp, top_n, "antidiag")

    run_dir, tuple_key, ckpt = _try_resume(runs_root, restart, pp, "antidiag", top_n, n)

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
        print(
            "\nCtrl-C received; finishing in-flight tasks and saving checkpoint...",
            flush=True,
        )

    old_handler = signal.signal(signal.SIGINT, _sig_handler)
    ctx = mp.get_context("fork")

    try:
        wall_t0 = time.time() - wall_offset
        cpu_t0 = cpu_time_total() - cpu_offset
        bar = tqdm(total=total_pairs, desc="pairs", unit="pair", disable=not show_progress)
        bar.update(_pairs_done_through_diag_k(start_k, n))

        exit_reason = "exhausted"
        completed_set: set[int] = set()
        done_below = start_k
        antidiag_break_at: int | None = None

        with concurrent.futures.ProcessPoolExecutor(workers, mp_context=ctx) as exe:
            in_flight: dict[concurrent.futures.Future, int] = {}
            k_next = start_k
            target_in_flight = workers * 2

            def _try_submit():
                nonlocal k_next
                if antidiag_break_at is not None or stop_requested[0]:
                    return
                while k_next < 2 * n - 2:
                    a_min = max(0, k_next - (n - 1))
                    a_max = (k_next - 1) // 2
                    if a_min > a_max:
                        k_next += 1
                        continue
                    f = exe.submit(_diag_task, k_next, topk.floor)
                    in_flight[f] = k_next
                    k_next += 1
                    return

            while len(in_flight) < target_in_flight:
                before = len(in_flight)
                _try_submit()
                if len(in_flight) == before:
                    break

            while in_flight:
                done, _ = concurrent.futures.wait(
                    list(in_flight.keys()),
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for f in done:
                    k = in_flight.pop(f)
                    result = f.result()
                    completed_set.add(k)

                    _merge_candidates_and_log_lifts(result["candidates"], topk, events, wall_t0)
                    stats.pairs_visited += result["pairs_visited"]
                    stats.pairs_h_ij_computed += result["pairs_computed"]
                    bar.update(result["length"])
                    events.diagonal_events.append(
                        {
                            "t": time.time() - wall_t0,
                            "k": k,
                            "length": result["length"],
                            "max_h_sum_observed": result["max_h_sum_observed"],
                            "pairs_visited": result["pairs_visited"],
                            "pairs_h_ij_computed": result["pairs_computed"],
                        }
                    )

                    while done_below in completed_set:
                        completed_set.discard(done_below)
                        done_below += 1

                    if (
                        antidiag_break_at is None
                        and topk.is_full
                        and result["max_h_sum_observed"] <= topk.floor
                    ):
                        antidiag_break_at = k

                    bar.set_postfix(
                        make_postfix(
                            stats, topk, wall_t0,
                            extra={"k": done_below, "in_flight": len(in_flight)},
                        ),
                        refresh=False,
                    )
                    if writer is not None:
                        ckpt_now = _build_checkpoint(
                            pp=pp, tuple_key=tuple_key, geometry="antidiag",
                            top_n=top_n, n_allowed=n,
                            cursor={"next_k": done_below},
                            completed=False, exit_reason="in_progress",
                            topk=topk, stats=stats,
                            wall_at_save=time.time() - wall_t0,
                            cpu_at_save=cpu_time_total() - cpu_t0,
                        )
                        writer.save(ckpt_now, events)

                    _try_submit()

                if stop_requested[0]:
                    break

            if antidiag_break_at is not None:
                exit_reason = "antidiag_break"
                bulk_skipped = (n * (n - 1) // 2) - stats.pairs_visited
                stats.pairs_skipped_antidiag_break = max(0, bulk_skipped)
                bar.update(max(0, bulk_skipped))
            elif stop_requested[0]:
                exit_reason = "interrupted"

        bar.close()
        stats.final_floor = topk.floor if topk.is_full else 0.0
        stats.exit_reason = exit_reason
        stats.wall_seconds = time.time() - wall_t0
        stats.cpu_seconds = cpu_time_total() - cpu_t0
        top_k = materialize_top_k(topk, h1_sorted)

        if writer is not None:
            next_k = (
                (2 * n - 2)
                if exit_reason in {"exhausted", "antidiag_break"}
                else done_below
            )
            ckpt_final = _build_checkpoint(
                pp=pp, tuple_key=tuple_key, geometry="antidiag",
                top_n=top_n, n_allowed=n,
                cursor={"next_k": next_k},
                completed=(exit_reason != "interrupted"),
                exit_reason=exit_reason,
                topk=topk, stats=stats,
                wall_at_save=stats.wall_seconds,
                cpu_at_save=stats.cpu_seconds,
            )
            writer.finalize(ckpt_final, events, [asdict(r) for r in top_k])

        return SolverResult(top_k=top_k, stats=stats, events=events)
    finally:
        signal.signal(signal.SIGINT, old_handler)
