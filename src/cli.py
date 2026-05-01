"""Top-level CLI dispatcher."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from src.preprocess import DEFAULT_ALLOWED, DEFAULT_ANSWERS, preprocess
from src.solver.types import PairResult, RunStats, SolverEvents, SolverResult

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"


def cmd_preprocess(args: argparse.Namespace) -> int:
    t0 = time.time()
    pp = preprocess(allowed_path=args.allowed, answers_path=args.answers)
    elapsed = time.time() - t0

    print(f"sha256:         {pp.sha256}")
    print(f"n_allowed:      {pp.n_allowed:,}")
    print(f"n_answers:      {pp.n_answers:,}")
    print(f"patterns shape: {pp.patterns.shape} dtype={pp.patterns.dtype}")
    print(
        f"h1: max={pp.h1.max():.4f} ({pp.allowed[int(pp.sorted_idx[0])]}) | "
        f"min={pp.h1.min():.4f} ({pp.allowed[int(pp.sorted_idx[-1])]})"
    )
    print(f"cache_hit:      {pp.cache_hit}")
    print(f"elapsed:        {elapsed:.2f}s")
    return 0


def _print_result(result: SolverResult, allowed: list[str], answers_set: set[str]) -> None:
    s = result.stats
    print()
    print(f"backend:                 {s.backend}")
    print(f"geometry:                {s.geometry}")
    print(f"n_allowed (used):        {s.n_allowed:,}")
    print(f"top_n:                   {s.top_n}")
    print(f"final_floor:             {s.final_floor:.4f}")
    print(f"exit_reason:             {s.exit_reason}")
    print(f"pairs_visited:           {s.pairs_visited:,}")
    print(f"pairs_h_ij_computed:     {s.pairs_h_ij_computed:,}")
    print(f"pairs_skipped_inner:     {s.pairs_skipped_inner_break:,}")
    print(f"pairs_skipped_outer:     {s.pairs_skipped_outer_break:,}")
    print(f"pairs_skipped_antidiag:  {s.pairs_skipped_antidiag_break:,}")
    print(f"wall_seconds:            {s.wall_seconds:.2f}")
    print(f"cpu_seconds:             {s.cpu_seconds:.2f}    (sum across processes)")
    print(f"gpu_kernel_seconds:      {s.gpu_kernel_seconds:.2f}    (cuda-event measured)")
    if s.pairs_h_ij_computed:
        print(f"throughput (h_ij/s):     {s.pairs_h_ij_computed / max(s.wall_seconds, 1e-9):,.0f}")
    print()
    n_show = min(len(result.top_k), 50)
    print(f"Top {n_show} pairs:  ([+-] = is guess in answers? guess1 then guess2)")
    for rank, r in enumerate(result.top_k[:n_show], start=1):
        w_i = allowed[r.i]
        w_j = allowed[r.j]
        flag = ("+" if w_i in answers_set else "-") + ("+" if w_j in answers_set else "-")
        print(
            f"  {rank:>2}.  {r.h_ij:.4f}  {w_i} + {w_j} [{flag}]   "
            f"pos=({r.sorted_pos_i:>5},{r.sorted_pos_j:>5})  "
            f"h1=({r.h_i:.4f},{r.h_j:.4f})"
        )


def cmd_show(args: argparse.Namespace) -> int:
    pp = preprocess(allowed_path=args.allowed, answers_path=args.answers)
    from src.solver.checkpoint import make_tuple_key
    key = make_tuple_key(
        wordlist_sha256=pp.sha256, backend=args.backend, geometry=args.geometry,
        top_n=args.top_n,
    )
    run_dir = RUNS_DIR / key
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        print(f"No summary.json at {run_dir}. Has the run completed?", file=sys.stderr)
        return 1

    summary = json.loads(summary_path.read_text())
    stats_fields = RunStats.__dataclass_fields__
    stats = RunStats(**{k: v for k, v in summary["stats"].items() if k in stats_fields})
    top_k = [PairResult(**r) for r in summary["top_k"]]
    result = SolverResult(top_k=top_k, stats=stats, events=SolverEvents())

    print(f"showing: {run_dir}")
    print(f"completed: {summary['completed']}, exit_reason: {summary['exit_reason']}")
    _print_result(result, pp.allowed, set(pp.answers))
    return 0


def cmd_solve(args: argparse.Namespace) -> int:
    pp = preprocess(allowed_path=args.allowed, answers_path=args.answers)
    print(f"loaded preprocessed (cache_hit={pp.cache_hit}); n_allowed={pp.n_allowed:,}")

    backend, geometry = args.backend, args.geometry
    runs_root = None if args.no_save else RUNS_DIR

    common_kwargs = dict(
        top_n=args.top_n,
        show_progress=not args.no_progress,
        runs_root=runs_root,
        restart=args.restart,
    )
    if backend == "cpu_st" and geometry == "rowmajor":
        from src.solver.backends.cpu_st import solve_rowmajor_st
        result = solve_rowmajor_st(pp, **common_kwargs)
    elif backend == "cpu_st" and geometry == "antidiag":
        from src.solver.backends.cpu_st import solve_antidiag_st
        result = solve_antidiag_st(pp, **common_kwargs)
    elif backend == "cpu_mt" and geometry == "rowmajor":
        from src.solver.backends.cpu_mt import solve_rowmajor_mt
        result = solve_rowmajor_mt(pp, workers=args.workers, **common_kwargs)
    elif backend == "cpu_mt" and geometry == "antidiag":
        from src.solver.backends.cpu_mt import solve_antidiag_mt
        result = solve_antidiag_mt(pp, workers=args.workers, **common_kwargs)
    else:
        raise NotImplementedError(f"backend={backend} geometry={geometry} not yet implemented")

    _print_result(result, pp.allowed, set(pp.answers))
    if runs_root is not None:
        from src.solver.checkpoint import make_tuple_key
        key = make_tuple_key(
            wordlist_sha256=pp.sha256, backend=backend, geometry=geometry, top_n=args.top_n,
        )
        print(f"run dir: {runs_root / key}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wordle_entropy", description="Unified Wordle entropy CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pp = sub.add_parser(
        "preprocess",
        help="Build (or load cached) pattern matrix, H1, sorted indices.",
    )
    pp.add_argument("--allowed", type=Path, default=DEFAULT_ALLOWED)
    pp.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
    pp.set_defaults(func=cmd_preprocess)

    sv = sub.add_parser("solve", help="Run a 2-guess pair search.")
    sv.add_argument("--allowed", type=Path, default=DEFAULT_ALLOWED)
    sv.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
    sv.add_argument("--backend", choices=["cpu_st", "cpu_mt", "gpu"], default="cpu_st")
    sv.add_argument("--geometry", choices=["rowmajor", "antidiag"], default="rowmajor")
    sv.add_argument("--top-n", type=int, default=50)
    sv.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker count for cpu_mt backend (default: os.cpu_count()).",
    )
    sv.add_argument("--no-progress", action="store_true")
    sv.add_argument(
        "--no-save",
        action="store_true",
        help="Skip checkpoint/output dir entirely; results returned in-memory only.",
    )
    sv.add_argument(
        "--restart",
        action="store_true",
        help="Discard existing checkpoint for this parameter tuple and start fresh.",
    )
    sv.set_defaults(func=cmd_solve)

    sh = sub.add_parser("show", help="Pretty-print a completed run's summary (with words).")
    sh.add_argument("--allowed", type=Path, default=DEFAULT_ALLOWED)
    sh.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
    sh.add_argument("--backend", choices=["cpu_st", "cpu_mt", "gpu"], default="cpu_st")
    sh.add_argument("--geometry", choices=["rowmajor", "antidiag"], default="rowmajor")
    sh.add_argument("--top-n", type=int, default=50)
    sh.set_defaults(func=cmd_show)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
