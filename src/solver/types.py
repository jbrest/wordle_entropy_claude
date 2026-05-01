"""Shared dataclasses for solver inputs/outputs."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class PairResult:
    h_ij: float
    i: int                # index into `allowed` (original, not sorted)
    j: int
    h_i: float
    h_j: float
    sorted_pos_i: int     # rank in H1-desc order
    sorted_pos_j: int
    t_inserted: float = 0.0   # seconds since solver start when this entered the heap


@dataclass
class RunStats:
    backend: str = ""
    geometry: str = ""
    n_allowed: int = 0
    n_answers: int = 0
    top_n: int = 0

    pairs_visited: int = 0                  # cheap-test executed
    pairs_h_ij_computed: int = 0            # full H_ij computed (subset of visited)
    pairs_skipped_inner_break: int = 0      # row tail skipped after inner break
    pairs_skipped_outer_break: int = 0      # entire rows skipped after outer break
    pairs_skipped_antidiag_break: int = 0   # diagonals skipped after antidiag global break

    final_floor: float = 0.0
    exit_reason: str = "exhausted"          # "exhausted" | "outer_break" | "antidiag_break"
    wall_seconds: float = 0.0
    cpu_seconds: float = 0.0                # total CPU incl. multiprocessing children (os.times)
    gpu_kernel_seconds: float = 0.0         # cumulative kernel exec time via CUDA events


@dataclass
class SolverEvents:
    floor_lifts: list[dict] = field(default_factory=list)
    row_events: list[dict] = field(default_factory=list)
    diagonal_events: list[dict] = field(default_factory=list)
    chunk_events: list[dict] = field(default_factory=list)
    worker_events: list[dict] = field(default_factory=list)


@dataclass
class SolverResult:
    top_k: list[PairResult]
    stats: RunStats
    events: SolverEvents
