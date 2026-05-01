"""Checkpoint, resume, and per-run output management.

A run is identified by a parameter tuple: (wordlist sha256, backend, geometry, top_n,
limit_allowed). The tuple key names a directory under `runs/` containing:

    checkpoint.json              # latest snapshot, atomically replaced
    floor_lifts.jsonl            # appended live; never rewound
    row_events.jsonl             # rowmajor only
    diagonal_events.jsonl        # antidiag only
    summary.json                 # written at completion (or interruption)
    checkpoint_final_<ts>.json   # immutable terminal snapshot on completion

Atomic write: temp file + fsync + os.replace. Resume reads checkpoint.json on start.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.solver.topk import TopK
from src.solver.types import SolverEvents

SCHEMA_VERSION = 1
H_QUANT = 1_000_000


def quantize(h: float) -> int:
    return int(round(h * H_QUANT))


def dequantize(q: int) -> float:
    return q / H_QUANT


def atomic_write_json(path: Path, obj: dict) -> None:
    """Write JSON atomically: temp file in same dir, fsync, then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path: Path, records: list[dict]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())


def make_tuple_key(
    *,
    wordlist_sha256: str,
    backend: str,
    geometry: str,
    top_n: int,
    limit_allowed: int | None = None,
) -> str:
    base = f"{wordlist_sha256[:8]}_{backend}_{geometry}_top{top_n}"
    if limit_allowed is not None:
        base += f"_n{limit_allowed}"
    return base


@dataclass
class Checkpoint:
    schema_version: int
    tuple_key: str
    wordlist_sha256: str
    backend: str
    geometry: str
    top_n: int
    limit_allowed: int | None
    n_allowed: int
    n_answers: int

    cursor: dict
    completed: bool
    exit_reason: str

    heap: list                  # [[h_ij_q, i, j, pos_i, pos_j], ...]
    stats_snapshot: dict        # asdict(RunStats) ∪ {wall_seconds_at_save, cpu_seconds_at_save}

    def is_compatible(
        self,
        *,
        wordlist_sha256: str,
        backend: str,
        geometry: str,
        top_n: int,
        limit_allowed: int | None,
        n_allowed: int,
        n_answers: int,
    ) -> bool:
        return (
            self.schema_version == SCHEMA_VERSION
            and self.wordlist_sha256 == wordlist_sha256
            and self.backend == backend
            and self.geometry == geometry
            and self.top_n == top_n
            and self.limit_allowed == limit_allowed
            and self.n_allowed == n_allowed
            and self.n_answers == n_answers
        )


def restore_topk_from_heap(top_n: int, heap: list) -> TopK:
    topk: TopK = TopK(top_n)
    for h_q, i, j, pos_i, pos_j in heap:
        topk.offer(dequantize(h_q), (int(i), int(j), int(pos_i), int(pos_j)))
    return topk


def load_checkpoint(run_dir: Path) -> Checkpoint | None:
    path = run_dir / "checkpoint.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        return Checkpoint(**data)
    except (json.JSONDecodeError, TypeError, KeyError):
        return None


def archive_run_dir(run_dir: Path) -> Path:
    """Move existing run dir to <name>.archive_<ts>/. Used when --restart is requested."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    archived = run_dir.with_name(f"{run_dir.name}.archive_{ts}")
    run_dir.rename(archived)
    return archived


@dataclass
class CheckpointWriter:
    """Throttled checkpoint writer + event JSONL streamer.

    Always saves on `force=True` (used at interruption / completion).
    Otherwise rate-limits to ~throttle_seconds between saves to bound overhead.
    """
    run_dir: Path
    tuple_key: str
    throttle_seconds: float = 5.0
    _last_save_t: float = field(default=0.0, init=False)

    def save(self, ckpt: Checkpoint, events: SolverEvents, force: bool = False) -> bool:
        now = time.monotonic()
        if not force and (now - self._last_save_t) < self.throttle_seconds:
            return False
        atomic_write_json(self.run_dir / "checkpoint.json", asdict(ckpt))
        append_jsonl(self.run_dir / "floor_lifts.jsonl", events.floor_lifts)
        append_jsonl(self.run_dir / "row_events.jsonl", events.row_events)
        append_jsonl(self.run_dir / "diagonal_events.jsonl", events.diagonal_events)
        append_jsonl(self.run_dir / "worker_events.jsonl", events.worker_events)
        append_jsonl(self.run_dir / "chunk_events.jsonl", events.chunk_events)
        events.floor_lifts.clear()
        events.row_events.clear()
        events.diagonal_events.clear()
        events.worker_events.clear()
        events.chunk_events.clear()
        self._last_save_t = now
        return True

    def finalize(self, ckpt: Checkpoint, events: SolverEvents, top_k_payload: list[dict]) -> Path:
        self.save(ckpt, events, force=True)
        summary = {
            "tuple_key": self.tuple_key,
            "schema_version": SCHEMA_VERSION,
            "exit_reason": ckpt.exit_reason,
            "completed": ckpt.completed,
            "stats": ckpt.stats_snapshot,
            "top_k": top_k_payload,
        }
        atomic_write_json(self.run_dir / "summary.json", summary)
        ts = time.strftime("%Y%m%d_%H%M%S")
        final_path = self.run_dir / f"checkpoint_final_{ts}.json"
        atomic_write_json(final_path, asdict(ckpt))
        return final_path
