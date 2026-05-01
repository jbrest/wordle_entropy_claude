"""Word-list loading, pattern matrix, single-guess entropies, sorted indices.

Outputs are persisted under data/.cache/ keyed by SHA256 of the input word lists,
so re-runs reuse them. Cache invalidates automatically when lists change.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_ALLOWED = DATA_DIR / "allowed.txt"
DEFAULT_ANSWERS = DATA_DIR / "answers.txt"
CACHE_DIR = DATA_DIR / ".cache"


@dataclass
class Preprocessed:
    allowed: list[str]
    answers: list[str]
    sha256: str
    patterns: np.ndarray         # uint8, shape (N_allowed, N_answers), values 0..242
    h1: np.ndarray               # float64, shape (N_allowed,)
    sorted_idx: np.ndarray       # int32, sorted_idx[k] = index in `allowed` of k-th highest H1
    cache_hit: bool

    @property
    def n_allowed(self) -> int:
        return len(self.allowed)

    @property
    def n_answers(self) -> int:
        return len(self.answers)


def load_words(path: Path) -> list[str]:
    words = path.read_text().splitlines()
    bad = [w for w in words if len(w) != 5 or not w.isalpha() or not w.islower()]
    if bad:
        raise ValueError(f"{path}: {len(bad)} malformed entries; first few: {bad[:3]}")
    return words


def wordlist_signature(allowed: list[str], answers: list[str]) -> str:
    h = hashlib.sha256()
    h.update(f"{len(allowed)}|{len(answers)}|".encode("ascii"))
    for w in allowed:
        h.update(w.encode("ascii") + b"\n")
    h.update(b"|")
    for w in answers:
        h.update(w.encode("ascii") + b"\n")
    return h.hexdigest()


def encode_pattern(guess: str, answer: str) -> int:
    """Wordle feedback for (guess, answer) as a base-3 integer in [0, 243).

    Two-pass: greens consumed first, then yellows over remaining counts. Matches
    NYT Wordle's duplicate-letter handling.
    """
    result = [0] * 5
    counts = Counter(answer)
    for i in range(5):
        if guess[i] == answer[i]:
            result[i] = 2
            counts[guess[i]] -= 1
    for i in range(5):
        if result[i] == 0 and counts[guess[i]] > 0:
            result[i] = 1
            counts[guess[i]] -= 1
    code = 0
    for r in result:
        code = code * 3 + r
    return code


def build_pattern_matrix(allowed: list[str], answers: list[str]) -> np.ndarray:
    matrix = np.zeros((len(allowed), len(answers)), dtype=np.uint8)
    for i, guess in enumerate(tqdm(allowed, desc="patterns", unit="guess")):
        for j, answer in enumerate(answers):
            matrix[i, j] = encode_pattern(guess, answer)
    return matrix


def single_guess_entropy(matrix_row: np.ndarray) -> float:
    counts = np.bincount(matrix_row, minlength=243)
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


def compute_h1(matrix: np.ndarray) -> np.ndarray:
    n = matrix.shape[0]
    h1 = np.empty(n, dtype=np.float64)
    for i in tqdm(range(n), desc="H1", unit="word"):
        h1[i] = single_guess_entropy(matrix[i])
    return h1


def preprocess(
    allowed_path: Path = DEFAULT_ALLOWED,
    answers_path: Path = DEFAULT_ANSWERS,
    cache_dir: Path = CACHE_DIR,
) -> Preprocessed:
    """Load lists, build (or reuse cached) pattern matrix + H1 + sort.

    Always returns valid artifacts.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    allowed = load_words(allowed_path)
    answers = load_words(answers_path)
    sig = wordlist_signature(allowed, answers)

    patterns_path = cache_dir / f"patterns_{sig}.npy"
    h1_path = cache_dir / f"h1_{sig}.npy"
    sorted_path = cache_dir / f"sorted_{sig}.npy"
    meta_path = cache_dir / f"meta_{sig}.json"

    if all(p.exists() for p in (patterns_path, h1_path, sorted_path, meta_path)):
        meta = json.loads(meta_path.read_text())
        if meta.get("sha256") == sig:
            return Preprocessed(
                allowed=allowed,
                answers=answers,
                sha256=sig,
                patterns=np.load(patterns_path, mmap_mode="r"),
                h1=np.load(h1_path),
                sorted_idx=np.load(sorted_path),
                cache_hit=True,
            )

    patterns = build_pattern_matrix(allowed, answers)
    h1 = compute_h1(patterns)
    sorted_idx = np.argsort(h1)[::-1].astype(np.int32)

    np.save(patterns_path, patterns)
    np.save(h1_path, h1)
    np.save(sorted_path, sorted_idx)
    meta_path.write_text(
        json.dumps(
            {
                "sha256": sig,
                "n_allowed": len(allowed),
                "n_answers": len(answers),
                "h1_max": float(h1.max()),
                "h1_max_word": allowed[int(sorted_idx[0])],
                "h1_min_word": allowed[int(sorted_idx[-1])],
            },
            indent=2,
        )
    )

    return Preprocessed(
        allowed=allowed,
        answers=answers,
        sha256=sig,
        patterns=patterns,
        h1=h1,
        sorted_idx=sorted_idx,
        cache_hit=False,
    )
