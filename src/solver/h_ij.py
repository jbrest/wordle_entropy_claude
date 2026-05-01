"""Joint pair entropy: H(G_i, G_j) over the answer-distribution induced by guesses i and j."""
from __future__ import annotations

import numpy as np


def joint_pair_entropy(row_i_scaled: np.ndarray, row_j: np.ndarray) -> float:
    """H(G_i, G_j) in bits.

    `row_i_scaled` must be `matrix[i].astype(uint16) * 243`; `row_j` is `matrix[j]` (uint8).
    Joint pattern code is `row_i_scaled + row_j`, ranging over [0, 243*243).
    """
    joint = row_i_scaled + row_j
    counts = np.bincount(joint, minlength=243 * 243)
    nz = counts[counts > 0]
    total = nz.sum()
    if total == 0:
        return 0.0
    p = nz.astype(np.float64) / total
    return float(-(p * np.log2(p)).sum())
