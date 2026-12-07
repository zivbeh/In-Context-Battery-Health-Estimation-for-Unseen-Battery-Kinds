"""The test protocol that every method shares: the kinds, how lab cells are drawn, and how errors are scored.

Each of the five kinds plays the new kind in turn; the other four are the old kinds, labelled over their whole life.
From the new kind, k lab cells are drawn (5 draws per k). Every other cell of the new kind is a "car": it has no
label, and we estimate its health at every moment of its record.
"""

import numpy as np
import pandas as pd

KINDS = ["kit", "xjtu", "cmu", "stanford_lg", "stanford_nca"]      # NASA, the locked test kind, is never read
LAB_CELL_COUNTS = [1, 2, 4, 8]                                     # k (xjtu has 8 cells, so no car at k = 8)
TEST_DRAWS = range(5)                                              # draws of the held kind's lab cells
TRAINING_DRAWS = range(100, 108)                                   # draws when an old kind plays the new kind
LOWEST_HEALTH = 0.70                                               # moments are scored from 100% down to 70%
BANDS = [("100-95", 0.95, 1.01), ("95-90", 0.90, 0.95), ("90-85", 0.85, 0.90), ("85-80", 0.80, 0.85),
         ("80-70", 0.70, 0.80), ("100-70", 0.70, 1.01), ("below 95", 0.70, 0.95)]


def draw_lab_cells(candidates: list, kind: str, k: int, draw: int) -> list:
    """The k lab cells of one episode. Seeded by (kind, k, draw), so every method sees the same lab cells."""
    rng = np.random.default_rng([KINDS.index(kind), k, draw])
    return sorted(rng.choice(candidates, k, replace=False))


def cell_mae(health: np.ndarray, estimate: np.ndarray, cell: np.ndarray) -> float:
    """Mean absolute error in points of health, averaged within each cell first so that long records do not
    dominate (the same as src/battery_icl/metrics.py)."""
    error = pd.Series(np.abs(estimate - health) * 100.0)
    return float(error.groupby(np.asarray(cell)).mean().mean())


def band_errors(moments: pd.DataFrame, methods: list) -> list[dict]:
    """Per health band and method: the cell-weighted error, and how many cells and moments the band holds."""
    rows = []
    for band, low, high in BANDS:
        b = moments[(moments.health >= low) & (moments.health < high)]
        if len(b):
            rows += [{"band": band, "method": method,
                      "mae": cell_mae(b.health.to_numpy(), b[method].to_numpy(), b.cell.to_numpy()),
                      "cells": b.cell.nunique(), "moments": len(b)} for method in methods]
    return rows
