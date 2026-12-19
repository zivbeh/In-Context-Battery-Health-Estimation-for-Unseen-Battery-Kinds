"""Knee detection per cell, and the kinds whose cells mostly have a knee.

A cell is judged if it has at least 8 readings and reaches 85% health. Its health from 100% to 70% against throughput
is fitted with a continuous two-segment line (the Bacon-Watts model with an abrupt transition [Bacon and Watts 1971],
as used for knees by Fermin-Cueto et al. 2020), with the break at every reading but the first and last three in turn,
and the best break kept. The cell has a knee when the segment after the break falls at least twice as fast as the
one before (or the one before does not fall), with the break above 72% health. A kind's cells turn sharply when at
least half of its judged cells have a knee.

    python scripts/knees.py      # writes paper/figures/knees.csv (one row per cell) and prints the share per kind
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "paper" / "figures" / "knees.csv"
RATIO, SHARE = 2.0, 0.5


def cell_knee(efc: np.ndarray, health: np.ndarray) -> dict:
    keep = health >= 0.70
    x, y = efc[keep].astype(float), health[keep].astype(float)
    if len(x) < 8 or y.min() > 0.85:
        return dict(judged=False, knee=False, knee_health=np.nan, ratio=np.nan)
    best, arg = np.inf, None
    for i in range(3, len(x) - 3):
        a = np.c_[np.ones_like(x), x, np.maximum(x - x[i], 0)]
        c = np.linalg.lstsq(a, y, rcond=None)[0]
        r = float(((a @ c - y) ** 2).sum())
        if r < best:
            best, arg = r, (i, c)
    i, c = arg
    before, after = c[1], c[1] + c[2]
    ratio = after / before if before < 0 else np.inf
    knee = bool(after < 0 and (before >= 0 or ratio >= RATIO) and y[i] > 0.72)
    return dict(judged=True, knee=knee, knee_health=float(y[i]), ratio=float(ratio))


def detect(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (kind, cell), g in m.groupby(["kind", "cell"]):
        g = g.sort_values("efc")
        rows.append(dict(kind=kind, cell=cell, **cell_knee(g.efc.to_numpy(), g.health.to_numpy())))
    return pd.DataFrame(rows)


def knee_kinds(cells: pd.DataFrame | None = None) -> list[str]:
    cells = pd.read_csv(CSV) if cells is None else cells
    share = cells[cells.judged].groupby("kind").knee.mean()
    return sorted(share[share >= SHARE].index)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "core"))
    import protocol
    m, _ = protocol.load()
    t = detect(m)
    t.to_csv(CSV, index=False)
    j = t[t.judged]
    print(j.groupby("kind").knee.agg(["mean", "size"]).sort_values("mean", ascending=False).round(2).to_string())
    print("knee kinds:", knee_kinds(t))
