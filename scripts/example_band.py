"""Figure 8 of the paper: three held-out test cells that turn sharply, with the network's estimate.

    python scripts/example_band.py [kind]      # default mich

Reads the estimates that scripts/run.py stores for k = 4 lab cells, draw 0 (data/predictions/pred_<kind>.parquet),
and the cells that turn sharply from paper/figures/knees.csv (scripts/knees.py).
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "scripts"))

import paper_figures as pf  # noqa: E402
import protocol  # noqa: E402


def main(kind: str = "mich") -> None:
    t = pd.read_parquet(protocol.DATA / "predictions" / f"pred_{kind}.parquet")
    t = t[t.health >= protocol.LOWEST_HEALTH]
    knees = pd.read_csv(pf.OUT / "knees.csv")
    turn = set(knees[(knees.kind == kind) & (knees.knee == True)].cell)
    fig, ax = plt.subplots(figsize=(pf.W, 2.5))
    ax.axhspan(95, 101, color=pf.BAND, lw=0, zorder=0)
    for c, g in t.groupby("cell"):
        ax.plot(g.u, 100 * g.health, color=pf.GREY, lw=0.4, alpha=0.4, zorder=1)
    cells = sorted([c for c in t.cell.unique() if c in turn], key=lambda c: t[t.cell == c].u.max())
    for c in [cells[len(cells) // 5], cells[len(cells) // 2], cells[4 * len(cells) // 5]]:
        g = t[t.cell == c]
        ax.plot(g.u, 100 * g.health, color=pf.INK, lw=0.9, zorder=3)
        ax.plot(g.u, 100 * g.ours, color=pf.BLUE, lw=1.3, zorder=4)
    ax.axhline(85, color=pf.INK, lw=0.6, ls="--"); ax.axvline(1, color=pf.INK, lw=0.6, ls=":")
    ax.set_ylim(68, 101)
    ax.set_xlabel("relative throughput $u$ = charge passed / lab cells’ charge passed at 95% health"); ax.set_ylabel("health (%)")
    ax.text(0.03, 0.20, "measured health", color=pf.INK, transform=ax.transAxes, ha="left")
    ax.text(0.03, 0.10, "estimate (this work)", color=pf.BLUE, transform=ax.transAxes, ha="left")
    ax.text(0.03, 85.4, "85% health", ha="left", va="bottom")
    ax.text(1.9, 96.4, "lab test", ha="left", va="bottom")
    fig.savefig(pf.OUT / "fig8_example_cells.png"); plt.close(fig)
    print(pf.OUT / "fig8_example_cells.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
