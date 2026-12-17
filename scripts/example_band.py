"""Figure 8 of the paper: three held-out cells with the estimate and its 80% range.

    python scripts/example_band.py [kind]      # default mich

The network of configs/methods.json (one seed) is trained without the held-out kind and without five
calibration kinds. Its errors on the calibration kinds (unseen, k = 4 lab cells, draw 0), binned by the estimate, give
the 10th and 90th percentiles that make the 80% range around the held-out kind's estimates. Prints the share of the
held-out kind's readings inside the range above and below 85% health.
"""

import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

import paper_figures as pf  # noqa: E402
import protocol  # noqa: E402
import run  # noqa: E402
from models import FITTERS  # noqa: E402

CALIBRATION = ["tongji1", "snl_nca", "samsung_30q", "isu_ilcc", "mich_exp"]


def main(kind: str = "mich") -> None:
    torch.set_num_threads(4)
    cfg = dict(json.loads((ROOT / "configs" / "methods.json").read_text())["ours"], ensemble=1)
    meta = run.build_episodes(0.95)               # loads data/episodes_95/, or builds it from data/life
    folder = Path(meta["folder"])
    path = folder / "train.parquet"
    train = pd.read_parquet(path, columns=run.needed_columns({"m": cfg}, pq.ParquetFile(path).schema.names))
    pool = [k for k in pf.POOL if meta["groups"][k] != meta["groups"][kind] and k not in CALIBRATION]
    model = FITTERS["sequence"](train[train.kind.isin(pool)].reset_index(drop=True), cfg)

    def estimate(k):
        f = pickle.loads((folder / f"test_{k}.pkl").read_bytes())[4, 0]
        est = model(f)
        cars = (f.is_lab == 0).to_numpy()
        f, est = f[cars].reset_index(drop=True), est[cars]
        f["est"] = protocol.running_min(est, f)
        return f[f.health >= protocol.LOWEST_HEALTH]

    cal = pd.concat([estimate(k).assign(kind=k) for k in CALIBRATION])
    bins = np.arange(0.5, 1.05, 0.05)
    err, b = (cal.health - cal.est).to_numpy(), np.digitize(cal.est, bins)
    lo = {x: np.percentile(err[b == x], 10) for x in np.unique(b) if (b == x).sum() >= 30}
    hi = {x: np.percentile(err[b == x], 90) for x in np.unique(b) if (b == x).sum() >= 30}
    edge = lambda d, x: d.get(x, d[min(d, key=lambda y: abs(y - x))])
    t = estimate(kind)
    bt = np.digitize(t.est, bins)
    t["lo"] = t.est + [edge(lo, x) for x in bt]
    t["hi"] = t.est + [edge(hi, x) for x in bt]
    inside = (t.health >= t.lo) & (t.health <= t.hi)
    print("inside the 80% range: above 85%", round(inside[t.health >= 0.85].mean(), 2),
          "below 85%", round(inside[t.health < 0.85].mean(), 2))
    fig, ax = plt.subplots(figsize=(pf.W, 2.5))
    ax.axhspan(95, 101, color=pf.BAND, lw=0, zorder=0)
    for c, g in t.groupby("cell"):
        ax.plot(g.u, 100 * g.health, color=pf.GREY, lw=0.4, alpha=0.4, zorder=1)
    cells = sorted(t.cell.unique(), key=lambda c: t[t.cell == c].u.max())
    for c in [cells[len(cells) // 5], cells[len(cells) // 2], cells[4 * len(cells) // 5]]:
        g = t[t.cell == c]
        ax.fill_between(g.u, 100 * g.lo.clip(upper=1), 100 * g.hi.clip(upper=1), color=pf.GOLD, alpha=0.35, lw=0,
                        zorder=2)
        ax.plot(g.u, 100 * g.health, color=pf.INK, lw=0.9, zorder=3)
        ax.plot(g.u, 100 * g.est, color=pf.BLUE, lw=1.3, zorder=4)
    ax.axhline(85, color=pf.INK, lw=0.6, ls="--"); ax.axvline(1, color=pf.INK, lw=0.6, ls=":")
    ax.set_ylim(68, 101)
    ax.set_xlabel("lab clock $u$ = charge passed / lab cells' charge passed at 95% health"); ax.set_ylabel("health (%)")
    ax.text(0.03, 0.30, "measured health", color=pf.INK, transform=ax.transAxes, ha="left")
    ax.text(0.03, 0.20, "estimate (this work)", color=pf.BLUE, transform=ax.transAxes, ha="left")
    ax.text(0.03, 0.10, "80% range", color="#B07D00", transform=ax.transAxes, ha="left")
    ax.text(0.03, 85.4, "85% health", ha="left", va="bottom")
    ax.text(1.9, 96.4, "lab test", ha="left", va="bottom")
    fig.savefig(pf.OUT / "fig8_example_cells.png"); plt.close(fig)
    print(pf.OUT / "fig8_example_cells.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
