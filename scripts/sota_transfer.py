"""Wang et al. 2024 (scripts/sota_pinn.py) given the same information as our network: trained on the old kinds only,
then (a) applied unchanged to the new kind (no lab cells) and (b) fine-tuned on its k = 4 lab cells up to 95% health,
for each of the five draws of lab cells used in the main evaluation. Scored on the same test cells.

    python scripts/sota_transfer.py [kinds ...] [--out results/sota_transfer.csv]

Old kinds are thinned to at most 60 readings per cell (evenly spaced, in order) to keep training time reasonable.
Features are scaled within each cell as in the authors' loader: over its whole record for old kinds and test cells,
and over the record up to 95% for lab cells, which is all the lab test provides.
"""

import argparse
import copy
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "scripts"))

import protocol  # noqa: E402
from sota_pinn import charge_features, pairs, scale_battery, train  # noqa: E402

SCORED = ("calce_cs2 calce_cx2 cmu hnei isu_ilcc kit lg_m50t_imperial lg_mj1_tum lishen_lr1865sz_sdu mich mich_exp "
          "na_ion nasa rwth_sanyo samsung_25r samsung_30q snl_nca snl_nmc sony_vtc5a sony_vtc6_snu "
          "stanford_formation stanford_nca tongji1 tongji2 tongji3 ul_pur").split()
TRAINING = SCORED + ["samsung_50e"]
BANDS = [("100-70", 0.7, 1.01), ("85-80", 0.80, 0.85), ("80-70", 0.70, 0.80)]


def cell_data(g: pd.DataFrame, upto95: bool = False):
    g = g.sort_values("efc")
    g = g[g.health >= protocol.LOWEST_HEALTH]
    if upto95:
        below = np.flatnonzero(g.health.to_numpy() < 0.95)
        g = g.iloc[: below[0] + 1] if len(below) else g
    if len(g) < 3:
        return None
    feats = charge_features(g).dropna()
    if len(feats) < 3:
        return None
    x = scale_battery(feats)
    t = np.arange(len(x), dtype=float)[:, None] / 100.0
    return np.c_[x, t], g.loc[feats.index, "health"].to_numpy(float)


def thin(xy, n=60):
    x, y = xy
    if len(x) <= n:
        return xy
    i = np.unique(np.linspace(0, len(x) - 1, n).round().astype(int))
    return x[i], y[i]


def finetune(net, cells: dict, epochs: int = 50, lr: float = 3e-4, seed: int = 0):
    torch.manual_seed(seed)
    net = copy.deepcopy(net)
    X1, X2, Y1, Y2 = pairs(cells)
    opt = torch.optim.Adam(list(net.u.parameters()) + list(net.F.parameters()), lr=lr)
    mse, relu = nn.MSELoss(), nn.ReLU()
    net.train()
    for _ in range(epochs):
        u1, f1 = net(X1); u2, f2 = net(X2)
        loss = (0.5 * mse(u1, Y1) + 0.5 * mse(u2, Y2) + 0.7 * (0.5 * mse(f1, torch.zeros_like(f1))
                + 0.5 * mse(f2, torch.zeros_like(f2))) + 0.2 * relu((u2 - u1) * (Y1 - Y2)).sum())
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net


def score(net, data: dict, cells, method, kind, draw):
    rows = []
    with torch.no_grad():
        for c in cells:
            x, y = data[c]
            p = net.u(torch.tensor(x, dtype=torch.float32)).numpy().ravel()
            for band, lo, hi in BANDS:
                s = (y >= lo) & (y < hi)
                if s.any():
                    rows.append(dict(kind=kind, method=method, k=4, draw=draw, cell=c, band=band,
                                     mae=100 * np.abs(p[s] - y[s]).mean()))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kinds", nargs="*")
    ap.add_argument("--out", default=str(ROOT / "results" / "sota_transfer.csv"))
    a = ap.parse_args()
    torch.set_num_threads(int(__import__("os").environ.get("TORCH_THREADS", 4)))
    groups = pickle.loads((protocol.DATA / "episodes_95" / "meta.pkl").read_bytes())["groups"]
    m, _ = protocol.load()
    cv = protocol.load_curves(m)
    cv = cv[cv.kind.isin(TRAINING)]
    full, kind_of = {}, {}
    for (kind, cell), g in cv.groupby(["kind", "cell"]):
        d = cell_data(g)
        if d is not None and len(d[0]) >= 5:
            full[cell], kind_of[cell] = d, kind
    out, rows = Path(a.out), []
    for held in a.kinds or SCORED:
        if not any(kind_of[c] == held for c in full):
            print(held, "skipped: no charge data", flush=True); continue
        old = {c: thin(v) for c, v in full.items() if groups[kind_of[c]] != groups[held]}
        net = train(old, seed=0)
        net.eval()
        test = pickle.loads((protocol.DATA / "episodes_95" / f"test_{held}.pkl").read_bytes())
        for draw in protocol.TEST_DRAWS:
            f = test.get((4, draw))
            if f is None:
                continue
            lab = sorted(f.loc[f.is_lab == 1, "cell"].unique())
            cars = [c for c in f.loc[f.is_lab == 0, "cell"].unique() if c in full]
            rows += score(net, full, cars, "wang_zero_shot", held, draw)
            labd = {}
            for c in lab:
                g = cv[(cv.kind == held) & (cv.cell == c)]
                d = cell_data(g, upto95=True)
                if d is not None and len(d[0]) >= 2:
                    labd[c] = d
            tuned = finetune(net, labd, seed=draw) if labd else net
            rows += score(tuned, full, cars, "wang_fine_tuned", held, draw)
        r = pd.DataFrame(rows)
        r.to_csv(out, index=False)
        k = r[(r.kind == held) & (r.band == "100-70")].groupby("method").mae.mean().round(2).to_dict()
        print(held, k, flush=True)


if __name__ == "__main__":
    main()
