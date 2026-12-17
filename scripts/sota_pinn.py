"""State of the art with full labels: Wang et al. 2024 (Nature Communications 15:4332, PINN4SOH), trained the standard
way on the new kind's own cells tested until they are drained (all labels), tested on its other cells.

    python scripts/sota_pinn.py [kinds ...] [--folds 5] [--out results/sota_per_cell.csv]

The network, losses and training are re-implemented from the authors' code (github.com/wang-fujin/PINN4SOH,
Model/Model.py, main_XJTU.py defaults): solution network u (MLP with sine activations, 60 units, dropout 0.2, then a
32-unit predictor), dynamics network F on [x, t, u, du/dx, du/dt]; loss = data MSE + 0.7 x PDE residual MSE + 0.2 x
monotonicity penalty on consecutive readings; Adam, warm-up 30 epochs 0.002 -> 0.01, cosine to 0.0002 over 200 epochs,
F at 0.001; batch 256; early stopping after 20 epochs without a lower validation MSE (20% of training readings),
best model kept; features min-max scaled to [-1, 1] within each battery, as in their loader; t = reading index.

Features (theirs, from the charge before each capacity measurement): their 8 constant-current voltage features
(mean, std, kurtosis, skewness, CC charge, CC time, slope, entropy over the top 30% of the voltage window) computed
from our stored charge-vs-voltage curve (time is proportional to charge at constant current), and the constant-
voltage charge. Their 7 other constant-voltage current features need the raw current trace, which is not stored.
Kinds without charge curves use the discharge curve the same way (as our method does).

Protocol: for each kind, cells split into `folds` groups; train on the others (all their readings, 100% to 70%
health), test on the group; error per cell as in the main evaluation (mean absolute error in health points).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import kurtosis, skew
from torch import nn
from torch.autograd import grad

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

import protocol  # noqa: E402

POINTS = 40


def charge_features(cv: pd.DataFrame) -> pd.DataFrame:
    """One row per stored curve: the CC-voltage features and the CV charge."""
    qc = cv[[f"qc{k}" for k in range(POINTS)]].to_numpy(float)
    total, cc = cv.qc_total.to_numpy(float), cv.qc_cc.to_numpy(float)
    if np.isfinite(qc).sum(1).max(initial=0) < POINTS // 2:          # discharge-only release: mirror the discharge
        qd = cv[[f"qd{k}" for k in range(POINTS)]].to_numpy(float)
        total = cv.qd_total.to_numpy(float)
        qc, cc = total[:, None] - qd, total
    lo, hi = float(cv.v_low.iloc[0]), float(cv.v_high.iloc[0])
    grid = np.linspace(lo, hi, POINTS)
    va = lo + 0.7 * (hi - lo)
    rows = []
    for q, t_, c in zip(qc, total, cc):
        g = np.isfinite(q)
        if g.sum() < 8 or not np.isfinite(c):
            rows.append([np.nan] * 9); continue
        qa = np.interp(va, grid[g], q[g])
        qs = np.linspace(qa, c, 200)
        v = np.interp(qs, q[g], grid[g])                      # voltage sampled evenly in charge = in time
        hist = np.histogram(v, bins=20)[0] / len(v)
        hist = hist[hist > 0]
        ccq = max(c - qa, 1e-9)
        rows.append([v.mean(), v.std(), kurtosis(v), skew(v), ccq, ccq, (v[-1] - v[0]) / ccq,
                     -(hist * np.log(hist)).sum(), (t_ - c) if np.isfinite(t_) else np.nan])
    return pd.DataFrame(rows, columns=["v_mean", "v_std", "v_kurt", "v_skew", "cc_q", "cc_time", "v_slope",
                                       "v_entropy", "cv_q"], index=cv.index)


class Sin(nn.Module):
    def forward(self, x):
        return torch.sin(x)


def mlp(n_in, n_out, layers, hidden, dropout=0.2):
    mods = []
    for i in range(layers):
        if i == 0:
            mods += [nn.Linear(n_in, hidden), Sin()]
        elif i == layers - 1:
            mods += [nn.Linear(hidden, n_out)]
        else:
            mods += [nn.Linear(hidden, hidden), Sin(), nn.Dropout(dropout)]
    net = nn.Sequential(*mods)
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
    return net


class PINN(nn.Module):
    def __init__(self, n_x: int):
        super().__init__()
        self.u = nn.Sequential(mlp(n_x + 1, 32, 3, 60), nn.Dropout(0.2), nn.Linear(32, 32), Sin(), nn.Linear(32, 1))
        for m in self.u.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight); nn.init.constant_(m.bias, 0)
        self.F = mlp(2 * (n_x + 1) + 1, 1, 3, 60)

    def forward(self, xt):
        xt = xt.clone().requires_grad_(True)
        x, t = xt[:, :-1], xt[:, -1:]
        u = self.u(torch.cat([x, t], 1))
        u_t = grad(u.sum(), t, create_graph=True)[0]
        u_x = grad(u.sum(), x, create_graph=True)[0]
        f = u_t - self.F(torch.cat([xt, u, u_x, u_t], 1))
        return u, f


def scale_battery(f: pd.DataFrame) -> np.ndarray:
    x = f.to_numpy(float)
    lo, hi = np.nanmin(x, 0), np.nanmax(x, 0)
    return np.nan_to_num(2 * (x - lo) / np.where(hi > lo, hi - lo, 1) - 1)


def pairs(cells: dict) -> tuple:
    x1, x2, y1, y2 = [], [], [], []
    for x, y in cells.values():
        x1.append(x[:-1]); x2.append(x[1:]); y1.append(y[:-1]); y2.append(y[1:])
    t = lambda a: torch.tensor(np.concatenate(a), dtype=torch.float32)
    return t(x1), t(x2), t(y1).view(-1, 1), t(y2).view(-1, 1)


def train(cells: dict, seed: int = 0, epochs: int = 200, early: int = 20) -> PINN:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X1, X2, Y1, Y2 = pairs(cells)
    idx = rng.permutation(len(X1))
    nv = len(idx) // 5
    va, tr = idx[:nv], idx[nv:]
    net = PINN(X1.shape[1] - 1)
    opt_u = torch.optim.Adam(net.u.parameters(), lr=0.002)
    opt_f = torch.optim.Adam(net.F.parameters(), lr=0.001)
    warm = np.linspace(0.002, 0.01, 30)
    cos = 0.0002 + 0.5 * (0.01 - 0.0002) * (1 + np.cos(np.pi * np.arange(epochs - 30) / (epochs - 30)))
    schedule = np.r_[warm, cos]
    mse, relu = nn.MSELoss(), nn.ReLU()
    best, best_state, wait = np.inf, None, 0
    for e in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 256)):
            u1, f1 = net(X1[b]); u2, f2 = net(X2[b])
            loss = (0.5 * mse(u1, Y1[b]) + 0.5 * mse(u2, Y2[b])
                    + 0.7 * (0.5 * mse(f1, torch.zeros_like(f1)) + 0.5 * mse(f2, torch.zeros_like(f2)))
                    + 0.2 * relu((u2 - u1) * (Y1[b] - Y2[b])).sum())
            opt_u.zero_grad(); opt_f.zero_grad(); loss.backward(); opt_u.step(); opt_f.step()
        for g in opt_u.param_groups:
            g["lr"] = schedule[min(e, len(schedule) - 1)]
        net.eval()
        with torch.no_grad():
            v = mse(net.u(X1[va]), Y1[va]).item()
        if v < best:
            best, best_state, wait = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait > early:
                break
    net.load_state_dict(best_state)
    return net


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kinds", nargs="*")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "results" / "sota_per_cell.csv"))
    a = ap.parse_args()
    torch.set_num_threads(int(__import__("os").environ.get("TORCH_THREADS", 4)))
    m, _ = protocol.load()                                    # thinned to <= 200 readings per cell, break-in dropped
    cv = protocol.load_curves(m)
    kinds = a.kinds or sorted(cv.kind.unique())
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in kinds:
        data = {}
        for cell, g in cv[cv.kind == kind].groupby("cell"):
            g = g.sort_values("efc")
            g = g[g.health >= protocol.LOWEST_HEALTH]
            feats = charge_features(g).dropna()
            if len(feats) < 5:
                continue
            x = scale_battery(feats)
            t = np.arange(len(x), dtype=float)[:, None] / 100.0          # reading index
            data[cell] = (np.c_[x, t], g.loc[feats.index, "health"].to_numpy(float))
        cells = sorted(data)
        if len(cells) < 5:
            print(kind, "skipped: too few cells with charge data", flush=True); continue
        groups = np.array_split(np.random.default_rng(0).permutation(cells), a.folds)
        for fold, test in enumerate(groups):
            net = train({c: data[c] for c in cells if c not in set(test)}, seed=fold)
            net.eval()
            with torch.no_grad():
                for c in test:
                    x, y = data[c]
                    p = net.u(torch.tensor(x, dtype=torch.float32)).numpy().ravel()
                    for band, lo, hi in [("100-70", 0.7, 1.01), ("85-80", 0.80, 0.85), ("80-70", 0.70, 0.80)]:
                        s = (y >= lo) & (y < hi)
                        if s.any():
                            rows.append(dict(kind=kind, cell=c, fold=fold, band=band, mae=100 * np.abs(p[s] - y[s]).mean()))
        r = pd.DataFrame(rows)
        k = r[(r.kind == kind) & (r.band == "100-70")]
        print(f"{kind}: {len(cells)} cells, MAE 100-70 {k.mae.mean():.2f}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
