"""The methods. Each is fitted on the old kinds' training episodes and returns health for a frame of car moments.

  predict_100     always 100%
  clock           the paper's baseline: old kinds' median health per 25 full cycles of raw throughput, no lab cell
  scaled_clock    the same on the new kind's clock u (no network): old kinds' median health per bin of u
  kernel_clock    each old kind's own curve of health against u, averaged with weights that favour old kinds whose
                  lab cells reached the cut the way the new kind's did (the early-shape inputs): no network
  accel           the new kind's clock u, sped up or slowed down per car by how hard it is used relative to the lab
                  cells: u_eff = u exp(beta . usage), capped to [0.22, 4.5]; health = a small network of u_eff (and,
                  optionally, of the early-shape inputs). Few parameters in the usage part, so it cannot run away
                  on usage far from training
  mlp             a small network on chosen inputs (the paper's "network without charge inputs" is mlp on u alone)
"""

import numpy as np
import pandas as pd
import torch
from torch import nn


def binned_curve(x: np.ndarray, health: np.ndarray, kind: np.ndarray, width: float, min_labels: int = 10,
                 across: str = "mean", smooth: int = 1):
    """Each kind's median health per bin of x, then the mean (or median) over the kinds that reach the bin,
    optionally a centred running mean over `smooth` bins, then a running minimum from 100% at x = 0.
    Returns x -> health (linear between bin centres, flat past the last bin)."""
    t = pd.DataFrame({"bin": (x // width).astype(int), "h": health, "kind": kind})
    per_kind = t.groupby(["kind", "bin"]).h.agg(["median", "size"])
    kept = per_kind[per_kind["size"] >= min_labels]["median"].groupby(level=1)
    if across.startswith("q"):           # a percentile across old kinds, e.g. q10 / q90 for an interval
        curve = kept.quantile(int(across[1:]) / 100).sort_index()
    else:
        curve = (kept.median() if across == "median" else kept.mean()).sort_index()
    if smooth > 1:
        curve = curve.rolling(smooth, center=True, min_periods=1).mean()
    at = np.r_[0.0, (curve.index.to_numpy() + 0.5) * width]
    level = np.minimum.accumulate(np.minimum(np.r_[1.0, curve.to_numpy()], 1.0))
    return lambda q: np.interp(q, at, level)


def fit_clock(train: pd.DataFrame, cfg: dict):
    curve = binned_curve(train.efc.to_numpy(), train.health.to_numpy(), train.kind.to_numpy(), 25.0)
    return lambda f: curve(f.efc.to_numpy())


def fit_scaled_clock(train: pd.DataFrame, cfg: dict):
    x = cfg.get("x", "u")
    curve = binned_curve(train[x].to_numpy(), train.health.to_numpy(), train.kind.to_numpy(), cfg.get("bin", 0.1),
                         across=cfg.get("across", "mean"), smooth=cfg.get("smooth", 1))
    return lambda f: curve(f[x].to_numpy())


def fit_calibrated_band(train: pd.DataFrame, cfg: dict):
    """One edge of a prediction band around the lab clock (median over old kinds), calibrated on the old kinds'
    out-of-kind errors: for each old kind, the curve is fitted on the other old kinds and its cars' errors
    (truth - estimate) are recorded against u; the cfg["q"] percentile of the errors in each band of u (each old kind
    weighted equally) is added to the curve fitted on all old kinds. q = 10 and 90 give an 80% band."""
    width, x, q = cfg.get("bin", 0.1), cfg.get("x", "u"), cfg["q"]
    curve = binned_curve(train[x].to_numpy(), train.health.to_numpy(), train.kind.to_numpy(), width, across="median")
    edges = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, np.inf])
    errors = []
    for kind in train.kind.unique():
        rest, own = train[train.kind != kind], train[train.kind == kind]
        c = binned_curve(rest[x].to_numpy(), rest.health.to_numpy(), rest.kind.to_numpy(), width, across="median")
        e = pd.DataFrame({"band": np.digitize(own[x].to_numpy(), edges), "err": own.health.to_numpy() - c(own[x])})
        e["w"] = 1.0 / e.groupby("band").err.transform("size")        # each kind weighs the same in every band
        errors.append(e)
    e = pd.concat(errors)
    shift = {}
    for band, g in e.groupby("band"):
        order = np.argsort(g.err.to_numpy())
        cw = np.cumsum(g.w.to_numpy()[order]) / g.w.sum()
        shift[band] = float(g.err.to_numpy()[order][np.searchsorted(cw, q / 100).clip(0, len(g) - 1)])
    last = shift[max(shift)]
    return lambda f: curve(f[x].to_numpy()) + np.array([shift.get(b, last) for b in np.digitize(f[x].to_numpy(),
                                                                                                    edges)])


def fit_kernel_clock(train: pd.DataFrame, cfg: dict):
    """Per old kind: its median health per bin of u (running minimum, defined up to the last bin it reaches) and its
    typical early shape (the median of its episodes' shape inputs). For a new kind's episode, old kind j gets weight
    exp(-|shape - shape_j|^2 / (2 tau^2)); at each u the estimate is the weighted mean over the old kinds that reach
    that u, and the plain mean over all old kinds' last values past that."""
    width, tau, features = cfg.get("bin", 0.1), cfg.get("tau", 0.1), cfg["features"]
    grid = np.arange(0, 20 + width, width)
    curves, shapes = [], []
    for kind, t in train.groupby("kind"):
        b = (t.u // width).astype(int)
        med = t.groupby(b).health.agg(["median", "size"])
        med = med[med["size"] >= 10]["median"]
        if med.empty:
            continue
        at = np.r_[0.0, (med.index.to_numpy() + 0.5) * width]
        level = np.minimum.accumulate(np.minimum(np.r_[1.0, med.to_numpy()], 1.0))
        curve = np.interp(grid, at, level)
        curve[grid > at[-1]] = np.nan                       # this kind says nothing past what it reached
        shape = t[features].median().to_numpy(float)
        if not np.isfinite(shape).all():
            continue                                        # an old kind without voltage curves
        curves.append(curve)
        shapes.append(shape)
    curves, shapes = np.array(curves), np.array(shapes)
    centre, spread = (shapes.mean(0), shapes.std(0) + 1e-9) if cfg.get("standardize") else (0.0, 1.0)
    shapes = (shapes - centre) / spread                     # distances in units of the old kinds' spread
    fallback = np.nanmean(curves, 0)
    fallback = np.minimum.accumulate(np.where(np.isfinite(fallback), fallback, np.nan))

    def predict(f: pd.DataFrame) -> np.ndarray:
        out = np.empty(len(f))
        for key, idx in f.reset_index(drop=True).groupby(["k", "draw"], sort=False).indices.items():
            shape = (f[features].iloc[idx[0]].to_numpy(float) - centre) / spread
            w = np.exp(-((shapes - shape) ** 2).sum(1) / (2 * tau ** 2))
            if not np.isfinite(w).all() or w.sum() < 1e-12:
                w = np.ones(len(shapes))
            have = np.isfinite(curves)
            mixed = (np.nan_to_num(curves) * w[:, None]).sum(0) / np.maximum((have * w[:, None]).sum(0), 1e-12)
            mixed = np.where(have.any(0), mixed, np.nan)
            mixed = np.where(np.isfinite(mixed), mixed, np.nan_to_num(fallback, nan=0.5))
            mixed = np.minimum.accumulate(mixed)
            out[idx] = np.interp(f.u.to_numpy()[idx], grid, mixed)
        return out

    return predict


class Monotone(nn.Module):
    """A network whose output can only fall as u grows: health = 1 - softplus(...) integrated is overkill here, so
    the u path uses non-negative weights (a standard monotone MLP), other inputs enter freely."""

    def __init__(self, n_other: int, hidden: int, depth: int):
        super().__init__()
        self.free = nn.Sequential(nn.Linear(max(n_other, 1), hidden), nn.Tanh())
        self.layers = nn.ModuleList([nn.Linear(1 + hidden if i == 0 else hidden, hidden) for i in range(depth)])
        self.out = nn.Linear(hidden, 1)
        self.n_other = n_other

    def forward(self, x):
        u, other = x[:, :1], x[:, 1:]
        h = torch.cat([u, self.free(other if self.n_other else torch.zeros_like(u))], 1)
        for i, layer in enumerate(self.layers):
            w = layer.weight
            if i == 0:     # the u column must enter with a non-negative weight, everything after it as well
                w = torch.cat([w[:, :1].abs(), w[:, 1:]], 1)
            else:
                w = w.abs()
            h = torch.tanh(nn.functional.linear(h, w, layer.bias))
        return 1.0 - nn.functional.softplus(nn.functional.linear(h, self.out.weight.abs(), self.out.bias)).squeeze(1)


def mlp_net(n_in: int, cfg: dict) -> nn.Module:
    if cfg.get("monotone"):
        return Monotone(n_in - 1, cfg.get("hidden", 32), cfg.get("depth", 2))
    act = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh, "silu": nn.SiLU}[cfg.get("act", "relu")]
    layers, width = [], n_in
    for _ in range(cfg.get("depth", 2)):
        layers += [nn.Linear(width, cfg.get("hidden", 32)), act()]
        width = cfg.get("hidden", 32)
    return nn.Sequential(*layers, nn.Linear(width, 1))


def fit_mlp(train: pd.DataFrame, cfg: dict):
    """Trained on the old kinds' episodes, each batch an equal share of every old kind. The ensemble averages
    networks with different seeds. Inputs are standardised on the training moments (u first, for the monotone net)."""
    inputs = cfg["inputs"]
    # Episodes without an input (a kind without voltage curves) are left out of training and are
    # estimated by the lookup curve (median over old kinds) instead.
    fallback = fit_scaled_clock(train, {"across": "median"})
    train = train.dropna(subset=inputs)
    kinds = sorted(train.kind.unique())
    x = {k: torch.tensor(train.loc[train.kind == k, inputs].to_numpy(np.float32)) for k in kinds}
    y = {k: torch.tensor(train.loc[train.kind == k, "health"].to_numpy(np.float32)) for k in kinds}
    allx = torch.cat(list(x.values()))
    mean, std = allx.mean(0), allx.std(0).clamp_min(1e-6)
    if cfg.get("monotone"):
        mean[0], std[0] = 0.0, std[0]          # keep u's origin, so the network sees 0 at the start of life
    nets = []
    for seed in range(cfg.get("ensemble", 1)):
        torch.manual_seed(cfg.get("seed", 0) + seed)
        rng = np.random.default_rng(cfg.get("seed", 0) + seed)
        net = mlp_net(len(inputs), cfg)
        opt = torch.optim.Adam(net.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("wd", 1e-4))
        loss_fn = nn.HuberLoss(delta=cfg.get("delta", 0.02))
        steps, per = cfg.get("steps", 4000), max(cfg.get("batch", 1024) // len(kinds), 1)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if cfg.get("cosine") else None
        for _ in range(steps):
            pick = {k: rng.integers(len(v), size=per) for k, v in x.items()}
            bx = (torch.cat([x[k][i] for k, i in pick.items()]) - mean) / std
            by = torch.cat([y[k][i] for k, i in pick.items()])
            loss = loss_fn(net(bx).reshape(-1), by)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched:
                sched.step()
        nets.append(net)

    @torch.no_grad()
    def predict(f: pd.DataFrame) -> np.ndarray:
        values = f[inputs].to_numpy(np.float32)
        missing = ~np.isfinite(values).all(1)
        fx = (torch.tensor(np.nan_to_num(values)) - mean) / std
        out = np.mean([n(fx).reshape(-1).numpy() for n in nets], 0)
        return np.where(missing, fallback(f), out)

    return predict


def fit_knots(train: pd.DataFrame, cfg: dict):
    """The lookup curve (median over old kinds), corrected past the lab cut from the episode's inputs. At each point of
    a grid of the clock u (1.25 ... 10 x the lab cells' throughput at the cut), the target is how far the episode's
    cars sit above or below the lookup curve there (median over its labelled moments within +-10% of the point, at
    least 10), and a ridge regression on the standardised inputs (cfg features) predicts it, each old kind weighted
    equally and only old kinds observed at that point counting (no features: the weighted mean offset). The
    correction is 0 at u <= 1 and interpolated between grid points; flat past the last point any old kind reached.
    A knee is a correction that turns sharply negative a little past the cut."""
    grid, features, alpha = np.array(cfg.get("grid", [1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10])), cfg.get("features", []), \
        cfg.get("alpha", 1.0)
    lookup = fit_scaled_clock(train, {"across": "median"})
    t = train.assign(res=train.health.to_numpy() - lookup(train))
    keys = ["kind", "k", "draw"]
    eps = t.groupby(keys, sort=False)[features].first().reset_index() if features else \
        t[keys].drop_duplicates().reset_index(drop=True)
    for g in grid:
        near = t[(t.u >= 0.9 * g) & (t.u <= 1.1 * g)]
        r = near.groupby(keys).res.agg(["median", "size"])
        r = r[r["size"] >= 10]["median"].rename(g).reset_index()
        eps = eps.merge(r, on=keys, how="left")
    usable = eps.dropna(subset=features) if features else eps
    mean = usable[features].mean().to_numpy(float) if features else np.zeros(0)
    std = usable[features].std().replace(0, 1).fillna(1).to_numpy(float) if features else np.ones(0)
    coef = {}
    for g in grid:
        e = usable[np.isfinite(usable[g])]
        if e.kind.nunique() < 3:
            continue
        w = 1.0 / e.groupby("kind").kind.transform("size").to_numpy(float)
        y = e[g].to_numpy(float)
        if features:
            z = np.c_[np.ones(len(e)), (e[features].to_numpy(float) - mean) / std]
            reg = alpha * w.sum() * np.diag(np.r_[0.0, np.ones(len(features))])
            coef[g] = np.linalg.solve(z.T @ (z * w[:, None]) + reg, z.T @ (w * y))
        else:
            coef[g] = np.r_[np.sum(w * y) / np.sum(w)]
    points = np.array(sorted(coef))

    def predict(f: pd.DataFrame) -> np.ndarray:
        out = lookup(f)
        if not len(points):
            return out
        for _, idx in f.reset_index(drop=True).groupby(["k", "draw"], sort=False).indices.items():
            row = f.iloc[idx[0]]
            z = (row[features].to_numpy(float) - mean) / std if features else np.zeros(0)
            if not np.isfinite(z).all():
                z = np.zeros(len(features))                      # no curves: the plain offset
            offset = np.array([coef[g] @ np.r_[1.0, z] for g in points])
            u = f.u.to_numpy()[idx]
            out[idx] += np.interp(u, np.r_[1.0, points], np.r_[0.0, offset]) * (u > 1.0)
        return out

    predict.coef = {float(g): c.round(4).tolist() for g, c in coef.items()}
    return predict


def fit_stretch(train: pd.DataFrame, cfg: dict):
    """The lookup curve (median over old kinds) up to the lab cut; past it, run faster or slower by one factor per new
    kind: health(u) = lookup(1 + (u - 1) s) for u > 1. Each old kind's s is the one (on a grid from e^-2 to e^2) that
    best fits its cars past the cut; log s is then predicted from the episode's inputs (cfg features) by ridge
    regression over the old kinds' episodes, each kind weighted equally. A knee kind is a large s."""
    features, alpha, x = cfg.get("features", []), cfg.get("alpha", 1.0), cfg.get("x", "u")
    base = fit_scaled_clock(train, {"across": "median", "x": x})
    lookup = lambda f: base(pd.DataFrame({x: f["u"].to_numpy()}))
    factors = np.exp(np.linspace(-2, 2, 81))
    train = train.assign(u=train[x].to_numpy())
    past = train[train.u > 1.0]
    target = {}
    for kind, t in past.groupby("kind"):
        u, h = t.u.to_numpy(), t.health.to_numpy()
        err = [np.abs(lookup(pd.DataFrame({"u": 1 + (u - 1) * f})) - h).mean() for f in factors]
        target[kind] = np.log(factors[int(np.argmin(err))])
    keys = ["kind", "k", "draw"]
    eps = train.groupby(keys, sort=False)[features].first().reset_index() if features else \
        train[keys].drop_duplicates().reset_index(drop=True)
    eps = eps[eps.kind.isin(target)].dropna(subset=features)
    eps["y"] = eps.kind.map(target)
    w = 1.0 / eps.groupby("kind").kind.transform("size").to_numpy(float)
    mean = eps[features].mean().to_numpy(float) if features else np.zeros(0)
    std = eps[features].std().replace(0, 1).fillna(1).to_numpy(float) if features else np.ones(0)
    z = np.c_[np.ones(len(eps)), (eps[features].to_numpy(float) - mean) / std]
    reg = alpha * w.sum() * np.diag(np.r_[0.0, np.ones(len(features))])
    b = np.linalg.solve(z.T @ (z * w[:, None]) + reg, z.T @ (w * eps.y.to_numpy(float)))

    def predict(f: pd.DataFrame) -> np.ndarray:
        values = f[features].to_numpy(float) if features else np.zeros((len(f), 0))
        zf = (values - mean) / std
        log_s = np.c_[np.ones(len(f)), np.nan_to_num(zf)] @ b
        log_s = np.where(np.isfinite(zf).all(1), log_s, b[0])          # no curves: the typical factor
        u = f[x].to_numpy()
        stretched = np.where(u > 1, 1 + (u - 1) * np.exp(np.clip(log_s, -2, 2)), u)
        return lookup(pd.DataFrame({"u": stretched}))

    predict.coef = b.round(3).tolist()
    predict.targets = {k: round(float(np.exp(v)), 2) for k, v in target.items()}
    return predict


class SequenceNet(nn.Module):
    """Reads a car's charging history (channels x steps) with a 1D convolution ("conv") or a GRU ("gru"), then a
    small MLP on [what it read, the other inputs]."""

    def __init__(self, channels: int, n_other: int, arch: str, hidden: int):
        super().__init__()
        self.arch = arch
        if arch == "conv":
            self.read = nn.Sequential(nn.Conv1d(channels, hidden, 3, padding=1), nn.ReLU(),
                                      nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU())
        else:
            self.read = nn.GRU(channels, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden + n_other if arch == "conv" else hidden + n_other, 32),
                                  nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, seq, other):                          # seq: batch x channels x steps
        if self.arch == "conv":
            h = self.read(seq)
            z = torch.cat([h.mean(2), h[:, :, -1]], 1)      # the whole history and its latest step
        else:
            _, last = self.read(seq.transpose(1, 2))
            z = last[0]
        return self.head(torch.cat([z, other], 1)).squeeze(1)


def fit_sequence(train: pd.DataFrame, cfg: dict):
    """Health from the car's charging history (curve_features.HISTORY_*) plus other inputs (cfg inputs, e.g. u),
    trained like fit_mlp: batches with an equal share of every old kind, Huber loss, an ensemble of seeds. Moments
    without a history (a kind without charge curves) get the lookup curve."""
    from curve_features import HISTORY_CHANNELS, HISTORY_COLUMNS, HISTORY_STEPS, LAB_SCALED_HISTORY
    other_cols, arch = cfg.get("inputs", ["u"]), cfg.get("arch", "conv")
    if cfg.get("history") == "lab":                     # the history in lab units instead of raw
        HISTORY_COLUMNS = LAB_SCALED_HISTORY
    fallback = fit_scaled_clock(train, {"across": "median"})
    one_model = cfg.get("fill_missing", False)
    if one_model:   # one network for every car: no curves -> curve inputs 0 and has_curves = 0 (an input)
        train = train.assign(**{c: train[c].fillna(0) for c in HISTORY_COLUMNS + other_cols})
    else:
        train = train.dropna(subset=HISTORY_COLUMNS + other_cols)
    kinds = sorted(train.kind.unique())
    C, T = len(HISTORY_CHANNELS), HISTORY_STEPS

    def tensors(f):
        seq = f[HISTORY_COLUMNS].to_numpy(np.float32).reshape(len(f), T, C).transpose(0, 2, 1)
        return torch.tensor(np.ascontiguousarray(seq)), torch.tensor(f[other_cols].to_numpy(np.float32))

    data = {k: tensors(train[train.kind == k]) + (torch.tensor(train.loc[train.kind == k, "health"]
                                                               .to_numpy(np.float32)),) for k in kinds}
    allseq = torch.cat([d[0] for d in data.values()])
    allo = torch.cat([d[1] for d in data.values()])
    smean, sstd = allseq.mean((0, 2), keepdim=True), allseq.std((0, 2), keepdim=True).clamp_min(1e-6)
    omean, ostd = allo.mean(0), allo.std(0).clamp_min(1e-6)
    # Early stopping: a fifth of the old kinds (never the test kind, which is not in train) is held out for
    # validation; the loss on them (each kind weighted equally) is checked every eval_every steps, the best
    # checkpoint is kept, and training stops after `patience` checks without improvement.
    val_kinds = set(np.random.default_rng(cfg.get("val_seed", 0)).permutation(kinds)[:max(1, len(kinds) // 5)].tolist())
    fit_kinds = [k for k in kinds if k not in val_kinds]
    val = {}
    for k in val_kinds:
        n = len(data[k][2])
        pick = np.random.default_rng(1).choice(n, min(n, 5000), replace=False)
        val[k] = ((data[k][0][pick] - smean) / sstd, (data[k][1][pick] - omean) / ostd, data[k][2][pick])
    nets = []
    for seed in range(cfg.get("ensemble", 3)):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = SequenceNet(C, len(other_cols), arch, cfg.get("hidden", 16))
        opt = torch.optim.Adam(net.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("wd", 1e-4))
        loss_fn = nn.HuberLoss(delta=cfg.get("delta", 0.02))
        per = max(cfg.get("batch", 4096) // len(fit_kinds), 1)
        best, best_state, waited = np.inf, None, 0
        for step in range(1, cfg.get("max_steps", 8000) + 1):
            pick = {k: rng.integers(len(data[k][2]), size=per) for k in fit_kinds}
            bs = (torch.cat([data[k][0][i] for k, i in pick.items()]) - smean) / sstd
            bo = (torch.cat([data[k][1][i] for k, i in pick.items()]) - omean) / ostd
            by = torch.cat([data[k][2][i] for k, i in pick.items()])
            loss = loss_fn(net(bs, bo), by)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % cfg.get("eval_every", 100) == 0:
                with torch.no_grad():
                    v = float(np.mean([loss_fn(net(a, b), y).item() for a, b, y in val.values()]))
                if v < best - 1e-6:
                    best, best_state, waited = v, {n_: t.clone() for n_, t in net.state_dict().items()}, 0
                else:
                    waited += 1
                    if waited >= cfg.get("patience", 10):
                        break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.stopped_at, net.best_val = step, best
        nets.append(net)

    @torch.no_grad()
    def predict(f: pd.DataFrame) -> np.ndarray:
        missing = (~np.isfinite(f[HISTORY_COLUMNS + other_cols].to_numpy(np.float32)).all(1) if not one_model
                   else np.zeros(len(f), bool))
        seq, other = tensors(f.fillna(0))
        seq, other = (seq - smean) / sstd, (other - omean) / ostd
        out = np.mean([n(seq, other).numpy() for n in nets], 0)
        return np.where(missing, fallback(f), out)

    return predict


def fit_guard(train: pd.DataFrame, cfg: dict):
    """Use a model on a new kind only if it passes a check on that kind's lab cells: on the lab cells' own moments up
    to the cut (is_lab = 1, true health known), its mean error must not exceed the fallback's (the lookup curve) by
    more than cfg margin (default 1.0 = no worse). Otherwise the whole episode gets the fallback."""
    model, fallback = FITTERS[cfg["model"]["fit"]](train, cfg["model"]), FITTERS[cfg["fallback"]["fit"]](train,
                                                                                                         cfg["fallback"])
    margin = cfg.get("margin", 1.0)

    def predict(f: pd.DataFrame) -> np.ndarray:
        pm, pf = model(f), fallback(f)
        out = pm.copy()
        if "is_lab" not in f:
            return out
        h, lab = f.health.to_numpy(), (f.is_lab == 1).to_numpy()
        for _, idx in f.reset_index(drop=True).groupby(["k", "draw"], sort=False).indices.items():
            check = idx[lab[idx]]
            if len(check) == 0:
                continue
            if np.abs(pm[check] - h[check]).mean() > margin * np.abs(pf[check] - h[check]).mean():
                out[idx] = pf[idx]
        return out

    return predict


class Accel(nn.Module):
    def __init__(self, n_usage: int, n_curve: int, hidden: int, depth: int):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(n_usage))
        layers, width = [], 1 + n_curve
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.Tanh()]
            width = hidden
        self.curve = nn.Sequential(*layers, nn.Linear(width, 1))
        self.n_usage = n_usage

    def forward(self, x):
        u, z, rest = x[:, :1], x[:, 1:1 + self.n_usage], x[:, 1 + self.n_usage:]
        speed = torch.exp((z @ self.beta).clamp(-1.5, 1.5)).unsqueeze(1)
        return self.curve(torch.cat([torch.log1p(u * speed), rest], 1)).squeeze(1)


def fit_accel(train: pd.DataFrame, cfg: dict):
    """Inputs are not standardised for u and usage (their zero means "same as the lab"); curve inputs are."""
    usage, extra = cfg["usage"], cfg.get("curve_inputs", [])
    cols = ["u"] + usage + extra
    kinds = sorted(train.kind.unique())
    x = {k: torch.tensor(train.loc[train.kind == k, cols].to_numpy(np.float32)) for k in kinds}
    y = {k: torch.tensor(train.loc[train.kind == k, "health"].to_numpy(np.float32)) for k in kinds}
    allx = torch.cat(list(x.values()))
    mean, std = torch.zeros(len(cols)), torch.ones(len(cols))
    if extra:
        mean[1 + len(usage):] = allx[:, 1 + len(usage):].mean(0)
        std[1 + len(usage):] = allx[:, 1 + len(usage):].std(0).clamp_min(1e-6)
    nets = []
    for seed in range(cfg.get("ensemble", 1)):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Accel(len(usage), len(extra), cfg.get("hidden", 32), cfg.get("depth", 2))
        opt = torch.optim.Adam([{"params": net.curve.parameters(), "weight_decay": cfg.get("wd", 1e-4)},
                                {"params": [net.beta], "weight_decay": cfg.get("beta_wd", 0.0)}], lr=cfg.get("lr", 1e-3))
        loss_fn = nn.HuberLoss(delta=cfg.get("delta", 0.02))
        per = max(cfg.get("batch", 1024) // len(kinds), 1)
        for _ in range(cfg.get("steps", 4000)):
            pick = {k: rng.integers(len(v), size=per) for k, v in x.items()}
            bx = (torch.cat([x[k][i] for k, i in pick.items()]) - mean) / std
            by = torch.cat([y[k][i] for k, i in pick.items()])
            loss = loss_fn(net(bx), by)
            opt.zero_grad()
            loss.backward()
            opt.step()
        nets.append(net)

    @torch.no_grad()
    def predict(f: pd.DataFrame) -> np.ndarray:
        fx = (torch.tensor(f[cols].to_numpy(np.float32)) - mean) / std
        return np.mean([n(fx).numpy() for n in nets], 0)

    predict.betas = [n.beta.detach().numpy().round(3).tolist() for n in nets]
    return predict


def fit_ensemble(train: pd.DataFrame, cfg: dict):
    """The mean of several methods' estimates (each fitted on the same old kinds)."""
    members = [FITTERS[m["fit"]](train, m) for m in cfg["members"]]
    return lambda f: np.mean([m(f) for m in members], 0)


def fit_column(train: pd.DataFrame, cfg: dict):
    """A training-free estimate read straight from one column (cfg["column"]) plus cfg["offset"], e.g. the window
    charge relative to the first charge. Readings without that column get the lookup curve over the old kinds."""
    fallback = fit_scaled_clock(train, {"across": "median"})
    col, offset = cfg["column"], cfg.get("offset", 0.0)

    def predict(f: pd.DataFrame) -> np.ndarray:
        v = f[col].to_numpy(float) + offset
        return np.where(np.isfinite(v), np.clip(v, 0.3, 1.1), fallback(f))

    return predict



FITTERS = {"guard": fit_guard, "sequence": fit_sequence, "stretch": fit_stretch, "knots": fit_knots, "band": fit_calibrated_band, "accel": fit_accel, "ensemble": fit_ensemble, "clock": fit_clock, "scaled_clock": fit_scaled_clock, "mlp": fit_mlp, "column": fit_column, "kernel_clock": fit_kernel_clock,
           "predict_100": lambda train, cfg: (lambda f: np.ones(len(f)))}
