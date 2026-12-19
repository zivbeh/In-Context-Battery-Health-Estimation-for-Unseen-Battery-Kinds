"""The evaluation protocol shared by every method: kinds, lab-cell draws, the lab cut, the inputs, and scoring.

One kind plays the new kind. From it, k lab cells are drawn (k = 1, 2, 4, 8; 5 draws per k); they are labelled until
their health first falls below the lab cut (95%). Every other cell of the new kind is a test cell: never labelled,
estimated at every capacity measurement of its record from 100% down to 70% health. Every other kind whose cell model
differs is an old kind, labelled over its whole life, and is the only data used to train a method.

Inputs a method may use at a test cell's reading (columns of an episode):
  u          the cell's charge throughput over the lab cells' median throughput at the cut (the lab clock)
  u_ctx_cv   the lab clock adjusted to the cell's usage: a ridge regression of each lab cell's log throughput at the
             cut on its usage (C-rates, temperature, depth of discharge), penalty chosen by leaving one lab cell out
             among {0.3, 1, 3, 10, no usage}
  has_curves whether the cell has full charge curves
  hist*_*    the cell's charge-curve history (curve_features.py), 7 quantities at 8 points of its life so far
Other columns (u_fit, v, shape_*, usage_*, ...) are computed for every episode as well.
Old kinds play the new kind in training episodes the same way (8 draws per k), so the inputs mean the same in
training and test.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from curve_features import (FEATURES as CURVE_FEATURES, calibrated, car_features, car_history, episode_features,
                            lab_calibration, lab_change, lab_scaled_history)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LIFE = DATA / "life"                                   # written by core/life.py
MIN_WINDOW = 0.8                # volts a curve must span to count as a full charge curve
BREAK_IN = 0.98                 # a cell's moments before it first reaches this health are break-in, dropped

LAB_CELL_COUNTS = [1, 2, 4, 8]
TEST_DRAWS = range(5)
TRAINING_DRAWS = range(100, 108)
LOWEST_HEALTH = 0.70
MOMENTS_PER_CELL = 200          # each cell is thinned to at most this many moments, evenly spaced in throughput
SHAPE_LEVELS = [0.99, 0.98, 0.97, 0.96]
CONTEXT_PENALTIES = [0.3, 1.0, 3.0, 10.0]
BANDS = [("100-95", 0.95, 1.01), ("95-90", 0.90, 0.95), ("90-85", 0.85, 0.90), ("85-80", 0.80, 0.85),
         ("80-70", 0.70, 0.80), ("100-70", 0.70, 1.01), ("below cut", 0.70, None)]

# A kind is useful when it can supply 4 lab cells that reach 95% and still has cells that age well past it.
USEFUL = {"min_cells": 6, "min_reach95": 4, "min_reach90": 3}
USAGE = ["c_dis", "c_ch", "temp", "dod"]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    moments = pd.read_parquet(LIFE / "moments.parquet")
    # break-in (capacity still rising) is not wear
    reached = moments.health.ge(BREAK_IN).groupby([moments.kind, moments.cell]).cummax()
    moments = moments[reached].reset_index(drop=True)
    moments = thin(moments)
    cells = moments.groupby(["kind", "cell"], sort=False).agg(
        group=("group", "first"), min_health=("health", "min"), n=("health", "size")).reset_index()
    return moments, cells


def thin(moments: pd.DataFrame) -> pd.DataFrame:
    """At most MOMENTS_PER_CELL moments per cell, evenly spaced in throughput, so a densely logged cell or kind does
    not outweigh the others in training (scoring already averages within cells first)."""
    keep = []
    for _, c in moments.groupby(["kind", "cell"], sort=False):
        if len(c) <= MOMENTS_PER_CELL:
            keep.append(c.index.to_numpy())
        else:
            targets = np.linspace(c.efc.iloc[0], c.efc.iloc[-1], MOMENTS_PER_CELL)
            idx = np.unique(np.searchsorted(c.efc.to_numpy(), targets).clip(0, len(c) - 1))
            keep.append(c.index.to_numpy()[idx])
    return moments.loc[np.concatenate(keep)].reset_index(drop=True)


def useful_kinds(cells: pd.DataFrame) -> list[str]:
    s = cells.groupby("kind").agg(n=("cell", "size"), r95=("min_health", lambda x: (x < 0.95).sum()),
                                  r90=("min_health", lambda x: (x < 0.90).sum()))
    ok = (s.n >= USEFUL["min_cells"]) & (s.r95 >= USEFUL["min_reach95"]) & (s.r90 >= USEFUL["min_reach90"])
    return sorted(s.index[ok])


@dataclass
class Kind:
    name: str
    group: str
    m: pd.DataFrame            # its moments, sorted by cell and throughput
    cut_efc: dict              # cut level -> cell -> throughput at the first moment below the cut (lab candidates)
    cut_days: dict
    level_efc: dict            # shape level -> cell -> throughput at the first moment below it
    cut_usage: dict            # cut level -> cell -> usage averages at the cut
    curves: dict = field(default_factory=dict)   # cell -> its voltage curves (with health), by throughput


def crossing(health: np.ndarray, level: float) -> int | None:
    """Index of the first moment below level after the cell has been above it (level + 2 points, at most 99.9%):
    some cells start below their peak and rise over a break-in, which is not a fall below the level."""
    above = np.flatnonzero(health >= min(level + 0.02, 0.999))
    if not len(above):
        return None
    below = np.flatnonzero(health[above[0]:] < level)
    return int(above[0] + below[0]) if len(below) else None


def first_below(m: pd.DataFrame, level: float, column: str) -> dict:
    out = {}
    for cell, c in m.groupby("cell", sort=False):
        i = crossing(c.health.to_numpy(), level)
        if i is not None:
            out[cell] = float(c[column].iloc[i])
    return out


def usage_at_cut(m: pd.DataFrame, level: float) -> dict:
    out = {}
    for cell, c in m.groupby("cell", sort=False):
        i = crossing(c.health.to_numpy(), level)
        if i is not None:
            out[cell] = {u: float(c[u].iloc[i]) for u in USAGE}
    return out


def load_curves(moments: pd.DataFrame) -> pd.DataFrame | None:
    """The voltage curves at capacity measurements, with the health label of the same moment."""
    path = LIFE / "curves.parquet"
    if not path.exists():
        return None
    cv = pd.read_parquet(path)
    # A curve over less than MIN_WINDOW volts is a partial cycle (e.g. RWTH's 3.5-3.9 V), not a full charge curve.
    cv = cv[(cv.v_high - cv.v_low) >= MIN_WINDOW]
    labels = pd.read_parquet(LIFE / "moments.parquet", columns=["kind", "cell", "efc", "health"])
    labels["efc"] = labels.efc.astype("float32")
    return cv.merge(labels.drop_duplicates(["kind", "cell", "efc"]), on=["kind", "cell", "efc"], how="inner")


def kind_data(moments: pd.DataFrame, name: str, curves: pd.DataFrame | None = None) -> Kind:
    m = moments[moments.kind == name].reset_index(drop=True)
    for u in USAGE:
        if u not in m:
            m[u] = np.nan
    cuts = {0.90, 0.95, 0.96, 0.97, 0.98, 0.99}
    return Kind(name=name, group=m.group.iloc[0], m=m,
                cut_efc={c: first_below(m, c, "efc") for c in cuts},
                cut_days={c: first_below(m, c, "days") for c in cuts},
                level_efc={lv: first_below(m, lv, "efc") for lv in SHAPE_LEVELS},
                cut_usage={c: usage_at_cut(m, c) for c in cuts},
                curves={} if curves is None else {c: g.sort_values("efc") for c, g in
                                                  curves[curves.kind == name].groupby("cell")})


def draw_lab_cells(kind: Kind, cut: float, k: int, draw: int) -> list | None:
    candidates = sorted(kind.cut_efc[cut])
    if len(candidates) < k:
        return None
    seed = [int.from_bytes(kind.name.encode()[:8].ljust(8, b"\0"), "little") % (2 ** 31), k, draw, int(cut * 100)]
    return sorted(np.random.default_rng(seed).choice(candidates, k, replace=False).tolist())


def episode(kind: Kind, cut: float, k: int, draw: int) -> pd.DataFrame | None:
    """The cars' moments of one episode with every input a method may use, the label, and the episode's identity."""
    lab = draw_lab_cells(kind, cut, k, draw)
    if lab is None:
        return None
    cars = kind.m[~kind.m.cell.isin(lab)]
    if cars.empty:
        return None
    s_efc = max(np.median([kind.cut_efc[cut][c] for c in lab]), 1e-6)
    fits = []
    for c in lab:                         # a line through each lab cell's labels from 100% to the cut, anchored at 1
        cm = kind.m[(kind.m.cell == c) & (kind.m.efc <= kind.cut_efc[cut][c])]
        a = ((1 - cm.health) * cm.efc).sum() / max((cm.efc ** 2).sum(), 1e-12)
        fits.append((1 - cut) / a if a > 0 else kind.cut_efc[cut][c])
    s_fit = max(np.median(fits), 1e-6)
    s_days = max(np.median([kind.cut_days[cut][c] for c in lab]), 1e-6)
    f = rows_frame(kind, cut, k, draw, lab, cars, s_efc, s_fit, s_days)
    # The lab cells' own moments up to the cut ride along (is_lab = 1); they are never scored and never trained on.
    lab_rows = kind.m[kind.m.cell.isin(lab)]
    lab_rows = lab_rows[lab_rows.efc <= lab_rows.cell.map(kind.cut_efc[cut])]
    f = pd.concat([f.assign(is_lab=0), rows_frame(kind, cut, k, draw, lab, lab_rows, s_efc, s_fit, s_days)
                   .assign(is_lab=1)], ignore_index=True)
    return f


def rows_frame(kind: Kind, cut: float, k: int, draw: int, lab: list, cars: pd.DataFrame, s_efc: float, s_fit: float,
               s_days: float) -> pd.DataFrame:
    """Every input a method may use, for the given moments (the cars', or the lab cells' own up to the cut)."""
    f = pd.DataFrame({"kind": kind.name, "cell": cars.cell.to_numpy(), "health": cars.health.to_numpy(),
                      "efc": cars.efc.to_numpy(), "days": cars.days.to_numpy(),
                      "u": np.clip(cars.efc.to_numpy() / s_efc, 0, 20),
                      "u_fit": np.clip(cars.efc.to_numpy() / s_fit, 0, 20),
                      "v": np.clip(cars.days.to_numpy() / s_days, 0, 20), "k": float(k), "draw": draw,
                      "log_s": np.log(s_efc), "log_sd": np.log(s_days), "lab_cells": " ".join(lab)})
    for u in USAGE:                       # the car's usage so far against the lab cells' usage up to their cut
        lab_value = np.nanmedian([kind.cut_usage[cut][c][u] for c in lab]) if any(
            np.isfinite(kind.cut_usage[cut][c][u]) for c in lab) else np.nan
        car = cars[u].to_numpy(float)
        if u == "temp":
            rel = (car - lab_value) / 10
            f["usage_temp"] = np.clip(np.nan_to_num(rel, nan=0.0), -3, 3)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.log(car / lab_value)
            f[f"usage_{u}"] = np.clip(np.nan_to_num(rel, nan=0.0, posinf=0.0, neginf=0.0), -3, 3)
    for penalty in CONTEXT_PENALTIES:
        f[f"u_ctx_{penalty:g}"] = np.clip(cars.efc.to_numpy() / context_scale(kind, cut, lab, cars, s_efc, penalty),
                                          0, 20)
    chosen = choose_penalty(kind, cut, lab)
    scale = np.full(len(cars), s_efc) if chosen is None else context_scale(kind, cut, lab, cars, s_efc, chosen)
    f["u_ctx_cv"] = np.clip(cars.efc.to_numpy() / scale, 0, 20)
    f["ctx_penalty"] = np.inf if chosen is None else chosen
    # time per unit of use against the lab cells': a car that rests more per cycle also ages with time
    f["usage_rest"] = np.clip(np.log((f.v + 0.05) / (f.u + 0.05)), -3, 3)
    # charge information: the lab cells' curve changes to the cut, and the test cell's own charging
    for name, value in episode_features(kind.curves, lab, kind.cut_efc[cut]).items():
        f[name] = value
    car = car_features(kind.curves, cars)       # the car's own charging after the lab stopped
    for name in car:
        f[name] = car[name].to_numpy()
    hist = car_history(kind.curves, cars)       # the car's charging history, for the sequence models
    scaled = lab_scaled_history(hist, lab_change(kind.curves, lab, kind.cut_efc[cut]))   # in lab units
    f = pd.concat([f, hist.set_axis(f.index), scaled.set_axis(f.index)], axis=1)
    # whether this car has full charge curves at all (no: the model must rely on the clock alone)
    f["has_curves"] = np.isfinite(hist.to_numpy()).all(1).astype("float32")
    cal = calibrated(car, lab_calibration(kind.curves, lab, kind.cut_efc[cut]))   # lab-calibrated health
    for name in cal:
        f[name] = cal[name].to_numpy()
    for level in SHAPE_LEVELS:            # how the lab cells reached the cut, relative to the cut
        name = f"shape_{int(level * 100)}"
        if level > cut:
            reached = [kind.level_efc[level].get(c, np.nan) for c in lab]
            f[name] = np.clip(np.nanmedian(reached) / s_efc, 0, 1.5) if np.isfinite(reached).any() else 1.0
        else:
            f[name] = 1.0                 # a level at or below the cut is the cut itself
    return f


def usage_matrix(values: list[dict] | pd.DataFrame) -> np.ndarray:
    """Usage as regression inputs: log C-rates, log depth of discharge, temperature in tens of C."""
    t = pd.DataFrame(values)
    out = np.column_stack([np.log(t.c_dis.astype(float)), np.log(t.c_ch.astype(float)), t.temp.astype(float) / 10,
                           np.log(t.dod.astype(float))])
    out[~np.isfinite(out)] = np.nan
    return out


def context_scale(kind: Kind, cut: float, lab: list, cars: pd.DataFrame, s_efc: float, penalty: float) -> np.ndarray:
    """Each car's throughput at the cut, predicted from its usage by a ridge regression fitted on the lab cells
    (log throughput at the cut on standardised usage; columns a lab cell lacks are dropped). Falls back to the
    lab median when there are fewer than 3 lab cells or no usable column; capped to [1/3, 3] x the median."""
    if len(lab) < 3:
        return np.full(len(cars), s_efc)
    x = usage_matrix([kind.cut_usage[cut][c] for c in lab])
    y = np.log([kind.cut_efc[cut][c] for c in lab])
    keep = np.isfinite(x).all(0) & (np.nanstd(x, 0) > 1e-6)
    if not keep.any():
        return np.full(len(cars), s_efc)
    x = x[:, keep]
    mean, std = x.mean(0), x.std(0)
    z = (x - mean) / std
    b = np.linalg.solve(z.T @ z + penalty * len(lab) * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    car = usage_matrix(cars[USAGE])[:, keep]
    car = np.where(np.isfinite(car), car, mean)          # a car with a missing value is treated as average
    predicted = np.exp(np.log(s_efc) + ((car - mean) / std) @ b)
    return np.clip(predicted, s_efc / 3, s_efc * 3)


def choose_penalty(kind: Kind, cut: float, lab: list) -> float | None:
    """Leave one lab cell out: predict its log throughput at the cut from the others' usage, for each penalty and
    for no usage at all (the others' median, None). Returns the best; ties go to the simpler choice."""
    if len(lab) < 4:
        return None
    y = np.log([kind.cut_efc[cut][c] for c in lab])
    errors = {None: 0.0, **{p: 0.0 for p in CONTEXT_PENALTIES}}
    for i, c in enumerate(lab):
        rest = [d for d in lab if d != c]
        errors[None] += (y[i] - np.median(np.delete(y, i))) ** 2
        one = kind.m[kind.m.cell == c].iloc[:1].copy()
        for u in USAGE:
            one[u] = kind.cut_usage[cut][c][u]
        for p in CONTEXT_PENALTIES:
            s_rest = np.median([kind.cut_efc[cut][d] for d in rest])
            pred = np.log(context_scale(kind, cut, rest, one, s_rest, p)[0])
            errors[p] += (y[i] - pred) ** 2
    best = min(errors.values())
    for p in [None] + sorted(CONTEXT_PENALTIES, reverse=True):      # simplest first
        if errors[p] <= best * 1.0 + 1e-12:
            return p


def cell_mae(f: pd.DataFrame, column: str) -> float:
    error = (f[column] - f.health).abs() * 100
    return float(error.groupby(f.cell.to_numpy()).mean().mean())


def band_errors(f: pd.DataFrame, methods: list, cut: float) -> list[dict]:
    rows = []
    for band, low, high in BANDS:
        high = cut if high is None else high
        b = f[(f.health >= low) & (f.health < high)]
        if len(b):
            rows += [{"band": band, "method": method, "mae": cell_mae(b, method), "cells": b.cell.nunique()}
                     for method in methods]
    return rows


def smoothed_min(estimate: np.ndarray, f: pd.DataFrame, window: int = 5) -> np.ndarray:
    """A running median over the last `window` readings of each car, then a running minimum: a single low estimate
    is not held for the rest of the car's life."""
    keys = [f.cell.to_numpy(), f.k.to_numpy(), f.draw.to_numpy()]
    s = pd.Series(np.clip(estimate, 0.3, 1.0))
    med = s.groupby(keys, sort=False).transform(lambda x: x.rolling(window, min_periods=1).median())
    return med.groupby(keys, sort=False).cummin().to_numpy()


def running_min(estimate: np.ndarray, f: pd.DataFrame) -> np.ndarray:
    """Health only falls: a running minimum along each car's moments (already in throughput order)."""
    out = pd.Series(np.clip(estimate, 0.3, 1.0)).groupby([f.cell.to_numpy(), f.k.to_numpy(), f.draw.to_numpy()],
                                                          sort=False).cummin()
    return out.to_numpy()
