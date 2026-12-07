"""Step 1: the charge measurement. No training.

A charge stretch's counted charge dq, divided by the charge a NEW cell of the kind takes between the same two resting
voltages (the new-cell charge a), is the cell's capacity ratio: its health. The new-cell charge comes from a curve
Qfull(V), the charge a new cell needs to fill up from resting voltage V, fitted for each car on
  - the lab cells' labelled charges within the lab budget (dq divided by the health label), and
  - the first N charges of every OTHER car of the kind, taken as new (health 1, no label): every car was new once.
A car never enters its own reference. Its health at a moment is the least-squares ratio sum(a dq) / sum(a^2) over its
last W usable charges known by then, kept within [0.3, 1.2], then a running minimum from 100% (health only falls).
Only charges are used: the charger controls them, while driving is uncontrolled.
N and W are chosen per held kind and k on the old kinds only (choose_n_and_w).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from protocol import KINDS, LAB_CELL_COUNTS, LOWEST_HEALTH, cell_mae, draw_lab_cells
from stretches import Kind

VOLTAGE_KNOTS = np.linspace(0, 1, 41)    # Qfull is piecewise linear in the normalised voltage
MIN_REFERENCE = 20                      # with fewer reference charges no curve is fitted and the car reads 100%
HEALTH_RANGE = (0.3, 1.2)
FIRST_CHARGES = [0, 10, 30]             # candidates for N
WINDOWS = [20, 50]                      # candidates for W


def interp_weights(v: np.ndarray) -> np.ndarray:
    """Rows of weights such that weights @ knots is the piecewise-linear curve at the voltages v."""
    w = np.zeros((len(v), len(VOLTAGE_KNOTS)))
    position = np.clip(v, 0, 1) * (len(VOLTAGE_KNOTS) - 1)
    low = np.minimum(position.astype(int), len(VOLTAGE_KNOTS) - 2)
    w[np.arange(len(v)), low] = 1 - (position - low)
    w[np.arange(len(v)), low + 1] = position - low
    return w


def new_cell_curve(v1: np.ndarray, v2: np.ndarray, new_charge: np.ndarray) -> np.ndarray:
    """Knots of Qfull(V) such that Qfull(v1) - Qfull(v2) fits the new-cell charges (least squares), kept smooth
    (second differences) and pinned to 0 at a full cell (V = 1)."""
    a = interp_weights(v1) - interp_weights(v2)
    smooth = np.diff(np.eye(len(VOLTAGE_KNOTS)), 2, axis=0)
    full_is_zero = np.eye(len(VOLTAGE_KNOTS))[-1:] * 10
    lhs = np.vstack([a, smooth, full_is_zero])
    rhs = np.r_[new_charge, np.zeros(len(smooth) + 1)]
    return np.linalg.lstsq(lhs, rhs, rcond=None)[0]


@dataclass
class Episode:
    """One episode: a kind plays the new kind with k lab cells; every other cell of it is a car."""
    k: int
    draw: int
    lab: list                 # the lab cells
    cars: list                # every other cell, in name order
    car_rows: list            # per car: its stretches (rows of the kind's table), in time order
    new_charge: np.ndarray    # per row of the kind's table: a, set on the cars' charges that have a reference
    usable: list              # per car: its charges with a value of a, in time order
    seen: list                # per car, per stretch: how many of its usable charges are known by then

    @property
    def moment_rows(self) -> np.ndarray:
        return np.concatenate(self.car_rows)

    @property
    def car_of_row(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.cars)), [len(r) for r in self.car_rows])


def build_episode(kind: Kind, k: int, draw: int, first_charges: int, budget: int) -> Episode | None:
    """The kind plays the new kind with k lab cells; each car gets its own reference curve (lab charges within the
    budget plus the other cars' first N charges) and the new-cell charge a of each of its charges."""
    if k > len(kind.lab_candidates):
        return None
    lab = draw_lab_cells(kind.lab_candidates, kind.name, k, draw)
    t = kind.table
    v1, v2, dq, health = t.v1.to_numpy(), t.v2.to_numpy(), t.dq.to_numpy(), t.health.to_numpy()
    is_charge = t.direction.to_numpy() == 1
    lab_charges = np.flatnonzero(t.cell.isin(lab).to_numpy() & kind.lab_rows[budget] & is_charge & ~np.isnan(health))
    cars = [cell for cell in kind.rows if cell not in lab]
    charges = {car: kind.rows[car][is_charge[kind.rows[car]]] for car in cars}
    new_charge = np.full(len(t), np.nan)
    for car in cars:
        others_first = np.concatenate([charges[o][:first_charges] for o in cars if o != car] + [np.zeros(0, int)])
        reference = np.r_[lab_charges, others_first]
        if len(reference) >= MIN_REFERENCE and len(charges[car]):
            # a lab charge divided by its health label is a new cell's charge; other cars' first charges count as new
            as_new = dq[reference] / np.r_[health[lab_charges], np.ones(len(others_first))]
            curve = new_cell_curve(v1[reference], v2[reference], as_new)
            own = charges[car]
            new_charge[own] = (interp_weights(v1[own]) - interp_weights(v2[own])) @ curve
    car_rows = [kind.rows[car] for car in cars]
    usable = np.isfinite(new_charge)
    return Episode(k, draw, lab, cars, car_rows, new_charge, usable=[rows[usable[rows]] for rows in car_rows],
                   seen=[np.cumsum(usable[rows]) for rows in car_rows])


def windows(usable: list, seen: list, w: int) -> tuple[np.ndarray, np.ndarray]:
    """For every stretch of every car (cars in order): the rows of the car's last w usable charges known by then.
    valid marks the filled slots; while a car has seen fewer than w charges, the first slots stay empty."""
    rows, valid = [], []
    for charges, count in zip(usable, seen):
        position = count[:, None] - w + np.arange(w)          # position in the car's list of usable charges
        filled = position >= 0
        r = np.zeros(position.shape, int)
        r[filled] = charges[position[filled]]
        rows.append(r)
        valid.append(filled)
    return np.concatenate(rows), np.concatenate(valid)


def swap_charges(usable: list) -> list:
    """Swap test: each car's usable charges replaced by the next car's (the last car takes the first's), resampled to
    the same number in time order. Each charge keeps the a of its own car's reference."""
    fed = [j for j, charges in enumerate(usable) if len(charges)]
    swapped = list(usable)
    for j, donor in zip(fed, fed[1:] + fed[:1]):
        n, given = len(usable[j]), usable[donor]
        swapped[j] = given[np.arange(n) * len(given) // n]
    return swapped


def running_min(health: np.ndarray, groups) -> np.ndarray:
    """Health only falls: the running minimum within each group (a car of one episode), rows in time order."""
    return pd.Series(health).groupby(groups, sort=False).cummin().to_numpy()


def charge_estimate(kind: Kind, ep: Episode, rows: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Health at every stretch of the cars from the window's charges (rows, valid: from windows)."""
    estimate = np.ones(len(rows))                     # before a car's first usable charge it reads 100%
    some = valid.any(1)
    a = np.where(valid[some], ep.new_charge[rows[some]], 0)
    dq = np.where(valid[some], kind.table.dq.to_numpy()[rows[some]], 0)
    estimate[some] = np.clip((a * dq).sum(1) / (a ** 2).sum(1), *HEALTH_RANGE)
    return running_min(np.minimum(estimate, 1.0), ep.car_of_row)


def candidate_errors(kind: Kind, k: int, draw: int, first_charges: int) -> list[dict]:
    """The 100-70 error of the charge measurement for this N and every W, on one episode of the kind. Always with the
    budget-95 lab data, as in the run that chose N and W."""
    ep = build_episode(kind, k, draw, first_charges, budget=95)
    if ep is None or not ep.cars:
        return []
    health = kind.table.health_known.to_numpy()[ep.moment_rows]
    cell = kind.table.cell.to_numpy()[ep.moment_rows]
    scored = health >= LOWEST_HEALTH
    if not scored.any():
        return []
    errors = []
    for w in WINDOWS:
        estimate = charge_estimate(kind, ep, *windows(ep.usable, ep.seen, w))
        errors.append({"kind": kind.name, "k": k, "draw": draw, "N": first_charges, "W": w,
                       "error": cell_mae(health[scored], estimate[scored], cell[scored])})
    return errors


def choose_n_and_w(errors: pd.DataFrame) -> dict:
    """(N, W) for each held kind and k, chosen on the old kinds only: each old kind's error (mean over its draws),
    then the median over the old kinds, so that one broken kind cannot decide. Ties go to the smaller N, then W."""
    per_kind = errors.groupby(["kind", "k", "N", "W"]).error.mean().reset_index()
    choice = {}
    for held in KINDS:
        for k in LAB_CELL_COUNTS:
            old = per_kind[(per_kind.kind != held) & (per_kind.k == k)]
            n, w = old.groupby(["N", "W"]).error.median().idxmin()
            choice[held, k] = (int(n), int(w))
    return choice
