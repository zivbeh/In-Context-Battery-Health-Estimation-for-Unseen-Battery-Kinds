"""Charge information from the lab cells: how their voltage curves changed between early life and the lab cut.

Only the lab cells' curves up to the cut are used, never a car's (a car's full-cycle curve would reveal its
capacity). For one lab cell, the reference is the median of its first n curves after it first reaches 98% health (n =
1-3, a third of its curves up to the cut), the cut curve the median of its last n curves at or before the cut. Each
curve is the charge passed (Ah) at 40 voltages evenly spaced over the cell's window, on discharge (qd) and on charge
(qc). With dQ(V) = (qd_ref(V) - qd_cut(V)) / nominal, the capacity lost by the time the voltage falls to V:

  f_logvar    log10 of the variance of dQ(V) over the window (Severson et al. 2019's feature)
  f_dvd       fall of the mean discharge voltage, over the window width: polarisation / resistance growth
  f_dcc       fall of the share of the charge taken at constant current (before the top voltage): resistance growth
  f_where     mean of dQ(V) over the window, over the total loss: ~1 when the capacity is lost early in the discharge
              (high voltages), ~0 when it goes at its end
  f_where_hi  the same over the upper half of the window
  f_where_ch  the same on charge: (qc_ref(V) - qc_cut(V)) / nominal over the total loss
  f_loss      the loss over the reference discharge, (qd_total_ref - qd_total_cut) / qd_total_ref: how much of the
              5% fade the full discharge shows (it differs from the label when the label's rate differs)
An episode's value is the median over its lab cells; NaN when no lab cell has curves.
"""

import numpy as np
import pandas as pd

POINTS = 40
QD = [f"qd{k}" for k in range(POINTS)]
QC = [f"qc{k}" for k in range(POINTS)]
FEATURES = ["f_logvar", "f_dvd", "f_dcc", "f_where", "f_where_hi", "f_where_ch", "f_loss"]
CLIP = {"f_logvar": (-7, 0), "f_dvd": (-0.2, 0.2), "f_dcc": (-0.5, 0.5), "f_where": (-2, 2), "f_where_hi": (-2, 2),
        "f_where_ch": (-2, 2), "f_loss": (-0.2, 0.3)}


def cell_features(cv: pd.DataFrame, efc_cut: float) -> dict:
    """cv: one cell's curves in throughput order, with its health at each (column health)."""
    nan = {f: np.nan for f in FEATURES}
    if cv is None or cv.empty:
        return nan
    start = np.flatnonzero(cv.health.to_numpy() >= 0.98)
    before = cv.iloc[start[0] if len(start) else 0:]
    before = before[before.efc <= efc_cut + 1e-9]
    if len(before) < 2:
        return nan
    n = max(1, min(3, len(before) // 3))
    ref, cut = before.iloc[:n].median(numeric_only=True), before.iloc[-n:].median(numeric_only=True)
    nominal, span = float(ref.nominal), float(ref.v_high - ref.v_low)
    if not (nominal > 0 and span > 0):
        return nan
    dq = (ref[QD].to_numpy(float) - cut[QD].to_numpy(float)) / nominal
    dqc = (ref[QC].to_numpy(float) - cut[QC].to_numpy(float)) / nominal
    loss = (ref.qd_total - cut.qd_total) / nominal
    scale = max(abs(loss), 0.005)
    ok, okc = np.isfinite(dq), np.isfinite(dqc)
    hi = ok & (np.arange(POINTS) >= POINTS // 2)
    out = {
        "f_logvar": np.log10(np.var(dq[ok]) + 1e-7) if ok.sum() >= 5 else np.nan,
        "f_dvd": (ref.vd_mean - cut.vd_mean) / span,
        "f_dcc": (ref.qc_cc / ref.qc_total - cut.qc_cc / cut.qc_total) if ref.qc_total > 0 and cut.qc_total > 0
        else np.nan,
        "f_where": dq[ok].mean() / scale if ok.sum() >= 5 else np.nan,
        "f_where_hi": dq[hi].mean() / scale if hi.sum() >= 3 else np.nan,
        "f_where_ch": dqc[okc].mean() / scale if okc.sum() >= 5 else np.nan,
        "f_loss": (ref.qd_total - cut.qd_total) / ref.qd_total if ref.qd_total > 0 else np.nan,
    }
    return {f: float(np.clip(v, *CLIP[f])) if np.isfinite(v) else np.nan for f, v in out.items()}


def episode_features(curves: dict, lab: list, cut_efc: dict) -> dict:
    """Median over the lab cells of each feature. curves: cell -> its curves (with health); cut_efc: cell -> efc."""
    rows = [cell_features(curves.get(c), cut_efc[c]) for c in lab]
    t = pd.DataFrame(rows, columns=FEATURES)
    return {f: float(np.nanmedian(t[f])) if t[f].notna().any() else np.nan for f in FEATURES}


# The car's own charging, as a charger sees it after the lab has stopped: partial charges, never a full capacity test.
CURVE_POINTS = [4, 8, 12, 16, 20, 24, 28, 32, 36]       # the car's charge curve, sampled along the window
FINGERPRINT = [f"c0_q{k}" for k in CURVE_POINTS]       # the car's as-new charge curve shape: a chemistry fingerprint
CAR_FEATURES = ["c_mid", "c_cc", "c_win", "c_vshift", "c_trend"] + [f"c_q{k}" for k in CURVE_POINTS] + FINGERPRINT
MID = (16, 32)          # grid points 16-32: the middle of the voltage window (40%-80% of it)


def car_series(cv: pd.DataFrame) -> pd.DataFrame:
    """One car's charging features at each of its curves, relative to its as-new reference (its first full charges):
    c_mid     charge taken while the voltage rises across the middle of the window, over the same when new
    c_cc      share of a charge taken at constant current (before the top voltage), minus the same when new
    c_win     charge taken between the two voltages where the car, when new, was 20% and 80% charged, over the same
              when new: a window set by charge, so it works on flat-voltage cells (LFP) too
    c_vshift  how far up the voltage at which the car reaches half its as-new charge has moved, over the window width
    c_trend   change of c_win over the last fifth of the car's throughput so far (falling fast = a bend coming)
    """
    cols = ["efc"] + CAR_FEATURES
    if cv is None or cv.empty:
        return pd.DataFrame(columns=cols)
    qc = cv[QC].to_numpy(float, copy=True)
    cc = (cv.qc_cc / cv.qc_total).to_numpy(float)
    qc_total = cv.qc_total.to_numpy(float)
    # A charge counts only if it is a full charge: it put back at least 90% of what the cell gave out in the same
    # check-up (a charge from a part-charged state, e.g. HNEI's first half charges, is not a charge curve).
    qd_total = cv.qd_total.to_numpy(float)
    partial = np.isfinite(qd_total) & (qd_total > 0) & (qc_total < 0.9 * qd_total)
    qc[partial] = np.nan
    qc_total = np.where(partial, np.nan, qc_total)
    if np.isfinite(qc).sum(1).max(initial=0) < POINTS // 2:
        # No charge curves in this release: use the discharge curve, turned the same way round (charge still to come
        # out below each voltage, which rises with the voltage like a charge curve). No constant-current share.
        qd = cv[QD].to_numpy(float)
        qc_total = cv.qd_total.to_numpy(float)
        qc = qc_total[:, None] - qd
        cc = np.zeros(len(cv))          # unknown on discharge: held at "as new" so it carries no information
    mid = qc[:, MID[1]] - qc[:, MID[0]]
    # "As new" = the cell's first full charge, with those of its next four full charges that agree with it within 2%
    # (a cell that loses several % early keeps only its first; a glitched early charge is left out).
    valid = np.flatnonzero(np.isfinite(qc).sum(1) >= POINTS // 2)[:10]
    ref = valid[:5][np.abs(qc_total[valid[:5]] / qc_total[valid[0]] - 1) <= 0.02] if len(valid) else valid
    efc = cv.efc.to_numpy(float)
    mid0 = np.nanmedian(mid[ref]) if len(ref) else np.nan
    cc0 = np.nanmedian(cc[ref]) if len(ref) else np.nan
    out = pd.DataFrame({"efc": efc,
                        "c_mid": np.clip(mid / mid0, 0, 2) if np.isfinite(mid0) and mid0 > 0 else np.nan,
                        "c_cc": np.clip(cc - cc0, -1, 1) if np.isfinite(cc0) else np.nan})
    low, high = float(cv.v_low.iloc[0]), float(cv.v_high.iloc[0])
    grid = np.linspace(low, high, POINTS)
    if len(ref):
        q0 = np.nanmedian(qc[ref], axis=0)
        good = np.isfinite(q0)
        total0 = float(np.nanmedian(qc_total[ref]))
        for k in CURVE_POINTS:          # charge taken by each voltage, as a share of the as-new charge, minus as new
            out[f"c_q{k}"] = np.clip((qc[:, k] - q0[k]) / max(total0, 1e-9), -1, 1)
            out[f"c0_q{k}"] = np.clip(q0[k] / max(total0, 1e-9), 0, 1.5)       # as-new shape (constant per car)
        total = total0
        # voltages where the new car had taken 20%, 50%, 80% of its charge (q rises with V on the grid)
        v20, v50, v80 = np.interp([0.2 * total, 0.5 * total, 0.8 * total], q0[good], grid[good])
        win0 = 0.6 * total
        win, shift = [], []
        for q in qc:
            g = np.isfinite(q)
            if g.sum() < 5 or win0 <= 0:
                win.append(np.nan); shift.append(np.nan); continue
            a, b = np.interp([v20, v80], grid[g], q[g])
            win.append((b - a) / win0)
            shift.append((np.interp(0.5 * total, q[g], grid[g]) - v50) / (high - low))
        out["c_win"] = np.clip(win, 0, 2)
        out["c_vshift"] = np.clip(shift, -0.5, 0.5)
        w = out.c_win.ffill().to_numpy()
        past = np.interp(0.8 * efc, efc, w)                 # c_win at four fifths of the throughput so far
        out["c_trend"] = np.clip(w - past, -1, 1)
    else:
        for f in ["c_win", "c_vshift", "c_trend"] + [f"c_q{k}" for k in CURVE_POINTS] + FINGERPRINT:
            out[f] = np.nan
    return out


def car_features(curves: dict, cars: pd.DataFrame) -> pd.DataFrame:
    """For every car moment: the car's latest charging features at or before that moment (as new before its first
    curve; NaN when the car has no curves at all)."""
    new = {"c_mid": 1.0, "c_cc": 0.0, "c_win": 1.0, "c_vshift": 0.0, "c_trend": 0.0,
           **{f"c_q{k}": 0.0 for k in CURVE_POINTS}}
    out = pd.DataFrame(index=cars.index, columns=CAR_FEATURES, dtype=float)
    for cell, idx in cars.groupby("cell", sort=False).groups.items():
        s = car_series(curves.get(cell))
        if s.empty:
            continue
        efc = cars.loc[idx, "efc"].to_numpy(float)
        j = np.searchsorted(s.efc.to_numpy(), efc, side="right") - 1
        for f in CAR_FEATURES:
            v = s[f].astype(float).ffill().to_numpy()
            if f.startswith("c0_"):                       # known from the car's first charges on: constant
                out.loc[idx, f] = v[0]
            else:
                out.loc[idx, f] = np.where(j >= 0, v[np.clip(j, 0, None)], new[f])
    return out


# The lab cells calibrate the car features for the new kind: on their own curves up to the cut they have both the
# feature and the true health, so a line through "as new" (health 1 at the as-new feature value) gives this kind's
# conversion. Each car's feature is turned into an estimated health with it.
CALIBRATED = {"c_mid": ("h_mid", 1.0), "c_win": ("h_win", 1.0), "c_vshift": ("h_vshift", 0.0), "c_cc": ("h_cc", 0.0)}
CALIBRATED_FEATURES = [name for name, _ in CALIBRATED.values()]


def lab_calibration(curves: dict, lab: list, cut_efc: dict) -> dict:
    """feature -> slope b of (health - 1) on (feature - as-new value), least squares over the lab cells' curves up
    to the cut. NaN when the lab cells show no change in the feature."""
    rows = []
    for c in lab:
        cv = curves.get(c)
        if cv is None or cv.empty:
            continue
        sr = car_series(cv)
        sr["health"] = cv.health.to_numpy(float)
        rows.append(sr[sr.efc <= cut_efc[c] + 1e-9])
    out = {}
    t = pd.concat(rows) if rows else pd.DataFrame()
    for f, (_, new) in CALIBRATED.items():
        if t.empty or f not in t:
            out[f] = np.nan
            continue
        g = t[[f, "health"]].astype(float).dropna()
        x, y = g[f].to_numpy() - new, g.health.to_numpy() - 1.0
        out[f] = float((x * y).sum() / (x * x).sum()) if len(g) >= 3 and (x * x).sum() > 1e-8 else np.nan
    return out


def calibrated(car: pd.DataFrame, slopes: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=car.index)
    for f, (name, new) in CALIBRATED.items():
        out[name] = np.clip(1.0 + slopes.get(f, np.nan) * (car[f].to_numpy(float) - new), 0.3, 1.1)
    return out


# The car's charging history for the sequence models: the car features at 1/8, 2/8, ..., 8/8 of the car's throughput
# so far (the latest curve at or before each point; as new before the first curve).
HISTORY_STEPS = 8
HISTORY_CHANNELS = ["c_win", "c_vshift", "c_cc", "c_mid", "c_q8", "c_q20", "c_q32"]
HISTORY_COLUMNS = [f"hist{t}_{f}" for t in range(HISTORY_STEPS) for f in HISTORY_CHANNELS]


def car_history(curves: dict, cars: pd.DataFrame) -> pd.DataFrame:
    new = {"c_mid": 1.0, "c_cc": 0.0, "c_win": 1.0, "c_vshift": 0.0, "c_q8": 0.0, "c_q20": 0.0, "c_q32": 0.0}
    out = {c: np.full(len(cars), np.nan) for c in HISTORY_COLUMNS}
    position = pd.Series(np.arange(len(cars)), index=cars.index)
    for cell, idx in cars.groupby("cell", sort=False).groups.items():
        s = car_series(curves.get(cell))
        if s.empty:
            continue
        rows = position.loc[idx].to_numpy()
        sefc = s.efc.to_numpy()
        efc = cars.loc[idx, "efc"].to_numpy(float)
        values = {f: s[f].astype(float).ffill().to_numpy() for f in HISTORY_CHANNELS}
        for t in range(HISTORY_STEPS):
            j = np.searchsorted(sefc, efc * (t + 1) / HISTORY_STEPS, side="right") - 1
            for f in HISTORY_CHANNELS:
                out[f"hist{t}_{f}"][rows] = np.where(j >= 0, values[f][np.clip(j, 0, None)], new[f])
    return pd.DataFrame(out, index=cars.index).astype("float32")


# The lab clock for charging: each car's charging change in units of how much the lab cells' charging had changed by
# the time they reached the cut (as u measures charge passed in units of the lab cells' charge at the cut). It turns
# "the car's curve changed by X" into "the car has changed n times as much as the lab cells at 95%", which means the
# same on every kind whatever the cell's own scale.
SCALED = {"c_win": 1.0, "c_vshift": 0.0, "c_cc": 0.0, "c_mid": 1.0, "c_q8": 0.0, "c_q20": 0.0, "c_q32": 0.0}
LAB_SCALED_HISTORY = [f"lhist{t}_{f}" for t in range(HISTORY_STEPS) for f in HISTORY_CHANNELS]


def lab_change(curves: dict, lab: list, cut_efc: dict) -> dict:
    """Median over the lab cells of each feature's change from as new to the cut (NaN if no lab curves)."""
    changes = {f: [] for f in SCALED}
    for c in lab:
        cv = curves.get(c)
        if cv is None or cv.empty:
            continue
        sr = car_series(cv)
        sr = sr[sr.efc <= cut_efc[c] + 1e-9]
        if sr.empty:
            continue
        last = sr.iloc[-max(1, min(3, len(sr) // 3)):].median(numeric_only=True)
        for f, new in SCALED.items():
            if f in last and np.isfinite(last[f]):
                changes[f].append(last[f] - new)
    return {f: float(np.median(v)) if v else np.nan for f, v in changes.items()}


def lab_scaled_history(hist: pd.DataFrame, change: dict) -> pd.DataFrame:
    """hist (car_history) re-expressed in lab units: (value - as new) / the lab cells' change at the cut. A lab change
    too small to divide by (under 1% of the feature's usual range) gives 0: that feature carries no scale."""
    out = {}
    for t in range(HISTORY_STEPS):
        for f in HISTORY_CHANNELS:
            scale = change.get(f, np.nan)
            v = hist[f"hist{t}_{f}"].to_numpy(float) - SCALED[f]
            out[f"lhist{t}_{f}"] = (np.clip(v / scale, -5, 30) if np.isfinite(scale) and abs(scale) > 0.002
                                    else np.zeros(len(v)))
    return pd.DataFrame(out, index=hist.index).astype("float32")
