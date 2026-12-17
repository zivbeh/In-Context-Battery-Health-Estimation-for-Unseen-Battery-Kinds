"""One format for every source outside BatteryLife: capacity measurements with the voltage curves measured there.

Each extractor (extract_<source>.py) writes, per cell:

    data/extra/<source>/<cell>.parquet   one row per capacity measurement, in test order:
        efc        charge passed up to the end of this measurement, in full equivalent cycles:
                   cumulative (Ah in + Ah out) / (2 x nominal), counting cycling AND check-ups
        days       test time up to the end of this measurement (days)
        capacity   the measured discharge capacity (Ah)
        optional   c_dis, c_ch (C-rates), temp (degC), dod (0-1): the cell's usage so far (running means)
        curves     qd0..qd39, qd_total, vd_mean, qc0..qc39, qc_total, qc_cc  (see curve_row; NaN if not measured)
    data/extra/<source>/<cell>.json      write_cell's meta: kind, cell model, chemistry, nominal, voltage window ...

life.py reads these (from_extra) and turns capacity into health with keep_measurements and health below.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

EXTRA = Path(__file__).resolve().parents[1] / "data" / "extra"
POINTS = 40
CURVE_COLUMNS = ([f"qd{k}" for k in range(POINTS)] + ["qd_total", "vd_mean"]
                 + [f"qc{k}" for k in range(POINTS)] + ["qc_total", "qc_cc"])


def charge_vs_voltage(voltage: np.ndarray, charge: np.ndarray, grid: np.ndarray, falling: bool) -> np.ndarray:
    """Charge passed when the voltage first reaches each grid point (NaN where it never does)."""
    if falling:
        v, g = -np.minimum.accumulate(voltage), -grid
    else:
        v, g = np.maximum.accumulate(voltage), grid
    i = np.searchsorted(v, g, side="left")
    q = charge[np.minimum(i, len(charge) - 1)].astype(float)
    q[i >= len(charge)] = np.nan
    return q


def curve_row(time_s, current_a, voltage_v, low: float, high: float) -> dict:
    """Curves of one measurement (a full charge and/or discharge), from its raw samples. Current > 0 is charge.
    Discharge: charge passed (Ah) when the voltage first falls to each of POINTS voltages from low to high; total
    discharged; mean discharge voltage. Charge: the same rising; total charged; charge taken before the top voltage is
    first reached (the constant-current part). Pass only the samples of the measurement itself (one discharge,
    and the charge next to it if there is one), not a whole multi-step check-up."""
    t, i, v = (np.asarray(x, dtype=float) for x in (time_s, current_a, voltage_v))
    ok = np.isfinite(t) & np.isfinite(i) & np.isfinite(v)
    t, i, v = t[ok], i[ok], v[ok]
    row = {c: np.nan for c in CURVE_COLUMNS}
    if len(t) < 10:
        return row
    dt = np.r_[0, np.clip(np.diff(t), 0, None)]
    grid = np.linspace(low, high, POINTS)
    out, into = i < 0, i > 0
    if out.sum() >= 5:
        q = np.cumsum(-i[out] * dt[out]) / 3600
        row.update({f"qd{k}": x for k, x in enumerate(charge_vs_voltage(v[out], q, grid, True))})
        row["qd_total"] = float(q[-1])
        row["vd_mean"] = float(np.sum(v[out] * -i[out] * dt[out]) / max(np.sum(-i[out] * dt[out]), 1e-12))
    if into.sum() >= 5:
        q = np.cumsum(i[into] * dt[into]) / 3600
        row.update({f"qc{k}": x for k, x in enumerate(charge_vs_voltage(v[into], q, grid, False))})
        row["qc_total"] = float(q[-1])
        top = np.flatnonzero(v[into] >= high - 0.01)
        row["qc_cc"] = float(q[top[0]]) if len(top) else float(q[-1])
    return row


def write_cell(source: str, cell: str, moments: pd.DataFrame, *, kind: str, cell_model: str, chemistry: str,
               nominal_ah: float, v_low: float, v_high: float, citation: str, doi: str, conditions: str,
               measurement: str) -> Path:
    """moments: columns efc, days, capacity (+ optional usage and curve columns), one row per measurement."""
    missing = {"efc", "days", "capacity"} - set(moments)
    assert not missing, f"missing columns {missing}"
    m = moments.copy()
    for c in CURVE_COLUMNS:
        if c not in m:
            m[c] = np.nan
    assert (np.diff(m.efc.to_numpy()) >= -1e-9).all(), "efc must not decrease"
    out = EXTRA / source
    out.mkdir(parents=True, exist_ok=True)
    m.to_parquet(out / f"{cell}.parquet", index=False)
    meta = dict(kind=kind, cell=cell, cell_model=cell_model, chemistry=chemistry, nominal_ah=nominal_ah,
                v_low=v_low, v_high=v_high, citation=citation, doi=doi, conditions=conditions,
                measurement=measurement)
    (out / f"{cell}.json").write_text(json.dumps(meta, indent=1, default=float))
    return out / f"{cell}.parquet"


def keep_measurements(capacity: pd.Series) -> np.ndarray:
    """A measurement is dropped only as a spike: an interior one more than 5% above or below both its neighbours'
    mean, on the same side of each. (Comparing with the median of a wider window would drop a genuine fast first
    fade, e.g. 7% over the first 100 cycles between sparse check-ups.)"""
    c = capacity.to_numpy(float)
    keep = np.ones(len(c), bool)
    if len(c) >= 3:
        prev, nxt = c[:-2], c[2:]
        mid = c[1:-1]
        spike = (np.abs(mid - (prev + nxt) / 2) > 0.05 * (prev + nxt) / 2) & (np.sign(mid - prev) == np.sign(mid - nxt))
        keep[1:-1] = ~spike
    return keep


def health(capacity: pd.Series) -> np.ndarray:
    """Labels from check-ups: spikes dropped, a 3-point running median on interior measurements (the first and last
    are kept as measured), over the cell's peak. NaN where a measurement was dropped."""
    c = capacity.reset_index(drop=True).where(keep_measurements(capacity.reset_index(drop=True)))
    smooth = c.dropna().rolling(3, center=True, min_periods=3).median()
    smooth = smooth.fillna(c.dropna()).reindex(c.index)
    return (smooth / smooth.max()).to_numpy()
