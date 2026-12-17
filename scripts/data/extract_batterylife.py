"""Reduce the BatteryLife collection to one row per cycle per cell.

    python scripts/data/extract_batterylife.py SNL CALCE ... [--workers 12] [--source hf|zenodo]

Sources: the open Zenodo record 21149533 (BatteryLife v12, rate-limited to about 1 MB/s per connection and refuses
bursts), or the ungated Hugging Face mirror bsebench-org/batterylife-processed-v10-2026-raw (the same zips as
released in v10, about 40 MB/s). The collection is ~32 GB of zipped pickles, one pickle per cell. The laptop and the lab box have little free disk,
so nothing is stored whole: each cell's pickle is read out of the remote zip with HTTP range requests, reduced in
memory, and only the per-cycle summary is written, to data/cycles/<dataset>/<cell>.parquet, with the
cell's metadata in <cell>.json. A cell already written is skipped, so the run can be restarted at any time.

Per cycle we keep what the throughput method and the health labels need: the charge counted in and out (from the
current, and the capacity counters as a check), the currents and voltage range (to tell full capacity checks from
partial cycles), temperature and time.
"""

import argparse
import json
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from remotezip import RemoteZip

SOURCES = {"zenodo": "https://zenodo.org/api/records/21149533/files/{}.zip/content",
           "hf": "https://huggingface.co/datasets/bsebench-org/batterylife-processed-v10-2026-raw/resolve/main/"
                 "source_archives/{}.zip"}
RETRIES = 6
OUT = Path(__file__).resolve().parents[2] / "data" / "cycles"
CURVES = Path(__file__).resolve().parents[2] / "data" / "curves"
POINTS = 40                                   # voltage points per curve, evenly spaced over the cell's window
MAX_CURVES = 300                              # curves kept per cell, evenly spaced over its full cycles
META_KEYS = ["cell_id", "form_factor", "anode_material", "cathode_material", "electrolyte_material",
             "nominal_capacity_in_Ah", "depth_of_charge", "depth_of_discharge", "already_spent_cycles",
             "max_voltage_limit_in_V", "min_voltage_limit_in_V", "charge_protocol", "discharge_protocol",
             "SOC_interval", "description", "reference"]


def column(cycle: dict, key: str) -> np.ndarray:
    value = cycle.get(key)
    if value is None:
        return np.array([], dtype=float)
    return np.asarray(value, dtype=float).ravel()


def reduce_cycle(cycle: dict) -> dict:
    """One cycle -> one row. Charge counted from the current over time (Ah), split into in (I > 0) and out."""
    time, current = column(cycle, "time_in_s"), column(cycle, "current_in_A")
    voltage, temperature = column(cycle, "voltage_in_V"), column(cycle, "temperature_in_C")
    qc, qd = column(cycle, "charge_capacity_in_Ah"), column(cycle, "discharge_capacity_in_Ah")
    row = {"cycle_number": cycle.get("cycle_number"), "n": len(current)}
    if len(time) == len(current) and len(time) > 1:
        dt = np.clip(np.diff(time), 0, None)
        i_mid = (current[1:] + current[:-1]) / 2
        row.update(ah_in=float((np.clip(i_mid, 0, None) * dt).sum() / 3600),
                   ah_out=float((np.clip(-i_mid, 0, None) * dt).sum() / 3600),
                   t_start=float(time[0]), t_end=float(time[-1]))
    finite = lambda a: a[np.isfinite(a)]
    for name, values in [("qc_max", qc), ("qd_max", qd), ("v_min", voltage), ("v_max", voltage),
                         ("i_max", current), ("i_min", current), ("temp_mean", temperature),
                         ("temp_max", temperature)]:
        v = finite(values)
        if len(v):
            row[name] = float({"min": v.min(), "max": v.max(), "mean": v.mean()}[name.split("_")[-1]])
    if len(current):
        on = current[np.abs(current) > 1e-6]
        row["i_mean_in"] = float(on[on > 0].mean()) if (on > 0).any() else 0.0
        row["i_mean_out"] = float(-on[on < 0].mean()) if (on < 0).any() else 0.0
    return row


def reduce_cell(raw: bytes) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    d = pickle.loads(raw)
    cycles = pd.DataFrame([reduce_cycle(c) for c in d.get("cycle_data", [])])
    meta = {k: d.get(k) for k in META_KEYS}
    return cycles, meta, cell_curves(d.get("cycle_data", []), meta)


def charge_vs_voltage(voltage: np.ndarray, charge: np.ndarray, grid: np.ndarray, falling: bool) -> np.ndarray:
    """Charge passed when the voltage first reaches each grid point (NaN where it never does). On discharge the
    voltage falls: the running minimum makes it monotone through noise and relaxation; on charge, the running max."""
    if falling:
        v = -np.minimum.accumulate(voltage); g = -grid
    else:
        v = np.maximum.accumulate(voltage); g = grid
    i = np.searchsorted(v, g, side="left")
    q = charge[np.minimum(i, len(charge) - 1)].astype(float)
    q[i >= len(charge)] = np.nan
    return q


def curve_row(cycle: dict, low: float, high: float) -> dict | None:
    """The cycle's charge and discharge curves, as charge passed (Ah, counted from the current within the cycle)
    at POINTS voltages from low to high; plus the mean discharge voltage and the charge taken before the top
    voltage is first reached (the constant-current part)."""
    t, i, v = column(cycle, "time_in_s"), column(cycle, "current_in_A"), column(cycle, "voltage_in_V")
    if not (len(t) == len(i) == len(v)) or len(t) < 10:
        return None
    dt = np.r_[0, np.clip(np.diff(t), 0, None)]
    grid = np.linspace(low, high, POINTS)
    row = {"cycle_number": cycle.get("cycle_number")}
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
    r = column(cycle, "internal_resistance_in_ohm")
    if len(r[np.isfinite(r)]):
        row["resistance"] = float(np.nanmedian(r))
    return row


def cell_curves(cycle_data: list, meta: dict) -> pd.DataFrame:
    """Curves of the cell's full cycles (discharge reaching near the bottom of the window), at most MAX_CURVES
    evenly spaced, always including the first 30 (the early reference)."""
    low, high = float(meta["min_voltage_limit_in_V"]), float(meta["max_voltage_limit_in_V"])
    nominal = float(meta["nominal_capacity_in_Ah"])
    full = []
    for j, c in enumerate(cycle_data):
        v, i = column(c, "voltage_in_V"), column(c, "current_in_A")
        if len(v) and len(i) == len(v) and (i < 0).any() and v[i < 0].min() <= low + 0.1:
            full.append(j)
    keep = set(full[:30]) | set(np.array(full)[np.unique(np.linspace(0, len(full) - 1, MAX_CURVES).astype(int))]
                                .tolist() if full else [])
    rows = [curve_row(cycle_data[j], low, high) for j in sorted(keep)]
    curves = pd.DataFrame([r for r in rows if r])
    return curves.assign(v_low=low, v_high=high, nominal=nominal) if len(curves) else curves


def extract(dataset: str, workers: int, source: str, curves_only: bool) -> None:
    url = SOURCES[source].format(dataset)
    with RemoteZip(url) as z:
        members = [n for n in z.namelist() if n.endswith(".pkl")]
    out = OUT / dataset
    out.mkdir(parents=True, exist_ok=True)
    curve_out = CURVES / dataset
    curve_out.mkdir(parents=True, exist_ok=True)
    done = lambda m: ((curve_out / (Path(m).stem + ".parquet")).exists()
                      and (curves_only or (out / (Path(m).stem + ".json")).exists()))
    todo = [m for m in members if not done(m)]
    print(f"{dataset}: {len(members)} cells, {len(todo)} to do ({source})", flush=True)
    local = threading.local()                # one open remote zip per worker thread, reused across its cells

    def one(member: str) -> str:
        for attempt in range(RETRIES):
            try:
                if getattr(local, "zip", None) is None:
                    local.zip = RemoteZip(url)
                raw = local.zip.read(member)
                break
            except Exception as error:       # rate limits and dropped connections: wait, reopen, retry
                local.zip = None
                if attempt == RETRIES - 1:
                    return f"FAILED {member}: {error}"
                time.sleep(20 * (attempt + 1))
        try:
            cycles, meta, curves = reduce_cell(raw)
        except Exception as error:
            return f"FAILED {member}: {error!r}"
        stem = Path(member).stem
        curves.to_parquet(curve_out / f"{stem}.parquet", index=False)
        if not curves_only:
            cycles.to_parquet(out / f"{stem}.parquet", index=False)
            (out / f"{stem}.json").write_text(json.dumps(meta, default=str))   # written last: marks the cell done
        return f"{stem} {len(cycles)} cycles {len(curves)} curves {len(raw) / 1e6:.0f} MB"

    with ThreadPoolExecutor(workers) as pool:
        for i, msg in enumerate(pool.map(one, todo), 1):
            print(f"  [{dataset} {i}/{len(todo)}] {msg}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--source", choices=sorted(SOURCES), default="hf")
    parser.add_argument("--curves-only", action="store_true", help="cells already reduced: add their curves")
    args = parser.parse_args()
    for dataset in args.datasets:
        extract(dataset, args.workers, args.source, args.curves_only)


if __name__ == "__main__":
    main()
