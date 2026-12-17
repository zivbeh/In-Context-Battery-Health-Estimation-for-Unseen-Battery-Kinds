"""Reduce the Seoul National University Markov-charging ageing study to the common format of extra.py.

    python scripts/data/extract_snu_markov.py [--workers 5] [--only "Dataset 1/Fast_01.csv"]

Source: Yong Jin Jeong (Seoul National University), "A unified deep learning framework for high-performance RUL
prediction", Mendeley Data V1 (2025), DOI 10.17632/npjy7vdgky.1, CC BY 4.0. Read from the Hugging Face raw mirror
bsebench-org/snu-markov-rul-2025-raw (source/Battery raw data.zip, 2.9 GB) by HTTP range reads: one CSV member at a
time, reduced in memory and discarded. Nothing from the archive is saved or executed.

The archive has three folders of CSVs (one per cell, a log every 10 s; current > 0 is charge, as in extra.py) and
two xlsx files per folder giving each cell's Markov sequence of "Fast k" / "Slow k" charge blocks. Which folder is
which cell is read from the data (0.2C check-up current, initial capacity, voltage window):
    Dataset 1  (90 cells)  Sony VTC6 18650, NCA/Gr-Si, 3.0 Ah: every cycle 1C (3 A) CC discharge to 2.5 V; charge to
               4.2 V either fast (~2.5C, 20 min limit) or slow (~0.5C, 2 h limit) following the cell's Markov
               sequence; 0.2C check-up every 31 cycles.                                        -> kind sony_vtc6_snu
    Dataset 2  (12 cells)  the same Sony VTC6 (3.0 Ah, same 0.6 A check-up, same initial capacity) but partial depth:
               1C discharge stops at 3.2 V; fast (~2.5C, 17 min) or slow (~0.5C, 100 min) charge to 4.2 V;
               0.2C check-up every 32 cycles.                                                  -> kind sony_vtc6_snu
    Dataset 3  (28 cells)  Samsung SDI INR18650-25R, NCA/Gr, 2.5 Ah: 1C (2.5 A) discharge to 2.5 V; fast (~2.2C) or
               slow (~0.35C, 2 h limit) charge to 4.2 V; 0.2C check-up every 31 cycles.                            -> kind samsung_25r
The Sony VTC6 is the same cell model as the existing kind "cmu"; these cells are kept as their own kind
(sony_vtc6_snu) because the lab and protocol differ.

Capacity measurement: the charge removed by each check-up's 0.2C constant-current discharge (|I| within 15% of
0.2 x nominal, starting above 4.1 V and ending at the 2.5 V cut-off, at least 30 min long). The check-up is: a short
0.2C discharge to 2.5 V (from wherever cycling left the cell), a 0.2C charge to 4.2 V, then the measured 0.2C
discharge to 2.5 V. The file's first block ("rpt", before cycling) is the same 0.2C charge + discharge and is the
first measurement. Only 0.2C discharges are used, so one rate per cell. Curves: extra.curve_row on the measured
discharge together with the 0.2C charge just before it, voltage window 2.5-4.2 V.

efc: cumulative (Ah in + Ah out) / (2 x nominal), integrating |current| x time over every sample of the file
(cycling, check-ups, partial discharges), up to the end of each measured discharge. Time steps come from the
tester's step clock (StepTime: differences within a step, zero at each step's first sample); the total-time column
is not used because it has corrupt rows (it jumps to 0 inside steps) and restarts with every new schedule (about
every 100 cycles). days: the summed step time up to the end of the measurement, i.e. recorded test time; pauses
between schedules are not logged and so not counted. The integral is checked against the tester's own per-step
charge counter (Capacity(Ah)); they agree to within 0.2% over the whole file.

Usage columns (running means up to each measurement): c_dis and c_ch = charge-weighted mean discharge / charge
current in C (nominal); dod = mean charge removed per cycle / nominal (cycles as numbered by the tester). There is
no temperature column in the release, so temp is not written.

Cells dropped: a cell with fewer than 5 valid measurements would be dropped (reason printed); in the run of
2026-12-16 none was, all 130 cells were written (102 sony_vtc6_snu, 28 samsung_25r). The archive
itself already lacks some cell numbers (Dataset 1 Fast 13, 34-37, Slow 25; Dataset 3 Slow 10, 12, 14, 16).
Each CSV begins at the tester's record ~8600 (step 10): the earliest steps before the first 0.2C check-up are not in
the release, so efc starts at the first check-up's charge.
"""

import argparse
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import remotezip

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
import extra  # noqa: E402

URL = ("https://huggingface.co/datasets/bsebench-org/snu-markov-rul-2025-raw/resolve/main/source/"
       "Battery%20raw%20data.zip")
SOURCE = "snu_markov"
CITATION = ('Jeong, Yong Jin (2025), "A unified deep learning framework for high-performance RUL prediction", '
            "Mendeley Data, V1")
DOI = "10.17632/npjy7vdgky.1"
V_LOW, V_HIGH = 2.5, 4.2
MEASUREMENT = ("0.2C constant-current discharge 4.2 -> 2.5 V of each periodic check-up (after a 0.2C charge from "
               "2.5 V); capacity = charge removed")
DATASETS = {
    "Dataset 1": dict(kind="sony_vtc6_snu", cell_model="Sony VTC6 18650", chemistry="NCA/Gr-Si", nominal_ah=3.0,
                      protocol="1C (3 A) CC discharge to 2.5 V every cycle; charge to 4.2 V by a Markov sequence of "
                               "fast (~2.5C, 20 min limit) and slow (~0.5C, 2 h limit) blocks; 0.2C check-up every "
                               "31 cycles"),
    "Dataset 2": dict(kind="sony_vtc6_snu", cell_model="Sony VTC6 18650", chemistry="NCA/Gr-Si", nominal_ah=3.0,
                      protocol="partial depth: 1C (3 A) CC discharge to 3.2 V every cycle; charge to 4.2 V by a "
                               "Markov sequence of fast (~2.5C, 17 min limit) and slow (~0.5C, 100 min limit) "
                               "blocks; 0.2C check-up (to 2.5 V) every 32 cycles"),
    "Dataset 3": dict(kind="samsung_25r", cell_model="Samsung SDI INR18650-25R", chemistry="NCA/Gr",
                      nominal_ah=2.5,
                      protocol="1C (2.5 A) CC discharge to 2.5 V every cycle; charge to 4.2 V by a Markov sequence "
                               "of fast (~2.2C) and slow (~0.35C, 2 h limit) blocks; 0.2C check-up every 31 cycles"),
}
COLUMNS = ["StepNo", "Type", "StepTime(H:M:S)", "Voltage(V)", "Current(A)", "Capacity(Ah)", "TotCycle"]
OUT = extra.EXTRA / SOURCE


def cell_name(member: str) -> str:
    folder, file = member.split("/")
    return f"d{folder.split()[-1]}_{Path(file).stem.lower()}"


def tot_seconds(text: pd.Series) -> np.ndarray:
    """'12d 07:28:13.63' or ' 23:53:47.95' (step or total clock) -> seconds."""
    s = text.astype(str).str.strip().str.replace(r"^(\d+)d\s+", r"\1 days ", regex=True)
    return pd.to_timedelta(s, errors="coerce").dt.total_seconds().to_numpy(float)


def reduce_cell(member: str) -> str:
    cell = cell_name(member)
    if (OUT / f"{cell}.parquet").exists() and (OUT / f"{cell}.json").exists():
        return f"{cell} skipped (already written)"
    spec = DATASETS[member.split("/")[0]]
    nominal = spec["nominal_ah"]
    t0 = time.time()
    for attempt in range(4):
        try:
            with remotezip.RemoteZip(URL) as z, z.open(member) as f:
                d = pd.read_csv(f, usecols=COLUMNS, dtype={"TotCycle": str, "Type": "category"})
            break
        except Exception as error:      # network hiccup: retry
            if attempt == 3:
                return f"FAILED {cell}: {error!r}"
            time.sleep(10 * (attempt + 1))
    i = d["Current(A)"].to_numpy(float)
    v = d["Voltage(V)"].to_numpy(float)
    # Steps: a run of rows with the same step number, type and cycle number (a new step also when the step clock
    # goes back). Time steps come from the step clock, which is clean; the total-time column has corrupt rows.
    step_s = tot_seconds(d["StepTime(H:M:S)"])
    key = d[["StepNo", "Type", "TotCycle"]].astype(str)
    dt = np.r_[0.0, np.diff(step_s)]
    new = (key.ne(key.shift())).any(axis=1).to_numpy() | ~(dt >= 0)
    new[0] = True
    dt[new] = 0.0                                       # a step's first sample is its start (step clock at 0)
    big_gap = int((dt > 60).sum())                      # logged every 10 s; rests every 5 min (current 0)
    t = np.cumsum(dt)                                   # recorded test time (s)
    ah = np.abs(i) * dt / 3600                          # charge moved in each sample interval (current at its end)
    ah_in, ah_out = np.where(i > 0, ah, 0.0), np.where(i < 0, ah, 0.0)
    efc = np.cumsum(ah) / (2 * nominal)

    step = np.cumsum(new) - 1
    n_steps = step[-1] + 1
    bounds = np.r_[np.flatnonzero(new), len(d)]
    first, last = bounds[:-1], bounds[1:] - 1
    restarts = int((d["StepTime(H:M:S)"].iloc[first].astype(str).str.strip() != "00:00:00.00").sum())
    typ = d["Type"].astype(str).to_numpy()[first]
    s_in = np.bincount(step, ah_in, n_steps)
    s_out = np.bincount(step, ah_out, n_steps)
    s_time = np.bincount(step, np.where(i != 0, dt, 0.0), n_steps)
    s_vmin = np.minimum.reduceat(v, first)
    s_vmax = np.maximum.reduceat(v, first)
    counter = np.maximum.reduceat(d["Capacity(Ah)"].fillna(0).to_numpy(float), first)
    # Check the integral against the tester's own per-step charge counter.
    agree = (s_in + s_out).sum() / max(counter.sum(), 1e-9)

    # Usage: running means over steps (charge-weighted C-rates) and over cycles (depth of discharge).
    c_in = np.cumsum(np.bincount(step, ah_in * np.abs(i), n_steps)) / np.maximum(np.cumsum(s_in), 1e-12) / nominal
    c_out = np.cumsum(np.bincount(step, ah_out * np.abs(i), n_steps)) / np.maximum(np.cumsum(s_out), 1e-12) / nominal
    cyc = d["TotCycle"].astype(str).to_numpy()
    cyc_id = np.r_[0, np.cumsum(cyc[1:] != cyc[:-1])]
    cyc_out = np.bincount(cyc_id, ah_out)
    cyc_end = np.r_[np.flatnonzero(np.diff(cyc_id)), len(d) - 1]

    rate = 0.2 * nominal
    mean_i = np.divide(s_in - s_out, np.maximum(s_time, 1e-9) / 3600)
    measured = np.flatnonzero((typ == "discharging") & (np.abs(-mean_i - rate) <= 0.15 * rate)
                              & (s_vmax >= 4.1) & (s_vmin <= V_LOW + 0.05) & (s_time >= 1800))
    rows = []
    for k in measured:
        row = dict(efc=efc[last[k]], days=t[last[k]] / 86400, capacity=s_out[k], c_dis=c_out[k], c_ch=c_in[k])
        done = cyc_end <= last[k]
        row["dod"] = cyc_out[done].mean() / nominal if done.any() else np.nan
        lo = first[k]
        j = k - 1                                       # the 0.2C full charge just before belongs to the check-up
        while j >= 0 and typ[j] == "resting":
            j -= 1
        if (j >= 0 and typ[j] == "charging" and abs(mean_i[j] - rate) <= 0.15 * rate and s_vmin[j] <= 2.8
                and s_vmax[j] >= V_HIGH - 0.02):
            lo = first[j]
        sel = slice(lo, last[k] + 1)
        row.update(extra.curve_row(t[sel], i[sel], v[sel], V_LOW, V_HIGH))
        rows.append(row)
    m = pd.DataFrame(rows)
    meas_agree = m.capacity.sum() / max(counter[measured].sum(), 1e-9) if len(m) else np.nan
    if len(m) < 5:
        return f"DROPPED {cell}: only {len(m)} 0.2C check-ups found"
    fast = np.mean(mean_i[(typ == "charging")] > 1.5 * nominal) if (typ == "charging").any() else np.nan
    name = Path(member).stem
    conditions = (f"{member.split('/')[0]}, {name.split('_')[0]}-start Markov user profile: {spec['protocol']}; "
                  f"{100 * fast:.0f}% of charge steps fast; temperature not reported")
    extra.write_cell(SOURCE, cell, m, kind=spec["kind"], cell_model=spec["cell_model"],
                     chemistry=spec["chemistry"], nominal_ah=nominal, v_low=V_LOW, v_high=V_HIGH,
                     citation=CITATION, doi=DOI, conditions=conditions, measurement=MEASUREMENT)
    return (f"{cell}: {len(m)} check-ups, efc {m.efc.iloc[-1]:.0f}, days {m.days.iloc[-1]:.0f}, capacity "
            f"{m.capacity.iloc[0]:.3f}->{m.capacity.iloc[-1]:.3f} Ah, integral/counter all {agree:.4f} checkups {meas_agree:.4f}, "
            f"steps not starting at 0 s {restarts}, gaps>60s {big_gap}, {time.time() - t0:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--only", nargs="*", help="archive members to do (default: every CSV)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with remotezip.RemoteZip(URL) as z:
        members = sorted(n for n in z.namelist() if re.fullmatch(r"Dataset \d/(Fast|Slow)_\d+\.csv", n))
    if args.only:
        members = [m for m in members if m in set(args.only)]
    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        for n, msg in enumerate(pool.map(reduce_cell, members), 1):
            print(f"[{n}/{len(members)}] {msg}", flush=True)
    print(f"done in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
