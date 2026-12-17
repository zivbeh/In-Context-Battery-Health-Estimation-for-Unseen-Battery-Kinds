"""Reduce the TUM LG INR18650-MJ1 design-of-experiments ageing study (Kroeger, Maisel, Jank, Abo Gamra, Brehler,
Lienkamp 2024, mediaTUM 10.14459/2024mp1745519, CC BY 4.0) to one row per check-up per cell, in
data/extra/tum_mj1/.

    python scripts/data/extract_tum_mj1.py [--workers 6]

42 LG MJ1 cells (3.5 Ah, NMC/graphite-SiOx, 2.5-4.2 V) cycled at 10/20/30 C, 5-100% depth of discharge (centred at
50% state of charge), 0.33-1 C charge, 1 C discharge, no CV, until 60% health. Every 5 days a check-up at 25 C: two
C/3 CC-CV charge / C/3 discharge cycles over 2.5-4.2 V, a C/10 pseudo-OCV, pulses. Each raw file (Raw/<cell>/Test*.csv,
15-20 MB, 641 in all, 8.9 GB) holds one check-up and the 5 days of cycling after it.

The files are fetched one at a time over the dataset's public rsync channel (rsync://m1745519@dataserv.ub.tum.de,
password m1745519, as published on the mediaTUM record) into a temporary folder, summarised and deleted.

Capacity = charge removed in the last C/3 (1.13 A) discharge from 4.2 V to 2.5 V of each check-up.
efc = all charge passed (in + out, from the tester's per-cycle charge and discharge counters, check-ups included) up to
the end of that discharge / (2 x 3.5 Ah). days = wall-clock time from the cell's first record.
Curves: that discharge and the C/3 CC-CV charge just before it.
Usage columns (the cell's test condition, constant): temp, dod, c_ch, c_dis = 1.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
import extra  # noqa: E402

RSYNC = "rsync://m1745519@dataserv.ub.tum.de/m1745519/Dataset/"
PASSWORD = "m1745519"
SOURCE = "tum_mj1"
TMP = Path(__file__).resolve().parents[2] / "data" / "tmp" / "tum_mj1_raw"
NOMINAL, V_LOW, V_HIGH = 3.5, 2.5, 4.2
# test matrix (Overview_Aging_Experiment.xlsx): cell -> (temperature C, depth of discharge %, charge C-rate)
CONDITIONS = {
    "Z005": (10, 10, 0.33), "Z006": (10, 10, 0.66), "Z007": (10, 10, 1), "Z008": (10, 55, 0.33),
    "Z009": (10, 55, 0.66), "Z010": (10, 55, 1), "Z011": (10, 100, 0.33), "Z012": (10, 100, 0.66),
    "Z013": (10, 100, 1), "Z017": (20, 10, 0.33), "Z018": (20, 10, 0.66), "Z019": (20, 10, 1),
    "Z020": (20, 55, 0.33), "Z021": (20, 55, 0.66), "Z022": (20, 55, 1), "Z023": (20, 100, 0.33),
    "Z024": (20, 100, 0.66), "Z025": (20, 100, 1), "Z029": (30, 10, 0.33), "Z030": (30, 10, 0.66),
    "Z031": (30, 10, 1), "Z032": (30, 55, 0.33), "Z033": (30, 55, 0.66), "Z034": (30, 55, 1),
    "Z035": (30, 100, 0.33), "Z036": (30, 100, 0.66), "Z037": (30, 100, 1), "Z014": (10, 90, 0.8),
    "Z015": (10, 20, 0.5), "Z016": (10, 68, 1), "Z026": (20, 80, 0.8), "Z027": (20, 90, 0.5),
    "Z028": (20, 36, 0.3), "Z038": (30, 68, 0.5), "Z039": (30, 36, 1), "Z040": (30, 90, 0.8),
    "Z041": (20, 100, 0.33), "Z042": (20, 100, 0.33), "Z043": (10, 10, 1), "Z044": (10, 10, 1),
    "Z045": (30, 90, 0.8), "Z046": (30, 90, 0.8)}
COLS = ["Step", "Instruction Name", "Cycle", "Total Time (Seconds)", "Real Time", "Voltage (V)", "Current (A)",
        "Charge Capacity (mAh)", "Discharge Capacity (mAh)"]


def rsync(args: list[str]) -> str:
    env = dict(os.environ, RSYNC_PASSWORD=PASSWORD)
    for attempt in range(4):
        r = subprocess.run(["rsync", "--contimeout=30", "--timeout=300", *args], env=env, capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout
    raise RuntimeError(r.stderr)


def summarise(path: Path) -> tuple[float, list[dict], pd.Timestamp, pd.Timestamp]:
    """Charge passed in the file (Ah), its C/3 check-up discharges, first and last time stamp."""
    d = pd.read_csv(path, usecols=COLS, low_memory=False)
    d = d.dropna(subset=["Cycle", "Current (A)", "Voltage (V)"]).reset_index(drop=True)
    when = pd.to_datetime(d["Real Time"], format="%m/%d/%Y %H:%M:%S", errors="coerce")
    per_cycle = d.groupby("Cycle", sort=False)[["Charge Capacity (mAh)", "Discharge Capacity (mAh)"]].max()
    ah_cycle = (per_cycle.sum(axis=1) / 1000)
    ah_before = ah_cycle.cumsum() - ah_cycle                  # charge in this file before each cycle
    seg = ((d.Step.diff() != 0) | (d.Cycle.diff() != 0)).cumsum()
    tests = []
    for _, s in d.groupby(seg, sort=False):
        i = s["Current (A)"].to_numpy(float)
        if not (s["Instruction Name"].iloc[0] == "I Disch." and -1.25 < np.median(i) < -1.0
                and s["Voltage (V)"].min() < V_LOW + 0.02 and s["Voltage (V)"].iloc[0] > 4.1):
            continue
        cyc = s.Cycle.iloc[0]
        dq = s["Discharge Capacity (mAh)"]
        cap = float(dq.max() - dq.iloc[0]) / 1000
        c = d[d.Cycle == cyc]
        charging = c.index[(c.index < s.index[0]) & c["Instruction Name"].isin(["I Charge", "V Charge"])]
        first = charging[0] if len(charging) else s.index[0]
        sample = d.loc[first:s.index[-1]]        # charge, rest, discharge: no time gap inside the samples
        current = sample["Current (A)"].to_numpy(float)
        current = np.where(np.abs(current) < 0.02, 0.0, current)          # rest-current noise is no flow
        curves = extra.curve_row(sample["Total Time (Seconds)"], current, sample["Voltage (V)"], V_LOW, V_HIGH)
        tests.append(dict(capacity=cap, ah_through=float(ah_before[cyc] + ah_cycle[cyc]), end=when[s.index[-1]],
                          **curves))
    return float(ah_cycle.sum()), tests, when.min(), when.max()


def one_cell(cell: str) -> str:
    listing = rsync(["--list-only", f"{RSYNC}Raw/{cell}/"])
    files = sorted((n for n in re.findall(r"(Test\d+_\S+\.csv)", listing)), key=lambda n: int(n[4:].split("_")[0]))
    tmp = TMP / cell
    tmp.mkdir(parents=True, exist_ok=True)
    ah_total, rows, start = 0.0, [], None
    for name in files:
        rsync(["-q", f"{RSYNC}Raw/{cell}/{name}", str(tmp) + "/"])
        try:
            ah, tests, first, last = summarise(tmp / name)
        finally:
            (tmp / name).unlink(missing_ok=True)
        start = first if start is None else min(start, first)
        if tests:
            t = tests[-1]                          # the second C/3 discharge of the check-up
            t["efc"] = (ah_total + t.pop("ah_through")) / (2 * NOMINAL)
            t["days"] = (t.pop("end") - start).total_seconds() / 86400
            t["file"] = name
            rows.append(t)
        ah_total += ah
    shutil.rmtree(tmp, ignore_errors=True)
    m = pd.DataFrame(rows)
    m = m[m.capacity > 0.3 * NOMINAL].reset_index(drop=True)   # a broken-off test is not a measurement
    temp, dod, c_ch = CONDITIONS[cell]
    m = m.assign(temp=float(temp), dod=dod / 100, c_ch=float(c_ch), c_dis=1.0).drop(columns="file")
    m = m[["efc", "days", "capacity", "c_dis", "c_ch", "temp", "dod"] + extra.CURVE_COLUMNS]
    m["efc"] = np.maximum.accumulate(m.efc.to_numpy())
    extra.write_cell(SOURCE, f"MJ1_{cell}", m, kind="LG MJ1 TUM DoE cycling", cell_model="LG INR18650-MJ1",
                     chemistry="NMC/graphite-SiOx", nominal_ah=NOMINAL, v_low=V_LOW, v_high=V_HIGH,
                     citation="Kroeger, T., Maisel, S., Jank, G., Abo Gamra, K., Brehler, T., Lienkamp, M. (2024): "
                              "Comparing experimental designs for parameterizing semi-empirical and deep learning-"
                              "based battery aging models, J. Energy Storage; data mediaTUM 1745519",
                     doi="https://mediatum.ub.tum.de/1745519",
                     conditions=f"{temp} C, DoD {dod}% around 50% SoC, CC charge {c_ch} C, 1 C discharge, no CV",
                     measurement="C/3 (1.13 A) discharge 4.2->2.5 V after C/3 CC-CV charge, check-up every 5 days at 25 C")
    return f"{cell}: {len(files)} files, {len(m)} check-ups, efc {ah_total / (2 * NOMINAL):.0f}, " \
           f"capacity {m.capacity.max():.3f}->{m.capacity.iloc[-1]:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("cells", nargs="*", default=sorted(CONDITIONS))
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for msg in pool.map(one_cell, args.cells):
            print(msg, flush=True)
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
