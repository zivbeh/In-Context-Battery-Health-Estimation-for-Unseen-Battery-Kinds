"""Reduce the Imperial College silicon-graphite ageing study (LG M50T 21700) to the common format of extra.py.

    python scripts/data/extract_imperial_sigr.py [--workers 4]

Source: N. Kirkaldy, M. A. Samieian, G. J. Offer, M. Marinescu, Y. Patel (Imperial College London), "Data from:
Lithium-ion battery degradation: measuring rapid loss of active silicon in silicon-graphite composite electrodes",
Zenodo (2022), DOI 10.5281/zenodo.7235858, CC BY 4.0; paper: ACS Appl. Energy Mater. 2022, 10.1021/acsaem.2c02047.
Read from the Hugging Face raw mirror bsebench-org/silicon-graphite-21700-degradation-2022-raw ("Battery Degradation
Data.zip", 850 MB) by HTTP range reads, one CSV member at a time, reduced in memory and discarded.

Cells: LG M50T (LG GBM50T2170, NMC811 / graphite-SiOx, 5.0 Ah nominal, 2.5-4.2 V), 17 cells, all kept:
    Expt 1: 0-30% SoC ageing (1C discharge to 2.5 V, 0.3C charge of 1.5 Ah), 256-257 cycles per ageing set;
            cells A, B, J at 10 C; D, E, F at 25 C; K, L, M at 40 C.
    Expt 5: 0-100% SoC ageing (1C discharge to 2.5 V, 0.3C CC-CV charge to 4.2 V), 78 cycles per ageing set;
            cells A, B, C at 10 C; D, E at 25 C; F, G, H at 40 C.
The LG M50T is the same cell model as the existing kind stanford_lg; these cells are their own kind (lg_m50t_imperial)
because the lab and protocol differ.

Capacity measurement: the C/10 (0.5 A) constant-current discharge 4.2 -> 2.5 V that opens every reference performance
test (RPT), at 25 C, after each ageing set (and at beginning of life, RPT0). Value = the study's "C/10 Capacity" in the
per-cell summary table (checked against the integral of the C/10 discharge file). Curves: extra.curve_row on that
C/10 discharge file (discharge only: the following C/10 charge is not in the release), window 2.5-4.2 V.

efc = cumulative (Ah in + Ah out) / (2 x 5.0 Ah) at the end of each C/10 discharge, the sum of:
  * break-in (estimated): 5 full 0.2C cycles before RPT0, counted as 10 x the RPT0 C/10 capacity;
  * ageing cycles: the study's "Charge Throughput (A.h)" (counted by the cycler, in + out of the ageing sets only);
  * RPTs: every released RPT discharge file (C/10, C/2, two GITTs on long RPTs; C/10 and two hybrid CC-pulse
    tests on short RPTs) is integrated (Ah in + Ah out). The CC-CV recharges between RPT steps are not released;
    each is estimated as the net charge removed by the step before it, and one more full recharge (the
    C/10 capacity) is counted at the start of each RPT. An RPT whose files are missing is estimated from the
    cell's other RPTs of the same type (ratio of RPT throughput to C/10 capacity).
  At measurement k the efc includes all earlier RPTs in full, ageing up to set k, the RPT-start recharge and the
  C/10 discharge itself. The RPT part is about 5% of the total.
days: (RPT start date - RPT0 start date) + the end time of the C/10 discharge within the RPT (file clock).
Usage columns: c_dis = 1.0, c_ch = 0.3, dod = 0.3 or 1.0 (the ageing protocol), temp = throughput-weighted running
mean of the measured ageing-set temperature (the chamber set point at RPT0). RPTs are all at 25 C and slow; the usage
columns describe the ageing cycles.

Cells dropped: none.
"""

import argparse
import io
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

SOURCE = "imperial_sigr"
URL = ("https://huggingface.co/datasets/bsebench-org/silicon-graphite-21700-degradation-2022-raw/resolve/main/"
       "Battery%20Degradation%20Data.zip")
ROOT = "Battery Degradation Data/"
OUT = extra.EXTRA / SOURCE
NOMINAL, V_LOW, V_HIGH = 5.0, 2.5, 4.2
KIND, MODEL = "lg_m50t_imperial", "LG M50T (LG GBM50T2170) 21700"
CHEMISTRY = "NMC811 / graphite-SiOx"
CITATION = ("Kirkaldy, Samieian, Offer, Marinescu, Patel (2022). Data from: Lithium-ion battery degradation: measuring "
            "rapid loss of active silicon in silicon-graphite composite electrodes. Zenodo; ACS Appl. Energy Mater. "
            "10.1021/acsaem.2c02047")
DOI = "10.5281/zenodo.7235858"
MEASUREMENT = "C/10 (0.5 A) CC discharge 4.2->2.5 V at the start of each reference performance test, at 25 C"
EXPT = {"1": dict(window="0-30%", dod=0.3, folder="0-30% SoC"), "5": dict(window="0-100%", dod=1.0,
                                                                          folder="0-100% SoC")}


def integrate(raw: bytes) -> dict:
    d = pd.read_csv(io.BytesIO(raw), usecols=["Time (s)", "Current (mA)", "Voltage (V)"])
    t, i = d["Time (s)"].to_numpy(float), d["Current (mA)"].to_numpy(float) / 1000
    dt = np.clip(np.diff(t), 0, 60)
    mid = (i[1:] + i[:-1]) / 2
    return dict(ah_in=float((np.clip(mid, 0, None) * dt).sum() / 3600),
                ah_out=float((np.clip(-mid, 0, None) * dt).sum() / 3600), t_end=float(t[-1]), frame=d)


def reduce_cell(job: tuple) -> str:
    expt, cell, temp_set, summary_member, files = job
    name = f"expt{expt}_cell{cell}"
    if (OUT / f"{name}.parquet").exists():
        return f"{name} skipped (done)"
    t0 = time.time()
    with remotezip.RemoteZip(URL) as z:
        s = pd.read_csv(io.BytesIO(z.read(summary_member)), index_col=0)
        rpt = {}
        for k in s["Ageing Sets"].astype(int):
            members = files.get(k, {})
            stats = {}
            for kind_, member in members.items():
                stats[kind_] = integrate(z.read(member))
                if kind_ != "0.1C":
                    del stats[kind_]["frame"]
            rpt[k] = stats
    cap = s["C/10 Capacity (mA.h)"].to_numpy(float) / 1000
    sets = s["Ageing Sets"].astype(int).to_numpy()
    long_rpt = s["C/2 Capacity (mA.h)"].notna().to_numpy()
    # RPT throughput (in + out), with estimated recharges: the net charge removed by each step, plus one at the start
    total = np.full(len(s), np.nan)
    for n, k in enumerate(sets):
        st = rpt[k]
        if "0.1C" in st and len(st) >= (4 if long_rpt[n] else 3):
            total[n] = cap[n] + sum(x["ah_in"] + x["ah_out"] + max(x["ah_out"] - x["ah_in"], 0) for x in st.values())
    ratio = total / cap
    for n in range(len(s)):
        if not np.isfinite(total[n]):
            same = ratio[(long_rpt == long_rpt[n]) & np.isfinite(ratio)]
            total[n] = (np.median(same) if len(same) else (8.0 if long_rpt[n] else 6.0)) * cap[n]
    ageing = s["Charge Throughput (A.h)"].fillna(0).to_numpy(float)
    breakin = 10 * cap[0]
    rows = []
    rpt_date = pd.to_datetime(s["RPT start date"])
    temps = s["Age set average temperature (degC)"].to_numpy(float)
    set_ah = np.diff(np.r_[0, ageing])
    for n, k in enumerate(sets):
        st = rpt[k].get("0.1C")
        q10 = st["ah_out"] if st else cap[n]
        before = breakin + ageing[n] + total[:n].sum() + cap[n] + q10
        days = (rpt_date.iloc[n] - rpt_date.iloc[0]).total_seconds() / 86400 + (st["t_end"] / 86400 if st else 0)
        w = set_ah[1:n + 1]
        temp = float(np.sum(w * temps[1:n + 1]) / w.sum()) if n and w.sum() > 0 else float(temp_set)
        row = dict(efc=before / (2 * NOMINAL), days=days, capacity=cap[n], c_dis=1.0, c_ch=0.3, temp=temp,
                   dod=EXPT[expt]["dod"], rpt=int(k), rpt_long=bool(long_rpt[n]),
                   c10_file_ah=st["ah_out"] if st else np.nan)
        if st:
            f = st["frame"]
            row.update(extra.curve_row(f["Time (s)"], f["Current (mA)"] / 1000, f["Voltage (V)"], V_LOW, V_HIGH))
        rows.append(row)
    m = pd.DataFrame(rows)
    conditions = (f"Expt {expt}: {EXPT[expt]['window']} SoC ageing at {temp_set} C chamber (base-cooled), 1C discharge "
                  f"to 2.5 V / 0.3C charge, {'256' if expt == '1' else '78'} cycles per ageing set; RPTs at 25 C")
    extra.write_cell(SOURCE, name, m, kind=KIND, cell_model=MODEL, chemistry=CHEMISTRY, nominal_ah=NOMINAL,
                     v_low=V_LOW, v_high=V_HIGH, citation=CITATION, doi=DOI, conditions=conditions,
                     measurement=MEASUREMENT)
    agree = np.nanmedian(m.c10_file_ah / m.capacity)
    return (f"{name}: {len(m)} RPTs ({m.qd20.notna().sum()} with curves), efc {m.efc.iloc[-1]:.0f}, days "
            f"{m.days.iloc[-1]:.0f}, cap {m.capacity.iloc[0]:.3f}->{m.capacity.iloc[-1]:.3f} Ah, file/summary "
            f"{agree:.4f}, RPT share {total.sum() / (total.sum() + ageing[-1] + breakin):.3f}, {time.time() - t0:.0f}s")


def jobs() -> list:
    with remotezip.RemoteZip(URL) as z:
        names = z.namelist()
    out = []
    for member in names:
        hit = re.search(r"Extracted Data - Main/.*/Expt (\d) - cell ([A-Z]) \((\d+)degC\) - Extracted Data\.csv$", member)
        if not hit:
            continue
        expt, cell, temp = hit.groups()
        files: dict = {}
        for n in names:
            f = re.search(rf"Timeseries Data from RPTs/.*/Expt {expt} - cell {cell} - RPT(\d+) - (.*) discharge data\.csv$",
                          n)
            if f:
                files.setdefault(int(f.group(1)), {})[f.group(2)] = n
        out.append((expt, cell, int(temp), member, files))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="*", help="cells to do, e.g. expt5_cellA (default: all)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = jobs()
    if args.only:
        todo = [j for j in todo if f"expt{j[0]}_cell{j[1]}" in args.only]
    with ProcessPoolExecutor(args.workers) as pool:
        for n, msg in enumerate(pool.map(reduce_cell, todo), 1):
            print(f"[{n}/{len(todo)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
