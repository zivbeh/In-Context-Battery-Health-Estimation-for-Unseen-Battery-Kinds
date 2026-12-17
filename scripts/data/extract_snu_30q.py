"""Samsung INR18650-30Q (NCA / graphite-SiO, 3.0 Ah, 2.5-4.2 V), Seoul National University: 60 cells cycled to SOH 80%
under 15 conditions, then all cycled on to deep fade (past the knee) under one common protocol.

    python scripts/data/extract_snu_30q.py [--workers 3] [--cells 1 33 ...] [--probe]

Source: Kim, Kim, Kim, Choi, "Single-point diagnosis for detecting the critical health state of lithium-ion
batteries", Mendeley Data v2, DOI 10.17632/zn82y35zr8.2 (CC BY 4.0). Read by HTTP range requests (remotezip) from the
Hugging Face mirror bsebench-org/snu-single-point-critical-health-30q-2024-raw (raw/Battery raw data.zip, the v2 zip;
the other mirror, seoul-knee-point-2025-raw, is v1 and lacks the last RPT of cells 1-4 and RPT 4 of cell 22). Nothing
is saved to disk except the output.

Files per cell, in test order (time order checked by matching end/start voltages and capacities):
    RPT Data/<n. cond #k>/0.csv, Cycle Data/<n. cond #k>/1. CYC..., RPT 1, Cycle file 2, ..., last RPT
    0.033C RPT Data/<n. cond #k>.csv      one 0.1C + one 0.033C full cycle, taken at SOH ~80%
    After SOH80 Data/<n. ... #k>.csv      common protocol for every cell after SOH 80%: 0.5C/0.5C CC-CV cycling
                                          2.5-4.2 V with two 0.2C (0.6 A) full cycles every 50 cycles
Cycling before SOH 80% (from the data): CC-CV charge at 0.5C, 1C or 3C to 4.2 V (4.35 V / 4.5 V for the
over-voltage groups), CC discharge at 1C to 2.5 V (1.0 V for the over-discharge "1V" group), at 10/25/45/60 degC
(the condition text names the chamber temperature; no temperature is logged). Each RPT is: 2 x (0.2C CC-CV charge,
0.2C discharge to 2.5 V), 2 x (1C charge, 0.2C discharge), a 0.2C GITT-like step test, DCIR pulses at 50% SOC.

Capacity measurement: the discharge capacity (instrument step capacity) of the SECOND 0.2C (0.6 A) CC discharge from
4.2 V to 2.5 V that follows a 0.2C CC-CV charge to 4.2 V. In RPTs that is cycle 2 of the first test (it equals the
source's own "0.2C & 1C_Capacity.xlsx" RPT values); after SOH 80% it is the second of each pair of 0.2C cycles. Same
rate and window throughout; the 1C-charge/0.2C-discharge cycles, the 0.1C/0.033C cycles and all cycling are not used
as measurements but their charge is counted. Curves: that 0.2C charge + discharge, low/high = 2.5/4.2 V.

efc: cumulative (Ah in + Ah out) / (2 x 3.0 Ah) over EVERY file of the cell (cycling, RPTs, the 0.033C test and the
after-SOH80 cycling), integrating the logged current (10 s samples; time resets inside a file are clipped to 0).
days: cumulative logged test time over all files; idle gaps between files are not recorded, so days undercounts
calendar time. c_ch, c_dis: charge-weighted mean charge/discharge C-rate of everything passed so far.

Cells dropped: none by design; a cell is skipped (and reported) if fewer than 3 measurements are found.
"""

import argparse
import io
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from remotezip import RemoteZip

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
import extra  # noqa: E402

SOURCE, KIND = "snu_30q", "samsung_30q"
URL = ("https://huggingface.co/datasets/bsebench-org/snu-single-point-critical-health-30q-2024-raw/resolve/main/raw/"
       "Battery%20raw%20data.zip")
NOMINAL, V_LOW, V_HIGH = 3.0, 2.5, 4.2
I_RPT = 0.6                                   # 0.2C
CITATION = ("Kim, Kim, Kim, Choi, Single-point diagnosis for detecting the critical health state of lithium-ion "
            "batteries, Mendeley Data v2 (2024)")
DOI = "10.17632/zn82y35zr8.2"
COLUMNS = ["StepNo", "Type", "TotTime(H:M:S)", "Voltage(V)", "Current(A)", "Capacity(Ah)", "TotCycle"]


def number(name: str) -> int:
    return int(re.match(r"\s*(\d+)", name).group(1))


def files_by_cell(names: list[str]) -> dict[int, dict]:
    cells: dict[int, dict] = {}
    for n in names:
        if not n.endswith(".csv"):
            continue
        parts = n.split("/")
        if parts[0] == "RPT Data":
            c = cells.setdefault(number(parts[1]), {"rpt": [], "cyc": []})
            c["folder"] = parts[1]
            c["rpt"].append(n)
        elif parts[0] == "Cycle Data":
            cells.setdefault(number(parts[1]), {"rpt": [], "cyc": []})["cyc"].append(n)
        elif parts[0] == "0.033C RPT Data":
            cells.setdefault(number(parts[1]), {"rpt": [], "cyc": []})["slow"] = n
        elif parts[0] == "After SOH80 Data":
            cells.setdefault(number(parts[1]), {"rpt": [], "cyc": []})["after"] = n
    for c in cells.values():
        c["rpt"].sort(key=lambda n: number(n.split("/")[-1]))
        c["cyc"].sort(key=lambda n: number(n.split("/")[-1]))
    return cells


def read(z: RemoteZip, name: str) -> pd.DataFrame:
    raw = z.read(name).replace(b"\x00", b"")       # a few files carry runs of NUL bytes inside numbers
    d = pd.read_csv(io.BytesIO(raw), usecols=COLUMNS, encoding="cp949", encoding_errors="replace")
    for c in ["Voltage(V)", "Current(A)", "Capacity(Ah)"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d["Voltage(V)"].notna() & d["Current(A)"].notna()].reset_index(drop=True)
    t = pd.to_timedelta(d["TotTime(H:M:S)"].astype(str).str.strip().str.replace("d", "D"),
                        errors="coerce").dt.total_seconds().to_numpy(float)
    out = pd.DataFrame({"t": t, "i": d["Current(A)"].to_numpy(float), "v": d["Voltage(V)"].to_numpy(float),
                        "cap": d["Capacity(Ah)"].to_numpy(float)})
    out["dt"] = np.r_[0.0, np.clip(np.diff(t), 0, None)]
    out.loc[~np.isfinite(out.dt), "dt"] = 0.0
    key = d.StepNo.astype(str) + "|" + d.Type.astype(str) + "|" + d.TotCycle.astype(str)
    out["seg"] = (key != key.shift()).cumsum().to_numpy()
    return out


def segments(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("seg", sort=False)
    s = pd.DataFrame({"a": g.apply(lambda x: x.index[0], include_groups=False),
                      "b": g.apply(lambda x: x.index[-1], include_groups=False),
                      "i": g.i.median(), "vmin": g.v.min(), "vmax": g.v.max(),
                      "ah": g.apply(lambda x: float(np.sum(np.abs(x.i) * x.dt) / 3600), include_groups=False),
                      "cap": g.cap.max()}).reset_index(drop=True)
    s["cls"] = np.where(s.i > 0.02, 1, np.where(s.i < -0.02, -1, 0))
    return s


def measurements(d: pd.DataFrame) -> list[tuple[int, int, float]]:
    """(first sample of the 0.2C charge, last sample of the 0.2C discharge, capacity) for each kept measurement."""
    s = segments(d)
    found = []
    dis = [k for k in range(len(s)) if s.cls[k] == -1 and s.ah[k] > 0.05]
    for j, k in enumerate(dis):
        if abs(s.i[k] + I_RPT) > 0.03 or s.vmin[k] > V_LOW + 0.05 or s.ah[k] < 0.3:
            continue
        first_v = d.v[s.a[k]: s.b[k] + 1][d.i[s.a[k]: s.b[k] + 1] < 0]
        if not len(first_v) or first_v.iloc[0] < 4.05:
            continue
        m = k - 1                                  # the charge right before (rests allowed between)
        while m >= 0 and s.cls[m] == 0:
            m -= 1
        if m < 0 or s.cls[m] != 1:
            continue
        top = m
        while top - 1 >= 0 and s.cls[top - 1] == 1:   # CC and CV may be separate steps
            top -= 1
        first_ch = top
        if abs(s.i[first_ch] - I_RPT) > 0.03 or s.vmax[first_ch: m + 1].max() < V_HIGH - 0.01:
            continue
        found.append((j, int(s.a[first_ch]), int(s.b[k]), float(s.cap[k]), float(s.ah[k])))
    good = {f[0] for f in found}
    kept = []
    for j, a, b, cap, ah in found:
        if j + 1 in good:                          # the first of a back-to-back pair: keep the second
            continue
        if abs(cap - ah) > 0.02:
            print(f"    note: instrument capacity {cap:.4f} vs integrated {ah:.4f}", flush=True)
        kept.append((a, b, cap))
    return kept


def describe_cycling(frames: list[pd.DataFrame]) -> str:
    d = pd.concat(frames, ignore_index=True)
    ch, dc = d.i > 0.05, d.i < -0.05
    ich = np.median(d.i[ch]) if ch.any() else np.nan
    idc = -np.median(d.i[dc]) if dc.any() else np.nan
    return (f"cycling before SOH80: charge {ich / NOMINAL:.2g}C CC-CV to {d.v.max():.2f} V, discharge "
            f"{idc / NOMINAL:.2g}C to {d.v[d.v > 0.5].min():.2f} V")


def one_cell(job: tuple) -> str:
    try:
        return extract_cell(job)
    except Exception as error:                     # reported, not fatal; rerun to retry
        return f"FAILED cell {job[0]}: {error!r}"[:300]


def extract_cell(job: tuple) -> str:
    num, files, probe = job
    folder = files["folder"]
    cond = re.sub(r"^\s*\d+\.?\s*", "", folder)
    slug = re.sub(r"[^a-z0-9]+", "_", cond.lower().replace("°c", "c")).strip("_")
    cell = f"c{num:02d}_{slug}"
    out = extra.EXTRA / SOURCE / f"{cell}.parquet"
    if out.exists() and not probe:
        return f"{cell} skipped (exists)"
    order = []
    rpt, cyc = files["rpt"], files["cyc"]
    for k in range(max(len(rpt), len(cyc) + 1)):
        if k < len(rpt):
            order.append(("rpt", rpt[k]))
        if k < len(cyc):
            order.append(("cyc", cyc[k]))
    if "slow" in files:
        order.append(("slow", files["slow"]))
    if "after" in files:
        order.append(("after", files["after"]))
    rows, cyc_frames = [], []
    ah_in = ah_out = t_tot = ich_w = idc_w = 0.0
    log = []
    with RemoteZip(URL) as z:
        for part, name in order:
            d = read(z, name)
            if part == "cyc":
                cyc_frames.append(d[["i", "v"]])
            q = d.i.to_numpy() * d.dt.to_numpy() / 3600
            cin = ah_in + np.cumsum(np.clip(q, 0, None))
            cout = ah_out + np.cumsum(np.clip(-q, 0, None))
            cich = ich_w + np.cumsum(np.clip(q, 0, None) * np.abs(d.i.to_numpy()))
            cidc = idc_w + np.cumsum(np.clip(-q, 0, None) * np.abs(d.i.to_numpy()))
            ct = t_tot + np.cumsum(d.dt.to_numpy())
            ms = measurements(d) if part in ("rpt", "after") else []
            for a, b, cap in ms:
                x = d.iloc[a: b + 1]
                row = dict(efc=(cin[b] + cout[b]) / (2 * NOMINAL), days=ct[b] / 86400, capacity=cap,
                           c_ch=cich[b] / max(cin[b], 1e-9) / NOMINAL, c_dis=cidc[b] / max(cout[b], 1e-9) / NOMINAL,
                           part=part)
                row.update(extra.curve_row(x.t.to_numpy(), x.i.to_numpy(), x.v.to_numpy(), V_LOW, V_HIGH))
                rows.append(row)
            ah_in, ah_out, t_tot, ich_w, idc_w = cin[-1], cout[-1], ct[-1], cich[-1], cidc[-1]
            log.append(f"   {part:5s} {name.split('/')[-1][:34]:34s} {d.t.iloc[-1] / 3600:7.1f} h  v {d.v.iloc[0]:.3f}->"
                       f"{d.v.iloc[-1]:.3f}  efc {(ah_in + ah_out) / (2 * NOMINAL):7.1f}  "
                       f"caps {' '.join(f'{m[2]:.3f}' for m in ms)}")
    m = pd.DataFrame(rows)
    text = "\n".join(log)
    if probe:
        return f"{cell}\n{text}"
    if len(m) < 3:
        return f"DROPPED {cell}: {len(m)} measurements\n{text}"
    conditions = (f"{cond}; {describe_cycling(cyc_frames)}; RPT (0.2C) every 25-100 cycles; at SOH ~80% one "
                  f"0.1C/0.033C check-up, then 0.5C/0.5C CC-CV 2.5-4.2 V cycling with two 0.2C cycles every 50 "
                  f"cycles until deep fade")
    extra.write_cell(SOURCE, cell, m.drop(columns="part"), kind=KIND, cell_model="Samsung INR18650-30Q",
                     chemistry="NCA/graphite-SiO", nominal_ah=NOMINAL, v_low=V_LOW, v_high=V_HIGH, citation=CITATION,
                     doi=DOI, conditions=conditions,
                     measurement="0.2C (0.6 A) CC discharge 4.2->2.5 V after 0.2C CC-CV charge (RPTs, then 0.2C "
                                 "check cycles after SOH80), second of each pair")
    n_rpt = int((m.part == "rpt").sum())
    return f"{cell}: {len(m)} measurements ({n_rpt} RPT + {len(m) - n_rpt} after SOH80), efc {m.efc.iloc[-1]:.0f}, " \
           f"health {m.capacity.iloc[-1] / m.capacity.max():.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cells", type=int, nargs="*")
    parser.add_argument("--probe", action="store_true", help="print the per-file summary, write nothing")
    args = parser.parse_args()
    with RemoteZip(URL) as z:
        cells = files_by_cell(z.namelist())
    jobs = [(n, cells[n], args.probe) for n in sorted(cells) if not args.cells or n in args.cells]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, msg in enumerate(pool.map(one_cell, jobs), 1):
            print(f"[{i}/{len(jobs)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
