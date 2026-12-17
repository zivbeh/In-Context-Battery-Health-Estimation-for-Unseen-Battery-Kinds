"""Shandong University reused-battery study, first-life (primary use) phase -> data/extra/shandong/<cell>.parquet.

    python scripts/data/extract_shandong.py [--workers 3] [--cells 13 14]

Source: Wang, Shuquan; Gao, Feng; Tian, Hao (2025). "Data for: Deep sorting of reused batteries for enabling long-term
consistency grouping with unknown prior conditions". Zenodo, DOI 10.5281/zenodo.14859405 (CC BY 4.0); supplement to
Cell Reports Physical Science (2025), DOI 10.1016/j.xcrp.2025.102657. Read from the Hugging Face mirror
bsebench-org/shandong-deep-sorting-reused-2025-raw (Primary_use_phase.zip, streamed by HTTP range reads, one CSV at a
time into memory). Second_life_phase.zip is not used.

Cells: 84 Lishen LR1865SZ 18650 cells (NMC532/graphite, 2.4 Ah nominal, 3.0-4.2 V), 16 charge/discharge protocols
(Protocol_ID column), cycled until about 80% health. Files are named by the experiment's channel number; the
cell name used here is that file number (sd<file>), with the paper's Battery_ID and Protocol_ID kept in conditions.
Cells 61 and 62 are absent from the source (damaged during testing).

Capacity measurement: the diagnostic cycle run every fifth cycle (cycle 1, 6, 11, ...): CC-CV charge at 0.5 C
(1.2 A) to 4.2 V, 30 min rest, CC discharge at 0.2 C (0.48 A) to 3.0 V. The capacity is the charge removed in that
0.2 C discharge (integrated current). It is found as a discharge step held at 0.40-0.56 A that ends below 3.05 V,
so the rate is the same in every measurement of every cell. Curves: extra.curve_row on that discharge (qd*, vd_mean)
and, separately, on the 0.5 C CC-CV charge of the same diagnostic cycle (qc*, qc_cc), low/high = 3.0/4.2 V
(computed separately so the rest between them is not integrated).

efc: cumulative (charge in + charge out) / (2 x 2.4 Ah), summing the cycler's per-cycle Charge_Capacity and
Discharge_Capacity counters (their maximum within each cycle) over every cycle -- operational and diagnostic --
up to the end of the measurement's cycle. The published files start a few hours into each test (the first logged
row index is ~900-1000; the initial characterisation steps are not included), so that early charge is not counted.
days: the cycler's Test_Time at the end of the measurement discharge / 86400.
Usage columns (running means over all cycles so far): c_ch, c_dis (mean |current| while charging / discharging,
over nominal), temp (mean surface temperature), dod (charge removed per cycle over the latest measured capacity,
capped at 1).

Restartable: a cell whose parquet already exists is skipped.
"""

import argparse
import io
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
import extra  # noqa: E402

URL = ("https://huggingface.co/datasets/bsebench-org/shandong-deep-sorting-reused-2025-raw/resolve/main/"
       "Primary_use_phase.zip")
SOURCE, NOMINAL, V_LOW, V_HIGH = "shandong", 2.4, 3.0, 4.2
CITATION = ("Wang S., Gao F., Tian H. (2025). Data for: Deep sorting of reused batteries for enabling long-term "
            "consistency grouping with unknown prior conditions. Zenodo. Paper: Cell Reports Physical Science, "
            "doi:10.1016/j.xcrp.2025.102657")
DOI = "10.5281/zenodo.14859405"
MEASUREMENT = ("diagnostic cycle every 5th cycle: 0.5C CC-CV charge to 4.2 V, 30 min rest, 0.2C (0.48 A) CC "
               "discharge to 3.0 V; capacity = charge removed in that discharge")
COLUMNS = ["Test_Time(s)", "Cycle_Index", "Step_Index", "Current(A)", "Voltage(V)", "Charge_Capacity(Ah)",
           "Discharge_Capacity(Ah)", "Aux_Temperature_1(C)", "Battery_ID", "Protocol_ID"]


def load(name: str) -> pd.DataFrame:
    from remotezip import RemoteZip
    for attempt in range(4):
        try:
            with RemoteZip(URL) as z:
                raw = z.read(name)
            break
        except Exception:
            if attempt == 3:
                raise
    d = pd.read_csv(io.BytesIO(raw), usecols=COLUMNS)
    d.columns = ["t", "cycle", "step", "i", "v", "qc", "qd", "temp", "battery_id", "protocol_id"]
    # Make time monotonic if the cycler clock was ever reset (add the previous end as an offset).
    t = d.t.to_numpy(float)
    jump = np.r_[0, np.diff(t)]
    back = jump < -1
    if back.any():
        t = t + np.cumsum(np.where(back, -jump + 10.0, 0.0))
    d["t"] = t
    return d


def extract(name: str) -> str:
    cell = f"sd{Path(name).stem}"
    out = extra.EXTRA / SOURCE / f"{cell}.parquet"
    if out.exists():
        return f"{cell} skipped (exists)"
    d = load(name)
    d["seg"] = ((d.step.diff() != 0) | (d.cycle.diff() != 0)).cumsum()
    g = d.groupby("seg")
    seg = pd.DataFrame({"cycle": g.cycle.first(), "step": g.step.first(), "n": g.size(),
                        "i_med": g.i.median(), "i_max": g.i.max(), "v_end": g.v.last(), "t_end": g.t.last()})
    is_meas = (seg.i_med <= -0.40) & (seg.i_med >= -0.56) & (seg.v_end < V_LOW + 0.05) & (seg.n >= 20)
    # per-cycle charge counters (Arbin counters restart each cycle) and usage
    dt = np.r_[0, np.clip(np.diff(d.t.to_numpy()), 0, 60)]
    d["ah_c"] = np.where(d.i > 0, d.i * dt / 3600, 0.0)
    d["ah_d"] = np.where(d.i < 0, -d.i * dt / 3600, 0.0)
    d["dt_c"] = np.where(d.i > 0.01, dt, 0.0)
    d["dt_d"] = np.where(d.i < -0.01, dt, 0.0)
    gc = d.groupby("cycle")
    cyc = pd.DataFrame({"qc": gc.qc.max(), "qd": gc.qd.max(), "ah_c": gc.ah_c.sum(), "ah_d": gc.ah_d.sum(),
                        "dt_c": gc.dt_c.sum(), "dt_d": gc.dt_d.sum(), "temp": gc.temp.mean()})
    cyc["thru"] = (cyc.qc + cyc.qd).cumsum()
    where = g.indices
    rows = []
    last_cap = NOMINAL
    for k, s in seg[is_meas].iterrows():
        dis = d.iloc[where[k]]
        cap = float((-dis.i * np.r_[0, np.clip(np.diff(dis.t), 0, 60)]).sum() / 3600)
        # the charge of the same diagnostic cycle: the charging segment(s) of this cycle before the discharge
        before = seg[(seg.cycle == s.cycle) & (seg.index < k) & (seg.i_med > 0)]
        row = extra.curve_row(dis.t, dis.i, dis.v, V_LOW, V_HIGH)
        if len(before):
            ch = d.iloc[np.concatenate([where[j] for j in before.index])]
            crow = extra.curve_row(ch.t, ch.i, ch.v, V_LOW, V_HIGH)
            row.update({c: crow[c] for c in extra.CURVE_COLUMNS if c.startswith("qc")})
        upto = cyc.loc[:s.cycle]
        dod = np.minimum((upto.qd / last_cap).to_numpy(), 1.0)
        last_cap = cap
        rows.append(dict(cycle=int(s.cycle), efc=float(upto.thru.iloc[-1] / (2 * NOMINAL)), days=s.t_end / 86400,
                         capacity=cap,
                         c_ch=float(upto.ah_c.sum() * 3600 / max(upto.dt_c.sum(), 1) / NOMINAL),
                         c_dis=float(upto.ah_d.sum() * 3600 / max(upto.dt_d.sum(), 1) / NOMINAL),
                         temp=float(upto.temp.mean()), dod=float(dod.mean()), **row))
    m = pd.DataFrame(rows)
    if len(m) < 3:
        return f"{cell} DROPPED: only {len(m)} measurements"
    bid, pid = int(d.battery_id.iloc[0]), int(d.protocol_id.iloc[0])
    op = seg[seg.n >= 3]                                    # pulsed protocols have 50 s (~6 sample) pulses
    ch_rates = sorted({round(x / NOMINAL, 1) for x in op.i_max[op.i_med > 0.05]})
    dis_rates = sorted({round(-x / NOMINAL, 1) for x in op.i_med[op.i_med < -0.05]})
    conditions = (f"file {Path(name).stem}, paper Battery_ID {bid}, Protocol_ID {pid}; step currents (diagnostic "
                  f"included): charge {ch_rates} C, discharge {dis_rates} C; logged surface temperature ~25-27 C; "
                  f"diagnostic every 5th cycle")
    extra.write_cell(SOURCE, cell, m, kind="lishen_lr1865sz_sdu", cell_model="Lishen LR1865SZ 18650 (2.4 Ah)",
                     chemistry="NMC532/graphite", nominal_ah=NOMINAL, v_low=V_LOW, v_high=V_HIGH,
                     citation=CITATION, doi=DOI, conditions=conditions, measurement=MEASUREMENT)
    h = m.capacity / m.capacity.max()
    return (f"{cell} bid {bid} prot {pid}: {len(m)} meas, {int(cyc.index.max())} cycles, cap {m.capacity.iloc[0]:.3f}"
            f"->{m.capacity.iloc[-1]:.3f} (min health {h.min():.2f}), efc {m.efc.iloc[-1]:.0f}, days "
            f"{m.days.iloc[-1]:.0f}; ch {ch_rates} dis {dis_rates}; integ/counter thru "
            f"{(cyc.ah_c.sum() + cyc.ah_d.sum()) / (cyc.qc.sum() + cyc.qd.sum()):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cells", nargs="*", help="file numbers (default: all)")
    args = parser.parse_args()
    from remotezip import RemoteZip
    with RemoteZip(URL) as z:
        names = sorted((i.filename for i in z.infolist() if i.filename.endswith(".csv")),
                       key=lambda s: int(Path(s).stem))
    if args.cells:
        names = [n for n in names if Path(n).stem in set(args.cells)]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (name, msg) in enumerate(zip(names, pool.map(safe, names)), 1):
            print(f"[{i}/{len(names)}] {msg}", flush=True)


def safe(name: str) -> str:
    try:
        return extract(name)
    except Exception as error:
        return f"FAILED {name}: {error!r}"


if __name__ == "__main__":
    main()
