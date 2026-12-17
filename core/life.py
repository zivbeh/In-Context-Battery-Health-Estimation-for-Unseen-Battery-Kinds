"""The life table: every cell of every kind, as labelled moments (charge throughput, days, health) with the voltage
curves at its capacity measurements.

    python core/life.py        # reads data/{cycles,curves,extra,stroebl,wildfeuer,processed_moments.csv},
                               # writes data/life/{moments,cells,curves}.parquet

Health = a cell's measured capacity over its own peak capacity. A capacity measurement is:
  BatteryLife      a cycle that spans the cell's whole voltage window (otherwise it is a partial cycle; cells
                   cycled in a partial window with no full cycles in the release have no labels and are dropped)
  Stroebl, TUM     a check-up's largest continuous discharge
  data/extra       the capacity measurement each extract script defines (extra.py format)
  processed tables KIT, CMU, Stanford NCA and NASA: the interpolated label every 0.5 full cycles of throughput, with
                   usage averages (scripts/data/extract_processed.py -> data/processed_moments.csv)

A kind is one cell model; cells of one model that appear in several datasets form one hold-out group, so a kind is
never seen in training while being tested.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "life"
SMOOTH = 5

# BatteryLife cell id -> kind. Hold-out groups join kinds that are the same cell model.
GROUPS = {
    "a123_lfp": ["matr", "hust", "snl_lfp"],          # A123 APR18650M1A in all three studies
    "ncr18650b": ["snl_nca", "ul_pur"],               # Panasonic NCR18650B family (conservative: treated as one)
}


def batterylife_kind(dataset: str, cell: str) -> str | None:
    rules = {"SNL": lambda c: "snl_" + re.search(r"18650_(LFP|NCA|NMC)", c).group(1).lower(),
             "CALCE": lambda c: "calce_" + re.search(r"CALCE_(CS2|CX2)", c).group(1).lower(),
             "Tongji": lambda c: "tongji" + re.match(r"Tongji(\d)", c).group(1),
             "MICH": lambda c: "mich", "MICH_EXP": lambda c: "mich_exp", "HNEI": lambda c: "hnei",
             "UL_PUR": lambda c: "ul_pur", "CALB": lambda c: "calb", "NA-ion": lambda c: "na_ion",
             "RWTH": lambda c: "rwth_sanyo", "SDU": lambda c: "sdu", "HUST": lambda c: "hust",
             "MATR": lambda c: "matr", "Stanford_2": lambda c: "stanford_formation",
             "ISU_ILCC": lambda c: "isu_ilcc", "XJTU": lambda c: "xjtu_all", "ZN-coin": lambda c: "zn_coin"}
    return rules[dataset](cell) if dataset in rules else None


def smooth_health(capacity: pd.Series) -> np.ndarray:
    smooth = capacity.rolling(SMOOTH, center=True, min_periods=1).median()
    return (smooth / smooth.max()).to_numpy()


def batterylife_cell(cycles: pd.DataFrame, meta: dict) -> pd.DataFrame | None:
    nominal = float(meta["nominal_capacity_in_Ah"])
    c = cycles.sort_values("cycle_number").reset_index(drop=True)
    for name in ["ah_in", "ah_out", "qc_max", "qd_max", "t_start", "t_end", "v_min", "v_max", "i_mean_in",
                 "i_mean_out", "temp_mean"]:
        if name not in c:
            c[name] = np.nan                     # not every release records every signal (e.g. temperature)
    moved = (c.ah_in.fillna(c.qc_max) + c.ah_out.fillna(c.qd_max)).fillna(0)
    efc = np.cumsum(moved.to_numpy()) / (2 * nominal)
    duration = (c.t_end - c.t_start).clip(lower=0).fillna(0).to_numpy()
    days = np.cumsum(duration) / 86400
    full = ((c.v_min <= float(meta["min_voltage_limit_in_V"]) + 0.1)
            & (c.v_max >= float(meta["max_voltage_limit_in_V"]) - 0.05) & (c.qd_max > 0.3 * nominal))
    # Capacity depends on the discharge rate. Some studies cycle at one rate and test capacity at another now and
    # then; mixing the two puts jumps of several points into the label. Keep measurements at the cell's usual rate.
    rate = c.i_mean_out / nominal
    usual = rate[full].median()
    full &= (rate - usual).abs() <= 0.25 * usual
    if full.sum() < 10:
        return None
    # How the cell has been used so far (what a battery management system logs): running means over every cycle up
    # to the moment, weighted by the charge each cycle moved; depth of discharge = charge out per cycle / nominal.
    out, into = c.ah_out.fillna(0).to_numpy(), c.ah_in.fillna(0).to_numpy()
    running = lambda value, weight: (np.cumsum(np.nan_to_num(value) * weight)
                                     / np.maximum(np.cumsum(weight * np.isfinite(value)), 1e-9))
    usage = {"c_dis": running(c.i_mean_out.to_numpy() / nominal, out),
             "c_ch": running(c.i_mean_in.to_numpy() / nominal, into),
             "temp": running(c.temp_mean.to_numpy(), out + into),
             "dod": running(out / nominal, np.ones(len(c)))}
    m = pd.DataFrame({"efc": efc[full], "days": days[full], "capacity": c.qd_max[full].to_numpy(),
                      "cycle_number": c.cycle_number[full].to_numpy(),
                      **{name: value[full.to_numpy()] for name, value in usage.items()}})
    if not np.isfinite(c.temp_mean.to_numpy()).any():
        m["temp"] = np.nan                       # no temperature in this release
    m["health"] = smooth_health(m.capacity)
    return m


def from_batterylife(curves: list | None = None) -> list[pd.DataFrame]:
    """curves: if a list is given, each cell's voltage curves at its capacity measurements are appended to it."""
    frames = []
    for folder in sorted((DATA / "cycles").iterdir()):
        if folder.name == "XJTU" and len(list(folder.glob("*.json"))) < 55:
            continue                              # until all six batches are in, the paper's 8 cells stand for XJTU
        for meta_path in sorted(folder.glob("*.json")):
            meta = json.loads(meta_path.read_text())
            kind = batterylife_kind(folder.name, meta_path.stem)
            if kind is None:
                continue
            m = batterylife_cell(pd.read_parquet(meta_path.with_suffix(".parquet")), meta)
            if m is not None:
                frames.append(m.assign(kind=kind, cell=meta_path.stem, source="BatteryLife/" + folder.name))
                curve_path = DATA / "curves" / folder.name / f"{meta_path.stem}.parquet"
                if curves is not None and curve_path.exists():
                    cv = pd.read_parquet(curve_path)
                    if len(cv):
                        cv = m[["cycle_number", "efc"]].merge(cv, on="cycle_number")
                        curves.append(cv.drop(columns=["cycle_number"]).assign(kind=kind, cell=meta_path.stem))
    return frames


# Kind names for data/extra sources whose metadata names the kind differently.
EXTRA_KINDS = {"LG MJ1 TUM DoE cycling": "lg_mj1_tum"}
# Kinds that are the same cell model as another kind: one hold-out group.
EXTRA_GROUPS = {"sony_vtc6_snu": "cmu",                         # Sony VTC6
                "lg_m50t_imperial": "stanford_lg",              # LG M50T
                "lishen_lr1865sz_sdu": "xjtu_all"}              # Lishen NCM523 18650s


def from_extra(curves: list | None = None) -> list[pd.DataFrame]:
    """Sources written by the extract_<source>.py scripts in the extra.py format (capacity measurements with curves),
    labelled by extra.health: spikes dropped (an interior measurement over 5% off both neighbours on the same side),
    3-point running median on interior measurements, over the cell's peak. Check-ups are sparse in these sources, so
    a wider-window outlier rule would discard a genuine fast first fade."""
    from extra import CURVE_COLUMNS
    frames = []
    folder = DATA / "extra"
    for meta_path in sorted(folder.glob("*/*.json")) if folder.exists() else []:
        meta = json.loads(meta_path.read_text())
        m = pd.read_parquet(meta_path.with_suffix(".parquet")).sort_values("efc", kind="stable").reset_index(drop=True)
        m = m[np.isfinite(m.capacity) & (m.capacity > 0)].reset_index(drop=True)
        if len(m) < 3:
            continue
        from extra import health, keep_measurements
        m = m[keep_measurements(m.capacity)].reset_index(drop=True)
        if len(m) < 3:
            continue
        m["health"] = health(m.capacity)
        kind, cell = EXTRA_KINDS.get(meta["kind"], meta["kind"]), f"{meta_path.parent.name}/{meta['cell']}"
        keep = ["efc", "days", "capacity", "health"] + [u for u in ["c_dis", "c_ch", "temp", "dod"] if u in m]
        frames.append(m[keep].assign(kind=kind, cell=cell, source=meta["citation"]))
        if curves is not None and m.qd20.notna().any():
            cv = m[["efc"] + CURVE_COLUMNS][m.qd20.notna()]
            curves.append(cv.assign(kind=kind, cell=cell, v_low=meta["v_low"], v_high=meta["v_high"],
                                    nominal=meta["nominal_ah"]))
    return frames


def from_checkups(files: pd.DataFrame, cell: str, kind: str, source: str, nominal: float) -> pd.DataFrame | None:
    """files: one cell's measurement files in order, with ah_in, ah_out, seconds, is_checkup, largest_discharge_ah.
    Moments are the check-ups; their throughput and time are everything passed up to the end of that check-up.
    A check-up reading over 1.3 x nominal or lasting over 120 days is a corrupted file (a time glitch in its log):
    it is dropped with its throughput (a check-up moves a few cycles at most)."""
    corrupt = files.is_checkup & ((files.largest_discharge_ah > 1.3 * nominal) | (files.seconds > 120 * 86400))
    files = files[~corrupt].reset_index(drop=True)
    files = files.assign(seconds=files.seconds.clip(upper=120 * 86400))    # the same glitch in cycling logs
    efc = np.cumsum((files.ah_in + files.ah_out).to_numpy()) / (2 * nominal)
    days = np.cumsum(files.seconds.to_numpy()) / 86400
    cu = files.is_checkup.to_numpy() & (files.largest_discharge_ah.to_numpy() > 0.5 * nominal)
    if cu.sum() < 3:
        return None
    m = pd.DataFrame({"efc": efc[cu], "days": days[cu], "capacity": files.largest_discharge_ah.to_numpy()[cu]})
    # A check-up more than 5% away from the median of its neighbours is a failed or mislabelled measurement.
    neighbours = m.capacity.rolling(5, center=True, min_periods=1).median()
    m = m[(m.capacity - neighbours).abs() <= 0.05 * neighbours].reset_index(drop=True)
    if len(m) < 3:
        return None
    smooth = m.capacity.rolling(3, center=True, min_periods=1).median()
    m["health"] = (smooth / smooth.max()).to_numpy()
    return m.assign(kind=kind, cell=cell, source=source)


def from_stroebl() -> list[pd.DataFrame]:
    folder = DATA / "stroebl"
    if not folder.exists():
        return []
    meta = pd.read_csv(folder / "meta.csv")
    meta = meta.set_index(meta.serial + "_s" + meta.stage.astype(str))
    frames = []
    for path in sorted(folder.glob("*.parquet")):
        try:
            f = pd.read_parquet(path).sort_values(["index", "file"])
        except Exception:                         # a file cut short by a stopped run; it is redone on the next run
            continue
        f = f[f.part != "AT"]                     # the final characterisation at three temperatures comes after the end
        f = f.assign(seconds=f.duration_s, is_checkup=f.part.isin(["CU", "exCU"]))
        m = from_checkups(f.reset_index(drop=True), path.stem, "samsung_50e", "Stroebl 2024", 5.0)
        if m is not None:
            r = meta.loc[path.stem]
            frames.append(m.assign(temp=r.amb_temp_tp, c_ch=r.c_ch_tp, c_dis=r.c_dch_tp, dod=r.dod_tp))
    return frames


def from_wildfeuer() -> list[pd.DataFrame]:
    path = DATA / "wildfeuer" / "files.parquet"
    if not path.exists():
        return []
    files = pd.read_parquet(path)
    files = files[files.get("error").isna()] if "error" in files else files
    overview = pd.read_csv(DATA / "wildfeuer" / "overview.csv")
    overview["cell"] = overview["Internal ID"].astype(str).str.extract(r"(\d+)$")[0]
    overview = overview.drop_duplicates("cell").set_index("cell")
    frames = []
    for cell, f in files.groupby("cell"):
        # order: CU000, Cyc01, CU001, Cyc02, ... (a cycling block n comes before check-up n)
        f = f.assign(order=np.where(f.part == "CU", 2 * f.number, 2 * f.number - 1)).sort_values("order")
        f = f.assign(seconds=f.hours * 3600, is_checkup=f.part == "CU").reset_index(drop=True)
        m = from_checkups(f, cell, "sony_vtc5a", "Wildfeuer 2023", 2.5)
        if m is None or cell not in overview.index:
            continue
        r = overview.loc[cell]
        # Data check: keep cyclically aged cells whose summed throughput agrees with the study's own total (within
        # 0.7-1.4x); larger mismatches are cells whose overview row does not describe these files.
        total = (f.ah_in + f.ah_out).sum() / (2 * 2.5)
        # Cells checked only at the beginning and end of life cannot be ordered against their cycling blocks.
        regular = "BOL" not in str(r["CU interval"]) and len(m) >= 5
        if r["Aging domain"] == "cyclic" and regular and 0.7 <= total / r["Total EFC"] <= 1.4:
            num = lambda v: pd.to_numeric(v, errors="coerce")    # alternating test points read e.g. "50 / 20"
            frames.append(m.assign(temp=num(r["T in °C"]), c_ch=num(r["C_ch in 1/h"]), c_dis=num(r["C_dis in 1/h"]),
                                   dod=num(r["DOD in %"]) / 100))
    return frames


def from_processed() -> list[pd.DataFrame]:
    """Kinds exported from the processed per-cell tables (scripts/data/extract_processed.py)."""
    frames = []
    for path in sorted(DATA.glob("*_moments.csv")):
        t = pd.read_csv(path)
        # The processed labels are relative to the first reference test and peak just under 100%; every other source
        # is relative to the cell's own peak, so these are brought to the same convention.
        t["health"] = t.health / t.groupby("cell").health.transform("max")
        frames.append(t.assign(source="processed (" + t.kind + ")"))
    return frames


def build() -> None:
    curves = []
    frames = from_batterylife(curves) + from_stroebl() + from_wildfeuer() + from_processed() + from_extra(curves)
    moments = pd.concat(frames, ignore_index=True)
    moments = moments[np.isfinite(moments.health) & np.isfinite(moments.efc)]
    group_of = {kind: group for group, kinds in GROUPS.items() for kind in kinds}
    group_of.update({kind: group_of.get(g, g) for kind, g in EXTRA_GROUPS.items()})
    moments["group"] = moments.kind.map(group_of).fillna(moments.kind)
    moments = moments.sort_values(["kind", "cell", "efc"], kind="stable").reset_index(drop=True)
    cells = moments.groupby(["kind", "cell"], sort=False).apply(cell_summary, include_groups=False).reset_index()
    OUT.mkdir(parents=True, exist_ok=True)
    moments.to_parquet(OUT / "moments.parquet", index=False)
    cells.to_parquet(OUT / "cells.parquet", index=False)
    cv = pd.concat(curves, ignore_index=True)
    num = cv.select_dtypes("number").columns
    cv[num] = cv[num].astype("float32")
    cv.to_parquet(OUT / "curves.parquet", index=False)
    print(f"curves: {len(cv)} rows, {cv.cell.nunique()} cells, {cv.kind.nunique()} kinds")
    print(cells.groupby("kind").agg(cells=("cell", "size"), reach95=("efc95", lambda x: x.notna().sum()),
                                    reach90=("min_health", lambda x: (x < 0.90).sum()),
                                    reach80=("min_health", lambda x: (x < 0.80).sum()),
                                    median_efc95=("efc95", "median")).to_string())


def cell_summary(m: pd.DataFrame) -> pd.Series:
    below = np.flatnonzero(m.health.to_numpy() < 0.95)
    return pd.Series({"group": m.group.iloc[0], "source": m.source.iloc[0], "moments": len(m),
                      "min_health": m.health.min(), "max_efc": m.efc.max(),
                      "efc95": m.efc.iloc[below[0]] if len(below) else np.nan,
                      "days95": m.days.iloc[below[0]] if len(below) else np.nan})


if __name__ == "__main__":
    build()
