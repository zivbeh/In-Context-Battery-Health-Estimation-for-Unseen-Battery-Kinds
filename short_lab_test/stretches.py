"""The stretch table: every rest-to-rest stretch of every cell, built once from the processed data.

    BATTERY_DATA=<data root> python short_lab_test/stretches.py     # writes short_lab_test/data/{stretches,cells}.csv

A rest is |current| < 0.02 C for at least 30 samples (5 minutes). At the end of a rest the voltage has settled close
to the resting voltage, which says how full the cell is. A stretch runs from the end of one rest to the end of the next
rest in the same block; the charge counted in between (dq) is what moved the cell from resting voltage v1 to v2. The
stretch is "known" at the end of its second rest: an estimate may use it from then on.
Per stretch: time known, v1, v2 (normalised voltage), dq (nominal capacities, + = charge in), the cell's charge
throughput by then (full cycles), and the health label at the stretch's middle and at the time known (NaN when the
record has no label there). Per cell: the first time its label falls below 95% (the lab's cut).
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from protocol import KINDS

HERE = Path(__file__).resolve().parent
PROCESSED_DIR = Path(os.environ.get("BATTERY_DATA", HERE.parent / "data")) / "processed"
TABLE_DIR = HERE / "data"
SAMPLE_HOURS = 10 / 3600            # one sample every 10 s
REST_CURRENT, REST_SAMPLES = 0.02, 30
MIN_SWING = 0.1                     # stretches whose resting voltage moves less than this carry too little signal
LAB_CUT = 0.95                      # lab cells are labelled until their health first falls below 95%


def cell_stretches(table: pd.DataFrame) -> list[dict]:
    """One row per pair of consecutive rests in a block. table: one cell's record with a 0..n-1 index."""
    # Charge throughput since the start of the record, in full cycles (one full cycle moves a capacity in and out).
    throughput = np.cumsum(np.abs(table["current_c"].to_numpy(np.float64))) * SAMPLE_HOURS / 2
    rows = []
    for _, block in table.groupby("block"):
        current = block["current_c"].to_numpy(np.float64)
        voltage = block["voltage_norm"].to_numpy(np.float64)
        health = block["health"].to_numpy(np.float64)
        time = block["time_s"].to_numpy(np.float64)
        edges = np.flatnonzero(np.diff(np.r_[0, (np.abs(current) < REST_CURRENT).astype(int), 0]))
        rest_ends = [end - 1 for start, end in zip(edges[::2], edges[1::2]) if end - start >= REST_SAMPLES]
        for a, b in zip(rest_ends, rest_ends[1:]):           # a, b: the most settled sample of each rest
            rows.append({"time_known_s": time[b], "v1": voltage[a], "v2": voltage[b],
                         "dq": current[a + 1 : b + 1].sum() * SAMPLE_HOURS, "throughput": throughput[block.index[b]],
                         "health": health[(a + b) // 2], "health_known": health[b]})
    return rows


def build(processed: Path = PROCESSED_DIR, out: Path = TABLE_DIR) -> None:
    frames, cuts = [], []
    for kind in KINDS:
        for path in sorted((processed / kind).glob("*.parquet")):
            table = pd.read_parquet(path, columns=["time_s", "current_c", "voltage_norm", "health", "block"])
            table = table.reset_index(drop=True)
            assert table.time_s.is_monotonic_increasing, f"{path} is not in time order"
            rows = cell_stretches(table)
            if rows:
                f = pd.DataFrame(rows)
                frames.append(f[(f.v2 - f.v1).abs() >= MIN_SWING].assign(kind=kind, cell=path.stem))
            below = np.flatnonzero(table["health"].to_numpy() < LAB_CUT)
            cuts.append({"kind": kind, "cell": path.stem,
                         "t95_s": table["time_s"].iloc[below[0]] if len(below) else np.nan})
        print(kind, "done", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    columns = ["kind", "cell", "time_known_s", "v1", "v2", "dq", "throughput", "health", "health_known"]
    pd.concat(frames, ignore_index=True)[columns].round(6).to_csv(out / "stretches.csv", index=False)
    pd.DataFrame(cuts).to_csv(out / "cells.csv", index=False)


def load_table(folder: Path = TABLE_DIR) -> pd.DataFrame:
    """Every stretch of the five kinds, sorted by kind, cell and time known, with its direction (+1 charge,
    -1 discharge) and its cell's 95% cut time (infinite for a cell that never falls below 95%)."""
    table, cells = pd.read_csv(folder / "stretches.csv"), pd.read_csv(folder / "cells.csv")
    cut = cells.set_index("cell").t95_s.fillna(np.inf)
    table = table[table.kind.isin(KINDS)]
    table = table.assign(direction=np.sign(table.dq), cut_s=table.cell.map(cut))
    table = table[table.direction != 0]
    return table.sort_values(["kind", "cell", "time_known_s"], kind="stable").reset_index(drop=True)


@dataclass
class Kind:
    """One kind's stretches and what every episode of it needs."""
    name: str
    table: pd.DataFrame      # its stretches, sorted by cell and time known
    rows: dict               # cell -> its row numbers in the table, in time order
    lab_candidates: list     # cells that can be drawn as lab cells: >= 1 labelled stretch before their 95% cut
    lab_rows: dict           # lab budget (95 or 50) -> which stretches a lab cell gives to the lab under it


def kind_data(table: pd.DataFrame, name: str) -> Kind:
    t = table[table.kind == name]
    # A charge must raise the resting voltage. 28% of xjtu's charges end lower, which no real charge can do.
    t = t[(t.direction != 1) | (t.v2 > t.v1)].reset_index(drop=True)
    before_cut = (t.time_known_s < t.cut_s).to_numpy()
    labelled = before_cut & t.health.notna().to_numpy()
    nth_labelled = pd.Series(labelled.astype(int)).groupby(t.cell.to_numpy(), sort=False).cumsum().to_numpy()
    return Kind(name=name, table=t, rows=dict(t.groupby("cell", sort=False).indices),
                lab_candidates=sorted(t.cell[labelled].unique()),
                # budget 95: everything before the cut; budget 50: only the first 50 labelled stretches before it
                lab_rows={95: before_cut, 50: labelled & (nth_labelled <= 50)})


if __name__ == "__main__":
    build()
