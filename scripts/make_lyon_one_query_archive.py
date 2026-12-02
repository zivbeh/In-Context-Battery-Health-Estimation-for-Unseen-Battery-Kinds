"""Build the six-cell Lyon archive used by the one-query Chronos-2 experiment.

Download the Wheeler et al. Lyon A123 dataset (DOI 10.57745/OLBXKT), keeping
its Data/*.zip and Matlab_script/extractedData.mat files in their original
layout. From the repository, with battery_icl installed, run e.g.:

    python scripts/make_lyon_one_query_archive.py "F:/Battery Dataset/Training/Lyon A123 LFP"

The six distinct cells cover WLTP groups 1, 2, 3, 4, 5 and 7. The deterministic
order starts with the two original pilot cells and preserves the row indices
of the expanded archive. Group 6 is a constant-current control.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat
import yaml

from battery_icl.clips import cut_clips, spread_evenly
from battery_icl.paths import DATASETS_YAML, PROCESSED_DIR
from battery_icl.standardize import Cell, KindSpec, standardize

DAYS_TO_SECONDS = 86400.0
AGING = re.compile(r"/WWH_18650_cell\w+_aging\d+to\d+\.csv$", re.I)
DIAGNOSTIC = re.compile(r"/WWH_18650_cell\w+_charac\d+\.csv$", re.I)


def read_references(archive, members, published):
    refs, missing = [], []
    for name in members:
        with archive.open(name) as stream:
            columns = ["DateTime", "Step_Index", "Charge_Capacity"]
            frame = pd.read_csv(stream, sep=";", usecols=columns)
        cycle = int(Path(name).stem.split("charac")[-1])
        step = frame.loc[frame.Step_Index.eq(13)].sort_values("DateTime")
        ref_capacity = published[cycle]
        if not np.isfinite(ref_capacity):
            missing.append(name)
            continue
        capacity = step.Charge_Capacity.max()
        if not np.isclose(capacity, ref_capacity, atol=1e-8) or not (step.DateTime.max() > 0):
            raise ValueError(f"Raw step-13 charge does not reproduce published diagnostic for {name}")
        refs.append({"file": name, "days": float(step.DateTime.max()),
                     "capacity_ah": float(capacity)})
    refs.sort(key=lambda row: row["days"])
    if len(refs) < 2 or np.any(np.diff([r["days"] for r in refs]) <= 0):
        raise ValueError("Need at least two distinct diagnostic timestamps")
    return refs, missing


def build_cell(path, spec, published):
    with ZipFile(path) as archive:
        names = [n for n in archive.namelist() if "/agingdata_50degC/" in n]
        refs, missing = read_references(archive, sorted(n for n in names if DIAGNOSTIC.search(n)), published)
        origin = refs[0]["days"]
        reference = pd.DataFrame({"time_s": [(r["days"] - origin) * DAYS_TO_SECONDS for r in refs],
                                  "capacity_ah": [r["capacity_ah"] for r in refs]})
        parts, intervals = [], []
        for name in sorted(n for n in names if AGING.search(n)):
            with archive.open(name) as stream:
                usage = pd.read_csv(stream, sep=";", usecols=["DateTime", "Current", "Voltage"])
            usage = usage.rename(columns={"DateTime": "time_s", "Current": "current_a", "Voltage": "voltage_v"})
            valid = usage.time_s.gt(0) & usage.voltage_v.gt(0) & np.isfinite(usage).all(axis=1)
            usage = usage.loc[valid].copy()
            usage["time_s"] = (usage.time_s - origin) * DAYS_TO_SECONDS
            usage["temperature_c"] = np.nan
            intervals.append({"file": name, "first_time_s": float(usage.time_s.min()),
                              "last_time_s": float(usage.time_s.max()), "discarded_rows": int((~valid).sum())})
            # Separate ageing files bracket diagnostic interruptions. Never cut across files.
            clean = standardize(Cell("lyon", path.stem, usage, reference), spec)
            result = cut_clips(clean, clip_len=180)
            if len(result[0]):
                parts.append(result)
            print(path.stem, Path(name).name, len(result[0]), flush=True)

    clips, labels, times = (np.concatenate(column) for column in zip(*parts))
    order = np.argsort(times, kind="stable")
    if np.any(np.diff(times[order]) < 1799):
        raise ValueError("Overlapping pilot clip midpoints")
    if not np.isfinite(clips).all() or not np.isfinite(labels).all():
        raise ValueError("Missing signal or SoH")
    keep = order[spread_evenly(len(clips), 500)]
    arrays = {"clips": clips[keep], "health": labels[keep], "time_s": times[keep],
              "cell": np.repeat(path.stem, len(keep))}
    info = {"cell": path.stem, "reference_origin_excel_days": origin, "references": refs,
            "missing_reference_files": missing, "ageing_members": intervals,
            "eligible_clips": len(clips), "retained_clips": len(keep)}
    return arrays, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Source folder containing Data and Matlab_script")
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR / "one_query_extra" / "lyon.npz")
    parser.add_argument("--cells", nargs="+", default=["Cell1a", "Cell7c", "Cell2b", "Cell5b", "Cell3a", "Cell4b"],
                        help="Physical cell IDs to process in the requested archive order")
    args = parser.parse_args()
    config = yaml.safe_load(DATASETS_YAML.read_text())["lyon"]
    spec = KindSpec(config["nominal_capacity_ah"], config["voltage_min"], config["voltage_max"])
    table = loadmat(args.source / "Matlab_script" / "extractedData.mat", simplify_cells=True)["cell"]
    # Missing measurements are represented as NaN or empty matrices in different cells.
    published = {
        cell["name"]: {
            record["cycle"]: float(record["chargecapacity"]) if np.size(record["chargecapacity"]) else np.nan
            for record in cell["charac"]
        }
        for cell in table
    }
    cells = args.cells
    if len(set(cells)) != len(cells) or any(cell not in published for cell in cells):
        parser.error("Specify distinct cell IDs listed in the published reference table")

    def process(cell):
        archive = args.source / "Data" / f"{cell}.zip"
        return build_cell(archive, spec, published[cell])

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(process, cells))
    arrays = {key: np.concatenate([arr[key] for arr, _ in results]) for key in results[0][0]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(".pending.npz")
    np.savez_compressed(pending, **arrays)
    pending.replace(args.out)
    metadata = {
        "source_doi": "10.57745/OLBXKT",
        "source": str(args.source),
        "license": "CC BY 4.0",
        "health": "Step-13 charge capacity verified against the published diagnostic measurements, normalized to the cell's peak and interpolated between diagnostics.",
        "signals": "50 C aging usage, current and voltage. Ten-second grid and 30-minute windows, 500 evenly distributed clips per cell.",
        "normalization": vars(spec),
        "cells": [info for _, info in results],
        "archive_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
    }
    args.out.with_name(args.out.stem + "_provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {args.out}, {len(arrays['health'])} clips from {len(cells)} cells", flush=True)


if __name__ == "__main__":
    main()
