"""Expand local KIT/TUM clip archives for balanced one-query training.

KIT uses the raw two-second current/voltage logs and EOC room-temperature
capacity diagnostics. TUM uses the same checked standardized tables as the
original pilot. Both retain evenly spaced, non-overlapping 30-minute clips.
"""

import argparse
from io import BytesIO
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import numpy as np
import pandas as pd

from battery_icl.clips import cut_clips, spread_evenly
from battery_icl.standardize import health_at, resample_block


KIT_CELLS = ("P065_1_S01_C03", "P069_1_S08_C02", "P072_3_S14_C02", "P076_3_S17_C02")
KIT_LOG_EPOCH = 1665593100  # Source Data Structure v05.3, LOG_AGE timestamp_s column
KIT_LOG_COLUMNS = {"timestamp_s": "time_s", "v_raw_V": "voltage_v", "i_raw_A": "current_a",
                   "t_cell_degC": "temperature_c"}


def kit_clips(path, events):
    events = events.sort_values("timestamp_s").reset_index(drop=True)
    diagnostics = events.loc[events.cyc_condition.eq(2) & events.cyc_charged.eq(0)]
    if len(diagnostics) < 2 or diagnostics.cap_aged_est_Ah.isna().any() or (diagnostics.delta_q_Ah >= 0).any():
        raise ValueError(f"Invalid room-temperature discharge diagnostics in {path}")
    references = pd.DataFrame({"time_s": diagnostics.timestamp_s - KIT_LOG_EPOCH,
                               "capacity_ah": diagnostics.cap_aged_est_Ah})
    dtypes = {col: "int32" if col == "timestamp_s" else "float32" for col in KIT_LOG_COLUMNS}
    raw = pd.read_csv(path, sep=";", dtype=dtypes, usecols=list(KIT_LOG_COLUMNS)).rename(columns=KIT_LOG_COLUMNS)
    raw = raw.dropna(subset=["current_a", "voltage_v"])
    t = raw.time_s.to_numpy()
    if np.any(np.diff(t) <= 0):
        raise ValueError(f"Invalid ageing log timestamps in {path}")
    regular = events.cyc_condition.eq(1).to_numpy()
    transitions = np.diff(np.r_[False, regular, False].astype(int))
    groups = zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1) - 1)
    parts = []
    for first, last in groups:
        start_event = events.iloc[first]
        start = max(start_event.timestamp_s - start_event.cyc_duration_s,
                    events.iloc[first - 1].timestamp_s if first else 0)
        end = events.iloc[last].timestamp_s
        lo, hi = np.searchsorted(t, np.array([start, end]) - KIT_LOG_EPOCH, side="right")
        boundaries = np.r_[lo, lo + np.flatnonzero(np.diff(t[lo:hi]) > 300) + 1, hi]
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            if right - left < 2 or t[right - 1] - t[left] < 1800:
                continue
            frame = resample_block(raw.iloc[left:right], dt_s=10)
            frame["current_c"] = frame.current_a / 3.0
            frame["voltage_norm"] = (frame.voltage_v - 2.5) / (4.2 - 2.5)
            frame["block"] = 0
            frame["health"] = health_at(references, frame.time_s.to_numpy())
            parts.append(cut_clips(frame, clip_len=180))
    return tuple(np.concatenate(columns) for columns in zip(*parts))


def tum_clips(table):
    columns = ["block", "time_s", "current_c", "voltage_norm", "health"]
    frame = pd.read_parquet(table, columns=columns)
    return cut_clips(frame, clip_len=180)


def retain(cell, data, cap, kind):
    clips, health, times = data
    valid = np.isfinite(clips).all(axis=(1, 2)) & np.isfinite(health) & np.isfinite(times)
    if kind == "tum":
        # Exclude the documented brief commuter voltage logger fault.
        valid &= (clips[:, 1, :].min(axis=1) >= -0.1) & (clips[:, 1, :].max(axis=1) <= 1.1)
    order = np.flatnonzero(valid)
    order = order[np.argsort(times[order], kind="stable")]
    if np.any(np.diff(times[order]) < 1799):
        raise ValueError(f"Overlapping clips in {cell}")
    keep = order[spread_evenly(len(order), cap)]
    return ({"clips": clips[keep], "health": health[keep], "time_s": times[keep],
             "cell": np.full(len(keep), cell)},
            {"candidate_clips": len(clips), "rejected": int((~valid).sum()), "retained": len(keep)})


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(2**20), b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["kit", "tum"])
    parser.add_argument("--source", required=True, type=Path,
                        help="KIT result tar or TUM directory containing the two standardized parquet files")
    parser.add_argument("--logs", type=Path, help="Directory containing the four extracted KIT log CSVs")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cap", type=int, default=1500)
    parser.add_argument("--kit-cells", nargs="+", default=list(KIT_CELLS),
                        help="KIT WLTP cell IDs whose raw logs have been extracted")
    args = parser.parse_args()
    if args.cap < 1 or (args.kind == "kit" and args.logs is None):
        parser.error("Use a positive clip cap and supply --logs for KIT.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    parts, info = [], {}
    if args.kind == "tum":
        paths = sorted(args.source.glob("*.parquet"))
        if {p.stem for p in paths} != {"commuter", "highway"}:
            raise ValueError("Expected one commuter and one highway table")
        for path in paths:
            part, stat = retain(path.stem, tum_clips(path), args.cap, args.kind)
            parts.append(part)
            info[path.stem] = dict(stat, input_sha256=digest(path))
            print(path.stem, stat, flush=True)
    else:
        with tarfile.open(args.source) as source:
            member = next(m for m in source.getmembers() if m.name.endswith("/cell_eocv2.zip"))
            with ZipFile(BytesIO(source.extractfile(member).read())) as events:
                for cell in args.kit_cells:
                    path = args.logs / f"cell_log_age_2s_{cell}.csv"
                    eoc = pd.read_csv(events.open(f"cell_eocv2_{cell}.csv"), sep=";")
                    part, stat = retain(cell, kit_clips(path, eoc), args.cap, args.kind)
                    parts.append(part)
                    info[cell] = dict(stat, input_sha256=digest(path))
                    print(cell, stat, flush=True)
    output = args.output_dir / f"{args.kind}.npz"
    np.savez_compressed(output, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    provenance = {"source": str(args.source.resolve()), "logs": str(args.logs.resolve()) if args.logs else None,
                  "cap": args.cap, "cells": info, "output_sha256": digest(output)}
    if args.kind == "kit":
        provenance["metadata_tar_sha256"] = digest(args.source)
        provenance["selection"] = ("Positions 0, 12, 23, 35 among 36 sorted WLTP cell IDs."
                                   if tuple(args.kit_cells) == KIT_CELLS else list(args.kit_cells))
    output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
