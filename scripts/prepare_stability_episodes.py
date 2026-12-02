"""Extend the one-query fit with new training targets, keeping every original episode."""

import argparse
from pathlib import Path
import json
import shutil

import numpy as np
import pandas as pd

from battery_icl.clips import time_grid
from battery_icl.paths import PROCESSED_DIR
from expand_one_query_archives import digest, retain, tum_clips
from prepare_one_query import SHOTS, TRAIN_KINDS, make_episodes


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def append_clips(original, extra, repeated_cell=False):
    """Retain source row numbers and append only new physical clip midpoints."""
    mask = np.ones(len(extra["cell"]), dtype=bool)
    for cell in np.unique(extra["cell"]):
        previous = original["cell"] == cell
        if previous.any():
            if not repeated_cell:
                raise ValueError(f"Expected a new physical cell, got {cell}")
            current = extra["cell"] == cell
            mask[current] = ~np.isin(extra["time_s"][current], original["time_s"][previous])
    return {key: np.concatenate([original[key], extra[key][mask]]) for key in original}


def pick_quotas(candidates, old, target):
    """Prioritize the least represented cells while retaining the original endpoints."""
    counts = {cell: len(old[cell]) for cell in candidates}
    extra = dict.fromkeys(candidates, 0)
    remaining = target - sum(counts.values())
    if remaining < 0 or sum(map(len, candidates.values())) < remaining:
        raise ValueError(f"Requested {target} targets, with {counts=} and insufficient candidate counts")
    for _ in range(remaining):
        viable = [c for c in candidates if extra[c] < len(candidates[c])]
        cell = min(viable, key=lambda c: (counts[c] + extra[c], c))
        extra[cell] += 1
    return extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=PROCESSED_DIR / "one_query_final")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "one_query_stability")
    parser.add_argument("--extra-lyon", type=Path, required=True)
    parser.add_argument("--extra-kit", type=Path)
    parser.add_argument("--tum-parquet", type=Path, required=True,
                        help="Previously processed commuter training-cell parquet")
    parser.add_argument("--endpoints-per-kind", type=int, default=2200)
    args = parser.parse_args()
    if args.output.resolve() == args.old.resolve():
        raise ValueError("Choose a separate output directory to keep the original pack")
    args.output.mkdir(parents=True, exist_ok=True)
    sources = args.output / "sources"
    sources.mkdir(exist_ok=True)
    old_protocol = json.loads((args.old / "protocol.json").read_text(encoding="utf-8"))
    protocol = {**old_protocol, "archives": old_protocol["archives"].copy()}
    original = load(args.old / "episodes.npz")
    old_rows = pd.read_csv(args.old / "episodes.csv")
    old_cells = pd.read_csv(args.old / "cells.csv")
    additions, features, labels, inventory = [], [], [], []
    for kind in TRAIN_KINDS:
        source = Path(old_protocol["archives"][kind]["path"])
        if digest(source) != old_protocol["archives"][kind]["sha256"]:
            raise ValueError(f"The original {kind} archive has changed")
        clips = load(source)
        role_by_cell = old_cells.loc[old_cells.dataset == kind].set_index("cell").split.to_dict()
        extra_path = {"lyon": args.extra_lyon, "kit": args.extra_kit}.get(kind)
        if extra_path is not None:
            clips = append_clips(clips, load(extra_path))
        if kind == "tum":
            cell = args.tum_parquet.stem
            if role_by_cell.get(cell) != "train":
                raise ValueError("The TUM parquet must belong to an original training cell")
            extra, _ = retain(cell, tum_clips(args.tum_parquet), 4500, kind)
            clips = append_clips(clips, extra, repeated_cell=True)
        if kind == "tum" or extra_path is not None:
            out = sources / f"{kind}.npz"
            np.savez_compressed(out, **clips)
            protocol["archives"][kind] = {"path": str(out.resolve()), "sha256": digest(out)}
        signals, y, t, ids = (clips[k] for k in ("clips", "health", "time_s", "cell"))
        if not (np.isfinite(signals).all() and np.isfinite(t).all() and np.isfinite(y).all()):
            raise ValueError(f"Nonfinite clips for {kind}")
        if np.any((y <= 0) | (y > 1.001)):
            raise ValueError(f"Expected fractional reference SoH in {kind}")
        means = signals.reshape(-1, 2, 6, 30).mean(axis=-1).reshape(-1, 12)
        old_q = old_rows[(old_rows.dataset == kind) & (old_rows.split == "train") & (old_rows.shots == 1)]
        candidates, previous, all_rows = {}, {}, {}
        for cell in sorted(set(ids)):
            if role_by_cell.get(cell, "train") != "train":
                continue
            where = np.flatnonzero(ids == cell)
            where = where[np.argsort(t[where], kind="stable")]
            times = t[where]
            if np.any(np.diff(times) < 1799):
                raise ValueError(f"Overlapping measurements in {kind}/{cell}")
            has_support = np.searchsorted(times, times[0] + (times - times[0]) / 2, side="right") >= max(SHOTS)
            eligible = where[has_support]
            prev = old_q.loc[old_q.cell.eq(cell), "query_index"].to_numpy()
            if not np.isin(prev, eligible).all():
                raise ValueError("Original query no longer eligible")
            candidates[cell] = eligible[~np.isin(eligible, prev)]
            previous[cell], all_rows[cell] = prev, where
        counts = pick_quotas(candidates, previous, args.endpoints_per_kind)
        for cell, n in counts.items():
            if n:
                for query in time_grid(candidates[cell], t, n):
                    for x, health, record in make_episodes(kind, cell, "train", all_rows[cell], query, means, y, t):
                        features.append(x)
                        labels.append(health)
                        additions.append(record)
            inventory.append(dict(dataset=kind, cell=cell, split="train", available_clips=len(all_rows[cell]),
                                  eligible_endpoints=len(candidates[cell])+len(previous[cell]),
                                  selected_endpoints=n+len(previous[cell]), original_targets=len(previous[cell]),
                                  new_targets=n))
    add = pd.DataFrame(additions)
    all_rows = pd.concat([old_rows, add], ignore_index=True)
    if all_rows.duplicated(["dataset", "cell", "query_time_s", "shots"]).any():
        raise ValueError("A training endpoint was counted twice at one shot setting")
    if all_rows.groupby(["dataset", "cell"]).split.nunique().gt(1).any():
        raise ValueError("A physical cell crosses split roles")
    train_counts = all_rows.query("split == 'train'").groupby(["dataset", "shots"]).size()
    if len(train_counts) != len(TRAIN_KINDS) * len(SHOTS) or not train_counts.eq(args.endpoints_per_kind).all():
        raise ValueError("Unexpected imbalance across datasets or shot counts")
    numeric = {"features": np.stack(features), "support_health": np.stack(labels),
               "target": add.true_soh.to_numpy(dtype=np.float32),
               "shots": add.shots.to_numpy(), "query_index": add.query_index.to_numpy()}
    extra_rows = {**numeric, **{k: add[k].to_numpy(dtype=str) for k in ("split", "dataset", "cell")}}
    new = {key: np.concatenate([arr, extra_rows[key]]) for key, arr in original.items()}
    pending = args.output / "episodes.pending.npz"
    np.savez_compressed(pending, **new)
    with (args.output / "episodes.csv").open("wb") as output, (args.old / "episodes.csv").open("rb") as input_file:
        shutil.copyfileobj(input_file, output)
    add[old_rows.columns].to_csv(args.output / "episodes.csv", index=False, header=False, mode="a")
    unchanged = old_cells[old_cells.split.ne("train")].assign(
        original_targets=lambda frame: frame.selected_endpoints, new_targets=0)
    cells = pd.concat([pd.DataFrame(inventory), unchanged], ignore_index=True)
    cells.to_csv(args.output / "cells.csv", index=False)
    protocol.update(training_endpoints_per_kind=args.endpoints_per_kind,
                    original_pack_sha256=digest(args.old / "episodes.npz"), original_rows=len(original["shots"]),
                    original_archives=old_protocol["archives"], new_lyon_sha256=digest(args.extra_lyon),
                    new_kit_sha256=digest(args.extra_kit) if args.extra_kit else None,
                    tum_training_parquet_sha256=digest(args.tum_parquet),
                    expansion="Append only. Each added query is a new training endpoint. Assign the next query "
                    "to a least represented training cell with available targets, breaking ties by cell ID. "
                    "Within each cell select that many unused endpoints on an evenly spaced elapsed-time grid.")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    pending.replace(args.output / "episodes.npz")
    print(cells.groupby(["dataset", "split"]).agg(cells=("cell", "size"), targets=("selected_endpoints", "sum"),
                                                added=("new_targets", "sum")).to_string())


if __name__ == "__main__":
    main()
