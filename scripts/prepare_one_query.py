"""Build matched same-cell support/query episodes from existing 30-minute clip archives."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from battery_icl.clips import time_grid
from battery_icl.paths import PROCESSED_DIR, REPO_ROOT


TRAIN_KINDS = ("cmu", "kit", "lyon", "tum", "xjtu")
NEW_KIND = "nasa"
SHOTS = (1, 5, 10)


def default_archives():
    pilots = REPO_ROOT.parent / "output" / "original_training_xshot_inputs"
    paths = {}
    for name in (*TRAIN_KINDS, NEW_KIND):
        local = PROCESSED_DIR / "clips" / f"{name}.npz"
        paths[name] = local if local.exists() else pilots / name / f"{name}.npz"
    return paths


def assign_cells(kind, cells, seed):
    """Reserve whole cells without looking at labels or terminal health."""
    if kind == NEW_KIND:
        return {cell: "new_kind_test" for cell in cells}
    if len(cells) < 2:
        raise ValueError(f"{kind} needs at least two physical cells")
    kind_seed = int.from_bytes(kind.encode(), "little")
    order = np.random.default_rng([seed, kind_seed]).permutation(sorted(cells))
    n_test = max(1, round(0.2 * len(cells)))
    n_val = max(1, round(0.15 * len(cells))) if len(cells) >= 3 else 0
    roles = dict.fromkeys(order, "train")
    roles.update(dict.fromkeys(order[:n_test], "seen_test"))
    roles.update(dict.fromkeys(order[n_test:n_test + n_val], "validation"))
    return roles


def allocate_queries(capacities, count):
    """Give training cells near-equal quotas without repeating an endpoint."""
    if sum(capacities.values()) < count:
        raise ValueError(f"Requested {count} distinct endpoints from cells with {capacities}")
    allocations = dict.fromkeys(sorted(capacities), 0)
    while count:
        for cell in allocations:
            if allocations[cell] < capacities[cell]:
                allocations[cell] += 1
                count -= 1
                if not count:
                    break
    return allocations


def make_episodes(kind, cell, role, rows, query, features, health, times, *, shots=SHOTS, pad_shots=None):
    """Create the matched K-shot inputs, support histories and audit rows for one target."""
    cutoff = times[rows[0]] + (times[query] - times[rows[0]]) / 2
    early = rows[times[rows] <= cutoff]
    width = max(shots) if pad_shots is None else pad_shots
    for k in shots:
        support = time_grid(early, times, k)
        x = np.full((width + 1, 12), np.nan, dtype=np.float32)
        y = np.full(width, np.nan, dtype=np.float32)
        x[:k], x[k], y[:k] = features[support], features[query], health[support]
        record = dict(split=role, dataset=kind, cell=cell, shots=k, query_index=int(query),
                      query_time_s=times[query], true_soh=health[query], cutoff_time_s=cutoff,
                      support_indices=json.dumps(support.tolist()),
                      support_times_s=json.dumps(times[support].tolist()),
                      support_health=json.dumps(health[support].tolist()))
        yield x, y, record


def prepare(archives, output_dir, endpoints_per_kind, seed, *, test_only=False):
    records, inputs, labels, sources, cell_records = [], [], [], {}, []
    for kind, path in archives.items():
        with np.load(path, allow_pickle=False) as archive:
            clips, health, names, times = (archive[key] for key in ("clips", "health", "cell", "time_s"))
        if clips.shape != (len(health), 2, 180) or times.shape != health.shape or names.shape != health.shape:
            raise ValueError(f"Invalid clip archive shape in {path}")
        if not (np.isfinite(clips).all() and np.isfinite(health).all() and np.isfinite(times).all()):
            raise ValueError(f"Nonfinite measurements in {path}")
        if np.any((health <= 0) | (health > 1.001)):
            raise ValueError(f"Expected fractional reference health in {path}")
        features = clips.astype(np.float32, copy=False).reshape(-1, 2, 6, 30).mean(axis=-1).reshape(-1, 12)
        sources[kind] = {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        cells = np.unique(names)
        roles = dict.fromkeys(cells, "new_kind_test") if test_only else assign_cells(kind, cells, seed)
        cell_rows, eligible = {}, {}
        for cell in cells:
            rows = np.flatnonzero(names == cell)
            rows = rows[np.argsort(times[rows], kind="stable")]
            t = times[rows]
            if np.any(np.diff(t) < 1799):
                raise ValueError(f"Overlapping 30-minute clips or duplicate times: {kind}/{cell}")
            cutoff = t[0] + (t - t[0]) / 2
            available_supports = np.searchsorted(t, cutoff, side="right")
            cell_rows[cell] = rows
            eligible[cell] = rows[available_supports >= max(SHOTS)]
            if not len(eligible[cell]):
                raise ValueError(f"No endpoint permits {max(SHOTS)} supports: {kind}/{cell}")
        capacity = {c: len(eligible[c]) for c in cells if roles[c] == "train"}
        quotas = allocate_queries(capacity, endpoints_per_kind) if capacity else {}
        for cell in cells:
            role = roles[cell]
            endpoints = eligible[cell][-1:]
            if role == "train":
                endpoints = time_grid(eligible[cell], times, quotas[cell]) if quotas[cell] else eligible[cell][:0]
            rows = cell_rows[cell]
            cell_records.append(dict(dataset=kind, cell=cell, split=role, available_clips=len(rows),
                                     eligible_endpoints=len(eligible[cell]), selected_endpoints=len(endpoints)))
            for query in endpoints:
                for x, y, record in make_episodes(kind, cell, role, rows, query, features, health, times):
                    inputs.append(x)
                    labels.append(y)
                    records.append(record)
    frame = pd.DataFrame(records)
    cell_frame = pd.DataFrame(cell_records)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "episodes.csv", index=False)
    cell_frame.to_csv(output_dir / "cells.csv", index=False)
    arrays = {key: frame[key].to_numpy(dtype=str) for key in ("split", "dataset", "cell")}
    np.savez_compressed(output_dir / "episodes.npz", **arrays, features=np.stack(inputs),
                        support_health=np.stack(labels), target=frame.true_soh.to_numpy(dtype=np.float32),
                        shots=frame.shots.to_numpy(), query_index=frame.query_index.to_numpy())
    meta = {"archives": sources, "shots": SHOTS,
            "features": "Six consecutive five-minute means of C-rate followed by six of normalized voltage.",
            "selection": "Whole-cell split. One final query per evaluation cell. Training queries evenly "
                         "span each training cell's eligible dates. Earlier supports span the first half of "
                         "elapsed time from the first clip to that query. K=1 uses the most recent early clip."}
    if test_only:
        meta.update(test_kinds=list(archives), training_kinds=[], selection="All cells are scored at their last "
                    "eligible endpoint. Same-cell supports come from the first half of elapsed time. K=1 uses "
                    "the latest early clip. Larger K spans the early period on an equal-time grid.")
    else:
        meta.update(seed=seed, training_endpoints_per_kind=endpoints_per_kind, new_kind=NEW_KIND,
                    training_kinds=TRAIN_KINDS, validation="Kinds with only two cells contribute one training "
                    "cell and one seen-test cell.")
    (output_dir / "protocol.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(cell_frame.groupby(["dataset", "split"]).agg(cells=("cell", "size"),
                                                       endpoints=("selected_endpoints", "sum")).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR / "one_query")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--endpoints-per-kind", type=int, default=450)
    parser.add_argument("--archive", nargs=2, action="append", metavar=("KIND", "FILE"), default=[])
    args = parser.parse_args()
    archives = default_archives()
    for name, filename in args.archive:
        if name not in archives:
            parser.error(f"Unknown archive {name}")
        archives[name] = Path(filename)
    if args.endpoints_per_kind < 1:
        parser.error("endpoints-per-kind must be positive")
    prepare(archives, args.output_dir, args.endpoints_per_kind, args.seed)


if __name__ == "__main__":
    main()
