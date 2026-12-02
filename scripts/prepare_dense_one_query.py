"""Build a fixed percentage of every cell's eligible queries for all four split roles."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from battery_icl.clips import time_grid
from battery_icl.paths import PROCESSED_DIR
from expand_one_query_archives import digest
from prepare_five_seed_external import SHOTS


def support_positions(t, counts, k):
    """Vectorized equivalent of time_grid on each query's first counts[i] clips."""
    if k == 1:
        return (counts - 1)[:, None]
    grid = np.linspace(t[0], t[counts - 1], k)
    chosen = np.empty((len(counts), k), dtype=np.int64)
    lower = np.zeros(len(counts), dtype=np.int64)
    for j, target in enumerate(grid):
        upper = counts - k + j
        right = np.clip(np.searchsorted(t, target, side="left"), lower, upper)
        left = np.maximum(lower, right - 1)
        selected = np.where(np.abs(t[left] - target) <= np.abs(t[right] - target), left, right)
        chosen[:, j] = selected
        lower = selected + 1
    if np.any(np.diff(chosen, axis=1) <= 0) or np.any(chosen >= counts[:, None]):
        raise ValueError("Support clips must be distinct, chronological and in the early half")
    return chosen


def cell_pack(kind, cell, role, rows, times, features, health, percent):
    t = times[rows]
    if np.any(np.diff(t) < 1799):
        raise ValueError(f"Overlapping clips in {kind}/{cell}")
    cutoffs = t[0] + (t - t[0]) / 2
    counts = np.minimum(np.searchsorted(t, cutoffs, side="right"), np.arange(len(t)))
    matched = counts[-1] >= max(SHOTS)
    available_k = tuple(k for k in SHOTS if k <= counts[-1])
    if not matched and role != "new_kind_test":
        raise ValueError(f"Development cell {kind}/{cell} lacks the matched shot conditions")
    if not available_k:
        raise ValueError(f"No earlier support clip in {kind}/{cell}")
    k_max = max(available_k)
    eligible = np.flatnonzero(counts >= k_max)
    size = (percent * len(eligible) + 50) // 100
    if not size:
        raise ValueError(f"No query selected for {kind}/{cell} at {percent}%")
    positions = time_grid(eligible, t, size)
    query = rows[positions]
    n = size * len(available_k)
    pack = {"dataset": np.repeat(str(kind), n), "cell": np.repeat(str(cell), n),
            "split": np.repeat(str(role), n), "shots": np.tile(np.asarray(available_k, dtype=np.uint8), size),
            "query_index": np.repeat(query.astype(np.int32), len(available_k)),
            "features": np.full((n, max(SHOTS) + 1, 12), np.nan, np.float32),
            "support_health": np.full((n, max(SHOTS)), np.nan, np.float32),
            "support_indices": np.full((n, max(SHOTS)), -1, np.int32),
            "target": np.repeat(health[query], len(available_k)).astype(np.float32),
            "query_time_s": np.repeat(t[positions], len(available_k)),
            "is_final": np.repeat(positions == len(t) - 1, len(available_k))}
    for offset, k in enumerate(available_k):
        local = support_positions(t, counts[positions], k)
        if np.any(t[local] > cutoffs[positions, None]) or np.any(local >= positions[:, None]):
            raise ValueError(f"Nonhistorical support in {kind}/{cell}")
        for idx in np.unique(np.linspace(0, size - 1, min(5, size), dtype=int)):
            expected = time_grid(rows[:counts[positions[idx]]], times, k)
            np.testing.assert_array_equal(rows[local[idx]], expected)
        support = rows[local]
        step = slice(offset, None, len(available_k))
        pack["features"][step, :k] = features[support]
        pack["features"][step, k] = features[query]
        pack["support_health"][step, :k] = health[support]
        pack["support_indices"][step, :k] = support
    name = {"train": "episodes", "validation": "episodes", "seen_test": "familiar",
            "new_kind_test": "external" if matched else "external_limited"}[role]
    inventory = dict(dataset=kind, cell=cell, split=role, pack=name, shots=",".join(map(str, available_k)),
                     available_clips=len(t), eligible_queries=len(eligible), selected_queries=size,
                     eligible_at_20=int(np.count_nonzero(counts >= max(SHOTS))), latest_support_count=int(counts[-1]))
    return pack, inventory


def save_pack(output, name, parts):
    arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    with NamedTemporaryFile(dir=output, suffix=".npz", delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        np.savez_compressed(stage, **arrays)
        stage.replace(output / f"{name}.npz")
    finally:
        stage.unlink(missing_ok=True)
    return dict(rows=len(arrays["target"]), sha256=digest(output / f"{name}.npz"))


def build(processed, output, percent):
    if not 1 <= percent <= 100:
        raise ValueError("Percentage must be in [1,100]")
    output.mkdir(parents=True, exist_ok=True)
    development = processed / "one_query_five_seed"
    previous = json.loads((development / "protocol.json").read_text())
    inventory = pd.read_csv(development / "cells.csv", dtype={"cell": str})
    external = processed / "five_seed_external"
    external_protocol = json.loads((external / "protocol.json").read_text())
    external_inventory = pd.read_csv(external / "cells.csv", dtype={"cell": str})
    # NASA was also present in the previous development pack as test-only. Source its rows once.
    train_kinds = previous["training_kinds"]
    roles = inventory.loc[inventory.dataset.isin(train_kinds), ["dataset", "cell", "split"]]
    roles = pd.concat([roles, external_inventory[["dataset", "cell"]].assign(split="new_kind_test")])
    if roles.duplicated(["dataset", "cell"]).any():
        raise ValueError("Each physical cell must occur exactly once across all split roles")
    role_by_cell = roles.set_index(["dataset", "cell"]).split
    sources = {kind: (Path(previous["archives"][kind]["path"]), previous["archives"][kind]["sha256"])
               for kind in train_kinds}
    for kind, sha in external_protocol["sha256"].items():
        path = processed / "five_seed_sources" / "rwth" / "rwth.npz" if kind == "rwth" else processed / "clips" / f"{kind}.npz"
        sources[kind] = path, sha
    cells, packs = [], {}
    for names, files in [(train_kinds, ("episodes", "familiar")),
                         (list(external_protocol["sha256"]), ("external", "external_limited"))]:
        parts = {file: [] for file in files}
        for kind in names:
            path, sha = sources[kind]
            if digest(path) != sha:
                raise ValueError(f"Clip archive changed for {kind}")
            with np.load(path, allow_pickle=False) as archive:
                signals, health, ids, t = (archive[k] for k in ("clips", "health", "cell", "time_s"))
            if signals.shape != (len(ids), 2, 180) or not all(np.isfinite(v).all() for v in (signals, t, health)):
                raise ValueError(f"Invalid source measurements for {kind}")
            features = signals.astype(np.float32, copy=False).reshape(-1, 2, 6, 30).mean(axis=-1).reshape(-1, 12)
            del signals
            if set(np.unique(ids)) != set(role_by_cell.loc[kind].index):
                raise ValueError(f"Archive cells differ from the original split for {kind}")
            for cell in sorted(np.unique(ids)):
                indices = np.flatnonzero(ids == cell)
                indices = indices[np.argsort(t[indices], kind="stable")]
                part, census = cell_pack(kind, cell, role_by_cell.loc[kind, cell], indices, t, features, health, percent)
                parts[census["pack"]].append(part)
                cells.append(census)
        for name in files:
            if parts[name]:
                packs[name] = save_pack(output, name, parts.pop(name))
                print(f"Ready {name}.npz ({packs[name]['rows']:,} rows)", flush=True)
    frame = pd.DataFrame(cells)
    frame.to_csv(output / "cells.csv", index=False)
    manifest = dict(percent=percent, shots=list(SHOTS), packs=packs,
                    selection="Round each cell's eligible query count half up and choose distinct clips nearest an evenly spaced time grid over its eligible span. Queries must have 20 distinct historical clips in the first half of elapsed time from the first clip to the query. Two RWTH cells lacking a 20-clip history are scored separately at feasible K. Earlier clips may provide retrospective measured labels, never model predictions.",
                    features="Six successive 5-minute means of current and six of voltage from each 30-minute clip.",
                    development_cell_inventory_sha256=digest(development / "cells.csv"),
                    external_cell_inventory_sha256=digest(external / "cells.csv"), cells_sha256=digest(output / "cells.csv"),
                    sources={kind: dict(path=str(path.resolve()), sha256=sha) for kind,(path,sha) in sources.items()})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(frame.groupby(["pack", "split"]).agg(cells=("cell", "size"), eligible=("eligible_queries", "sum"),
                                               selected=("selected_queries", "sum")).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "one_query_all_splits_75pct")
    parser.add_argument("--percent", type=int, default=75)
    args = parser.parse_args()
    build(args.processed, args.output, args.percent)
