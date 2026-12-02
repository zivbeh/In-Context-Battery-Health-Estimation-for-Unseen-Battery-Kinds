"""Expand the same-cell battery training data and preserve the previous matched queries."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from battery_icl.clips import cut_clips, time_grid
from battery_icl.paths import PROCESSED_DIR
from expand_one_query_archives import digest
from prepare_one_query import make_episodes, TRAIN_KINDS
from prepare_stability_episodes import append_clips, load, pick_quotas


SHOTS = (1, 2, 5, 10, 20)


def training_cell_clips(parquets, cells):
    """Read all eligible, nonoverlapping XJTU clips from the original training cells."""
    parts, hashes = [], {}
    for cell in sorted(cells):
        path = parquets / f"{cell}.parquet"
        signal, labels, times = cut_clips(pd.read_parquet(path), clip_len=180)
        parts.append(dict(clips=signal, health=labels, time_s=times, cell=np.repeat(cell, len(times))))
        hashes[cell] = digest(path)
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}, hashes


def build(args):
    old = load(args.previous / "episodes.npz")
    old_rows = pd.read_csv(args.previous / "episodes.csv")
    old_cells = pd.read_csv(args.previous / "cells.csv")
    original = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    if args.output.resolve() == args.previous.resolve():
        raise ValueError("Use a new destination")
    sources = args.output / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    protocol = dict(shots=SHOTS, training_kinds=TRAIN_KINDS, archives={}, xjtu_parquets={},
                    previous_pack_sha256=digest(args.previous / "episodes.npz"), previous_rows=len(old_rows),
                    extra_kit_sha256=digest(args.extra_kit), extra_lyon_sha256=digest(args.extra_lyon),
                    requested_targets_per_kind=args.targets,
                    selection="Retain all old episodes and their original support indices. For old endpoints, "
                    "select the added K conditions from exactly the same historical source-clip pool. When "
                    "an old training endpoint lacks 20 first-half supports it remains archived with its four "
                    "feasible K values. Add new endpoints evenly across each cell's available dates. Give new "
                    "targets to least represented cells first. All new endpoints support the five K values.")
    additions, features, support_health, inventory = [], [], [], []
    for name in (*TRAIN_KINDS, "nasa"):
        info = original["archives"][name]
        archive = Path(info["path"])
        if digest(archive) != info["sha256"]:
            raise ValueError(f"Original {name} archive changed")
        data = load(archive)
        prev_length = len(data["health"])
        # Before the previous expansion some TUM examples came from a sparser clip archive.
        # Appended source rows preserve row IDs; a length cutoff restores the historical pool.
        earlier = original["original_archives"][name]
        if earlier["sha256"] == info["sha256"]:
            orig_length = prev_length
        else:
            earlier_file = Path(earlier["path"])
            if digest(earlier_file) != earlier["sha256"]:
                raise ValueError(f"Earlier {name} source changed")
            with np.load(earlier_file, allow_pickle=False) as arr:
                orig_length = len(arr["cell"])
        old_roles = old_cells.loc[old_cells.dataset == name].set_index("cell").split.to_dict()
        if name in ("kit", "lyon"):
            data = append_clips(data, load(args.extra_kit if name == "kit" else args.extra_lyon))
        elif name == "xjtu":
            extra, hashes = training_cell_clips(args.xjtu_parquets, [c for c in old_roles if old_roles[c] == "train"])
            data = append_clips(data, extra, repeated_cell=True)
            protocol["xjtu_parquets"] = hashes
        if len(data["cell"]) != prev_length:
            archive = sources / f"{name}.npz"
            np.savez_compressed(archive, **data)
        protocol["archives"][name] = dict(path=str(archive.resolve()), sha256=digest(archive))
        signals, labels, times, ids = (data[k] for k in ("clips", "health", "time_s", "cell"))
        if not (np.isfinite(signals).all() and np.isfinite(labels).all() and np.isfinite(times).all()):
            raise ValueError(f"Nonfinite source in {name}")
        means = signals.reshape(-1, 2, 6, 30).mean(axis=-1).reshape(-1, 12)
        subset = old_rows[(old_rows.dataset == name) & (old_rows.shots == 1)]
        old_by_cell = {c:g for c,g in subset.groupby("cell")}
        all_rows, unused, previous, complete = {}, {}, {}, {}

        def add(cell, role, rows, q, shot_values):
            for f, h, row in make_episodes(name, cell, role, rows, q, means, labels, times,
                                           shots=shot_values, pad_shots=max(SHOTS)):
                features.append(f)
                support_health.append(h)
                additions.append(row)

        for cell in sorted(set(ids)):
            role = old_roles.get(cell, "train")
            rows = np.flatnonzero(ids == cell)
            rows = rows[np.argsort(times[rows], kind="stable")]
            t = times[rows]
            if np.any(np.diff(t) < 1799):
                raise ValueError(f"Overlapping clips in {name}/{cell}")
            all_rows[cell] = rows
            valid = rows[np.searchsorted(t, t[0] + (t-t[0])/2, side="right") >= max(SHOTS)]
            frame = old_by_cell.get(cell)
            old_q = [] if frame is None else frame.query_index.tolist()
            n_complete = 0
            if frame is not None:
                for record in frame.itertuples():
                    limit = orig_length if record.Index < original["original_rows"] else prev_length
                    pool = rows[rows < limit]
                    cutoff = times[pool[0]] + (times[record.query_index] - times[pool[0]])/2
                    early = pool[times[pool] <= cutoff]
                    if len(early) < 10 or int(early[-1]) != json.loads(record.support_indices)[0]:
                        raise ValueError(f"Changed original support for {name}/{cell}/{record.query_index}")
                    enough = len(early) >= max(SHOTS)
                    if not enough and role != "train":
                        raise ValueError(f"Previously held-out endpoint lacks 20 supports for {cell}")
                    add(cell, role, pool, record.query_index, (2,20) if enough else (2,))
                    n_complete += int(enough)
            if role == "train":
                previous[cell] = old_q
                unused[cell] = valid[~np.isin(valid, old_q)]
                complete[cell] = n_complete
            else:
                inventory.append(dict(dataset=name, cell=cell, split=role, available_clips=len(rows),
                                      previous_targets=len(old_q), new_targets=0, selected_endpoints=len(old_q),
                                      complete_five_k=len(old_q), excluded_incomplete=0))
        if previous:
            capacity = sum(map(len,previous.values())) + sum(map(len,unused.values()))
            count = min(args.targets,capacity)
            quotas = pick_quotas(unused, previous, count)
            for cell, add_count in quotas.items():
                for q in (time_grid(unused[cell], times, add_count) if add_count else []):
                    add(cell, "train", all_rows[cell], q, SHOTS)
                old_count=len(previous[cell])
                inventory.append(dict(dataset=name,cell=cell,split="train",available_clips=len(all_rows[cell]),
                                      previous_targets=old_count,new_targets=add_count,
                                      selected_endpoints=old_count+add_count,complete_five_k=complete[cell]+add_count,
                                      excluded_incomplete=old_count-complete[cell]))
            print(name, count, "targets from", len(quotas), "training cells", flush=True)

    add_frame = pd.DataFrame(additions)
    added = {k: add_frame[k].to_numpy(dtype=str) for k in ("split", "dataset", "cell")}
    added.update({k: add_frame[k].to_numpy(dtype=old[k].dtype) for k in ("shots", "query_index")})
    added["target"] = add_frame.true_soh.to_numpy(dtype=old["target"].dtype)
    added["features"] = np.stack(features)
    added["support_health"] = np.stack(support_health)
    extra_width = max(SHOTS) - old["support_health"].shape[1]
    old["features"] = np.pad(old["features"], ((0,0),(0,extra_width),(0,0)), constant_values=np.nan)
    old["support_health"] = np.pad(old["support_health"], ((0,0),(0,extra_width)), constant_values=np.nan)
    combined = {k: np.concatenate([v,added[k]]) for k,v in old.items()}
    grid = pd.concat([old_rows,add_frame]).groupby(["dataset","cell","query_index"]).shots.agg(tuple)
    if not all(tuple(sorted(ks)) in (SHOTS, SHOTS[:-1]) for ks in grid):
        raise ValueError("A physical target has a duplicate or unexpected K")
    frame = pd.DataFrame(inventory)
    frame.to_csv(args.output/"cells.csv",index=False)
    train = frame.query("split=='train'")
    counts = train.groupby("dataset")[["available_clips","previous_targets","new_targets","selected_endpoints",
                                       "complete_five_k","excluded_incomplete"]].sum()
    if counts.previous_targets.sum() != (old_rows["split"].eq("train") & old_rows.shots.eq(1)).sum():
        raise ValueError("Original training targets lost")
    protocol["training_counts"] = counts.to_dict(orient="index")
    protocol["selection"] += " The fit scheduler trains on complete five-K targets only."
    with (args.output/"episodes.csv").open("wb") as dest, (args.previous/"episodes.csv").open("rb") as src:
        shutil.copyfileobj(src,dest)
    add_frame[old_rows.columns].to_csv(args.output/"episodes.csv",mode="a",index=False,header=False)
    pending = args.output/"pending.npz"
    np.savez_compressed(pending, **combined)
    protocol["pack_sha256"] = digest(pending)
    (args.output/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")
    pending.replace(args.output/"episodes.npz")
    print(counts.to_string(),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=PROCESSED_DIR/"one_query_stability")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR/"one_query_five_seed")
    parser.add_argument("--extra-lyon", type=Path, required=True)
    parser.add_argument("--extra-kit", type=Path, required=True)
    parser.add_argument("--xjtu-parquets", type=Path, default=PROCESSED_DIR/"xjtu")
    parser.add_argument("--targets", type=int, default=5000)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
