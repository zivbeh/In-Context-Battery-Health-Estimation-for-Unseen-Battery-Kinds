"""Create a fixed percentage subset of the complete five-shot training endpoints."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from battery_icl.clips import time_grid
from battery_icl.paths import PROCESSED_DIR
from expand_one_query_archives import digest


KEY = ["dataset", "cell", "query_index"]
SHOTS = (1, 2, 5, 10, 20)
KINDS = {"cmu", "kit", "lyon", "tum", "xjtu"}


def select_endpoints(frame, percent=10):
    if not isinstance(percent, int) or not 1 <= percent <= 100:
        raise ValueError("percent must be an integer from 1 through 100")
    training = frame[frame.split == "train"]
    grouped = training.groupby(KEY, sort=True)
    if grouped.query_time_s.nunique().ne(1).any():
        raise ValueError("A training endpoint has inconsistent query times")
    shot_sets = grouped.shots.agg(lambda v: tuple(sorted(v)))
    if not shot_sets.isin([SHOTS, SHOTS[:-1]]).all():
        raise ValueError("A training endpoint has a duplicate or unexpected shot count")
    complete = shot_sets.map(lambda values: values == SHOTS)
    eligible = grouped.query_time_s.first()[complete].reset_index()
    if set(eligible.dataset) != KINDS:
        raise ValueError("Expected five training datasets")
    selected, by_kind, by_cell = [], {}, []
    for name, group in eligible.groupby("dataset", sort=True):
        counts = group.groupby("cell", sort=True).size()
        total = len(group)
        target = (total * percent + 50) // 100
        base = (counts * target) // total
        remainders = ((counts * target) % total).sort_values(ascending=False, kind="stable")
        quota = base.copy()
        quota.loc[remainders.index[:target - int(base.sum())]] += 1
        if quota.min() < 1:
            raise ValueError("Proportional allocation would exclude a training cell")
        by_kind[name] = dict(complete_endpoints=total, selected_endpoints=target)
        for cell, available in group.groupby("cell", sort=True):
            available = available.sort_values(["query_time_s", "query_index"], kind="stable")
            times = available.query_time_s.to_numpy()
            n = int(quota[cell])
            rows = time_grid(np.arange(len(times)), times, n)
            selected.extend(available.iloc[rows][KEY].itertuples(index=False, name=None))
            by_cell.append(dict(dataset=name, cell=cell, complete_endpoints=len(available),
                                selected_endpoints=n))
    return pd.MultiIndex.from_tuples(selected, names=KEY), shot_sets.index[complete], by_kind, by_cell


def clip_coverage(frame):
    counts = {}
    for dataset, rows in frame.groupby("dataset", sort=True):
        targets = set(zip(rows.cell, rows.query_index))
        supports = set()
        for cell, indices in rows[["cell", "support_indices"]].itertuples(index=False, name=None):
            supports.update((cell, index) for index in json.loads(indices))
        counts[dataset] = dict(targets=len(targets), supports=len(supports),
                               target_or_support=len(targets | supports))
    totals = {key: sum(record[key] for record in counts.values())
              for key in ("targets", "supports", "target_or_support")}
    return dict(**totals, by_dataset=counts)


def build(source, output, percent=10):
    if source.resolve() == output.resolve():
        raise ValueError("Source and subset folders must differ")
    csv_path, npz_path = source / "episodes.csv", source / "episodes.npz"
    columns = ["split", *KEY, "shots", "query_time_s", "support_indices"]
    frame = pd.read_csv(csv_path, usecols=columns, dtype={"cell": str})
    if frame.groupby(["dataset", "cell"]).split.nunique().ne(1).any():
        raise ValueError("A physical cell occurs in multiple splits")
    chosen, complete, by_kind, by_cell = select_endpoints(frame, percent)
    nontrain = frame.split.ne("train").to_numpy()
    keys = pd.MultiIndex.from_frame(frame[KEY])
    keep = nontrain | keys.isin(chosen)
    if np.sum(keep & ~nontrain) != len(chosen) * len(SHOTS):
        raise ValueError("Selected targets did not retain exactly five variants")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        with np.load(npz_path, allow_pickle=False) as full:
            for field in ["split", *KEY, "shots"]:
                if not np.array_equal(full[field], frame[field].to_numpy()):
                    raise ValueError(f"Source CSV and NPZ differ in {field}")
            arrays = {field: full[field][keep] for field in full.files}
            np.savez_compressed(stage / "episodes.npz", **arrays)
            with np.load(stage / "episodes.npz", allow_pickle=False) as sub:
                for field in full.files:
                    expected = full[field][nontrain]
                    actual = sub[field][nontrain[keep]]
                    if expected.dtype != actual.dtype or expected.shape != actual.shape or expected.tobytes() != actual.tobytes():
                        raise ValueError(f"Held-out NPZ values changed in {field}")
        with csv_path.open("rb") as src, (stage / "episodes.csv").open("wb") as dest:
            dest.write(src.readline())
            for line, retain in zip(src, keep, strict=True):
                if retain:
                    dest.write(line)
        manifest = dict(
            source_sha256=digest(npz_path), source_csv_sha256=digest(csv_path),
            subset_sha256=digest(stage / "episodes.npz"), subset_csv_sha256=digest(stage / "episodes.csv"),
            shots=SHOTS, complete_training_endpoints=sum(v["complete_endpoints"] for v in by_kind.values()),
            selected_training_endpoints=len(chosen), training_rows=int((~nontrain & keep).sum()),
            preserved_nontrain_rows=frame.loc[nontrain,"split"].value_counts().to_dict(),
            training_datasets=by_kind, training_cells=by_cell,
            training_clip_coverage=dict(
                definition="Distinct (dataset, cell, archive index) over all five K conditions "
                           "of complete training endpoints. A clip may be both a support and a target.",
                parent_complete=clip_coverage(frame[~nontrain & keys.isin(complete)]),
                subset=clip_coverage(frame[~nontrain & keep])),
            algorithm=f"Within each training dataset round {percent}% of complete five-K endpoints half up. "
                      "Allocate endpoint quotas proportional to each cell's complete endpoint count "
                      "by largest remainder (cell ID ascending breaks ties). Within each cell "
                      "match evenly spaced elapsed times to distinct chronological query endpoints, "
                      "including both limits when the quota exceeds one. Earliest match breaks ties "
                      "and the final clip is used for a one-endpoint quota. Select without reading labels. "
                      "Retain all five variants, all nontraining rows, and original row order. "
                      "Use the identical pack for every seed.")
        if percent != 10:
            # Keep the published 10% manifest reproducible byte for byte.
            ten_percent = select_endpoints(frame, 10)[0]
            shared = chosen.intersection(ten_percent)
            manifest.update(target_percent=percent, overlap_with_10pct=dict(
                shared_training_endpoints=len(shared), ten_percent_endpoints=len(ten_percent),
                by_dataset=shared.get_level_values("dataset").value_counts().sort_index().to_dict()))
        if percent == 50:
            quarter = select_endpoints(frame, 25)[0]
            shared = chosen.intersection(quarter)
            manifest["overlap_with_25pct"] = dict(
                shared_training_endpoints=len(shared), twenty_five_percent_endpoints=len(quarter),
                by_dataset=shared.get_level_values("dataset").value_counts().sort_index().to_dict())
        (stage / "subset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for file in ("episodes.csv", "episodes.npz", "subset_manifest.json"):
            (stage / file).replace(output / file)
    print(f"{output}: {len(chosen)} training endpoints in {len(by_cell)} cells", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PROCESSED_DIR / "one_query_five_seed")
    parser.add_argument("--percent", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or (PROCESSED_DIR / f"one_query_five_seed_{args.percent}pct")
    build(args.source, output, args.percent)
