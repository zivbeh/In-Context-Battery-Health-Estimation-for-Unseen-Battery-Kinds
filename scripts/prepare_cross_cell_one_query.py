"""Pair the existing 75% K=20 queries with labeled clips from a different cell."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from battery_icl.clips import time_grid
from battery_icl.paths import PROCESSED_DIR, RESULTS_DIR
from expand_one_query_archives import digest
from prepare_dense_one_query import save_pack


K = 20
SEED = 20261203
N_DRAWS = 3
CALIBRATION_CELL = ("tum", "highway")
EXPECTED = {"train": (46, 28132), "validation": (6, 2836),
            "seen_test": (8, 3515), "new_kind_test": (156, 52732)}


def rng_for(seed, *parts):
    """Derive independent reproducible streams from identifiers alone."""
    key = json.dumps([seed, *parts], ensure_ascii=True).encode("utf8")
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], "big"))


def assign_folds(kind, cells, seed):
    shuffled = rng_for(seed, "fold", kind).permutation(sorted(cells))
    return {str(cell): i % 3 for i, cell in enumerate(shuffled)}


def donor_assignments(kind, cell, split, n, training, folds, seed):
    """Return an n x draws matrix of IDs, without observing query measurements or ages."""
    if split == "new_kind_test":
        pool = [donor for donor in folds if folds[donor] != folds[cell]]
    else:
        pool = [donor for donor in training if donor != cell]
    count = N_DRAWS if split in ("seen_test", "new_kind_test") else 1
    if len(pool) < count or cell in pool:
        raise ValueError(f"No valid pool of {count} distinct donors for {kind}/{cell}")
    rng = rng_for(seed, "donor", kind, cell, split)
    shuffled = rng.permutation(sorted(pool))
    if split == "train":
        # Each donor appears equally often (within one); independently shuffle clip positions.
        return rng.permutation(np.resize(shuffled, n))[:, None]
    return np.tile(shuffled[:count], (n, 1))


def load_queries(path, checksum):
    if digest(path) != checksum:
        raise ValueError(f"Reference pack changed: {path}")
    with np.load(path, allow_pickle=False) as a:
        rows = np.flatnonzero(a["shots"] == K)
        q = {name: a[name][rows] for name in
             ("dataset", "cell", "split", "shots", "query_index", "target", "query_time_s", "is_final")}
        q["query_features"] = a["features"][rows, K]
    if pd.DataFrame({name: q[name] for name in ("dataset", "query_index")}).duplicated().any():
        raise ValueError("Expected one matched reference row per dataset and query index")
    return q


def load_source(kind, source, processed):
    path = Path(source["path"])
    if not path.is_file():
        candidates = list(processed.rglob(f"{kind}.npz"))
        path = next((p for p in candidates if digest(p) == source["sha256"]), path)
    if digest(path) != source["sha256"]:
        raise ValueError(f"Source archive changed: {kind}")
    with np.load(path, allow_pickle=False) as a:
        ids, t, y = a["cell"], a["time_s"], a["health"]
        x = a["clips"].astype(np.float32, copy=False).reshape(-1, 2, 6, 30).mean(-1).reshape(-1, 12)
    return ids, t, y, x


def build_pack(name, reference, manifest, inventory, processed, output, seed, assignments, libraries):
    q = load_queries(reference / f"{name}.npz", manifest["packs"][name]["sha256"])
    parts = []
    for kind in pd.unique(q["dataset"]):
        by_kind = inventory.loc[inventory.dataset == kind]
        train = set(by_kind.loc[by_kind.split == "train", "cell"])
        if kind == CALIBRATION_CELL[0]:
            train.add(CALIBRATION_CELL[1])
        external_cells = set(by_kind.loc[by_kind.pack == "external", "cell"])
        folds = assign_folds(kind, external_cells, seed)
        ids, t, y, x = load_source(kind, manifest["sources"][kind], processed)
        bank = {}
        for donor in sorted(train | external_cells):
            indices = np.flatnonzero(ids == donor)
            ordered = indices[np.argsort(t[indices], kind="stable")]
            support = time_grid(ordered, t, K)
            if len(np.unique(support)) != K or np.any(np.diff(t[support]) <= 0):
                raise ValueError(f"Invalid donor chronology for {kind}/{donor}")
            bank[donor] = support.astype(np.int32)
            libraries[(kind, donor)] = dict(dataset=kind, cell=donor,
                donor_role="calibration_only" if (kind, donor) == CALIBRATION_CELL else
                           "external" if donor in folds else "train",
                fold=folds.get(donor, -1), available_clips=len(ordered),
                support_indices=",".join(map(str, support)))
        kind_rows = np.flatnonzero(q["dataset"] == kind)
        for cell in pd.unique(q["cell"][kind_rows]):
            if (kind, cell) == CALIBRATION_CELL:
                continue
            rows = kind_rows[q["cell"][kind_rows] == cell]
            query = q["query_index"][rows]
            role = str(q["split"][rows[0]])
            census = by_kind.loc[by_kind.cell == cell].iloc[0]
            if role != census.split or len(rows) != census.selected_queries or census.pack != name:
                raise ValueError(f"Incorrect reference cohort for {kind}/{cell}")
            np.testing.assert_array_equal(ids[query], np.repeat(cell, len(rows)))
            np.testing.assert_array_equal(t[query], q["query_time_s"][rows])
            np.testing.assert_array_equal(y[query], q["target"][rows])
            np.testing.assert_array_equal(x[query], q["query_features"][rows])
            choices = donor_assignments(kind, cell, role, len(rows), train, folds, seed)
            for draw, donors in enumerate(choices.T):
                support = np.empty((len(rows), K), np.int32)
                for donor in np.unique(donors):
                    is_donor = donors == donor
                    support[is_donor] = bank[donor]
                    assignments.append(dict(dataset=kind, cell=cell, split=role,
                        target_fold=folds.get(cell, -1), donor_draw=draw, donor_cell=donor,
                        donor_fold=folds.get(donor, -1), n_queries=int(is_donor.sum())))
                if np.any(donors == cell) or not (ids[support] == donors[:, None]).all():
                    raise ValueError(f"Support from wrong physical cell for {kind}/{cell}")
                features = np.concatenate([x[support], x[query, None]], axis=1)
                p = {key: arr[rows] for key, arr in q.items() if key != "query_features"}
                p.update(features=features, support_indices=support, support_health=y[support],
                         donor_cell=donors, donor_draw=np.full(len(rows), draw, np.uint8),
                         target_fold=np.full(len(rows), folds.get(cell, -1), np.int8))
                parts.append(p)
    info = save_pack(output, name, parts)
    print(f"Ready {name}.npz: {info}", flush=True)
    return info


def audit(assignments):
    a = pd.DataFrame(assignments)
    def physical_cells(frame):
        return set(zip(frame.dataset, frame.cell))

    train = a[a.split == "train"]
    training_cells = physical_cells(train)
    exposed = training_cells | set(zip(train.dataset, train.donor_cell))
    if exposed - training_cells != {CALIBRATION_CELL} or exposed & physical_cells(a[a.split != "train"]):
        raise ValueError("Invalid overlap between development and evaluation cells")
    same_kind = a[a.split.isin(["validation", "seen_test"])]
    if not set(zip(same_kind.dataset, same_kind.donor_cell)).issubset(training_cells):
        raise ValueError("Familiar evaluation used nontraining donors")
    external = a[a.split == "new_kind_test"]
    if set(external.dataset).intersection(a.loc[a.split != "new_kind_test", "dataset"]):
        raise ValueError("External dataset appeared in development or familiar evaluation")
    if (external.donor_fold == external.target_fold).any() or external.target_fold.min() < 0:
        raise ValueError("Target fold contributed external support")
    for _, cell in a[a.split.isin(["seen_test", "new_kind_test"])].groupby(["dataset", "cell"]):
        if len(cell) != N_DRAWS or cell.donor_cell.nunique() != N_DRAWS or cell.n_queries.nunique() != 1:
            raise ValueError("Test assignments require three distinct donors with identical query coverage")
    counts = {}
    for role, (n_cells, n_queries) in EXPECTED.items():
        subset = a[a.split == role]
        queries = int(subset.loc[subset.donor_draw == 0, "n_queries"].sum())
        observed_cells = len(physical_cells(subset))
        if observed_cells != n_cells or queries != n_queries:
            raise ValueError(f"{role}: expected {n_cells}/{n_queries}, got {observed_cells}/{queries}")
        counts[role] = dict(cells=n_cells, unique_queries=queries, rows=int(subset.n_queries.sum()))
    return counts


def build(processed, output, report, seed):
    reference = processed / "one_query_all_splits_75pct"
    manifest = json.loads((reference / "manifest.json").read_text(encoding="utf8"))
    if digest(reference / "cells.csv") != manifest["cells_sha256"] or manifest["percent"] != 75:
        raise ValueError("Expected verified 75% sampling inventory")
    inventory = pd.read_csv(reference / "cells.csv", dtype={"cell": str})
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    assignments, libraries, packs = [], {}, {}
    for name in ("episodes", "familiar", "external"):
        packs[name] = build_pack(name, reference, manifest, inventory, processed, output,
                                 seed, assignments, libraries)
    counts = audit(assignments)
    pd.DataFrame(assignments).to_csv(report / "donor_assignments.csv", index=False)
    pd.DataFrame(libraries.values()).to_csv(report / "donor_library.csv", index=False)
    protocol = dict(seed=seed, k=K, test_draws=N_DRAWS, counts=counts, packs=packs,
        reference_packs={n: manifest["packs"][n] for n in packs},
        source_sha256={k: v["sha256"] for k, v in manifest["sources"].items()},
        cells_sha256=manifest["cells_sha256"],
        query_selection="Use identical 75% K=20 query indices and features; exclude every TUM highway query.",
        calibration_exception="TUM highway is exclusively a development donor for commuter training. Its 1097 former familiar-test queries are removed for all methods.",
        training_donors="Different same-dataset training cell; randomly permute a balanced list of donors over each cell's query rows. No query time, signal or label used in assignment.",
        validation_donors="One fixed same-dataset training donor per validation cell.",
        familiar_donors="Three distinct same-dataset training donors per target cell, fixed across all its queries.",
        external_donors="Independently shuffle sorted K=20-eligible physical cell IDs per dataset and assign three folds round robin. Select three distinct archival donors outside each target's entire fold, fixed across its queries. No external data enters model fitting or epoch selection.",
        donor_clips="For each archived donor, choose 20 distinct chronological clips nearest a uniform grid of elapsed time spanning the full available donor archive, including endpoints.",
        feature_channels=manifest["features"],
        inventory_sha256={f: digest(report / f) for f in ("donor_assignments.csv", "donor_library.csv")})
    (report / "donor_pack_manifest.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf8")
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "one_query_cross_cell_75pct")
    parser.add_argument("--report", type=Path, default=RESULTS_DIR / "one_query_cross_cell_75pct")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    build(args.processed, args.output, args.report, args.seed)
