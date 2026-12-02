"""Check support-label availability for a five-seed training subset (CPU only).

Run after building the subset. Supply the KIT result tar and the extracted TUM
raw directory. The remaining source paths follow the project's data layout.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat

from battery_icl.datasets import cmu, tum, xjtu
from battery_icl.datasets.common import discharged_ah
from battery_icl.paths import RAW_DIR, PROCESSED_DIR, REPO_ROOT, RESULTS_DIR
from expand_one_query_archives import digest, KIT_LOG_EPOCH
from prepare_five_seed_subset import KEY, select_endpoints

ROW_KEY = ["split", "dataset", "cell", "query_index", "shots"]
SHOT_COUNTS = {1, 2, 5, 10, 20}


def verify_subset(full, subset, full_dir, subset_dir, percent=10):
    """Check all selected metadata and NPZ inputs against the original episodes."""
    parent_keys = pd.MultiIndex.from_frame(full[ROW_KEY])
    keys = pd.MultiIndex.from_frame(subset[ROW_KEY])
    positions = parent_keys.get_indexer(keys)
    if not keys.is_unique or (positions < 0).any():
        raise ValueError("Subset contains an unknown or repeated episode")
    pd.testing.assert_frame_equal(subset[full.columns], full.iloc[positions].reset_index(drop=True))
    if subset.split.ne("train").sum() != full.split.ne("train").sum():
        raise ValueError("A validation or test row was dropped")
    expected = select_endpoints(full, percent=percent)[0]
    selected = pd.MultiIndex.from_frame(subset.loc[subset.split.eq("train"), KEY].drop_duplicates())
    if set(selected) != set(expected):
        raise ValueError("The selected targets differ from the per-cell time grid")
    grid = subset[subset.split == "train"].groupby(ROW_KEY[:-1]).shots.agg(set)
    if not all(ks == SHOT_COUNTS for ks in grid):
        raise ValueError("A selected training endpoint lacks a shot count")
    with np.load(full_dir / "episodes.npz") as old, np.load(subset_dir / "episodes.npz") as new:
        if set(old.files) != set(new.files):
            raise ValueError("Parent and subset archive fields differ")
        for name in old.files:
            np.testing.assert_array_equal(old[name][positions], new[name])


def cmu_diagnostics(raw, cell):
    data = pd.read_csv(raw / "cmu" / f"{cell}.csv", usecols=["time_s", "I_mA"])
    data["current_a"] = data.I_mA / 1000
    return [(start, capacity, end) for start, end, capacity in cmu.capacity_tests(data)]


def kit_diagnostics(archive, cells):
    result = {}
    with tarfile.open(archive) as source:
        member = next(m for m in source.getmembers() if m.name.endswith("/cell_eocv2.zip"))
        with ZipFile(BytesIO(source.extractfile(member).read())) as nested:
            for cell in cells:
                with nested.open(f"cell_eocv2_{cell}.csv") as stream:
                    data = pd.read_csv(stream, sep=";")
                ref = data[data.cyc_condition.eq(2) & data.cyc_charged.eq(0)]
                times = ref.timestamp_s - KIT_LOG_EPOCH
                result[cell] = list(zip(times, ref.cap_aged_est_Ah, times, strict=True))
    return result


def lyon_diagnostics(provenance):
    result = {}
    for path in provenance:
        source = json.loads(path.read_text())
        for cell in source.get("cells", []) + source.get("added", []):
            if not isinstance(cell, dict) or "references" not in cell:
                continue
            origin = cell["reference_origin_excel_days"]
            refs = []
            for diagnostic in cell["references"]:
                time = (diagnostic["days"] - origin) * 86400
                refs.append((time, diagnostic["capacity_ah"], time))
            if cell["cell"] in result and result[cell["cell"]] != refs:
                raise ValueError(f"Conflicting diagnostic records for {cell['cell']}")
            result[cell["cell"]] = refs
    return result


def tum_diagnostics(raw, cell):
    files = [(tum._start_of_test(p), p) for p in (raw / tum.FOLDERS[cell]).glob("*.txt")]
    start = min(time for time, _ in files)
    refs = []
    for time, path in sorted(files):
        if "_CU_" not in path.name or "pOCV" in path.name:
            continue
        time_column = tum._header(path)[-1].split("\t")[0]
        measurements = tum._read(path, [time_column, "cap_dis_measure"])
        measured = measurements[measurements.cap_dis_measure.ne(0)]
        if measured.empty:
            continue
        capacity = measured.cap_dis_measure.iloc[-1]
        elapsed = measured.loc[measured.cap_dis_measure.eq(capacity), time_column].iloc[0]
        seconds = 3600 if time_column == "~Time[h]" else 1
        offset = (time - start).total_seconds()
        refs.append((offset, abs(capacity) / 3600, offset + elapsed * seconds))
    return refs


def xjtu_diagnostics(raw, cell):
    path = raw / "xjtu" / xjtu.BATCH_DIR / f"{cell}.mat"
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    cycles = np.atleast_1d(mat["data"])
    start = xjtu._start_time(cycles[0])
    refs = []
    for cycle in cycles:
        if "test capacity" not in str(cycle.description):
            continue
        current = np.minimum(np.atleast_1d(cycle.current_A).astype(float), 0)
        time = (xjtu._start_time(cycle) - start).total_seconds() + np.arange(len(current))
        last_interval = min(len(time) - 1, np.flatnonzero(current)[-1] + 1)
        refs.append((time[0], discharged_ah(time, current), time[last_interval]))
    return refs


def check_endpoints(rows, diagnostics):
    # The TUM commuter files include an exact duplicate diagnostic.
    refs = np.unique(np.asarray(diagnostics, dtype=float), axis=0)
    times, capacity, available = refs.T
    if len(times) < 2 or np.any(np.diff(times) <= 0) or not np.isfinite(refs).all():
        raise ValueError(f"Invalid diagnostic series for {rows.cell.iloc[0]}")
    support = np.stack(rows.support_times_s.map(json.loads))
    observed = np.stack(rows.support_health.map(json.loads))
    health = capacity / capacity.max()
    np.testing.assert_allclose(np.interp(support, times, health, left=np.nan, right=np.nan),
                               observed, rtol=0, atol=3e-6)
    np.testing.assert_allclose(np.interp(rows.query_time_s, times, health, left=np.nan, right=np.nan),
                               rows.true_soh, rtol=0, atol=3e-6)
    deadline = rows.query_time_s.to_numpy() + 900
    interpolation = np.any(available[np.searchsorted(times, support)] > deadline[:, None], axis=1)
    peak = available[capacity == capacity.max()].min() > deadline
    return rows[ROW_KEY[:-1]].assign(interpolation=interpolation, peak=peak, either=interpolation | peak)


def counts(rows):
    return {"endpoints": len(rows), **{key: int(rows[key].sum()) for key in ("interpolation", "peak", "either")}}


def scheduled_k20_exposure(subset, selected, plan_path, subset_hash):
    """Replay the training sampler from episode metadata, without loading a model."""
    from run_five_seed import BalancedFiveShotSchedule

    plan = json.loads(plan_path.read_text())
    if plan["episode_pack_sha256"] != subset_hash:
        raise ValueError("The training plan names a different pack")
    data = SimpleNamespace(split=subset.split.to_numpy(), kind=subset.dataset.to_numpy(),
                           cell=subset.cell.to_numpy(), query=subset.query_index.to_numpy(),
                           shots=subset.shots.to_numpy())
    sampler = BalancedFiveShotSchedule(data, plan["per_kind_per_epoch"])
    if sampler.counts != plan["training_endpoints"]:
        raise ValueError("Plan and sampler disagree about eligible training targets")
    train = subset[subset.split.eq("train") & subset.shots.eq(20)]
    flags = train[ROW_KEY[:-1]].reset_index(names="row").merge(
        selected, on=ROW_KEY[:-1], validate="one_to_one").set_index("row")
    by_seed = []
    for seed in plan["seeds"]:
        visits = np.concatenate([sampler.epoch(seed, e) for e in range(1, plan["epochs"] + 1)])
        k20 = visits[data.shots[visits] == 20]
        if len(visits) != plan["epochs"] * sampler.epoch_size:
            raise ValueError("Wrong number of training presentations in the replay")
        hits = np.bincount(visits, minlength=len(subset))[sampler.train]
        frequency, totals = np.unique(hits, return_counts=True)
        histogram = {str(n): int(total) for n, total in zip(frequency, totals, strict=True)}
        if histogram != plan["episode_visit_counts"]:
            raise ValueError("Replayed visit counts disagree with the fitting plan")
        repeated = flags.loc[k20]
        unique = flags.loc[np.unique(k20)]
        by_seed.append({"seed": seed, "unique": counts(unique), "presentations": len(k20),
                        "affected_presentations": int(repeated.either.sum())})
    return {"plan_sha256": digest(plan_path), "epochs": plan["epochs"],
            "presentations_per_seed_all_shots": plan["epochs"] * sampler.epoch_size,
            "definition": "Scheduled K=20 visits over the complete epoch budget. Counts are shared across methods using the same seed. Earlier selected checkpoints see only their training prefix.",
            "by_seed": by_seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", type=Path, default=PROCESSED_DIR / "one_query_five_seed_10pct")
    parser.add_argument("--parent", type=Path, default=PROCESSED_DIR / "one_query_five_seed")
    parser.add_argument("--external", type=Path, default=PROCESSED_DIR / "five_seed_external")
    parser.add_argument("--baseline-audit", type=Path, default=RESULTS_DIR / "one_query_five_seed/label_timing_audit.json")
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--kit-tar", type=Path, required=True)
    parser.add_argument("--tum-raw", type=Path, required=True)
    parser.add_argument("--lyon-provenance", type=Path, nargs="+")
    parser.add_argument("--schedule-plan", type=Path, help="Also replay this run's per-seed K=20 training visits on CPU.")
    parser.add_argument("--output", type=Path, help="Default: results/<subset folder>/label_timing_audit.json")
    args = parser.parse_args()
    output = args.output or RESULTS_DIR / args.subset.name / "label_timing_audit.json"
    audit = json.loads(args.baseline_audit.read_text())
    parents = {"training": args.parent, "external": args.external, "limited_support": args.external / "limited_support"}
    for kind, folder in parents.items():
        if digest(folder / "episodes.npz") != audit["episode_pack_sha256"][kind]:
            raise ValueError(f"Audited {kind} pack has changed")
    manifest_path = args.subset / "subset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    subset_hash = digest(args.subset / "episodes.npz")
    subset_csv_hash = digest(args.subset / "episodes.csv")
    hashes = {"source_sha256": audit["episode_pack_sha256"]["training"],
              "source_csv_sha256": digest(args.parent / "episodes.csv"),
              "subset_sha256": subset_hash, "subset_csv_sha256": subset_csv_hash}
    if any(manifest[key] != value for key, value in hashes.items()):
        raise ValueError("Subset manifest hashes do not match the source or selected episodes")
    full = pd.read_csv(args.parent / "episodes.csv")
    subset = pd.read_csv(args.subset / "episodes.csv")
    verify_subset(full, subset, args.parent, args.subset, percent=manifest.get("target_percent", 10))
    full = full[full.shots.eq(20) & full.split.isin(["train", "validation", "seen_test"])]
    kit = kit_diagnostics(args.kit_tar, full.loc[full.dataset.eq("kit"), "cell"].unique())
    provenance = args.lyon_provenance or [
        REPO_ROOT.parent / "output/original_training_xshot_inputs/lyon/provenance.json",
        *sorted(PROCESSED_DIR.rglob("lyon*provenance.json")),
    ]
    lyon = lyon_diagnostics(provenance)
    readers = {"kit": kit.__getitem__, "lyon": lyon.__getitem__, "tum": lambda cell: tum_diagnostics(args.tum_raw, cell),
               "cmu": lambda cell: cmu_diagnostics(args.raw, cell), "xjtu": lambda cell: xjtu_diagnostics(args.raw, cell)}
    checked = []
    for (dataset, cell), rows in full.groupby(["dataset", "cell"]):
        checked.append(check_endpoints(rows, readers[dataset](cell)))
    flags = pd.concat(checked)
    for dataset, train in flags[flags.split == "train"].groupby("dataset"):
        if counts(train) != audit["k20_train_by_kind"][dataset]:
            raise ValueError(f"Full-data timing audit is not reproduced for {dataset}")
    targets = subset[subset.shots.eq(20) & subset.split.isin(["train", "validation", "seen_test"])]
    selected = targets[ROW_KEY[:-1]].merge(flags, on=ROW_KEY[:-1], validate="one_to_one", how="left")
    if selected["either"].isna().any():
        raise ValueError("A selected endpoint lacks a timing audit")
    for split, group in selected.groupby("split"):
        audit["k20_splits"][split] = counts(group)
    audit["k20_train_by_kind"] = {ds: counts(group) for ds, group in selected[selected.split == "train"].groupby("dataset")}
    for ds, totals in audit["k20_train_by_kind"].items():
        if totals["endpoints"] != manifest["training_datasets"][ds]["selected_endpoints"]:
            raise ValueError(f"Selected endpoint count differs from the manifest for {ds}")
    audit["subset_provenance"] = {
        "parent_training_pack_sha256": audit["episode_pack_sha256"]["training"],
        "parent_audit_sha256": digest(args.baseline_audit),
        "subset_manifest_sha256": digest(manifest_path),
        "subset_episodes_csv_sha256": subset_csv_hash,
        "external_audit": "Inherited after matching both external pack hashes.",
        "development_audit": "Diagnostic reconstruction reproduced the parent counts. The subset rows and arrays match the original episodes.",
        "script": "scripts/audit_five_seed_subset_timing.py",
    }
    audit["episode_pack_sha256"]["training"] = subset_hash
    if args.schedule_plan:
        audit["scheduled_k20_exposure"] = scheduled_k20_exposure(subset, selected, args.schedule_plan, subset_hash)
    audit["definitions"]["episode_packs"] = "SHA-256 over all bytes in the subset training, matched external and limited-support external episodes.npz files."
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit["k20_splits"], indent=2))


if __name__ == "__main__":
    main()
