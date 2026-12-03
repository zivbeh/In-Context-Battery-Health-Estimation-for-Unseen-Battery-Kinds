"""Compare LoRA ranks on the same dense 75% test queries, optionally extending to rank 4 or 2."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from battery_icl.paths import PROCESSED_DIR, RESULTS_DIR
from run_one_query_adaptation import pack_digest
from run_one_query_stability import atomic_json, publish_snapshot
from score_all_splits_75pct import (
    COHORTS, QUERY, lock_lora, paired_intervals, prediction_columns,
    roles_from_pack, score_cohort, summarize,
)
from score_five_seed_shots import KS, MODES, SEEDS, open_selection


RANKS = (8, 16, 24)
RANK_SETS = {None: RANKS, 4: (4, *RANKS), 2: (2, 4, *RANKS)}
BASE = "one_query_all_splits_75pct_100ep"
ORIGINAL_PAIRS = ((8, 16), (24, 16), (24, 8))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_lock(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Existing protocol differs from the current experiment in {path}")
    else:
        atomic_json(path, value)


def validation_choices(folders, train_hash, checkpoint, inference_ranks):
    baseline = read_json(folders[16] / "plan.json")
    invariants = ("episode_pack_sha256", "checkpoint", "seeds", "shots", "epochs", "per_kind_per_epoch",
                  "batch_size", "prior_selection_sha256", "training_endpoints", "episode_visit_counts",
                  "selection", "schedule", "attention", "min_shot_conditions", "targets_by_shot_coverage")
    if baseline["seeds"] != list(SEEDS) or baseline["shots"] != list(KS) or baseline["epochs"] != 100:
        raise ValueError("Expected the fixed five-seed 100-epoch experiment")
    locks, weights, models = {}, {}, []
    for rank, folder in folders.items():
        plan = read_json(folder / "plan.json")
        selection = read_json(folder / "selection.json")
        trained = selection["modes"]["lora"]
        if (any(plan[key] != baseline[key] or selection[key] != plan[key] for key in invariants)
                or train_hash != plan["episode_pack_sha256"]
                or trained["config"] != plan["configs"]["lora"]
                or trained["config"]["rank"] != rank or trained["config"]["lr"] != 2e-4
                or "lr_scheduler" in plan):
            raise ValueError(f"Train/validation protocol or adapter settings differ for rank {rank}")
        runs = open_selection(folder, train_hash, ["lora"], SEEDS, checkpoint,
                              expected_modes=MODES if rank == 16 else ("lora",))
        macro = []
        for mode, seed, fitted_rank, path in runs:
            metadata = read_json(path.parent / "fit.json")
            curve = pd.read_csv(path.parent / "curve.csv")
            selected = curve.loc[curve.validation_macro_mae_pp.idxmin()]
            if (fitted_rank != rank or metadata["rank"] != rank or metadata["seed"] != seed
                    or metadata["config"] != trained["config"] or "lr_scheduler" in metadata
                    or curve.epoch.tolist() != list(range(1, 101))
                    or not np.isfinite(curve.filter(regex="^validation_").to_numpy()).all()
                    or selected.epoch != metadata["best_epoch"]
                    or not np.isclose(selected.validation_macro_mae_pp, metadata["best_validation_mae_pp"])):
                raise ValueError(f"Unexpected retained fit or validation curve in {path.parent}")
            macro.append(selected.validation_macro_mae_pp)
            weights[f"r{rank}_seed{seed}"] = pack_digest(path)
            if rank in inference_ranks:
                models.append((str(rank), mode, seed, rank, path))
        lock = lock_lora(folder, runs)
        locks[str(rank)] = dict(lock, mean_best_macro_validation_mae_pp=float(np.mean(macro)))
    winner = min(folders, key=lambda rank: (locks[str(rank)]["mean_best_macro_validation_mae_pp"], rank))
    return dict(selected_rank=winner, ranks=locks,
                rank_criterion="Lowest mean best macro validation MAE across paired seeds and all five K; ties use smaller rank",
                fixed_comparison_k=20), weights, models


def attach_predictions(frame, folder, cohort, source_arms):
    """Copy each seed prediction only when its episode, target and controls match exactly."""
    metadata = [*QUERY, "shots", "query_time_s", "is_final", "true_soh",
                "control__last_label", "control__support_mean"]
    columns = {old: new for arm, rank in source_arms.items()
               for old, new in zip(prediction_columns(arm, "lora"), prediction_columns(str(rank), "lora"), strict=True)}
    prior = pd.read_parquet(folder / f"test_predictions_{cohort}.parquet", columns=[*metadata, *columns])
    if not frame[metadata].equals(prior[metadata]):
        raise ValueError(f"Archived predictions in {folder} use different query data for {cohort}")
    for old, new in columns.items():
        if not np.isfinite(prior[old]).all() or (new in frame and not frame[new].equals(prior[old])):
            raise ValueError(f"Invalid or changed archived prediction in {cohort} for {new}")
        frame[new] = prior[old]


def rank_table(frame):
    return frame.rename(columns={"arm": "rank"}).astype({"rank": int})


def check_baseline(scores, archived_path):
    expected = pd.read_csv(archived_path).query("arm == 'current' and method == 'lora'")
    keys = ["cohort", "dataset", "shots"]
    a = scores.loc[scores.arm == "16"].set_index(keys).sort_index()
    b = expected.set_index(keys).sort_index()
    if not a.index.equals(b.index) or not np.array_equal(a[["cells", "queries"]], b[["cells", "queries"]]):
        raise ValueError(f"Rank-16 cohort or counts differ from {archived_path}")
    np.testing.assert_allclose(a.ensemble_mae_pp, b.ensemble_mae_pp, rtol=0, atol=1e-10)


def archived_comparison(folder, source_ranks, plan, choice, baseline_manifest):
    """Bind the completed comparison to the same data, validation choices and weights."""
    manifest_file = folder / "test_manifest.json"
    archived = read_json(manifest_file)
    archived_plan = read_json(folder / "test_plan.json")
    source_lock = folder / "validation_rank_selection.json"
    old_choice = read_json(source_lock)
    old_weights = {f"r{rank}_seed{seed}": plan["weights"][f"r{rank}_seed{seed}"] for rank in source_ranks for seed in SEEDS}
    shared = ("training_pack", "test_packs", "seeds", "batch_size", "precision", "timing_mask_sha256",
              "archived_rank16_predictions")
    manifest_plan = {k: v for k, v in archived.items() if k not in ("complete", "cohorts", "weighting", "bootstrap")}
    prior_winner = min(source_ranks, key=lambda r: (choice["ranks"][str(r)]["mean_best_macro_validation_mae_pp"], r))
    if (not archived["complete"] or archived["ranks"] != list(source_ranks) or archived["weights"] != old_weights
            or archived_plan != manifest_plan or old_choice["selected_rank"] != prior_winner
            or any(archived[k] != plan[k] for k in shared)
            or any(archived[k] != baseline_manifest[k] for k in ("cohorts", "weighting", "bootstrap"))
            or archived["validation_selection_sha256"] != pack_digest(source_lock)
            or old_choice["ranks"] != {str(r): choice["ranks"][str(r)] for r in source_ranks}
            or any(old_choice[k] != choice[k] for k in ("fixed_comparison_k", "rank_criterion"))):
        raise ValueError(f"The completed archived rank comparison in {folder} does not match this experiment")
    return dict(ranks=list(source_ranks), manifest_sha256=pack_digest(manifest_file),
                predictions_sha256={c: pack_digest(folder / f"test_predictions_{c}.parquet") for c in COHORTS})


def check_archived_table(table, path, source_ranks):
    old = pd.read_csv(path)
    kept = table.loc[table["rank"].isin(source_ranks)]
    if "reference_rank" in table:
        kept = kept.loc[kept.reference_rank.isin(source_ranks)]
    keys = [k for k in ("rank", "reference_rank", "cohort", "dataset", "cell", "method", "shots",
                        "seed", "reference_shots", "contrast") if k in old]
    pd.testing.assert_frame_equal(kept.sort_values(keys).reset_index(drop=True), old.sort_values(keys).reset_index(drop=True),
                                  rtol=0, atol=1e-10, check_dtype=False, obj=str(path))


def comparison_dir(root, added_rank):
    name = f"rank{added_rank}" if added_rank is not None else "rank"
    return root / f"{BASE}_{name}_comparison"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-dir", type=Path, default=PROCESSED_DIR / "one_query_all_splits_75pct")
    parser.add_argument("--fit-root", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output", type=Path)
    extension = parser.add_mutually_exclusive_group()
    extension.add_argument("--include-rank4", action="store_const", dest="added_rank", const=4,
                           help="Score rank 4 and reuse the completed rank 8/16/24 comparison in --fit-root.")
    extension.add_argument("--include-rank2", action="store_const", dest="added_rank", const=2,
                           help="Score rank 2 and reuse the completed rank 4/8/16/24 comparison in --fit-root.")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.batch_size < 1:
        raise RuntimeError("Scoring requires CUDA and a positive batch size")
    torch.set_num_threads(2)
    ranks = RANK_SETS[args.added_rank]
    source_ranks = ranks[1:] if args.added_rank else ()
    arm_methods = [(str(rank), ("lora",)) for rank in ranks]
    folders = {r: args.fit_root / (BASE if r == 16 else f"{BASE}_lora_r{r}") for r in ranks}
    baseline = folders[16]
    archive = comparison_dir(args.fit_root, 4 if args.added_rank == 2 else None)
    out = args.output or comparison_dir(RESULTS_DIR, args.added_rank)
    prior_folders = [*folders.values(), archive, comparison_dir(args.fit_root, None)]
    if args.added_rank and any(out.resolve() == folder.resolve() for folder in prior_folders):
        raise ValueError(f"Choose a new output folder for the rank-{args.added_rank} comparison")
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(read_json(baseline / "plan.json")["checkpoint"])
    train = args.pack_dir / "episodes.npz"
    train_hash = pack_digest(train)
    inference_ranks = (args.added_rank,) if args.added_rank else (8, 24)
    choice, weights, models = validation_choices(folders, train_hash, checkpoint, inference_ranks)
    save_lock(out / "validation_rank_selection.json", choice)

    prior = read_json(baseline / "test_manifest.json")
    if not prior["complete"] or prior["training_packs"]["current"] != train_hash:
        raise ValueError("The archived rank-16 test run differs from the training protocol")
    for seed in SEEDS:
        if prior["weights"]["current"][f"lora_{seed}"] != weights[f"r16_seed{seed}"]:
            raise ValueError(f"The archived rank-16 predictions use a different checkpoint for seed {seed}")
    pack_hashes = {name: pack_digest(args.pack_dir / filename) for name, (filename, _) in COHORTS.items()}
    masks = baseline / "label_timing_flags.npz"
    if (prior["test_packs"] != pack_hashes or prior["timing_mask_sha256"] != pack_digest(masks)
            or prior["batch_size"] != args.batch_size):
        raise ValueError("Test packs, retrospective timing flags or batch size differ from rank 16")
    plan = dict(training_pack=train_hash, test_packs=pack_hashes, weights=weights,
                archived_rank16_predictions={c: pack_digest(baseline / f"test_predictions_{c}.parquet") for c in COHORTS},
                validation_selection_sha256=pack_digest(out / "validation_rank_selection.json"),
                timing_mask_sha256=prior["timing_mask_sha256"], seeds=list(SEEDS), ranks=list(ranks),
                batch_size=args.batch_size, gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                precision="Native inference without autocast; compact independent episode attention")
    if source_ranks:
        plan["reused_comparison"] = archived_comparison(archive, source_ranks, plan, choice, prior)
    save_lock(out / "test_plan.json", plan)
    roles = roles_from_pack(train)
    parts = [[], [], []]
    finals, clear, census = [], [], {}
    held_cells = set()
    for cohort, (filename, _) in COHORTS.items():
        frame = score_cohort(args.pack_dir / filename, out, cohort, models, checkpoint, args.batch_size, roles)
        cells = set(zip(frame.dataset, frame.cell))
        if held_cells & cells:
            raise ValueError("Physical test cell appears in multiple cohorts")
        held_cells.update(cells)
        attach_predictions(frame, baseline, cohort, {"current": 16})
        if source_ranks:
            attach_predictions(frame, archive, cohort, {str(r): r for r in source_ranks})
        parquet = out / f"test_predictions_{cohort}.parquet"
        pending = parquet.with_suffix(".parquet.tmp")
        frame.to_parquet(pending, index=False, compression="snappy")
        publish_snapshot(pending, parquet)
        for pieces, table in zip(parts, summarize(frame, arm_methods=arm_methods), strict=True):
            pieces.append(table)
        finals.append(summarize(frame, final_only=True, arm_methods=arm_methods)[2])
        with np.load(masks, allow_pickle=False) as timing_flags:
            keep = timing_flags[cohort] == 0
        if keep.shape != (len(frame),):
            raise ValueError(f"Retrospective timing flags have the wrong shape for {cohort}")
        if keep.any():
            clear.append(summarize(frame.loc[keep], arm_methods=arm_methods)[2])
        census[cohort] = dict(cells=len(cells), queries=len(frame.drop_duplicates(QUERY)), episodes=len(frame))
        del frame
    if census != prior["cohorts"]:
        raise ValueError("Held-out cells, queries or shot-condition counts differ from the baseline")
    cells, by_seed, scores = [pd.concat(tables, ignore_index=True) for tables in parts]
    tables = {"test_cells": cells, "test_by_seed": by_seed, "test_scores": scores,
              "final_query_scores": pd.concat(finals, ignore_index=True),
              "timing_clear_scores": pd.concat(clear, ignore_index=True)}
    for name in ("test_scores", "final_query_scores", "timing_clear_scores"):
        check_baseline(tables[name], baseline / f"{name}.csv")
    tables = {key: rank_table(table) for key, table in tables.items()}
    contrasts = []
    pairs = [(rank, other) for i, rank in enumerate(ranks) if rank not in RANKS for other in ranks[i+1:]]
    for rank, reference in [*pairs, *ORIGINAL_PAIRS]:
        pair = paired_intervals(cells, choice["ranks"], methods=("lora",),
                                current_arm=str(rank), reference_arm=str(reference))
        contrasts.append(pair.assign(rank=rank, reference_rank=reference))
    tables["matched_intervals"] = pd.concat(contrasts, ignore_index=True)
    if source_ranks:
        for name, table in tables.items():
            check_archived_table(table, archive / f"{name}.csv", source_ranks)
    for name, table in tables.items():
        dest = out / f"{name}.csv"
        pending = dest.with_suffix(".csv.tmp")
        table.to_csv(pending, index=False)
        publish_snapshot(pending, dest)
    atomic_json(out / "test_manifest.json", dict(plan, complete=True, cohorts=census,
                weighting=prior["weighting"], bootstrap=prior["bootstrap"]))
    print(tables["test_scores"].query(
        "cohort=='external' and dataset=='equal_dataset_mean' and shots==20").to_string(index=False))


if __name__ == "__main__":
    main()
