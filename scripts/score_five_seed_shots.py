"""Score five validation-selected Chronos-2 fits on fixed one-step test queries."""

import argparse
from copy import copy
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from battery_icl.paths import PROCESSED_DIR, RESULTS_DIR
from run_one_query_adaptation import Episodes, evaluate, load_selected, make_components, pack_digest, write_json


KS = (1, 2, 5, 10, 20)
MODES = ("head", "lora", "full")
SEEDS = (282, 283, 284, 285, 286)
CELL = ["cohort", "dataset", "cell"]
KEY = [*CELL, "position", "shots", "query_index"]
PRIOR = RESULTS_DIR / "one_query_stability"


def open_selection(folder, train_hash, modes, seeds, checkpoint, *, expected_modes=MODES):
    manifest = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    if not manifest["complete"] or set(manifest["modes"]) != set(expected_modes):
        raise RuntimeError("Training and validation selection must finish before evaluation")
    runs = []
    for mode in modes:
        entry = manifest["modes"][mode]
        if sorted(int(row["seed"]) for row in entry["runs"]) != list(seeds):
            raise ValueError(f"Incomplete {mode} seed set")
        for row in entry["runs"]:
            directory = folder / row["dir"]
            fit = json.loads((directory / "fit.json").read_text(encoding="utf-8"))
            curve = pd.read_csv(directory / "curve.csv")
            epoch = curve.loc[curve.validation_macro_mae_pp.idxmin(), "epoch"]
            if (int(epoch) != int(row["best_epoch"]) or fit["episode_pack_sha256"] != train_hash
                    or Path(fit["checkpoint"]).name != checkpoint.name):
                raise ValueError(f"Checkpoint provenance mismatch in {directory}")
            runs.append((mode, int(row["seed"]), int(entry["config"].get("rank") or 8), directory / "best.pt"))
    return runs


def frame_for(data, rows, positions, cohort):
    return pd.DataFrame(dict(cohort=cohort, dataset=data.kind[rows], cell=data.cell[rows],
                             position=positions, shots=data.shots[rows], query_index=data.query[rows],
                             true_soh=data.y[rows].cpu().numpy(),
                             last_label=data.health[rows, -1].cpu().numpy(),
                             support_mean=data.health[rows].nanmean(dim=1).cpu().numpy()))


def verify_queries(frames, fit_data):
    frame = pd.concat(frames, ignore_index=True)
    if frame.duplicated([*CELL, "position", "shots"]).any():
        raise ValueError("Duplicated test observation")
    groups = frame.groupby([*CELL, "position"])
    if (groups.query_index.nunique() != 1).any() or (groups.shots.nunique() != len(KS)).any():
        raise ValueError("All K must use exactly the same query")
    if frame.groupby([*CELL, "query_index"]).position.nunique().gt(1).any():
        raise ValueError("Two test positions used the same physical query")
    fit_rows = np.isin(fit_data.split, ["train", "validation"])
    training = set(zip(fit_data.kind[fit_rows], fit_data.cell[fit_rows]))
    if training & set(zip(frame.dataset, frame.cell)):
        raise ValueError("A physical test cell crosses the fit/validation split")
    if set(frame.loc[frame.cohort == "external", "dataset"]) & set(fit_data.kind[fit_rows]):
        raise ValueError("An external test dataset contributed to fitting")


def validate_historical_repeat(predictions):
    """Check legacy K outputs including invariance to padding beyond one input patch."""
    old = pd.read_csv(PRIOR / "predictions.csv").query("mode == 'lora'")
    new = predictions.query("method == 'prior_lora' and position == 100")
    columns = ["dataset", "cell", "shots", "query_index", "seed"]
    merged = old.merge(new, on=columns, validate="one_to_one", suffixes=("_old", "_new"))
    if len(merged) != len(old) or not np.allclose(merged.true_soh_old, merged.true_soh_new, atol=1e-7):
        raise ValueError("Historic episode identities or labels changed")
    delta = (merged.prediction_old - merged.prediction_new).abs().max() * 100
    if delta > .02:
        raise ValueError(f"Historical LoRA repeat differs by {delta:.4f} SoH points")
    return float(delta)


def summaries(scored):
    """Average queries within cells, cells within datasets, datasets equally in the macro."""
    endpoint = scored[scored.position == 100]
    external = scored[scored.cohort == "external"]
    complete = external.groupby(CELL).position.transform("nunique") == 3
    pieces = []
    for scope, source in (("final", endpoint), ("three_positions", external[complete])):
        cells = source.groupby([*CELL, "method", "seed", "shots"], as_index=False).ae_pp.mean()
        keys = ["cohort", "method", "seed", "shots"]
        detail = cells.groupby([*keys, "dataset"], as_index=False).agg(
            mae_pp=("ae_pp", "mean"), cells=("cell", "size"))
        macro = detail.groupby(keys, as_index=False).agg(mae_pp=("mae_pp", "mean"), cells=("cells", "sum"))
        macro["dataset"] = "equal_dataset_mean"
        pieces.append(pd.concat([detail, macro], ignore_index=True).assign(scope=scope))
    return pd.concat(pieces, ignore_index=True)


def previous_comparison(predictions):
    """Compare old and expanded LoRA with identical seeds, queries and K."""
    matched = predictions[predictions.method.isin(["lora", "prior_lora"])
                          & predictions.seed.isin(SEEDS[:3]) & predictions.shots.isin([1, 5, 10])]
    wide = matched.pivot(index=[*KEY, "true_soh", "seed"], columns="method", values="prediction").reset_index()
    if wide[["lora", "prior_lora"]].isna().any().any():
        raise ValueError("Missing paired prior LoRA estimate")
    data = []
    for name in ("lora", "prior_lora"):
        part = wide.groupby([*KEY, "true_soh"],as_index=False)[name].mean()
        part["ae_pp"] = (part[name] - part.true_soh).abs() * 100
        data.append(summaries(part.assign(method=name, seed=0)))
    key = ["cohort", "dataset", "scope", "cells", "shots"]
    joined = pd.concat(data).pivot(index=key, columns="method", values="mae_pp").reset_index()
    joined["delta_pp"] = joined.lora - joined.prior_lora
    return joined.rename(columns={"lora":"expanded_3seed_ensemble_mae_pp", "prior_lora":"previous_3seed_ensemble_mae_pp"})


def shot_changes(ensemble):
    """Paired changes for additional labeled clips; stratified resampling for the external mean."""
    ext = ensemble.query("cohort == 'external' and method == 'lora' and position == 100")
    paired = ext.pivot(index=["dataset", "cell"], columns="shots", values="ae_pp").sort_index()
    if paired.isna().any().any():
        raise ValueError("Unpaired LoRA support-count comparison")
    contrasts = [(1, 2), (2, 5), (5, 10), (10, 20), (1, 20)]
    draws = 5000
    rng = np.random.default_rng(28205)
    results, distributions = [], []
    for kind, group in paired.groupby(level="dataset"):
        sample = rng.integers(0, len(group), size=(draws, len(group)))
        changes = np.column_stack([(group[b] - group[a]).values for a,b in contrasts])
        boot = np.vstack([changes[sample, i].mean(axis=1) for i in range(len(contrasts))])
        distributions.append(boot)
        for j, (k0, k1) in enumerate(contrasts):
            low, high = np.quantile(boot[j], [.025, .975])
            results.append(dict(dataset=kind, from_k=k0, to_k=k1, cells=len(group),
                                improved_cells=int((changes[:, j] < 0).sum()), delta_mae_pp=changes[:, j].mean(),
                                lower_95_pp=low, upper_95_pp=high))
    macro_boot = np.mean(distributions, axis=0)
    for j, (k0, k1) in enumerate(contrasts):
        included = [v for v in results if v["from_k"] == k0 and v["to_k"] == k1]
        low, high = np.quantile(macro_boot[j], [.025, .975])
        results.append(dict(dataset="equal_dataset_mean", from_k=k0, to_k=k1, cells=len(paired),
                            improved_cells=sum(v["improved_cells"] for v in included),
                            delta_mae_pp=np.mean([v["delta_mae_pp"] for v in included]),
                            lower_95_pp=low, upper_95_pp=high))
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, default=RESULTS_DIR / "one_query_five_seed")
    parser.add_argument("--train-pack", type=Path, default=PROCESSED_DIR / "one_query_five_seed" / "episodes.npz")
    parser.add_argument("--external-pack", type=Path, default=PROCESSED_DIR / "five_seed_external" / "episodes.npz")
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    train_hash = pack_digest(args.train_pack)
    runs = open_selection(args.fit, train_hash, MODES, SEEDS, args.checkpoint)
    validation = []
    for mode, seed, _, path in runs:
        if mode != "lora":
            continue
        history = pd.read_csv(path.parent / "curve.csv")
        best = history.loc[history.validation_macro_mae_pp.idxmin()]
        validation.append([float(best[f"validation_k{k}_mae_pp"]) for k in KS])
    errors = np.mean(validation, axis=0)
    rule = {"criterion": "Lowest mean per-K validation MAE over five seeds at the retained epochs; ties use smaller K",
            "selected_k": int(KS[int(np.argmin(errors))]),
            "validation_mae_pp": dict(zip(map(str,KS), errors.tolist())),
            "selection_sha256":pack_digest(args.fit / "selection.json")}
    lock = args.fit / "validation_lora_k.json"
    if lock.exists() and json.loads(lock.read_text()) != rule:
        raise ValueError("Existing validation-selected support count differs from current fit metadata")
    write_json(lock,rule)
    previous = json.loads((PRIOR / "plan.json").read_text(encoding="utf-8"))
    old_runs = open_selection(PRIOR, previous["episode_pack_sha256"], ["lora"], SEEDS[:3], args.checkpoint)
    fit_data, external = Episodes(args.train_pack), Episodes(args.external_pack)
    with np.load(args.external_pack, allow_pickle=False) as pack:
        position = pack["position"].astype(int)
    if set(position) != {50,75,100} or set(external.split) != {"new_kind_test"}:
        raise ValueError("Unexpected test pack")
    ext_rows = np.arange(len(position))
    seen_rows = np.flatnonzero(fit_data.split == "seen_test")
    plans = [(external, ext_rows, frame_for(external, ext_rows, position, "external")),
             (fit_data, seen_rows, frame_for(fit_data, seen_rows, 100, "familiar"))]
    verify_queries([p[2] for p in plans], fit_data)
    # Two RWTH cells allow fewer supports. Score them separately so changing K
    # in the primary cohort always compares the same physical cells.
    limited_path = args.external_pack.parent / "limited_support" / "episodes.npz"
    if limited_path.exists():
        limited = Episodes(limited_path)
        if set(limited.kind) != {"rwth"} or set(limited.cell) & set(external.cell[external.kind == "rwth"]):
            raise ValueError("Unexpected limited-support cohort")
        small = np.arange(len(limited.shots))
        plans.append((limited, small, frame_for(limited, small, 100, "limited_support")))
    pieces = []
    for _, _, frame in plans:
        for name in ["last_label", "support_mean"]:
            pieces.append(frame[[*KEY, "true_soh"]].assign(method=name, seed=0, prediction=frame[name]))
    models = [("frozen",0,"frozen",8,None)]
    models += [(m,seed,m,rank,path) for m,seed,rank,path in runs]
    models += [("prior_lora",seed,m,rank,path) for m,seed,rank,path in old_runs]
    for label, seed, mode, rank, path in models:
        model, head = make_components(args.checkpoint, mode, rank)
        if path is not None:
            load_selected(mode, model, head, path)
        for data, indices, frame in plans:
            keep = np.isin(frame.shots, [1,5,10]) if label == "prior_lora" else np.ones(len(frame), bool)
            model_inputs = data
            if label == "prior_lora":
                # Reproduce the older model's native ten-position input padding.
                model_inputs = copy(data)
                model_inputs.past = data.past[:, -10:]
                model_inputs.health = data.health[:, -10:]
            predictions = evaluate(mode, model, head, model_inputs, indices[keep], batch_size=45)
            pieces.append(frame.loc[keep,[*KEY,"true_soh"]].assign(method=label, seed=seed, prediction=predictions))
        del model, head
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Scored {label} seed={seed}",flush=True)
    combined = pd.concat(pieces, ignore_index=True)
    combined["ae_pp"] = (combined.prediction - combined.true_soh).abs() * 100
    limited = combined[combined.cohort == "limited_support"]
    if not limited.empty:
        limited.to_csv(args.fit / "rwth_limited_predictions.csv", index=False)
        all_rwth = combined[(combined.dataset == "rwth") & (combined.position == 100)]
        sensitivity = all_rwth.groupby(["cell","method","shots"],as_index=False).agg(
            prediction=("prediction","mean"), true_soh=("true_soh","first"))
        sensitivity["ae_pp"] = (sensitivity.prediction-sensitivity.true_soh).abs()*100
        sensitivity.groupby(["method","shots"],as_index=False).agg(cells=("cell","nunique"),
            ensemble_mae_pp=("ae_pp","mean")).to_csv(args.fit / "rwth_all_eligible.csv",index=False)
    combined = combined[combined.cohort != "limited_support"].copy()
    repeat_diff = validate_historical_repeat(combined)
    combined.to_csv(args.fit / "test_predictions.csv", index=False)
    ensemble = combined.groupby([*KEY, "method"],as_index=False).agg(
        true_soh=("true_soh","first"), prediction=("prediction","mean"))
    ensemble["ae_pp"] = (ensemble.prediction-ensemble.true_soh).abs()*100
    ensemble.to_csv(args.fit / "ensemble_predictions.csv", index=False)
    previous_comparison(combined).to_csv(args.fit / "lora_same_seed_comparison.csv",index=False)
    per_fit = summaries(combined)
    per_fit.to_csv(args.fit / "test_by_seed.csv",index=False)
    grouping = ["cohort","dataset","scope","method","shots"]
    scores = per_fit.groupby(grouping, as_index=False).agg(cells=("cells","first"), seeds=("seed","size"),
                   seed_mean_mae_pp=("mae_pp","mean"),seed_sd_mae_pp=("mae_pp","std"))
    en = summaries(ensemble.assign(seed=0)).rename(columns={"mae_pp":"ensemble_mae_pp"})
    scores = scores.merge(en[grouping+["ensemble_mae_pp"]], on=grouping, validate="one_to_one")
    scores.to_csv(args.fit / "test_scores.csv",index=False)
    shot_changes(ensemble).to_csv(args.fit / "lora_paired_shot_changes.csv",index=False)
    write_json(args.fit / "test_manifest.json", dict(external_pack=pack_digest(args.external_pack),
               training_pack=train_hash, selection=pack_digest(args.fit/"selection.json"),
               prior_selection=pack_digest(PRIOR/"selection.json"), seeds=SEEDS, shots=KS,
               repeated_prior_max_diff_pp=repeat_diff, primary_position=100,
               secondary_positions=[50,75,100], gpu=torch.cuda.get_device_name(),
               external_cells=plans[0][2].groupby("dataset").cell.nunique().to_dict(),
               familiar_cells=plans[1][2].groupby("dataset").cell.nunique().to_dict()))


if __name__ == "__main__":
    main()
