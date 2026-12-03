"""Score the matched K=20 context ablations on familiar and external cells."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from battery_icl.paths import RESULTS_DIR


SEEDS = (282, 283, 284, 285, 286)
RANKS = (24, 2)
COHORTS = ("familiar", "external")
DRAWS = {"A": (0,), "B": (0,), "C": (0, 1, 2), "D": (0, 1, 2)}
CONTRASTS = (("B", "A"), ("C", "A"), ("D", "C"))
MACRO = "equal_dataset_mean"
BOOT_DRAWS = 5_000
BOOT_SEED = 28275
QUERY = ["dataset", "cell", "query_index"]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def condition_losses(frame, rank, condition):
    """Ensemble before absolute error; average errors, not forecasts, over shuffles."""
    draws = DRAWS[condition]
    prediction = np.stack([
        frame[[f"r{rank}_{condition}_{seed}_{draw}" for seed in SEEDS]].to_numpy(dtype=float)
        for draw in draws
    ], axis=2)
    if not np.isfinite(prediction).all():
        raise ValueError(f"Missing or nonfinite prediction for rank {rank}, condition {condition}")
    prediction = np.concatenate([prediction.mean(axis=1, keepdims=True), prediction], axis=1)
    loss = 100 * abs(prediction - frame.true_soh.to_numpy(dtype=float)[:, None, None])
    loss = np.concatenate([loss.mean(axis=2, keepdims=True), loss], axis=2)
    columns = pd.MultiIndex.from_product([(0, *SEEDS), (-1, *draws)], names=["seed", "draw"])
    idx = pd.MultiIndex.from_frame(frame[["dataset", "cell"]])
    return pd.DataFrame(loss.reshape(len(frame), len(columns)), index=idx, columns=columns)


def summarize_slice(frame, cohort, subset):
    if frame.empty:
        raise ValueError(f"No queries for {cohort}, {subset}")
    counts = frame.groupby(["dataset", "cell"], sort=True, observed=True).size().rename("queries")
    counts_by_dataset = counts.groupby(level="dataset", observed=True).agg(queries="sum", cells="size")
    counts_by_dataset.loc[MACRO] = counts_by_dataset.sum()
    cell_rows, stability_rows = [], []
    for rank in RANKS:
        for condition in DRAWS:
            losses = condition_losses(frame, rank, condition)
            by_cell = losses.groupby(level=["dataset", "cell"], sort=True, observed=True).mean()
            info = dict(cohort=cohort, slice=subset, rank=rank, condition=condition)
            primary = by_cell[(0, -1)].rename("ensemble_mae_pp").to_frame().join(counts)
            cell_rows.append(primary.reset_index().assign(**info))
            by_dataset = by_cell.groupby(level="dataset", sort=True, observed=True).mean()
            by_dataset.loc[MACRO] = by_dataset.mean(axis=0)
            # Transpose before melting so seed and draw stay separate, ordered column levels.
            per_run = by_dataset.T.reset_index().melt(
                id_vars=["seed", "draw"], var_name="dataset", value_name="mae_pp"
            )
            stability_rows.append(per_run.join(counts_by_dataset, on="dataset").assign(**info))
    cells = pd.concat(cell_rows, ignore_index=True)
    stability = pd.concat(stability_rows, ignore_index=True)
    scores = stability.loc[stability.seed.eq(0) & stability.draw.eq(-1)].drop(columns=["seed", "draw"])
    return cells, stability, scores.rename(columns={"mae_pp": "ensemble_mae_pp"})


def paired_bootstrap(cells, n_draws=BOOT_DRAWS):
    """Resample each physical cell once per draw for all its conditions and ranks."""
    rows = []
    comparison_keys = [(rank, a, b) for rank in RANKS for a, b in CONTRASTS]
    for (subset, cohort), group in cells.groupby(["slice", "cohort"], sort=True):
        rng = np.random.default_rng(BOOT_SEED)
        parts, draws_by_dataset = [], []
        for dataset, block in group.groupby("dataset", sort=True, observed=True):
            wide = block.pivot(index="cell", columns=["rank", "condition"], values="ensemble_mae_pp")
            counts = block.pivot(index="cell", columns=["rank", "condition"], values="queries")
            if counts.isna().any().any() or not counts.nunique(axis=1).eq(1).all():
                raise ValueError(f"Unmatched query counts for {subset}/{cohort}/{dataset}")
            deltas = np.column_stack([wide[r, a] - wide[r, b] for r, a, b in comparison_keys])
            if not np.isfinite(deltas).all():
                raise ValueError(f"Unmatched cells for {subset}/{cohort}/{dataset}")
            chosen = rng.integers(len(wide), size=(n_draws, len(wide)))
            sampled = deltas[chosen].mean(axis=1)
            parts.append((dataset, len(wide), int(counts.iloc[:, 0].sum()), deltas.mean(axis=0)))
            draws_by_dataset.append(sampled)
        # Each dataset contributes the same weight to the cohort estimate and each replicate.
        parts.append((MACRO, sum(x[1] for x in parts), sum(x[2] for x in parts),
                      np.mean([x[3] for x in parts], axis=0)))
        draws_by_dataset.append(np.mean(draws_by_dataset, axis=0))
        for (dataset, n_cells, n_queries, estimates), sampled in zip(parts, draws_by_dataset, strict=True):
            lower, upper = np.quantile(sampled, [0.025, 0.975], axis=0)
            for j, (rank, a, b) in enumerate(comparison_keys):
                rows.append(dict(slice=subset, cohort=cohort, dataset=dataset, rank=rank,
                                 contrast=f"{a}-{b}", cells=n_cells, queries=n_queries,
                                 delta_pp=estimates[j], lower_95_pp=lower[j], upper_95_pp=upper[j]))
    return pd.DataFrame(rows)


def verify_predictions(frame, cohort, archive):
    cols = ["true_soh", *(f"{r}__lora__{s}" for r in RANKS for s in SEEDS)]
    prior = pd.read_parquet(archive / f"test_predictions_{cohort}.parquet", columns=["shots", *QUERY, *cols])
    prior = prior[prior.shots.eq(20)].set_index(QUERY).sort_index()
    current = frame.set_index(QUERY).sort_index()
    if (not current.index.is_unique or current.index.to_frame().isna().any().any()
            or not current.index.equals(prior.index) or set(current.cohort) != {cohort}
            or not pd.api.types.is_bool_dtype(current.timing_clear) or current.timing_clear.isna().any()
            or not np.isfinite(current.true_soh).all()):
        raise ValueError(f"Invalid query identity, truth or timing flag for {cohort}")
    a_columns = ["true_soh", *(f"r{r}_A_{s}_0" for r in RANKS for s in SEEDS)]
    np.testing.assert_array_equal(current[a_columns].to_numpy(), prior[cols].to_numpy())


def verify_scores(scores, archive):
    keys = ["cohort", "dataset", "rank"]
    for subset, filename in (("all", "test_scores.csv"), ("timing_clear", "timing_clear_scores.csv")):
        old = pd.read_csv(archive / filename)
        old = old[old.shots.eq(20) & old["rank"].isin(RANKS) & old.cohort.isin(COHORTS) & old.method.eq("lora")]
        new = scores[scores["slice"].eq(subset) & scores.condition.eq("A")]
        new, old = (v.set_index(keys).sort_index() for v in (new, old))
        if not new.index.equals(old.index) or not (new[["cells", "queries"]] == old[["cells", "queries"]]).all().all():
            raise ValueError(f"Archived A counts do not match in {subset}")
        np.testing.assert_allclose(new.ensemble_mae_pp, old.ensemble_mae_pp, rtol=0, atol=1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "one_query_context_controls_75pct")
    parser.add_argument("--archive", type=Path, default=RESULTS_DIR / "one_query_all_splits_75pct_100ep_rank2_comparison")
    args = parser.parse_args()
    out, archive = args.output, args.archive
    source = json.loads((out / "inference_complete.json").read_text())
    protocol_sha = sha256(out / "protocol.json")
    if not source["complete"] or source["protocol_sha256"] != protocol_sha:
        raise ValueError("Inference incomplete or protocol changed")
    source_manifest = json.loads((archive / "test_manifest.json").read_text())
    if not source_manifest["complete"]:
        raise ValueError("Rank study baseline is incomplete")
    all_cells, all_stability, all_scores = [], [], []
    for cohort in COHORTS:
        parquet = out / f"{cohort}.parquet"
        if sha256(parquet) != source["predictions_sha256"][cohort]:
            raise ValueError(f"Saved {cohort} predictions differ from inference completion manifest")
        data = pd.read_parquet(parquet)
        verify_predictions(data, cohort, archive)
        for subset, frame in (("all", data), ("timing_clear", data[data.timing_clear])):
            cells, stability, scores = summarize_slice(frame, cohort, subset)
            all_cells.append(cells)
            all_stability.append(stability)
            all_scores.append(scores)
    cells = pd.concat(all_cells, ignore_index=True)
    scores = pd.concat(all_scores, ignore_index=True)
    verify_scores(scores, archive)
    common = ["slice", "cohort", "dataset"]
    tables = {
        "condition_scores": scores[[*common, "rank", "condition", "cells", "queries", "ensemble_mae_pp"]],
        "paired_contrasts": paired_bootstrap(cells),
        "cell_scores": cells[[*common, "cell", "rank", "condition", "queries", "ensemble_mae_pp"]],
        "stability": pd.concat(all_stability, ignore_index=True)[
            [*common, "rank", "condition", "seed", "draw", "cells", "queries", "mae_pp"]],
    }
    hashes = {}
    for name, frame in tables.items():
        path = out / f"{name}.csv"
        pending = path.with_suffix(".csv.tmp")
        frame.to_csv(pending, index=False)
        pending.replace(path)
        hashes[path.name] = sha256(path)
    manifest = dict(complete=True, protocol_sha256=protocol_sha,
                    inference_complete_sha256=sha256(out / "inference_complete.json"),
                    training_pack=source_manifest["training_pack"],
                    archived_test_manifest_sha256=sha256(archive / "test_manifest.json"),
                    predictions_sha256=source["predictions_sha256"], files_sha256=hashes,
                    bootstrap_draws=BOOT_DRAWS, bootstrap_seed=BOOT_SEED,
                    contrasts=[f"{a}-{b}" for a, b in CONTRASTS], seeds=SEEDS, ranks=RANKS, shots=20)
    path = out / "score_manifest.json"
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)
    print(tables["paired_contrasts"].query("dataset == @MACRO").to_string(index=False))


if __name__ == "__main__":
    main()
