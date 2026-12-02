"""Compare 50 and 100 epochs on the same training targets and held-out final queries."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from five_seed_data_comparison import CONDITIONS, _load_arm, _pair_final_queries, _summarize, _verify_arm


def _verify_validation(folder, selection, manifest, lock):
    """Check every retained epoch and reconstruct the LoRA shot choice from validation."""
    if sha256((folder / "selection.json").read_bytes()).hexdigest() != manifest["selection"]:
        raise ValueError(f"Selection file differs from the scored selection in {folder}")
    shots = selection["shots"]
    per_k = [f"validation_k{k}_mae_pp" for k in shots]
    selected_lora = []
    for method, block in selection["modes"].items():
        if sorted(run["seed"] for run in block["runs"]) != sorted(selection["seeds"]):
            raise ValueError(f"Missing expected {method} seeds in {folder}")
        for run in block["runs"]:
            curve = pd.read_csv(folder / run["dir"] / "curve.csv")
            if (run["epochs_run"] != selection["epochs"] or
                    not np.array_equal(curve.epoch, np.arange(1, selection["epochs"] + 1)) or
                    not np.isfinite(curve[["training_huber_pp", "validation_macro_mae_pp", *per_k]]).all().all()):
                raise ValueError(f"Incomplete training or validation curve for {folder / run['dir']}")
            best = curve.loc[curve.validation_macro_mae_pp.idxmin()]
            if (int(best.epoch) != run["best_epoch"] or
                    not np.isclose(best.validation_macro_mae_pp, run["best_validation_mae_pp"])):
                raise ValueError(f"Validation-selected epoch differs from the curve for {folder / run['dir']}")
            if method == "lora":
                selected_lora.append(best[per_k].to_numpy(dtype=float))
    means = np.mean(selected_lora, axis=0)
    if (shots[int(np.argmin(means))] != lock["selected_k"] or
            not np.allclose(means, [lock["validation_mae_pp"][str(k)] for k in shots])):
        raise ValueError(f"Validation curves disagree with the locked LoRA K in {folder}")


def _paired_intervals(external, counts, shots):
    """Resample physical cells, keeping the two budgets and all methods/shot counts paired."""
    draw_count, seed = 5000, 28250
    rng = np.random.default_rng(seed)
    keys = pd.MultiIndex.from_product([CONDITIONS, shots], names=["method", "shots"])
    draws, means = [], []
    if set(external.dataset) != set(counts):
        raise ValueError("Paired data omit an external dataset")
    for dataset, group in external.groupby("dataset", sort=True):
        matrix = group.pivot(index="cell", columns=["method", "shots"], values="delta_pp").reindex(columns=keys)
        if len(matrix) != counts[dataset] or not np.isfinite(matrix).all().all():
            raise ValueError(f"Expected paired predictions for each external cell and condition in {dataset}")
        values = matrix.to_numpy()
        indices = rng.integers(len(matrix), size=(draw_count, len(matrix)))
        draws.append(values[indices].mean(axis=1))
        means.append(values.mean(axis=0))
    table = keys.to_frame(index=False)
    table["delta_pp"] = np.mean(means, axis=0)
    table["lower_95_pp"], table["upper_95_pp"] = np.quantile(np.mean(draws, axis=0), [.025, .975], axis=0)
    table["cells"], table["draws"], table["bootstrap_seed"] = sum(counts.values()), draw_count, seed
    return table


def compare_epoch_budgets(reference_fit: Path, longer_fit: Path):
    """Return checked final-query MAEs and paired external intervals for 100 minus 50 epochs."""
    reference_fit, longer_fit = Path(reference_fit), Path(longer_fit)
    short, short_check, short_lock = _load_arm(reference_fit)
    long, long_check, long_lock = _load_arm(longer_fit)
    for folder, selection, manifest, lock in [(reference_fit, short, short_check, short_lock),
                                               (longer_fit, long, long_check, long_lock)]:
        _verify_arm(selection, manifest, short, short_check, lock)
        _verify_validation(folder, selection, manifest, lock)
    invariant = ["episode_pack_sha256", "training_endpoints", "methods", "attention", "selection",
                 "per_kind_per_epoch", "incomplete_endpoints_excluded", "prior_selection_sha256"]
    if (short["epochs"], long["epochs"]) != (50, 100) or any(short[key] != long[key] for key in invariant):
        raise ValueError("Expected 50 and 100 epochs on the same targets under the same adaptation recipe")

    # The common pairer subtracts its second argument from its first. Adopt duration-specific
    # column names after it verifies the identical query labels, frozen control and saved metrics.
    pairs = _pair_final_queries(pd.read_csv(longer_fit / "ensemble_predictions.csv"),
                                pd.read_csv(reference_fit / "ensemble_predictions.csv"))
    scores = _summarize(pairs, pd.read_csv(longer_fit / "test_scores.csv"),
                        pd.read_csv(reference_fit / "test_scores.csv"))
    scores = scores.rename(columns={"mae_10pct_pp": "mae_100ep_pp", "mae_100pct_pp": "mae_50ep_pp"})
    scores = scores[["cohort", "dataset", "method", "shots", "mae_50ep_pp", "mae_100ep_pp", "delta_pp"]]
    intervals = _paired_intervals(pairs[pairs.cohort.eq("external")], long_check["external_cells"], long["shots"])
    external = scores.query("cohort == 'external' and dataset == 'equal_dataset_mean'").set_index(["method", "shots"])
    point_estimate = external.loc[pd.MultiIndex.from_frame(intervals[["method", "shots"]]), "delta_pp"]
    if not np.allclose(point_estimate.to_numpy(), intervals.delta_pp, rtol=0, atol=1e-8):
        raise ValueError("Paired intervals and the recomputed ensemble MAEs disagree")
    return scores, intervals
