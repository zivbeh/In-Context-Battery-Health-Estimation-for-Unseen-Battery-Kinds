"""Report the five-seed LoRA rank comparison, optionally including ranks 4 and 2."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure

from battery_icl.paths import RESULTS_DIR
from one_query_report_charts import GRID, STYLE, _svg
from report_five_seed_shots import KS, SEEDS, STYLE_SHEET, download_file, read_json
from report_one_query_stability import render_table


RANK_STYLES = {
    2: ("#45484b", "P"), 4: ("#81518c", "D"), 8: ("#396ba3", "o"),
    16: ("#16756c", "s"), 24: ("#9c5424", "^"),
}
BASE = RESULTS_DIR / "one_query_all_splits_75pct_100ep"
VAL = "validation_macro_mae_pp"
TRAIN = "training_huber_pp"
COHORTS = {"familiar": "Familiar test", "external": "External test"}


def read_fits(folders, locks):
    histories, checkpoints = [], []
    if set(locks["ranks"]) != {str(r) for r in folders}:
        raise ValueError("The requested ranks differ from the validation selection")
    for rank, folder in folders.items():
        selection = read_json(folder / "selection.json")
        if not selection["complete"] or selection["seeds"] != list(SEEDS) or selection["shots"] != list(KS):
            raise ValueError(f"Unexpected seeds, support counts or completion status in {folder}")
        block = selection["modes"]["lora"]
        if (block["config"]["rank"] != rank or block["config"]["lr"] != 2e-4 or "lr_scheduler" in selection
                or sorted(r["seed"] for r in block["runs"]) != list(SEEDS)):
            raise ValueError(f"Expected fixed-rate rank-{rank} LoRA for all five seeds")
        per_k = []
        for run in block["runs"]:
            location = folder / run["dir"]
            fit = read_json(location / "fit.json")
            curve = pd.read_csv(location / "curve.csv")
            val_columns = [f"validation_k{k}_mae_pp" for k in KS]
            if (curve.epoch.tolist() != list(range(1, 101)) or fit["epochs_run"] != 100
                    or fit["seed"] != run["seed"] or fit["rank"] != rank
                    or not np.isfinite(curve[[TRAIN, VAL, *val_columns]]).all().all()):
                raise ValueError(f"Unexpected training history in {location}")
            best = curve.loc[curve[VAL].idxmin()]
            if (int(best.epoch) != run["best_epoch"] or fit["best_epoch"] != run["best_epoch"]
                    or not np.isclose(best[VAL], run["best_validation_mae_pp"])):
                raise ValueError(f"Saved checkpoint differs from minimum validation MAE in {location}")
            per_k.append(best[val_columns].to_numpy(dtype=float))
            checkpoints.append(dict(rank=rank, seed=run["seed"], best_epoch=int(best.epoch),
                                    best_validation_mae_pp=best[VAL], trainable=fit["trainable"]))
            histories.append(curve.assign(rank=rank, seed=run["seed"]))
        lock = locks["ranks"][str(rank)]
        means = np.mean(per_k, axis=0)
        if (lock["selected_k"] != KS[np.argmin(means)]
                or not np.allclose(means, [lock["validation_mae_pp"][str(k)] for k in KS])):
            raise ValueError(f"Rank {rank} validation-selected K differs from saved curves")
    checkpoints = pd.DataFrame(checkpoints)
    macro = checkpoints.groupby("rank").best_validation_mae_pp.mean().sort_index()
    if (int(macro.idxmin()) != locks["selected_rank"] or
            not np.allclose(macro, [locks["ranks"][str(r)]["mean_best_macro_validation_mae_pp"] for r in macro.index])):
        raise ValueError("Validation rank selection differs from saved curves")
    return pd.concat(histories, ignore_index=True), checkpoints


def render_rank_plot(fig, ax, ranks, key):
    two_rows = len(ranks) > 4
    if two_rows:
        fig.set_figheight(3.65)
    fig.subplots_adjust(left=.15, right=.97, bottom=.19, top=.75 if two_rows else .83)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3 if two_rows else len(ranks),
              columnspacing=1.2, frameon=False)
    return _svg(fig, key)


def plot_history(curves, metric, label, ranks):
    key = f"ranks-{metric}"
    with rc_context({**STYLE, "svg.hashsalt": key}):
        fig = Figure(figsize=(5.8, 3.3))
        ax = fig.subplots()
        for rank in ranks:
            color, _ = RANK_STYLES[rank]
            values = curves.loc[curves["rank"] == rank].pivot(index="epoch", columns="seed", values=metric)
            ax.plot(values.index, values.mean(axis=1), label=f"Rank {rank}", color=color, linewidth=1.8)
            ax.fill_between(values.index, values.min(axis=1), values.max(axis=1), color=color, alpha=.10)
        ax.set(xlim=(1, 100), xlabel="Epoch", ylabel=label)
        ax.grid(axis="y", color=GRID)
        return render_rank_plot(fig, ax, ranks, key)


def plot_test(scores, ranks):
    matched = scores[scores.dataset.eq("equal_dataset_mean") & scores.cohort.isin(COHORTS)]
    matched = matched.set_index(["cohort", "rank", "shots"]).ensemble_mae_pp.sort_index()
    positions = np.arange(len(KS))
    ceiling = max(1, np.ceil(matched.max() * 1.06))
    panels = []
    for cohort, label in COHORTS.items():
        key = f"ranks-test-{cohort}"
        with rc_context({**STYLE, "svg.hashsalt": key}):
            fig = Figure(figsize=(5.8, 3.3))
            ax = fig.subplots()
            for rank in ranks:
                color, marker = RANK_STYLES[rank]
                by_k = matched.loc[(cohort, rank)].reindex(KS)
                ax.plot(positions, by_k, marker=marker, color=color, label=f"Rank {rank}", ms=5)
            ax.grid(axis="y", color=GRID)
            ax.set(xlabel="Earlier labeled clips (K)", xticks=positions, xticklabels=KS,
                   ylabel="MAE (SoH points)", ylim=(0, ceiling))
            panels.append(f"<figure><h4>{label}</h4>{render_rank_plot(fig, ax, ranks, key)}</figure>")
    return "".join(panels)


def summary_tables(scores, checkpoints, locks, intervals, ranks):
    matched = scores.loc[scores.cohort.isin(COHORTS) & scores.dataset.eq("equal_dataset_mean")]
    values = matched.set_index(["rank", "shots", "cohort"]).ensemble_mae_pp
    expected = pd.MultiIndex.from_product([ranks, KS, COHORTS], names=values.index.names)
    if not values.index.is_unique or set(expected) != set(values.index) or not np.isfinite(values).all():
        raise ValueError("Missing or duplicated primary ensemble scores")
    rows, selected_rows = [], []
    for rank in ranks:
        group = checkpoints[checkpoints["rank"] == rank]
        if group.trainable.nunique() != 1:
            raise ValueError(f"Rank {rank} has inconsistent trainable parameter counts")
        valid = group.best_validation_mae_pp.mean()
        k = locks["ranks"][str(rank)]["selected_k"]
        rows.append([rank, f"{group.trainable.iloc[0]:,}", f"{valid:.3f}",
                     *[f"{values.loc[rank, 20, cohort]:.3f}" for cohort in COHORTS]])
        selected_rows.append([rank, k, f"{locks['ranks'][str(rank)]['validation_mae_pp'][str(k)]:.3f}",
                              *[f"{values.loc[rank, k, cohort]:.3f}" for cohort in COHORTS]])
    fixed = render_table(["Rank", "Trainable parameters", "Best validation MAE, all K",
                          "Familiar test, K = 20", "External test, K = 20"], rows,
                         "Matched support count for all ranks")
    selected = render_table(["Rank", "Selected K", "Validation at selected K", "Familiar test", "External test"],
                            selected_rows, "Support count chosen on validation for each rank")
    comparisons = intervals[(intervals.cohort == "external") & (intervals.contrast == "fixed_k") &
                            (intervals.shots == 20) & (intervals.reference_shots == 20)]
    pairs = set(combinations(ranks, 2))
    observed = {tuple(sorted(pair)) for pair in zip(comparisons["rank"], comparisons.reference_rank)}
    if observed != pairs or len(comparisons) != len(pairs):
        raise ValueError("Incomplete fixed-K external comparison intervals")
    paired_rows = []
    for row in comparisons.itertuples():
        ref = values.loc[row.reference_rank, 20, "external"]
        cur = values.loc[row.rank, 20, "external"]
        if not np.isclose(cur - ref, row.delta_pp, atol=1e-7):
            raise ValueError("Paired difference disagrees with the ensemble scores")
        paired_rows.append([f"{row.rank} minus {row.reference_rank}", f"{row.delta_pp:+.3f}",
                            f"[{row.lower_95_pp:+.3f}, {row.upper_95_pp:+.3f}]"])
    paired = render_table(["Rank comparison", "MAE change", "95% interval"], paired_rows,
                          "Paired cell-bootstrap differences on different-kind test cells at K = 20")
    return fixed, selected, paired


def per_seed_test(scores, individual, ranks):
    keys = ["rank", "cohort", "dataset", "method", "shots", "cells", "queries"]
    seeds = individual.pivot(index=keys, columns="seed", values="mae_pp").sort_index()
    reported = scores.set_index(keys).sort_index()
    if (seeds.columns.tolist() != list(SEEDS) or not np.isfinite(seeds).all().all()
            or not seeds.index.equals(reported.index)
            or not np.allclose(seeds.mean(axis=1), reported.seed_mean_mae_pp)
            or not np.allclose(seeds.std(axis=1), reported.seed_sd_mae_pp)):
        raise ValueError("Individual test results disagree with the five-seed summary")
    fixed = seeds.xs(("external", "equal_dataset_mean", "lora", 20),
                     level=["cohort", "dataset", "method", "shots"]).droplevel(["cells", "queries"])
    rows = [[seed, *[f"{fixed.loc[r, seed]:.3f}" for r in ranks]] for seed in SEEDS]
    return render_table(["Seed", *[f"Rank {r}" for r in ranks]], rows,
                        "Different-kind test MAE of each individual fit at K = 20")


def five_rank_report_link(out):
    directory = f"{BASE.name}_rank2_comparison"
    sibling = out.resolve().parent / directory
    if sibling == out.resolve() or not (sibling / "report.html").is_file():
        return ""
    try:
        manifest = read_json(sibling / "test_manifest.json")
    except (OSError, ValueError):
        return ""
    if not isinstance(manifest, dict) or manifest.get("complete") is not True:
        return ""
    return (f'<p><a href="../{directory}/report.html">'
            'View the comparison of ranks 2, 4, 8, 16 and 24</a></p>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASE)
    for rank in (2, 4, 8, 24):
        parser.add_argument(f"--rank{rank}", type=Path, default=BASE.with_name(f"{BASE.name}_lora_r{rank}"))
    parser.add_argument("--include-rank4", action="store_true", help="Compare ranks 4, 8, 16 and 24.")
    parser.add_argument("--include-rank2", action="store_true", help="Compare ranks 2, 4, 8, 16 and 24.")
    parser.add_argument("--output", type=Path, help="Directory containing the completed rank comparison scores.")
    args = parser.parse_args()
    folders = {8: args.rank8, 16: args.baseline, 24: args.rank24}
    suffix = "rank_comparison"
    if args.include_rank4 or args.include_rank2:
        folders = {4: args.rank4, **folders}
        suffix = "rank4_comparison"
    if args.include_rank2:
        folders = {2: args.rank2, **folders}
        suffix = "rank2_comparison"
    ranks = tuple(folders)
    out = args.output or BASE.with_name(f"{BASE.name}_{suffix}")
    manifest = read_json(out / "test_manifest.json")
    if not manifest["complete"]:
        raise ValueError("The rank comparison requires completed held-out scoring")
    locks = read_json(out / "validation_rank_selection.json")
    curves, checkpoints = read_fits(folders, locks)
    checkpoints.to_csv(out / "validation_checkpoints.csv", index=False)
    curves.to_csv(out / "training_history.csv", index=False)
    sections = rank_results(out, ranks, locks, curves, checkpoints)
    related = "" if args.include_rank2 else five_rank_report_link(out)
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>Chronos-2 LoRA rank comparison</title>
    <style>{STYLE_SHEET}</style></head><body><main><div class="hero"><h1>LoRA rank and battery-health error</h1>
    <p>75% of each cell’s eligible clips · five paired seeds · 100 epochs</p>{related}</div>
    {sections}</main></body></html>"""
    pending = out / "report.html.tmp"
    pending.write_text(html, encoding="utf-8")
    pending.replace(out / "report.html")
    print(out / "report.html")


def rank_results(out, ranks, locks, curves, checkpoints, *, download_prefix=""):
    """Render the same rank tables and figures for the standalone and combined reports."""
    scores = pd.read_csv(out / "test_scores.csv")
    intervals = pd.read_csv(out / "matched_intervals.csv")
    fixed, selected, paired = summary_tables(scores, checkpoints, locks, intervals, ranks)
    seed_test_table = per_seed_test(scores, pd.read_csv(out / "test_by_seed.csv"), ranks)
    val = checkpoints.pivot(index="seed", columns="rank", values="best_validation_mae_pp")
    epoch = checkpoints.pivot(index="seed", columns="rank", values="best_epoch")
    seed_rows = [[seed, *[f"{val.loc[seed, r]:.3f} ({epoch.loc[seed, r]})" for r in ranks]]
                 for seed in SEEDS]
    by_seed = render_table(["Seed", *[f"Rank {r}" for r in ranks]], seed_rows,
                           "Lowest validation MAE for each fit, with the retained epoch in parentheses")
    macro = scores[scores.dataset.eq("equal_dataset_mean") & scores.shots.eq(20)]
    external = macro[macro.cohort.eq("external")].set_index("rank").ensemble_mae_pp
    familiar = macro[macro.cohort.eq("familiar")].set_index("rank").ensemble_mae_pp
    familiar_best, external_best = int(familiar.idxmin()), int(external.idxmin())
    winner = int(locks["selected_rank"])
    validation_best = val[winner].mean()
    selection_k = locks["ranks"][str(winner)]["selected_k"]
    sizes = macro[macro["rank"] == winner].set_index("cohort")
    counts = [f"{int(sizes.loc[c, 'queries']):,} queries from {int(sizes.loc[c, 'cells'])} cells" for c in COHORTS]
    summary = (f"Validation selected <strong>rank {winner}</strong> ({validation_best:.3f} SoH points). "
               f"With 20 earlier labeled clips, <strong>rank {familiar_best}</strong> had the lowest "
               f"error on new cells from familiar datasets ({familiar.loc[familiar_best]:.3f} points). "
               f"<strong>Rank {external_best}</strong> had the lowest error on external datasets "
               f"({external.loc[external_best]:.3f} points).")
    if 4 in ranks:
        followup, previous = ranks[:2]
        comparison = intervals.query(
            "cohort == 'external' and contrast == 'fixed_k' and shots == 20 and reference_shots == 20"
            " and rank == @followup and reference_rank == @previous"
        ).iloc[0]
        summary += (f" The rank {followup} minus rank {previous} difference was {comparison.delta_pp:+.3f} points "
                    f"(95% paired cell-bootstrap interval {comparison.lower_95_pp:+.3f} to "
                    f"{comparison.upper_95_pp:+.3f}). The rank-{followup} follow-up used the same external "
                    f"datasets already examined for the other ranks.")
    files = [("validation_checkpoints.csv", "Per-seed validation checkpoints"),
             ("training_history.csv", "All training curves"), ("test_scores.csv", "Test MAE by dataset and K"),
             ("test_by_seed.csv", "Individual seed test scores"), ("matched_intervals.csv", "Paired comparisons"),
             ("timing_clear_scores.csv", "Support-label timing sensitivity"),
             ("final_query_scores.csv", "Final-query scores")]
    downloads = "".join(download_file(out / filename, label, prefix=download_prefix) for filename, label in files)
    return f"""<section id="lora-ranks"><h2>LoRA rank comparison</h2><p class="result">{summary}</p>
    <p>Rank sets the width of the low-rank updates to the attention query and value matrices.
    Each fit used a fixed learning rate of 0.0002, batch size 90 and 1,400 AdamW updates. Rank 16 uses
    the saved fixed-rate baseline. LoRA scaling α/r was 2 for every rank.</p>
    {fixed}<p>Errors are in SoH percentage points. Each seed retained the epoch with the lowest validation MAE
    averaged across 1, 2, 5, 10 and 20 supports. Test errors average the five seed predictions before computing
    absolute error, then weight cells equally within each dataset and datasets equally within each cohort.</p>
    <p>The familiar test used {counts[0]} across five training-source datasets. The external test used {counts[1]}
    across four different datasets. Each query is one completed 30-minute clip.</p>
    <h3>Test error across support counts</h3><div class="plots">{plot_test(scores, ranks)}</div>{paired}
    <p class="note">Negative differences favor the first rank. Intervals resample physical cells within each
    dataset, keeping both ranks’ predictions and all queries from a sampled cell paired.</p>
    {selected}<p class="note">Validation chose K = {selection_k} for the selected rank. The selected-K table
    allows the number of labeled clips to vary by rank.</p></section>
    <section id="rank-training"><h2>Training and validation by LoRA rank</h2><p>Lines show the five-seed mean at each epoch.
    Shaded areas span the observed seed minimum and maximum.</p><div class="plots">
    <figure><h3>Validation MAE</h3>{plot_history(curves, VAL, "MAE (SoH points)", ranks)}</figure>
    <figure><h3>Training loss</h3>{plot_history(curves, TRAIN, "Huber loss (SoH points)", ranks)}</figure></div>{by_seed}</section>
    <section id="rank-data"><h2>LoRA results by seed and data downloads</h2>{seed_test_table}<div class="downloads">{downloads}</div>
    <p>The timing sensitivity excludes queries whose earlier support label relied on a later capacity
    measurement. The test files include separate lower-shot scores for two RWTH cells with short histories.</p>
    </section>"""


if __name__ == "__main__":
    main()
