"""Render the paired one-query context controls from the scored held-out predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure

from battery_icl.paths import RESULTS_DIR
from one_query_report_charts import GRID, STYLE, _svg
from report_five_seed_shots import SEEDS, SEED_COLORS, STYLE_SHEET, download_file, history_plot, read_json
from report_one_query_stability import render_table


CONTEXT_DIR = "one_query_context_controls_75pct"
RANKS = (24, 2)
COHORTS = {"external": "External", "familiar": "Familiar"}
SLICES = {"all": "All queries", "timing_clear": "Timing-clear"}
CONDITIONS = {
    "A": "Correct context", "B": "SoH history only",
    "C": "Shuffled intact pairs", "D": "Broken pairs",
}
CONTRASTS = {"B-A": "Electrical inputs", "C-A": "Chronological order", "D-C": "Correct pairing"}
MACRO = "equal_dataset_mean"
FILES = {
    "condition_scores.csv": "Condition errors", "paired_contrasts.csv": "Paired differences and intervals",
    "cell_scores.csv": "Cell-level errors", "stability.csv": "Seed and shuffle results",
    "protocol.json": "Inference protocol", "score_manifest.json": "Scoring manifest",
}


def interval(row):
    return f"{row.delta_pp:+.4f} [{row.lower_95_pp:+.4f}, {row.upper_95_pp:+.4f}]"


def pairing_interpretation(row):
    if row.lower_95_pp > 0:
        return "The interval favors keeping each older clip with its measured SoH."
    if row.upper_95_pp < 0:
        return "The interval favors the reassigned pairs under these shuffle conditions."
    return "The interval includes zero, so these cells do not resolve the direction of the pairing effect."


def condition_plot(means, cohort, upper):
    key = f"context-controls-mae-{cohort}"
    labels = [f"{letter} · {label}" for letter, label in CONDITIONS.items()]
    positions = np.arange(len(labels))
    with rc_context({**STYLE, "svg.hashsalt": key}):
        fig = Figure(figsize=(5.25, 3.3))
        ax = fig.subplots()
        fig.subplots_adjust(left=.31, right=.98, bottom=.18, top=.85)
        ax.grid(axis="x", color=GRID, zorder=0)
        for rank, offset, color, hatch in ((24, -.17, "#16756c", None), (2, .17, "#81518c", "//")):
            values = means.loc[("all", cohort, rank), list(CONDITIONS)].to_numpy()
            bars = ax.barh(positions + offset, values, height=.29, color=color, hatch=hatch,
                           edgecolor="white", linewidth=.35, zorder=2, label=f"Rank {rank}")
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8.5)
        ax.set(yticks=positions, yticklabels=labels, ylim=(len(labels)-.5, -.5),
               xlim=(0, upper), xlabel="Mean absolute error (SoH points)")
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
        return _svg(fig, key).replace(
            "<svg ", f'<svg role="img" aria-label="{COHORTS[cohort]} cell errors for conditions A to D, '
                     'grouped by rank. Exact values follow in the condition table." ', 1
        )


def pairing_plot(data, cohort, limits):
    key = f"context-controls-pairing-{cohort}"
    group = data[data.cohort.eq(cohort)].set_index(["rank", "dataset"])
    datasets = [MACRO, *sorted(set(group.index.get_level_values("dataset")) - {MACRO})]
    names = ["Cohort mean" if dataset == MACRO else dataset.replace("_", " ").upper() for dataset in datasets]
    with rc_context({**STYLE, "svg.hashsalt": key}):
        fig = Figure(figsize=(5.4, 3.35))
        ax = fig.subplots()
        fig.subplots_adjust(left=.25, right=.96, bottom=.19, top=.87)
        positions = np.arange(len(datasets))
        for rank, offset, color, marker in ((24, -.12, "#16756c", "o"), (2, .12, "#81518c", "s")):
            rows = group.loc[rank].loc[datasets]
            y = positions + offset
            ax.hlines(y, rows.lower_95_pp, rows.upper_95_pp, color=color, lw=1.5)
            ax.plot(rows.delta_pp, y, marker, color=color, ms=4.8, label=f"Rank {rank}")
        ax.axvline(0, color="#697775", lw=.9)
        ax.grid(axis="x", color=GRID)
        ax.set(yticks=positions, yticklabels=names, xlabel="Broken minus intact MAE (SoH points)",
               xlim=limits, ylim=(len(datasets) - .6, -.55))
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
        return _svg(fig, key)


def context_section(out, manifest):
    if manifest.get("complete") is not True:
        raise ValueError("The paired context controls require completed scoring")
    scores = pd.read_csv(out / "condition_scores.csv")
    pairs = pd.read_csv(out / "paired_contrasts.csv")
    stability = pd.read_csv(out / "stability.csv")
    group = ["slice", "cohort", "dataset", "rank"]
    pivot = scores.pivot(index=group, columns="condition", values="ensemble_mae_pp")
    differences = pairs.pivot(index=group, columns="contrast", values="delta_pp")
    if not pivot.index.equals(differences.index):
        raise ValueError("Context scores and paired intervals cover different groups")
    reconstructed = np.column_stack([pivot[c[0]] - pivot[c[2]] for c in CONTRASTS])
    if not np.allclose(reconstructed, differences[list(CONTRASTS)], rtol=0, atol=1e-8):
        raise ValueError("Paired differences disagree with the context condition errors")
    if not np.isfinite(pairs[["lower_95_pp", "upper_95_pp"]]).all().all() or (pairs.lower_95_pp > pairs.upper_95_pp).any():
        raise ValueError("Invalid paired cell-bootstrap intervals")

    means = pivot.xs(MACRO, level="dataset")
    counts = scores[scores.condition.eq("A") & scores.dataset.eq(MACRO)].set_index(["slice", "cohort", "rank"])
    macro = pairs[pairs.dataset.eq(MACRO)].set_index(["slice", "cohort", "rank", "contrast"])
    primary = macro.loc[("all", "external", 24, "D-C")]
    electrical = macro.loc[("all", "external", 24, "B-A")]
    replication = macro.loc[("all", "external", 2, "D-C")]
    primary_clean = macro.loc[("timing_clear", "external", 24, "D-C")]
    condition_rows, paired_rows = [], []
    for split, label in SLICES.items():
        for cohort, title in COHORTS.items():
            for rank in RANKS:
                idx = (split, cohort, rank)
                n = counts.loc[idx]
                condition_rows.append([title, rank, label, int(n.cells), f"{int(n.queries):,}",
                                       *[f"{means.loc[idx, c]:.3f}" for c in CONDITIONS]])
                paired_rows.append([title, rank, label, *[interval(macro.loc[(*idx, c)]) for c in CONTRASTS]])
    cohort_table = render_table(["Cohort", "Rank", "Queries included", "Cells", "Queries",
                                 *[f"{c} · {name}" for c, name in CONDITIONS.items()]],
                                condition_rows, "Five-seed ensemble MAE in SoH percentage points")
    upper = max(.1, float(means.xs("all", level="slice").to_numpy().max()) * 1.17)
    error_charts = "".join(f"<figure><h4>{label} cells</h4>{condition_plot(means, c, upper)}</figure>"
                           for c, label in COHORTS.items())
    paired_table = render_table(["Cohort", "Rank", "Queries included", "Electrical inputs (B−A)",
                                 "Chronological order (C−A)", "Correct pairing (D−C)"],
                                paired_rows, "Change in MAE and 95% paired cell-bootstrap interval (SoH points)")
    plotted = pairs[pairs["slice"].eq("all") & pairs.contrast.eq("D-C")]
    left = min(0, plotted.lower_95_pp.min(), plotted.delta_pp.min())
    right = max(0, plotted.upper_95_pp.max(), plotted.delta_pp.max())
    pad = max((right-left)*.07, .0001)
    charts = "".join(f"<figure><h4>{label} cells</h4>{pairing_plot(plotted, c, (left-pad, right+pad))}</figure>"
                     for c, label in COHORTS.items())

    draws = stability[stability.dataset.eq(MACRO) & stability["slice"].eq("all") &
                      stability.condition.isin(["C", "D"])].pivot(
        index=["cohort", "rank", "seed", "draw"], columns="condition", values="mae_pp")
    gap = draws.D - draws.C
    stability_rows = []
    for cohort, title in COHORTS.items():
        for rank in RANKS:
            g = gap.loc[(cohort, rank)]
            across_draws = g.loc[0].reindex([0, 1, 2])
            across_seeds = g.xs(-1, level="draw").reindex(SEEDS)
            if across_draws.isna().any() or across_seeds.isna().any():
                raise ValueError("Missing shuffle or individual-seed stability scores")
            stability_rows.append([title, rank, *[f"{x:+.4f}" for x in across_draws],
                                   f"{across_seeds.min():+.4f} to {across_seeds.max():+.4f}"])
    repeat_table = render_table(["Cohort", "Rank", "Shuffle 1", "Shuffle 2", "Shuffle 3", "Five individual fits, range"],
                                stability_rows, "Broken minus intact MAE across shuffles and fitted seeds")
    links = "".join(download_file(out / filename, label, prefix="context_") for filename, label in FILES.items())
    references = ""
    reference_file = out / "query_only" / "reference_scores.csv"
    if reference_file.is_file():
        ref = pd.read_csv(reference_file)
        ref = ref[ref.dataset.eq(MACRO)].set_index(["slice", "cohort", "method"]).sort_index()
        rows = []
        for split, label in SLICES.items():
            for cohort, title in COHORTS.items():
                n = counts.loc[(split, cohort, 24)]
                group_ref = ref.loc[(split, cohort)]
                if not (group_ref.cells.eq(n.cells) & group_ref.queries.eq(n.queries)).all():
                    raise ValueError("The query-only references use different held-out cells or queries")
                rows.append([title, label, f"{group_ref.loc['query_only_mlp', 'mae_pp']:.3f}",
                             f"{group_ref.loc['last_label', 'mae_pp']:.3f}", f"{means.loc[(split, cohort, 24), 'A']:.3f}",
                             f"{means.loc[(split, cohort, 2), 'A']:.3f}"])
        ref_table = render_table(["Cohort", "Queries included", "Query-only MLP", "Latest SoH",
                                  "Correct context · Rank 24", "Correct context · Rank 2"], rows,
                                 "Reference predictions on identical query targets, MAE in SoH points")
        references = f"""<h3>How well can the query clip predict health on its own?</h3>
        <p>A separately trained multilayer perceptron uses the 12 query electrical features. It uses the
        same training cells, five seeds, and 100-epoch budget. The latest-SoH reference copies the most
        recent supplied label. D−C provides the within-checkpoint test of whether the older pairs matter.</p>{ref_table}"""
        links += download_file(reference_file, "Query-only and latest-SoH references", prefix="context_")
        curve_file = reference_file.with_name("training_history.csv")
        if curve_file.is_file():
            checkpoint = read_json(reference_file.with_name("selection.json"))
            curves = pd.read_csv(curve_file).sort_values(["seed", "epoch"])
            expected = pd.MultiIndex.from_product([SEEDS, range(1, checkpoint["epochs"] + 1)], names=["seed", "epoch"])
            if (checkpoint["training_pack"] != manifest["training_pack"] or checkpoint["seeds"] != list(SEEDS)
                    or not curves.set_index(["seed", "epoch"]).index.equals(expected)):
                raise ValueError("Query-only learning curves differ from the scored split or seed set")
            retained = pd.DataFrame(checkpoint["retained"]).set_index("seed")
            curves["selected"] = curves.epoch.eq(curves.seed.map(retained.epoch))
            best = curves.loc[curves.selected].set_index("seed").validation_mae_pp
            np.testing.assert_allclose(best, retained.validation_mae_pp)
            np.testing.assert_allclose(best, curves.groupby("seed").validation_mae_pp.min())
            curves["mode"] = "query_only"
            legend = "".join(f'<span><i style="background:{color}"></i>Seed {seed}</span>'
                             for seed, color in zip(SEEDS, SEED_COLORS, strict=True))
            figures = "".join(f"<figure><h4>{label}</h4>{history_plot(curves, 'query_only', metric)}</figure>"
                              for label, metric in (("Training loss", "training_huber_pp"), ("Validation MAE", "validation_mae_pp")))
            references += f"""<details id="query-only-training"><summary>Query-only MLP training and validation curves</summary>
            <p>Each line follows one seed. Open circles mark its lowest validation MAE.</p>
            <p class="legend">{legend}</p><div class="plots">{figures}</div></details>"""
            links += download_file(curve_file, "Query-only learning curves", prefix="query_only_")
    return f"""<section id="context-controls"><h2>Do matched electrical clips and health labels help?</h2>
    <p>On external cells with the validation-selected rank 24, the change in MAE after breaking older clip–label
    pairs was <strong>{primary.delta_pp:+.4f} SoH points</strong> (95% paired interval
    {primary.lower_95_pp:+.4f} to {primary.upper_95_pp:+.4f}). {pairing_interpretation(primary)}
    At exploratory rank 2 the change was {interval(replication)}.</p>
    <p>With rank 24, correct context gave {means.loc[('all', 'external', 24), 'A']:.3f} points of
    external MAE. Supplying just the SoH history gave {means.loc[('all', 'external', 24), 'B']:.3f}
    points, a paired change of {interval(electrical)}.</p>
    <p>Shuffling the older clips with their labels changed external MAE from
    {means.loc[('all', 'external', 24), 'A']:.3f} to {means.loc[('all', 'external', 24), 'C']:.3f} at rank 24
    and from {means.loc[('all', 'external', 2), 'A']:.3f} to {means.loc[('all', 'external', 2), 'C']:.3f}
    at rank 2.</p>
    <p>Each saved checkpoint predicted one hidden SoH per query with 20 earlier same-cell clips.
    All four conditions used identical query targets and fixed model weights. Rank 2 was chosen for a
    follow-up after performance on these external datasets had been examined.</p>
    <ul><li><b>A · Correct context.</b> All 20 chronological clip–label pairs and the query’s electrical features.</li>
    <li><b>B · SoH history only.</b> The adapters were tuned with electrical inputs. At inference they
    receive only the 20 chronological SoH labels as a univariate series.</li>
    <li><b>C · Shuffled intact pairs.</b> Shuffle the oldest 19 clips with their own labels. Keep the latest pair
    fixed and retain the query’s electrical features.</li>
    <li><b>D · Broken pairs.</b> Keep C’s exact label sequence and the latest pair. Reassign the 19
    older electrical clips so that every one is paired with a different label position.</li></ul>
    <h3>Prediction error under each context condition</h3>
    <div class="plots">{error_charts}</div>
    <p class="note">Both panels use all queries and the same linear scale starting at zero.
    Shorter bars indicate more accurate predictions.</p>{cohort_table}
    <h3>Effect of breaking the older pairs</h3>
    <p>D−C isolates alignment under shuffled order. Positive values favor intact pairs. B−A measures the
    effect of removing both support and query electrical features from a model tuned with those inputs.
    C−A changes the temporal order of the older SoH labels and electrical vectors together.
    The most recent pair stays fixed in A, C, and D.</p>
    <div class="plots">{charts}</div>
    <p class="note">Points show the mean change in error. Lines show 95% intervals from
    {manifest['bootstrap_draws']:,} paired bootstrap draws of cells within each dataset. Queries from the same
    cell stay together. Both panels use the same linear scale. A dataset with one test cell has no
    within-dataset cell variation in this interval.</p>
    {paired_table}
    <p>Timing-clear queries use only support labels available by the end of the query clip.
    In that subset the external rank-24 pairing effect was {interval(primary_clean)} SoH points.</p>
    <details><summary>Variation across three shuffles and five fitted seeds</summary>{repeat_table}</details>
    {references}
    <p>For each query and shuffle, we averaged predictions across training seeds 282–286 before computing
    absolute error. Conditions C and D use three paired randomizations per query, shared across ranks and
    seeds. We averaged their absolute errors across shuffles, then averaged queries within cells, cells
    within datasets, and datasets equally within each cohort. Individual-seed rows use each fit on its own.</p>
    <div class="downloads">{links}</div></section>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR / CONTEXT_DIR)
    args = parser.parse_args()
    out = args.results
    body = context_section(out, read_json(out / "score_manifest.json"))
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>Battery health · Context controls</title>
    <style>{STYLE_SHEET}</style></head><body><main><div class="hero"><h1>Battery-health context controls</h1>
    <p>Chronos-2 · 75% split · 20 earlier clips · Five fitted seeds</p></div>{body}</main></body></html>"""
    pending = out / "report.html.tmp"
    pending.write_text(html, encoding="utf-8")
    pending.replace(out / "report.html")
    print(out / "report.html")


if __name__ == "__main__":
    main()
