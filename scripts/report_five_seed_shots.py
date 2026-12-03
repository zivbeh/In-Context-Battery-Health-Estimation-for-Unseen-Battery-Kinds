"""Make an offline, self-contained report from the completed five-seed shot study."""

import argparse
import base64
import hashlib
import json
from html import escape
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure

from battery_icl.paths import PROCESSED_DIR, RESULTS_DIR
from one_query_report_charts import GRID, STYLE, _svg
from report_one_query_stability import download, render_table


KS = (1, 2, 5, 10, 20)
SEEDS = (282, 283, 284, 285, 286)
MODES = {"head": "Embedding head", "lora": "Rank-16 LoRA", "full": "Full fine-tuning"}
NAMES = {"nasa": "NASA Randomized Battery Usage", "stanford_nca": "Stanford Dynamic Cycling",
         "stanford_lg": "Stanford LG M50T", "rwth": "RWTH Drive Cycle",
         "equal_dataset_mean": "Equal-dataset average", "cmu": "CMU", "kit": "KIT",
         "lyon": "Lyon", "tum": "TUM", "xjtu": "XJTU"}
REFERENCES = {"frozen": "Frozen Chronos-2", "last_label": "Last support SoH", "support_mean": "Support mean"}
SEED_COLORS = ("#155b75", "#ac5723", "#17826b", "#74549b", "#85566c")


def name(kind):
    return NAMES.get(kind, str(kind))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def download_file(path, label, *, prefix=""):
    mime = "application/json" if path.suffix == ".json" else "text/csv"
    content = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f'<a href="data:{mime};base64,{content}" download="{escape(prefix + path.name)}">'
            f'{escape(label)} ↓</a>')


def point(v):
    return f"{float(v):.2f}"


def mean_sd(row):
    return f"{point(row.seed_mean_mae_pp)} ± {point(row.seed_sd_mae_pp)}"


def series(rows, **conditions):
    for column, key in conditions.items():
        rows = rows.loc[rows[column] == key]
    return rows.set_index("shots").sort_index()


def cohort_plot(rows, kind, maximum):
    direct = series(rows, dataset=kind, method="lora", scope="final")
    prior = series(rows, dataset=kind, method="prior_lora", scope="final")
    x = np.arange(len(KS))
    y = direct.seed_mean_mae_pp.to_numpy()
    spread = direct.seed_sd_mae_pp.to_numpy()
    with rc_context({**STYLE, "svg.hashsalt": f"shots-{kind}"}):
        fig = Figure(figsize=(5.5, 3.1))
        ax = fig.subplots()
        fig.subplots_adjust(left=.145, right=.96, bottom=.2, top=.94)
        ax.fill_between(x, y - spread, y + spread, color="#16756c", alpha=.17)
        ax.plot(x, y, color="#16756c", marker="o", ms=5, lw=2.2, label="Current training, five seeds")
        ix = [KS.index(k) for k in prior.index]
        ax.plot(ix, prior.seed_mean_mae_pp, ls="--", marker="s", ms=4, lw=1.4,
                color="#66656f", markerfacecolor="white", label="Earlier training, three seeds")
        ax.set(xticks=x, xticklabels=KS, xlabel="Earlier labeled clips (K)",
               ylabel="Mean absolute SoH error (points)", ylim=(0, maximum), xlim=(-.2, 4.2))
        ax.grid(axis="y", color=GRID)
        return _svg(fig, f"shots-{kind}")


def read_histories(fit_dir, selection):
    histories, checkpoints = [], []
    for mode in MODES:
        selected = selection["modes"][mode]["runs"]
        if sorted(r["seed"] for r in selected) != list(SEEDS):
            raise ValueError(f"Expected five complete fits for {mode}")
        for run in selected:
            curve = pd.read_csv(fit_dir / run["dir"] / "curve.csv")
            epoch = int(run["best_epoch"])
            if len(curve) != run["epochs_run"] or int(curve.loc[curve.validation_macro_mae_pp.idxmin(), "epoch"]) != epoch:
                raise ValueError(f"History disagrees with {mode} seed {run['seed']} checkpoint")
            curve["mode"], curve["seed"], curve["selected"] = mode, run["seed"], curve.epoch == epoch
            histories.append(curve)
            checkpoints.append((MODES[mode], run["seed"], epoch, point(run["best_validation_mae_pp"]),
                                point(curve.training_huber_pp.iloc[-1])))
    return pd.concat(histories, ignore_index=True), checkpoints


def history_plot(history, mode, field, references=()):
    validation = field.startswith("validation")
    key = f"history-{mode}-{field}"
    grouped = history.loc[history["mode"] == mode].groupby("seed")
    with rc_context({**STYLE, "svg.hashsalt": key}):
        fig = Figure(figsize=(5.5, 3.05))
        ax = fig.subplots()
        fig.subplots_adjust(left=.145, right=.97, bottom=.20, top=.94)
        for seed, color in zip(SEEDS, SEED_COLORS, strict=True):
            row = grouped.get_group(seed)
            ax.plot(row.epoch, row[field], color=color, marker="o", ms=2.8, lw=1.4)
            if validation:
                chosen = row[row.selected]
                ax.scatter(chosen.epoch, chosen[field], s=85, marker="o", facecolor="none",
                           edgecolor=color, lw=1.4, zorder=4)
        for _, previous_history, color, lines, _ in references:
            previous = previous_history.loc[previous_history["mode"] == mode].groupby("epoch")[field].mean()
            ax.plot(previous.index, previous, color=color, ls=lines, lw=2.1)
        limit = int(history.epoch.max())
        interval = 10 if limit >= 40 else 3
        ticks = sorted({1, limit, *range(interval, limit + 1, interval)})
        ax.set(xticks=ticks, xlabel="Epoch", ylabel="Validation MAE (SoH points)" if validation
               else "Training loss (smooth L1)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID)
        return _svg(fig, key)


def observed_training_clips(train_pack, subset, selection, cells):
    """Replay the saved cyclic schedule to count distinct physical clips shown to each seed."""
    from run_five_seed import BalancedFiveShotSchedule

    csv_path = train_pack.with_suffix(".csv")
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != subset["subset_csv_sha256"]:
        raise ValueError("Clip-index CSV differs from the subset manifest")
    identifiers = ["split", "dataset", "cell", "shots", "query_index"]
    records = pd.read_csv(csv_path, usecols=[*identifiers, "support_indices"])
    if not cells[identifiers].equals(records[identifiers]):
        raise ValueError("Archive rows and clip-index CSV rows do not align")
    episodes = SimpleNamespace(split=cells.split.to_numpy(), kind=cells.dataset.to_numpy(),
                               cell=cells.cell.to_numpy(), query=cells.query_index.to_numpy(),
                               shots=cells.shots.to_numpy())
    schedule = BalancedFiveShotSchedule(episodes, selection["per_kind_per_epoch"])
    clip_codes = np.full((len(cells), max(KS) + 1), -1, dtype=np.int64)
    cell_codes = pd.factorize(pd.MultiIndex.from_frame(cells[["dataset", "cell"]]))[0]
    for row in records.loc[schedule.train].itertuples():
        # Use the same physical key as the subset manifest: dataset, cell, archive index.
        positions = [row.query_index, *json.loads(row.support_indices)]
        if len(positions) != 1 + row.shots or min(positions) < 0 or max(positions) >= 2**32:
            raise ValueError("Invalid training clip indices")
        clip_codes[row.Index, :len(positions)] = (int(cell_codes[row.Index]) << 32) + np.asarray(positions)
    counts = []
    for seed in selection["seeds"]:
        rows = np.concatenate([schedule.epoch(seed, epoch) for epoch in range(1, selection["epochs"] + 1)])
        ids = np.unique(clip_codes[np.unique(rows)])
        counts.append(int(np.count_nonzero(ids >= 0)))
    return counts


def primary_section(scores, bootstrap, manifest, kinds, k_lock, one_shot_movement):
    primary = scores.query("cohort == 'external' and scope == 'final'")
    macro = series(primary, dataset="equal_dataset_mean", method="lora")
    if tuple(macro.index) != KS:
        raise ValueError("Incomplete primary LoRA results")
    fewer = sum(series(primary, dataset=k, method="lora").loc[20, "seed_mean_mae_pp"]
                < series(primary, dataset=k, method="lora").loc[1, "seed_mean_mae_pp"] for k in kinds)
    reference = primary.query("method in ['lora','prior_lora'] and dataset != 'equal_dataset_mean'")
    upper = float((reference.seed_mean_mae_pp + reference.seed_sd_mae_pp).max()) * 1.08
    figures, table_rows = [], []
    for k in kinds:
        n = int(manifest["external_cells"][k])
        figures.append(f'<figure><h3>{escape(name(k))}</h3><p>{n} cells · final query</p>'
                       f'{cohort_plot(primary, k, upper)}</figure>')
    for k in [*kinds, "equal_dataset_mean"]:
        results = series(primary, dataset=k, method="lora")
        table_rows.append([name(k), *[mean_sd(results.loc[shot]) for shot in KS]])
    contrasts = bootstrap.query("dataset == 'equal_dataset_mean'")
    last = contrasts.query("from_k == 10 and to_k == 20").iloc[0]
    location = ("entirely below zero" if last.upper_95_pp < 0 else
                "entirely above zero" if last.lower_95_pp > 0 else "across zero")
    ci_rows = [(f"{d.from_k} → {d.to_k}", f"{d.delta_mae_pp:+.2f}",
                f"[{d.lower_95_pp:+.2f}, {d.upper_95_pp:+.2f}]", f"{d.improved_cells} / {d.cells}")
               for d in contrasts.itertuples()]
    cell_rows = [(name(d.dataset), f"{d.from_k} → {d.to_k}", f"{d.delta_mae_pp:+.2f}",
                  f"[{d.lower_95_pp:+.2f}, {d.upper_95_pp:+.2f}]", f"{d.improved_cells} / {d.cells}")
                 for d in bootstrap.itertuples() if d.dataset in kinds and d.to_k == 20]
    preferred = int(k_lock["selected_k"])
    return f"""
    <section id="shots"><h2>Does LoRA benefit from more labeled clips?</h2>
    <p>Across {len(kinds)} external datasets, equally weighted, average individual-fit MAE was
    <strong>{macro.loc[1, 'seed_mean_mae_pp']:.2f} points at K = 1</strong> and
    <strong>{macro.loc[20, 'seed_mean_mae_pp']:.2f} at K = 20</strong>.
    Error was lower at twenty shots in {fewer} of the {len(kinds)} datasets. At one shot the LoRA ensemble’s
    predictions differed from the last support SoH by {one_shot_movement:.4f} points on average across
    the external cells.</p>
    <p>Before external scoring, validation selected <strong>K = {preferred}</strong> with
    {k_lock['validation_mae_pp'][str(preferred)]:.2f} points of mean validation error. On the external sets,
    that support count gave {macro.loc[preferred, 'seed_mean_mae_pp']:.2f} ±
    {macro.loc[preferred, 'seed_sd_mae_pp']:.2f} points across the five fits.</p>
    <p class="note">Solid green lines show the mean error across five training seeds. Shading spans one sample standard
    deviation across fits. Dashed gray lines give the earlier three-seed LoRA mean where matching K values exist.
    Both axes use a shared scale across panels. Each tick denotes a tested support count.</p>
    <div class="plots">{''.join(figures)}</div>
    {render_table(["Dataset", *[f"K = {x}" for x in KS]], table_rows, "LoRA final-query MAE, mean ± seed SD (SoH points)")}
    <h3>Paired change on the same batteries</h3>
    {render_table(["Change in K","Ensemble MAE change (pp)","95% cell interval","Cells improved"],ci_rows,
                  "Difference in error after averaging each cell’s five seed predictions; negative is better")}
    <p>Moving from ten earlier clips to twenty changed the ensemble’s error by {last.delta_mae_pp:+.2f}
    points. The 95% interval extended {location} ({last.lower_95_pp:+.2f} to {last.upper_95_pp:+.2f} points).</p>
    <p class="note">The intervals use 5,000 draws of cells with replacement within each dataset and then average dataset
    means equally. They measure cell-sampling uncertainty conditional on the fitted ensemble and these datasets.
    The shading above measures variation across training seeds.</p>
    <details><summary>Does twenty-shot performance improve within each dataset?</summary>
    {render_table(["Dataset","Change in K","Ensemble change (pp)","95% cell interval","Cells improved"],
                  cell_rows, "Matched changes from one or ten labeled clips to twenty")}
    </details></section>"""


def audit_section(audit, cell_counts):
    splits = audit["k20_splits"]
    final = audit["matched_final_k20"]
    final_cells = final["endpoints"]
    rows = []
    for key, label in (("train", "Eligible training targets in the archive"), ("validation", "Validation"),
                       ("seen_test", "Test on new cells from the training datasets")):
        rows.append((label, splits[key]["either"], splits[key]["endpoints"]))
    rows.extend([("External test, final query", final["either"], final_cells),
                 ("External test, all three positions", splits["external_matched"]["either"],
                  splits["external_matched"]["endpoints"])])
    counts = [(label, f"{affected:,}", f"{total:,}", f"{100 * affected / total:.2f}%")
              for label, affected, total in rows]
    cases = sorted(audit["matched_affected"], key=lambda case: (case["position"], case["cell"]))
    final_names = " and ".join(escape(case["cell"]) for case in cases if case["position"] == 100)
    case_rows = [(case["cell"], f'{case["position"]}%', f'{case["days_after_query_end"]:.2f}')
                 for case in cases]
    train = splits["train"]
    peak_kinds = ", ".join(name(k) for k,d in audit["k20_train_by_kind"].items() if d["peak"])
    peak_detail = f" ({peak_kinds})" if peak_kinds else ""
    exposure_detail = ""
    scheduled = audit.get("scheduled_k20_exposure")
    if scheduled:
        rows = [(str(item["seed"]), f"{item['unique']['either']:,}", f"{item['unique']['endpoints']:,}")
                for item in scheduled["by_seed"]]
        exposure_detail = render_table(["Seed", "Affected 20-shot targets used", "Distinct 20-shot targets used"],
                                       rows, f"Actual training exposure over {scheduled['epochs']} epochs, shared by all methods at each seed")
    return f"""<section id="audit"><h2>Were the support labels available at prediction time?</h2>
    <p>The {cell_counts['train']} training cells, {cell_counts['validation']} validation cells,
    {cell_counts['seen_test']} familiar-dataset test cells and {final_cells}
    external test cells had disjoint cell IDs. Each prediction used the completed query clip’s current
    and voltage with its own SoH hidden. Validation determined checkpoint selection and the preferred K.</p>
    <p>A support clip’s SoH may only become available after its electrical signal has been recorded.
    Each label interpolates between two capacity tests and uses the highest capacity
    recorded for that cell as its reference. Either calculation can require a measurement from after
    the query. The audit counted only measurements used to construct a support label. Later measurements
    used solely to score a hidden target were excluded.</p>
    {render_table(["Split", "Affected queries", "Queries checked", "Share"], counts,
                  "20 shots · at least one support label relied on a measurement after the completed query")}
    <p>The final external queries are included in the three-position row. Each cell and time is counted once
    across seeds. The training row audits every archived 20-shot episode, including any that a particular
    seed’s training schedule skipped. On the training split, later tests used in interpolation affected {train["interpolation"]:,}
    queries. The full-record peak capacity became available after the query for {train["peak"]:,}
    training endpoints{peak_detail}. Each retained checkpoint used only the training completed up to its
    selected epoch.</p>{exposure_detail}
    <p>All {len(cases)} affected external query times came from Stanford LG, at every tested K.
    They include the final queries for {final_names}.
    Both additional RWTH cells in the separate limited-support analysis also used post-query diagnostics
    at their feasible K values.</p>
    <details><summary>Timing of the affected Stanford LG queries</summary>
    {render_table(["Cell", "Query position", "Days after query completion"], case_rows,
                  "Delay until the required diagnostic became available on the dataset’s recording clock")}
    </details>
    <h3>What if the labels had to be ready by the end of the early half?</h3>
    <p>At K = 20, <strong>{final["final_post_cutoff"]} of {final_cells} final queries</strong> used at least one support
    label that required a diagnostic after that earlier cutoff. The support clips themselves all met the
    cutoff. Most of those diagnostics were complete by the time of prediction.</p>
    <p>NASA and Stanford Dynamic Cycling had been evaluated in previous runs. Earlier project experiments
    also used both Stanford cohorts for development, and Stanford Dynamic Cycling’s voltage bounds came
    from that dataset’s quantiles. For an online evaluation, fix each cell’s reference capacity at its
    initial measurement and rebuild supports using only diagnostics complete by the chosen deadline.
    The effect on MAE requires a new fit and evaluation.</p></section>"""


def scope_section(scores, comparison, kinds, timing, current_label):
    rows = []
    for kind in [*kinds,"equal_dataset_mean"]:
        repeated = series(scores, cohort="external", dataset=kind, scope="three_positions", method="lora")
        rows.append([name(kind), *[point(repeated.loc[k, "ensemble_mae_pp"]) for k in KS]])
    previous = comparison.query("scope == 'final' and dataset == 'equal_dataset_mean'")
    if "cohort" in previous.columns:
        previous = previous[previous.cohort == "external"]
    changes = [(int(d.shots), point(d.previous_3seed_ensemble_mae_pp), point(d.expanded_3seed_ensemble_mae_pp),
                f"{d.delta_pp:+.2f}") for d in previous.sort_values("shots").itertuples()]
    return f"""<section id="cohorts"><h2>Performance at earlier test times</h2>
    <p>The secondary analysis evaluates three queries per eligible cell, nearest 50%, 75%, and 100% of
    elapsed recording time. Each requires one estimate. The support set is formed from the earlier half of the record
    available up to that query. Predictions are never fed into the next query. The three errors from one cell are
    correlated and are averaged before computing dataset-level results.</p>
    <p>{escape(timing)}</p>
    <p class="note">The final RWTH queries were a median of 0.44 days from the nearest capacity reference
    (range 0.42–4.50 days), with 7.17–26.46 days between neighboring checks. Four earlier queries interpolated
    between reference checks more than 90 days apart. The longest interval was 282.59 days, so the reference
    SoH for these earlier queries is less tightly constrained.</p>
    {render_table(["Dataset", *[f"K = {k}" for k in KS]], rows, "LoRA five-seed ensemble MAE across all three time positions (SoH points)")}
    <h3>Comparison with the earlier three-seed study</h3>
    <p>The runs below use seeds 282, 283 and 284 in both ensembles and identical final queries at the support counts
    present in both studies. Changes combine the effects of training data, the shot schedule, and training duration.</p>
    {render_table(["K","Earlier study",current_label,"Change (pp)"], changes, "Equal-dataset external MAE, matched three-seed ensembles")}
    </section>"""


def methods_section(scores, kinds):
    blocks = []
    familiar = sorted(set(scores.loc[scores.cohort == "familiar", "dataset"]) - {"equal_dataset_mean"})
    for cohort, names in (("external", [*kinds, "equal_dataset_mean"]),
                          ("familiar", ["equal_dataset_mean", *familiar])):
        for kind in names:
            group = scores[(scores.cohort == cohort) & (scores.scope == "final") & (scores.dataset == kind)]
            rows = []
            for method, label in {**MODES, **REFERENCES}.items():
                result = series(group, method=method)
                if tuple(result.index) != KS:
                    raise ValueError(f"Missing {kind}, {method} scores")
                rows.append([label, *[point(result.loc[k, "ensemble_mae_pp"]) for k in KS]])
            caption = name(kind) if kind != "equal_dataset_mean" else f"{cohort.capitalize()} datasets, equally weighted"
            blocks.append(render_table(["Method", *[f"K = {k}" for k in KS]], rows, caption))
    return f"""<section id="methods"><h2>How do the other models compare?</h2>
    <p>Each trained method uses its five-seed ensemble. The frozen model uses the native pretrained head.
    The two references copy the latest support label or average the supplied labels. The familiar-dataset
    results use held-out physical cells from the five training datasets.</p>
    <details><summary>Final-query errors by method, dataset and K</summary>{''.join(blocks)}</details></section>"""


def epoch_comparison_section(scores, intervals, short_lock, long_lock, history, short_history, plan):
    from one_query_report_charts import METHODS

    fixed_k = int(short_lock["selected_k"])
    macro = scores.query("cohort == 'external' and dataset == 'equal_dataset_mean'").set_index(["method", "shots"])
    paired = intervals.set_index(["method", "shots"])
    lora = macro.loc[("lora", fixed_k)]
    change = paired.loc[("lora", fixed_k)]
    if change.upper_95_pp < 0:
        inference = "The interval favors the longer run."
    elif change.lower_95_pp > 0:
        inference = "The interval favors the shorter run."
    else:
        inference = "The interval spans zero, so the test cells do not establish a benefit from longer training."
    summary = (f"At K = {fixed_k}, the support count selected by the 50-epoch run, LoRA’s external ensemble MAE "
               f"went from <strong>{lora.mae_50ep_pp:.2f} to {lora.mae_100ep_pp:.2f} SoH points</strong>. "
               f"The paired change was {change.delta_pp:+.2f} points (95% cell interval "
               f"{change.lower_95_pp:+.2f} to {change.upper_95_pp:+.2f}). {inference}")
    grid = np.arange(len(KS))
    with rc_context({**STYLE, "svg.hashsalt": "epoch-change"}):
        fig = Figure(figsize=(7.7, 3.35))
        ax = fig.subplots()
        fig.subplots_adjust(left=.13, right=.97, top=.83, bottom=.21)
        ax.axhline(0, color="#627477", ls="--", lw=1)
        for offset, mode in zip((-.18, 0, .18), MODES, strict=True):
            label, color, marker = METHODS[mode]
            values = paired.loc[mode].loc[list(KS)]
            y = values.delta_pp.to_numpy()
            # Percentile bounds need not enclose the point estimate.
            ax.vlines(grid + offset, values.lower_95_pp, values.upper_95_pp, color=color, lw=1.7)
            ax.plot(grid + offset, y, marker=marker, ls="none", color=color, ms=5, label=label)
        ax.set(xticks=grid, xticklabels=KS, xlabel="Earlier labeled clips (K)",
               ylabel="MAE change (SoH points)", xlim=(-.45, len(KS) - .55))
        ax.grid(axis="y", color=GRID)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), frameon=False, ncol=3, fontsize=9)
        chart = _svg(fig, "epoch-change")
    rows, fixed_rows = [], []
    for mode, label in MODES.items():
        for shot in KS:
            row, interval = macro.loc[(mode, shot)], paired.loc[(mode, shot)]
            metrics = (point(row.mae_50ep_pp), point(row.mae_100ep_pp), f"{interval.delta_pp:+.2f}",
                       f"[{interval.lower_95_pp:+.2f}, {interval.upper_95_pp:+.2f}]")
            rows.append((label, shot, *metrics))
            if shot == fixed_k:
                fixed_rows.append((label, *metrics))
    val_rows = []
    overlap_keys = ["mode", "seed", "epoch"]
    reference = short_history.set_index(overlap_keys).sort_index()
    repeated = history.loc[history.epoch <= 50].set_index(overlap_keys).sort_index()
    if not reference.index.equals(repeated.index):
        raise ValueError("First 50 epochs do not align by method, seed and epoch")
    common_metrics = ["training_huber_pp", "validation_macro_mae_pp"]
    differences = (repeated[common_metrics] - reference[common_metrics]).abs()
    if not np.isfinite(differences.to_numpy()).all():
        raise ValueError("A repeated fit contains non-finite metrics")
    max_validation_difference = differences.validation_macro_mae_pp.max()
    prefix_note = ("The first 50 epochs reproduced every saved training loss and validation MAE exactly."
                   if differences.to_numpy().max() == 0 else
                   f"The two runs were fitted independently. Across matching seeds, methods and epochs 1–50, "
                   f"the largest difference in validation MAE was {max_validation_difference:.3g} SoH points.")
    for mode, label in MODES.items():
        short = short_history.loc[(short_history["mode"] == mode) & short_history.selected]
        long = history.loc[(history["mode"] == mode) & history.selected]
        val_rows.append((label, point(short.validation_macro_mae_pp.mean()), point(long.validation_macro_mae_pp.mean()),
                         f"{sum(long.epoch > 50)} / {len(long)}"))
    locked_rows = []
    for epoch, lock, field in [(50, short_lock, "mae_50ep_pp"), (100, long_lock, "mae_100ep_pp")]:
        k = int(lock["selected_k"])
        locked_rows.append((epoch, k, point(lock["validation_mae_pp"][str(k)]), point(macro.loc[("lora", k), field])))
    targets = sum(plan["training_endpoints"].values())
    n_per_epoch = len(plan["training_endpoints"]) * plan["per_kind_per_epoch"]
    steps = ceil(n_per_epoch / plan["batch_size"])
    section = f"""<section id="epochs"><h2>What changed after 50 more epochs?</h2>
    <p>Both runs used the same {targets:,} training targets, five seeds, initialization and training settings.
    The epoch limit doubled from 50 to 100. Each fit therefore had {100 * n_per_epoch:,} example presentations and
    {100 * steps:,} optimizer updates, up from {50 * n_per_epoch:,} and {50 * steps:,}. Each run retained its lowest-validation-error checkpoint.
    {prefix_note}</p>
    {render_table(["Method", "50 epochs", "100 epochs", "Change (pp)", "95% cell interval"], fixed_rows,
                  f"External ensemble MAE at K = {fixed_k}, in SoH percentage points")}
    <figure class="epoch-contrast"><h3>Change in final-query error by support count</h3>{chart}
    <figcaption class="note">Values below zero favor 100 epochs. Each marker compares five-seed ensembles on the
    same external cells at the same K. Bars are paired 95% intervals from 5,000 draws of cells with replacement
    within each dataset. The four dataset means carry equal weight.</figcaption></figure>
    <details><summary>External ensemble MAE and paired intervals for all methods and shot counts</summary>
    {render_table(["Method", "K", "50 epochs", "100 epochs", "Change (pp)", "95% cell interval"], rows,
                  "Final-query ensemble MAE in SoH percentage points")}</details>
    {render_table(["Method", "50-epoch budget", "100-epoch budget", "Best epoch above 50"], val_rows,
                  "Validation MAE at the retained checkpoint, averaged across the five seeds and all K")}
    {render_table(["Epoch budget", "Selected K", "Mean validation MAE", "External ensemble MAE"], locked_rows,
                  "LoRA support count selected separately on validation for each training budget")}
    <p><a href="#training">View individual training and validation curves.</a></p></section>"""
    return section, summary


def training_section(history, checkpoints, selection, cell_counts, current_label, references=()):
    swatches = "".join(f'<span><i style="background:{c}"></i>Seed {seed}</span>'
                       for seed, c in zip(SEEDS, SEED_COLORS, strict=True))
    groups = []
    for mode, label in MODES.items():
        plots = "".join(f'<figure><h4>{title}</h4>{history_plot(history,mode,metric,references)}</figure>'
                        for title,metric in [("Training loss","training_huber_pp"),("Validation error","validation_macro_mae_pp")])
        groups.append(f'<h3>{label}</h3><div class="plots">{plots}</div>')
    all_targets = sum(selection["training_endpoints"].values())
    excluded = sum(selection["incomplete_endpoints_excluded"].values())
    excluded_note = (f"An additional {excluded:,} training targets had fewer than twenty eligible supports."
                     if excluded else "")
    target_counts = ", ".join(f"{name(kind)} {count:,}" for kind,count in selection["training_endpoints"].items())
    epochs = selection["epochs"]
    per_epoch = selection["per_kind_per_epoch"] * len(selection["training_endpoints"])
    steps = ceil(per_epoch / selection["batch_size"])
    configs = selection["configs"]
    shot_coverage = {}
    for count in selection["training_endpoints"].values():
        visits, remainder = divmod(epochs * selection["per_kind_per_epoch"], count)
        for n_visits, n_targets in [(visits, count - remainder), (visits + 1, remainder)]:
            if n_targets:
                n_shots = min(len(KS), n_visits)
                shot_coverage[n_shots] = shot_coverage.get(n_shots, 0) + n_targets
    measured = selection.get("targets_by_shot_coverage")
    if measured is not None and {int(k): v for k,v in measured.items()} != shot_coverage:
        raise ValueError("Scheduled target/K coverage does not match the saved training plan")
    if set(shot_coverage) == {len(KS)}:
        exposure_note = "By the end of training, every target had appeared with all five support counts."
    else:
        observed = ", ".join(f"{n_targets:,} targets at {n_shots} of {len(KS)} support counts"
                             for n_shots, n_targets in sorted(shot_coverage.items()))
        used = sum(n_shots * n_targets for n_shots, n_targets in shot_coverage.items())
        exposure_note = (f"By the end of training, each seed had seen {observed}. This covers {used:,} of "
                         f"{all_targets * len(KS):,} possible target and support-count combinations.")
    historical_curve = ""
    if references:
        lines = ", ".join(f"{description} for {label}" for label, _, _, _, description in references)
        historical_curve = (f" The five solid lines show individual seeds for {current_label}. Reference "
                            f"lines show the five-seed mean at each epoch, {lines}. Each ends at its epoch budget.")
    duration_summary = ""
    if len(references) > 1:
        short_epochs = min(int(curves.epoch.max()) for _,curves,_,_,_ in references)
        if short_epochs == epochs:
            short_epochs = epochs // 2
        rows = []
        for mode, label in MODES.items():
            all_histories = [(current_label, history), *[(lbl, hist) for lbl,hist,_,_,_ in references]]
            for arm, curves in all_histories:
                run = curves.loc[curves["mode"] == mode]
                best = run[run.selected]
                last_epoch = int(run.epoch.max())
                final = run.loc[run.epoch == last_epoch, "validation_macro_mae_pp"].mean()
                selected = best.validation_macro_mae_pp.mean()
                late = f"{int((best.epoch > short_epochs).sum())} / {len(best)}" if last_epoch > short_epochs else "—"
                rows.append([label, arm, late, point(selected), point(final), f"{final-selected:+.2f}"])
        duration_summary = render_table(["Model", "Target budget and epochs", f"Selected after epoch {short_epochs}",
                                         "Selected MAE", "Final MAE", "Final minus selected"], rows,
                                        "Validation MAE by training budget, averaged across five seeds (SoH points)")
    return f"""<section id="training"><h2>Training and checkpoint stability</h2>
    <p>Each of the 15 models started from the pretrained Chronos-2 checkpoint. Training drew on {all_targets:,}
    distinct target clips from {cell_counts['train']} physical cells. Each of {epochs} epochs used
    {selection['per_kind_per_epoch']:,} targets from each of the five training datasets, totaling
    {epochs * per_epoch:,} example presentations and {epochs * steps:,} optimizer steps per fit.
    {exposure_note} Checkpoints were retained at the epoch with the lowest validation error.
    The head learning rate was {configs['head']['lr']:g}, rank-{configs['lora']['rank']} LoRA used
    {configs['lora']['lr']:g}, and full fine-tuning used {configs['full']['lr']:g}.</p>
    <p>The complete target pools contained {target_counts}. {excluded_note}</p>{duration_summary}
    <div class="legend">{swatches}</div>
    <p class="note">The objective is smooth L1 on SoH percentage-point errors with a 1-point transition.
    Validation MAE weights each represented dataset and K equally. Rings mark the checkpoint used to score each fit.
    The frozen baseline has no optimization history.{historical_curve}</p>{''.join(groups)}
    <details><summary>Selected checkpoints for all 15 fits</summary>
    {render_table(["Model","Seed","Selected epoch","Validation MAE (pp)","Final training loss"],
                  checkpoints, "Minimum validation MAE within each run")}</details></section>"""


STYLE_SHEET = """
:root{--ink:#183538;--muted:#506363;--line:#cad4ce;--teal:#106d63;--paper:#f6f7f3}
*{box-sizing:border-box}html{scroll-padding-top:16px}body{margin:0;color:var(--ink);background:var(--paper);
font:16px/1.52 'Inter','Source Sans 3','Segoe UI',Arial,sans-serif;font-variant-numeric:tabular-nums}
header{border-bottom:1px solid var(--line)}main,nav{max-width:1140px;margin:auto;padding:0 clamp(17px,4vw,54px)}
nav{display:flex;flex-wrap:wrap;align-items:center;gap:16px;min-height:48px;font-size:14px}nav b{margin-right:auto}
a{color:var(--teal);text-underline-offset:.23em}nav a{text-decoration:none}a:hover{text-decoration:underline}
h1,h2{font-family:'STIX Two Text',Georgia,serif;line-height:1.08;font-weight:500;letter-spacing:-.035em;text-wrap:balance}
h1{font-size:clamp(37px,5vw,64px);max-width:900px;margin:0}h2{font-size:clamp(28px,3.2vw,38px);margin:0 0 12px}
h3{margin:22px 0 5px;font-size:19px}h4{font-size:16px;margin:0}.hero{padding:37px 0 24px}.hero p,p{max-width:94ch}
.hero p{font-size:18px;color:var(--muted)}section{padding:26px 0;border-top:1px solid var(--line)}
.hero .result{border-left:3px solid var(--teal);padding:6px 0 6px 14px;color:var(--ink)}
.epoch-contrast{max-width:775px}.epoch-contrast figcaption{margin:6px 9px 10px}
.plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:13px}figure{min-width:0;margin:0;
background:white;border:1px solid var(--line);border-radius:5px;padding:10px 8px 3px}
figure h3,figure h4,figure p{margin:2px 9px 3px}figure p,.note{color:var(--muted);font-size:14px}
.table-wrap{overflow-x:auto;margin-top:14px}table{border-collapse:collapse;width:100%;background:#fff;font-size:14px}
caption{text-align:left;font-size:14px;font-weight:650;color:var(--muted);padding:0 0 6px}
th,td{text-align:right;padding:7px 8px;border-bottom:1px solid #e3e8e4}th:first-child,td:first-child{text-align:left}
thead{background:#e7eeea}details{border-top:1px solid var(--line);padding:10px 0}summary{font-weight:650;cursor:pointer}
.legend,.downloads{display:flex;gap:10px 18px;flex-wrap:wrap}.legend span{font-size:13px}.legend i{display:inline-block;
width:15px;height:3px;vertical-align:middle;margin-right:5px}.downloads a{font-size:14px}
@media(max-width:740px){.plots{grid-template-columns:1fr}nav{gap:9px;font-size:12px}td,th{white-space:nowrap;padding:4px 6px}
.hero,section{padding:20px 0}.hero p{font-size:16px}}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, default=RESULTS_DIR / "one_query_five_seed")
    parser.add_argument("--full-fit", type=Path, help="Completed 100%% data run to compare with a subset")
    parser.add_argument("--short-fit", type=Path, help="Shorter reference fit on the current or comparison subset")
    parser.add_argument("--other-subset-fit", type=Path,
                        help="Same-duration fit on a smaller subset, matched on optimizer updates")
    parser.add_argument("--matched-subset-fits", nargs=2, type=Path, metavar=("REFERENCE_A", "REFERENCE_B"),
                        help="Compare the 50%% primary run with equal-budget 10%% and 25%% runs")
    parser.add_argument("--epoch-reference", type=Path,
                        help="50-epoch fit on the same 50%% pool as the 100-epoch fit; keep the earlier fraction comparison")
    parser.add_argument("--train-pack", type=Path, help="Training archive (defaults to the fit's matching processed folder)")
    parser.add_argument("--external-pack", type=Path, default=PROCESSED_DIR / "five_seed_external" / "episodes.npz")
    args = parser.parse_args()
    if args.short_fit is not None and args.full_fit is None:
        parser.error("--short-fit requires --full-fit")
    if args.other_subset_fit is not None and (args.full_fit is None or args.short_fit is None):
        parser.error("--other-subset-fit requires --full-fit and --short-fit")
    if args.matched_subset_fits and any((args.full_fit, args.short_fit, args.other_subset_fit)):
        parser.error("Choose either --matched-subset-fits or the historical --full-fit comparison")
    if args.epoch_reference and not args.matched_subset_fits:
        parser.error("--epoch-reference requires the earlier 10% and 25% runs via --matched-subset-fits")
    folder = args.fit
    train_pack = args.train_pack or PROCESSED_DIR / folder.name / "episodes.npz"
    selection = json.loads((folder / "selection.json").read_text())
    manifest = json.loads((folder / "test_manifest.json").read_text())
    k_lock = json.loads((folder / "validation_lora_k.json").read_text())
    audit_bytes = (folder / "label_timing_audit.json").read_bytes()
    audit = json.loads(audit_bytes)
    if any(audit["episode_pack_sha256"][key] != manifest[key + "_pack"] for key in ("training", "external")):
        raise ValueError("Label timing audit and scored episode archives differ")
    scheduled = audit.get("scheduled_k20_exposure")
    if scheduled and scheduled["plan_sha256"] != hashlib.sha256((folder / "plan.json").read_bytes()).hexdigest():
        raise ValueError("Scheduled label audit and training plan differ")
    if not selection["complete"] or manifest["seeds"] != list(SEEDS) or manifest["shots"] != list(KS):
        raise ValueError("Report requires all five seeds and all five shot counts")
    train_hash = hashlib.sha256(train_pack.read_bytes()).hexdigest()
    if train_hash != manifest["training_pack"] or train_hash != selection["episode_pack_sha256"]:
        raise ValueError("The supplied training archive differs from the fitted or scored archive")
    with np.load(train_pack, allow_pickle=False) as packed:
        cells = pd.DataFrame({key: packed[key] for key in ("split", "dataset", "cell", "shots", "query_index")})
    cell_counts = cells[cells.shots == max(KS)].drop_duplicates(["split", "dataset", "cell"]).groupby("split").size()
    if audit["k20_splits"]["train"]["endpoints"] != sum(selection["training_endpoints"].values()):
        raise ValueError("Training endpoint count differs between label audit and training selection")
    scores = pd.read_csv(folder / "test_scores.csv")
    changes = pd.read_csv(folder / "lora_paired_shot_changes.csv")
    comparison = pd.read_csv(folder / "lora_same_seed_comparison.csv")
    ensemble = pd.read_csv(folder / "ensemble_predictions.csv")
    one = ensemble.query("cohort == 'external' and position == 100 and shots == 1").pivot(
        index=["dataset", "cell"], columns="method", values="prediction")
    one_shot_movement = (one.lora - one.last_label).abs().mean() * 100
    history, checkpoints = read_histories(folder, selection)
    kinds = sorted(manifest["external_cells"], key=lambda k: list(NAMES).index(k) if k in NAMES else 999)
    subset_path = train_pack.with_name("subset_manifest.json")
    compare_subsets = args.full_fit is not None or args.matched_subset_fits is not None
    if subset_path.is_file() and not compare_subsets:
        raise ValueError("A subset report requires --full-fit or --matched-subset-fits")
    data_section, volume_downloads, coverage_note, references = "", [], "", []
    current_label = "Current study"
    volume_link = ""
    epoch_summary = ""
    if compare_subsets:
        subset = json.loads(subset_path.read_text())
        full_targets = int(subset["complete_training_endpoints"])
        current_pct = round(100 * sum(selection["training_endpoints"].values()) / full_targets)
        if subset.get("target_percent", current_pct) != current_pct:
            raise ValueError("Subset percentage disagrees with training endpoint counts")
        current_label = f"{current_pct}% targets, {selection['epochs']} epochs"
        if args.matched_subset_fits:
            from five_seed_matched_budgets import compare_matched_budgets

            if args.epoch_reference:
                from five_seed_data_comparison import _load_arm
                from five_seed_epoch_comparison import compare_epoch_budgets

                short_folder = args.epoch_reference
                short_plan, short_manifest, short_lock = _load_arm(short_folder)
                epoch_scores, epoch_intervals = compare_epoch_budgets(short_folder, folder)
                short_history, _ = read_histories(short_folder, short_plan)
                epoch_section, epoch_summary = epoch_comparison_section(
                    epoch_scores, epoch_intervals, short_lock, k_lock, history, short_history, selection)
                previous_section, volume_downloads = compare_matched_budgets(
                    pd.read_csv(short_folder / "test_scores.csv"), pd.read_csv(short_folder / "ensemble_predictions.csv"),
                    short_manifest, subset, short_plan, short_lock, kinds, args.matched_subset_fits)
                data_section = epoch_section + previous_section
                volume_downloads.extend([(epoch_scores, "matched_epoch_scores", "50- and 100-epoch scores"),
                                         (epoch_intervals, "matched_epoch_intervals", "Paired epoch intervals")])
                curve_specs = [(short_folder, "50epoch_training_history", "#30383c", "--", "dashed black")]
            else:
                data_section, volume_downloads = compare_matched_budgets(
                    scores, ensemble, manifest, subset, selection, k_lock, kinds, args.matched_subset_fits)
                curve_specs = [(path, "", color, ls, description) for path,(color,ls,description) in zip(
                    args.matched_subset_fits, [("#30383c", "--", "dashed black"), ("#534595", "-.", "dash-dotted violet")],
                    strict=True)]
        else:
            from five_seed_data_comparison import compare_training_data

            data_section, volume_downloads = compare_training_data(scores, ensemble, manifest, args.full_fit,
                                                                   subset, selection, k_lock, kinds, args.short_fit,
                                                                   other_subset_folder=args.other_subset_fit)
            curve_specs = [(args.full_fit, "full_training_history", "#30383c", "--", "dashed black"),
                           (args.other_subset_fit, "other_subset_training_history", "#534595", "-.", "dash-dotted violet"),
                           (args.short_fit, "short_training_history", "#ac5328", ":", "dotted orange")]
        covered = subset["training_clip_coverage"]
        reduced, original = covered["subset"], covered["parent_complete"]
        support_fraction = reduced["target_or_support"] / original["target_or_support"]
        coverage_note = (f"<p>The {current_pct}% limit applies to prediction targets. Including all available earlier "
                         f"supports, the archive contains {reduced['target_or_support']:,} distinct clips versus "
                         f"{original['target_or_support']:,} in the parent archive ({support_fraction:.1%}). "
                         f"The corresponding counts of distinct support clips are {reduced['supports']:,} "
                         f"and {original['supports']:,}.</p>")
        if any(int(k) < len(KS) and n for k,n in selection.get("targets_by_shot_coverage", {}).items()):
            shown = observed_training_clips(train_pack, subset, selection, cells)
            coverage_note += (f"<p>Over all {selection['epochs']} epochs, the five seeds used "
                              f"{min(shown):,}–{max(shown):,} distinct clips each. This counts each clip once, "
                              "whether it appeared as a query, as a support, or in both roles.</p>")
        elif args.epoch_reference and selection["episode_visit_counts"].get("0", 0) == 0:
            coverage_note += (f"<p>Every seed used all {reduced['target_or_support']:,} of those training clips "
                              f"during the {selection['epochs']} epochs.</p>")
        for fit_dir, filename, color, linestyle, description in curve_specs:
            if fit_dir is None:
                continue
            plan = json.loads((fit_dir / "selection.json").read_text())
            pct = round(100 * sum(plan["training_endpoints"].values()) / full_targets)
            filename = filename or f"{pct}pct_training_history"
            arm_label = f"{pct}% targets, {plan['epochs']} epochs"
            curves, _ = read_histories(fit_dir, plan)
            references.append((arm_label, curves, color, linestyle, description))
            volume_downloads.append((curves, filename, f"Training history, {arm_label}"))
        volume_link = '<a href="#data-volume">Training budgets</a>'
        if args.epoch_reference:
            volume_link = '<a href="#epochs">50 vs 100 epochs</a><a href="#data-volume">Training fractions</a>'
    census = pd.read_csv(args.external_pack.with_name("cells.csv"))
    rwth_census = census[census.dataset == "rwth"]
    with np.load(args.external_pack, allow_pickle=False) as data:
        rwth = (data["dataset"] == "rwth") & (data["shots"] == 20) & data["complete_3"]
        positions, actual = data["position"][rwth], data["achieved_pct"][rwth]
    windows = []
    for target in (50, 75):
        times = actual[positions == target]
        if times.size:
            windows.append(f"{target}% target, median {np.median(times):.1f}% (range {times.min():.1f}–{times.max():.1f}%)")
    timing = (f"On RWTH, {rwth_census.matched_final.sum()} of {len(rwth_census)} available cells supplied twenty "
              f"earlier labeled clips for the final query, and {rwth_census.complete_3.sum()} supplied all three "
              "evaluation positions. Actual query times were measured as a fraction of the full recording. "
              + ". ".join(windows) + ".")
    parts = [data_section, audit_section(audit, cell_counts),
             primary_section(scores, changes, manifest, kinds, k_lock, one_shot_movement),
             scope_section(scores, comparison, kinds, timing, current_label),
             methods_section(scores, kinds),
             training_section(history, checkpoints, selection, cell_counts, current_label, references)]
    downloads = [(scores, "test_scores", "All scores"), (pd.read_csv(folder / "test_by_seed.csv"), "test_by_seed", "Scores by seed"),
                 (changes, "lora_paired_shot_changes", "Paired shot changes"),
                 (comparison, "lora_same_seed_comparison", "Historical three-seed comparison"),
                 (history, "training_history", "Current training history"), *volume_downloads]
    links = "".join(download(frame, filename, label) for frame, filename, label in downloads)
    json_downloads = [(audit_bytes, "label_timing_audit.json", "Label timing audit")]
    if compare_subsets:
        json_downloads.append((subset_path.read_bytes(), "subset_manifest.json", "Training subset manifest"))
    for blob, filename, label in json_downloads:
        encoded = base64.b64encode(blob).decode("ascii")
        links += f'<a href="data:application/json;base64,{encoded}" download="{filename}">{label} (JSON) ↓</a>'
    n_cells = sum(manifest["external_cells"].values())
    selected_k = int(k_lock["selected_k"])
    primary_mae = series(scores, cohort="external", scope="final", dataset="equal_dataset_mean",
                         method="lora").loc[selected_k, "ensemble_mae_pp"]
    heading = (f"Battery health with {current_pct}% of the training targets over {selection['epochs']} epochs" if compare_subsets
               else "Battery health from one to twenty labeled clips")
    headline = (epoch_summary or
                f"Validation selected {selected_k} earlier labeled clips. With that many clips, the five-seed LoRA "
                f"ensemble achieved a mean absolute error of <strong>{primary_mae:.2f} SoH percentage points</strong> "
                f"on the final query, weighting all {len(kinds)} datasets equally.")
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>{heading} · Chronos-2</title><style>{STYLE_SHEET}</style></head><body>
    <header><nav aria-label="Report sections"><b>CS 282 · Battery health</b>{volume_link}<a href="#audit">Leakage audit</a><a href="#shots">LoRA shots</a>
    <a href="#cohorts">Test times</a><a href="#methods">Methods</a><a href="#training">Training</a></nav></header>
    <main><div class="hero"><h1>{heading}</h1>
    <p class="result"><strong>Retrospective result.</strong> {headline} Some support labels used later capacity tests.
    <a href="#audit">See which predictions were affected.</a></p>{coverage_note}
    <p>Each trained method was evaluated across five seeds on {n_cells} cells from {len(kinds)} external datasets.
    The primary evaluation estimates the final query clip’s current state of health from that clip’s electrical features
    and earlier labeled examples from the same battery. Every shot count and model sees the same query.</p>
    <p>Eligible support clips come from the first half of the elapsed time up to each query. K = 1 uses the latest
    eligible clip. For K ≥ 2, the first and last eligible clips anchor a uniform time grid, and each interior
    grid point takes the nearest distinct clip. The intermediate clips can change as K changes.</p></div>
    {''.join(parts)}<section><h2>Download the results</h2><div class="downloads">{links}</div>
    </section></main></body></html>"""
    history.to_csv(folder / "training_history.csv", index=False)
    for frame, filename, _ in volume_downloads:
        if not filename.endswith("_training_history"):
            frame.to_csv(folder / f"{filename}.csv", index=False)
    (folder / "report.html").write_text(html, encoding="utf-8")
    print(folder / "report.html")


if __name__ == "__main__":
    main()
