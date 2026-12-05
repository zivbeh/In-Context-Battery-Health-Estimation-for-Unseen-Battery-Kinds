"""Score and render the fixed-K cross-cell donor experiment on matched targets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure

from battery_icl.paths import RESULTS_DIR
from one_query_report_charts import GRID, STYLE, _svg
from report_five_seed_shots import STYLE_SHEET, download_file, name, read_json
from report_one_query_stability import render_table
from score_context_controls import BOOT_DRAWS, BOOT_SEED, MACRO, QUERY, SEEDS, sha256


CROSS_CELL_DIR = "one_query_cross_cell_75pct"
COHORTS = ("external", "familiar")
CELL = ["dataset", "cell"]
METHODS = {
    "cross": "Cross-cell LoRA",
    "same": "Same-cell LoRA",
    "archive": "Archived same-cell LoRA",
    "query_only": "Query-only MLP",
    "donor_mean": "Donor mean SoH",
    "donor_last": "Donor final SoH",
    "own_last": "Target’s last support SoH",
}
FILES = {
    "scores.csv": "MAE by dataset", "paired_contrasts.csv": "Paired differences and intervals",
    "cell_scores.csv": "MAE by target cell", "seed_scores.csv": "Individual fitted seeds",
    "donor_sensitivity.csv": "Sensitivity to donor choice", "donor_cell_scores.csv": "Donor-level errors",
    "training_history.csv": "Epoch histories", "validation_checkpoints.csv": "Selected checkpoints",
    "donor_pack_manifest.json": "Donor protocol", "donor_assignments.csv": "Donor assignments",
    "donor_library.csv": "Donor clip indices", "score_manifest.json": "Scoring manifest",
}
DRAW = "donor_draw"
TRAIN_ARMS = {"cross": ("Cross-cell", "#126774"), "same": ("Same-cell", "#a15128")}


def predictions(frame, prefix):
    return frame[[f"{prefix}{seed}" for seed in SEEDS]].to_numpy(dtype=float)


def check_panel(frame, cohort):
    if frame[[*QUERY, "donor_cell", DRAW]].isna().any().any() or frame.duplicated([*QUERY, DRAW]).any():
        raise ValueError(f"Missing or duplicate target/donor keys in {cohort}")
    if frame.cell.eq(frame.donor_cell).any() or ("cohort" in frame and not frame.cohort.eq(cohort).all()):
        raise ValueError(f"Invalid donor identity or cohort in {cohort}")
    if set(frame[DRAW]) != {0, 1, 2} or not frame.groupby(QUERY).size().eq(3).all():
        raise ValueError(f"Every target query needs three distinct donor draws in {cohort}")
    panels = frame[[*CELL, DRAW, "donor_cell"]].drop_duplicates()
    if panels.duplicated([*CELL, DRAW]).any() or panels.duplicated([*CELL, "donor_cell"]).any():
        raise ValueError(f"The three donors must be distinct and fixed across all queries of a cell in {cohort}")
    if "target_fold" in frame and "donor_fold" in frame and cohort == "external":
        if frame.target_fold.eq(frame.donor_fold).any():
            raise ValueError("External targets must use donors from another fold")
    for col in ["true_soh", *[f"same_{s}" for s in SEEDS]]:
        if not frame.groupby(QUERY)[col].nunique(dropna=False).eq(1).all():
            raise ValueError(f"{col} varies across donors for identical targets")


def load_reference(path, cohort, prefix, *, archived):
    columns = [*QUERY, "true_soh", *[f"{prefix}{s}" for s in SEEDS]]
    kwargs = {"filters": [("shots", "=", 20)]} if archived else {}
    if archived:
        columns.append("control__last_label")
    frame = pd.read_parquet(path, columns=columns, **kwargs)
    if cohort == "familiar":
        frame = frame.loc[~frame.dataset.eq("tum")]
    if frame.duplicated(QUERY).any():
        raise ValueError(f"Duplicate reference targets in {path}")
    return frame.set_index(QUERY).sort_index()


def score_cohort(frame, archived, query_only, cohort):
    """Take the seed ensemble within donor, then score, then average donors per query."""
    check_panel(frame, cohort)
    target = frame.drop_duplicates(QUERY).set_index(QUERY).sort_index()
    for ref in (archived, query_only):
        if not target.index.equals(ref.index):
            raise ValueError(f"Unmatched reference query keys in {cohort}")
        np.testing.assert_allclose(target.true_soh, ref.true_soh, rtol=0, atol=1e-7)
    query_ids = pd.MultiIndex.from_frame(frame[QUERY])
    forecasts = {
        "cross": predictions(frame, "cross_"),
        "same": predictions(frame, "same_"),
        "archive": predictions(archived.reindex(query_ids), "24__lora__"),
        "query_only": predictions(query_only.reindex(query_ids), "query_only_"),
        "donor_mean": frame.donor_mean.to_numpy(dtype=float)[:, None],
        "donor_last": frame.donor_last.to_numpy(dtype=float)[:, None],
        "own_last": archived["control__last_label"].reindex(query_ids).to_numpy(dtype=float)[:, None],
    }
    truth = frame.true_soh.to_numpy(dtype=float)
    if not np.isfinite(truth).all() or not all(np.isfinite(p).all() for p in forecasts.values()):
        raise ValueError(f"Missing or nonfinite truth or prediction in {cohort}")
    losses = frame[[*QUERY, DRAW, "donor_cell"]].copy()
    seed_errors = {}
    for method, pred in forecasts.items():
        losses[method] = 100 * np.abs(pred.mean(axis=1) - truth)
        if pred.shape[1] > 1:
            for i, seed in enumerate(SEEDS):
                seed_errors[(method, seed)] = 100 * np.abs(pred[:, i] - truth)
    # Each query has exactly three equally weighted donors fixed across its target cell.
    per_query = losses.groupby(QUERY, sort=True)[list(METHODS)].mean()
    cells = per_query.groupby(level=CELL).mean()
    cells["queries"] = per_query.groupby(level=CELL).size()
    counts = cells.groupby(level="dataset").queries.agg(["size", "sum"]).rename(
        columns={"size": "cells", "sum": "queries"})
    counts.loc[MACRO] = counts.sum()

    def macro(frame):
        result = frame.groupby(level="dataset").mean()
        result.loc[MACRO] = result.mean()
        return result

    scores = macro(cells[list(METHODS)]).rename_axis("dataset").reset_index().melt(
        id_vars="dataset", var_name="method", value_name="mae_pp").join(counts, on="dataset")
    per_seed = pd.DataFrame(seed_errors, index=query_ids).groupby(level=QUERY).mean().groupby(level=CELL).mean()
    seed_scores = macro(per_seed).T.rename_axis(index=["method", "seed"], columns="dataset").reset_index().melt(
        id_vars=["method", "seed"], var_name="dataset", value_name="mae_pp")
    donor = losses.groupby([*CELL, DRAW, "donor_cell"])[["cross", "donor_mean", "donor_last"]].mean()
    donor["queries"] = cells.queries.reindex(donor.index.droplevel([DRAW, "donor_cell"])).to_numpy()
    # Per-target-cell range preserves the meaning of donor sensitivity when draw 0
    # denotes a different physical donor for each target.
    spread = donor.cross.groupby(level=CELL).agg(["min", "max"])
    spread["range"] = spread["max"] - spread["min"]
    for draw in (0, 1, 2):
        spread[f"draw_{draw}"] = donor.cross.xs(draw, level=DRAW).droplevel("donor_cell")
    sensitivity = macro(spread).rename(columns={
        "min": "mean_best_donor_mae_pp", "max": "mean_worst_donor_mae_pp",
        "range": "mean_cell_donor_range_pp",
        **{f"draw_{d}": f"draw_{d}_mae_pp" for d in range(3)}}).reset_index()
    tables = {"scores": scores, "paired_contrasts": paired_intervals(cells), "cell_scores": cells.reset_index(),
              "seed_scores": seed_scores, "donor_cell_scores": donor.reset_index(), "donor_sensitivity": sensitivity}
    return {key: value.assign(cohort=cohort) for key, value in tables.items()}


def paired_intervals(cells):
    """Paired target-cell bootstrap, conditional on the three sampled donor assignments."""
    rng = np.random.default_rng(BOOT_SEED)
    refs = [method for method in METHODS if method != "cross"]
    points, boot_means, rows = [], [], []

    def append(dataset, point, samples, n_cells, n_queries):
        lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
        for i, ref in enumerate(refs):
            rows.append(dict(dataset=dataset, reference=ref, cells=n_cells, queries=n_queries,
                             delta_pp=point[i], lower_95_pp=lo[i], upper_95_pp=hi[i]))

    for dataset, block in cells.groupby(level="dataset", sort=True):
        delta = block[["cross"]].to_numpy() - block[refs].to_numpy()
        indices = rng.integers(len(block), size=(BOOT_DRAWS, len(block)))
        estimates = delta[indices].mean(axis=1)
        point = delta.mean(axis=0)
        append(dataset, point, estimates, len(block), int(block.queries.sum()))
        points.append(point)
        boot_means.append(estimates)
    append(MACRO, np.mean(points, axis=0), np.mean(boot_means, axis=0), len(cells), int(cells.queries.sum()))
    return pd.DataFrame(rows)


def difference_plot(paired, cohort, limits, *, donor_only=False):
    key = f"cross-cell-{'donor' if donor_only else 'differences'}-{cohort}"
    sliced = paired[paired.cohort.eq(cohort)].set_index(["reference", "dataset"])
    datasets = [MACRO, *sorted(set(sliced.index.get_level_values("dataset")) - {MACRO})]
    with rc_context({**STYLE, "svg.hashsalt": key}):
        fig = Figure(figsize=(5.6, 3.5))
        ax = fig.subplots()
        fig.subplots_adjust(left=.33, bottom=.20, top=.83, right=.98)
        y = np.arange(len(datasets))
        series = (("donor_mean", 0, "o", "#126774"),) if donor_only else (
            ("same", -.15, "o", "#126774"), ("query_only", .15, "s", "#a15128"))
        for reference, offset, marker, color in series:
            part = sliced.loc[reference].loc[datasets]
            ax.hlines(y + offset, part.lower_95_pp, part.upper_95_pp, color=color, lw=1.4)
            ax.plot(part.delta_pp, y + offset, ls="none", marker=marker, color=color, ms=5, label=METHODS[reference])
        short = {MACRO: "Cohort average", "nasa": "NASA", "rwth": "RWTH", "stanford_lg": "Stanford LG",
                 "stanford_nca": "Stanford NCA"}
        ax.set(xlim=limits, ylim=(len(y)-.5, -.5), yticks=y,
               yticklabels=[short.get(d, name(d)) for d in datasets],
               xlabel="Cross-cell minus donor mean MAE (SoH points)" if donor_only else
                      "Cross-cell minus reference MAE (SoH points)")
        ax.axvline(0, color="#54625f", ls="--", lw=1)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        if not donor_only:
            ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, fontsize=8, frameon=False)
        return _svg(fig, key).replace("<svg ", '<svg role="img" aria-label="Paired error differences by dataset" ', 1)


def history_plot(history, metric):
    key = f"cross-cell-{metric}"
    validation = metric == "validation_macro_mae_pp"
    with rc_context({**STYLE, "svg.hashsalt": key}):
        fig = Figure(figsize=(5.6, 3.2))
        ax = fig.subplots()
        fig.subplots_adjust(left=.16, right=.98, top=.86, bottom=.19)
        for arm, (label, color) in TRAIN_ARMS.items():
            series = history.loc[history.arm.eq(arm)].groupby("epoch")[metric].agg(["min", "mean", "max"])
            ax.fill_between(series.index.to_numpy(), series["min"].to_numpy(), series["max"].to_numpy(),
                            color=color, alpha=.14)
            ax.plot(series.index, series["mean"], color=color, label=label, lw=1.8)
        ax.set(xlabel="Epoch", ylabel="Validation MAE (SoH points)" if validation else "Training Huber loss")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False, fontsize=8.5)
        return _svg(fig, key).replace("<svg ", '<svg role="img" aria-label="Epoch histories for both LoRA arms" ', 1)


def check_history(history, retained):
    metrics = ["training_huber_pp", "validation_macro_mae_pp"]
    keys = ["arm", "seed"]
    expected = pd.MultiIndex.from_product([list(TRAIN_ARMS), SEEDS, range(1, 101)], names=[*keys, "epoch"])
    history_keys = history.set_index([*keys, "epoch"]).index.sort_values()
    if not history_keys.equals(expected.sort_values()) or not np.isfinite(history[metrics].to_numpy()).all():
        raise ValueError("Expected 100 finite epoch records for each arm and each of five fitted seeds")
    by_seed = retained.set_index(keys).sort_index()
    minima = history.groupby(keys).validation_macro_mae_pp.min().sort_index()
    if not by_seed.index.equals(minima.index):
        raise ValueError("Missing or duplicate retained checkpoints")
    selected = history.merge(retained, on=keys, validate="many_to_one")
    selected = selected.loc[selected.epoch.eq(selected.best_epoch)].set_index(keys).sort_index()
    if not selected.index.equals(minima.index):
        raise ValueError("Selected epoch does not exist in the recorded history")
    np.testing.assert_allclose(selected.validation_macro_mae_pp, minima, atol=1e-6, rtol=0)
    np.testing.assert_allclose(by_seed.best_validation_mae_pp, minima, atol=1e-6, rtol=0)


def interval_text(row):
    return f"{row.delta_pp:+.2f} [{row.lower_95_pp:+.2f}, {row.upper_95_pp:+.2f}]"


def cross_cell_section(out, manifest):
    """Embed the standalone experiment section in this or the historical offline report."""
    out = Path(out)
    if not manifest["complete"]:
        raise ValueError("Cross-cell scoring is incomplete")
    for filename, digest in manifest["files_sha256"].items():
        if sha256(out / filename) != digest:
            raise ValueError(f"Cross-cell report input changed after scoring: {filename}")
    scores = pd.read_csv(out / "scores.csv")
    paired = pd.read_csv(out / "paired_contrasts.csv")
    sensitivity = pd.read_csv(out / "donor_sensitivity.csv").set_index(["cohort", "dataset"])
    history = pd.read_csv(out / "training_history.csv")
    retained = pd.read_csv(out / "validation_checkpoints.csv")
    totals = scores[scores.method.eq("cross")].set_index(["cohort", "dataset"])
    mae = scores.pivot(index=["cohort", "dataset"], columns="method", values="mae_pp")
    pairs = paired.set_index(["cohort", "dataset", "reference"])
    error_rows, diff_rows, donor_rows = [], [], []
    for cohort in COHORTS:
        for dataset in [MACRO, *sorted(set(mae.loc[cohort].index) - {MACRO})]:
            idx = (cohort, dataset)
            title = "Equal-dataset average" if dataset == MACRO else name(dataset)
            cells = totals.loc[idx]
            prefix = [cohort.title(), title]
            error_rows.append([*prefix, int(cells.cells), f"{int(cells.queries):,}",
                               *[f"{mae.loc[idx, m]:.2f}" for m in METHODS]])
            diff_rows.append([*prefix, *[interval_text(pairs.loc[(*idx, r)]) for r in ("same", "query_only", "donor_mean")]])
            r = sensitivity.loc[idx]
            donor_rows.append([*prefix, *[f"{r[key]:.2f}" for key in
                               ("draw_0_mae_pp", "draw_1_mae_pp", "draw_2_mae_pp", "mean_cell_donor_range_pp")]])
    compact = render_table(["Method", "Familiar datasets", "Unseen datasets"], [
        [METHODS[m], f"{mae.loc[('familiar', MACRO), m]:.2f}", f"{mae.loc[('external', MACRO), m]:.2f}"]
        for m in ("cross", "donor_mean", "query_only", "same")],
        "Mean absolute error in state-of-health percentage points (lower is better)")
    errors = render_table(["Cohort", "Dataset", "Cells", "Queries", *METHODS.values()], error_rows,
                          "Mean absolute error in SoH percentage points. Lower is better.")
    differences = render_table(["Cohort", "Dataset", "vs. same-cell LoRA", "vs. query-only MLP", "vs. donor mean"],
                               diff_rows, "Cross-cell minus reference MAE with 95% paired target-cell intervals (SoH points)")
    donor_table = render_table(["Cohort", "Dataset", "Donor draw 1", "Donor draw 2", "Donor draw 3", "Within-cell range"],
                              donor_rows, "Cross-cell MAE for each donor assignment and mean within-target range (SoH points)")
    focus = paired[paired.reference.isin(["same", "query_only"])]
    left = min(0, focus.lower_95_pp.min(), focus.delta_pp.min())
    right = max(0, focus.upper_95_pp.max(), focus.delta_pp.max())
    pad = max(.1, (right-left)*.05)
    charts = "".join(f"<figure><h4>{c.title()} target cells</h4>{difference_plot(paired, c, (left-pad, right+pad))}</figure>"
                     for c in COHORTS)
    donor_differences = paired[paired.reference.eq("donor_mean")]
    low = min(0, donor_differences.lower_95_pp.min())
    high = max(0, donor_differences.upper_95_pp.max())
    margin = max(.1, (high - low) * .07)
    donor_charts = "".join(
        f"<figure><h4>{label}</h4>{difference_plot(paired, c, (low-margin, high+margin), donor_only=True)}</figure>"
        for c, label in (("familiar", "Held-out cells from familiar datasets"), ("external", "Cells from unseen datasets")))
    curves = "".join(f"<figure><h4>{label}</h4>{history_plot(history, key)}</figure>" for label, key in
                     (("Training loss", "training_huber_pp"), ("Validation error", "validation_macro_mae_pp")))
    epochs = render_table(["Context", "Seed", "Selected epoch", "Validation MAE (points)"],
                          [[TRAIN_ARMS[r.arm][0], int(r.seed), int(r.best_epoch), f"{r.best_validation_mae_pp:.3f}"]
                           for r in retained.sort_values(["arm", "seed"]).itertuples()],
                          "Lowest validation MAE for each fit")
    links = "".join(download_file(out / f, label, prefix="cross_cell_") for f, label in FILES.items())
    ext = mae.loc[("external", MACRO)]
    donor_gap = pairs.loc[("external", MACRO, "donor_mean")]
    relative = "lower" if donor_gap.delta_pp < 0 else "higher"
    seen_gap = pairs.loc[("familiar", MACRO, "donor_mean")]
    seen_direction = "lower" if seen_gap.delta_pp < 0 else "higher"
    outcome = (f"Across four unseen battery datasets, Chronos-2 averaged <strong>{ext['cross']:.2f} points</strong> "
               f"of error using 20 labeled clips from one donor battery. Simply predicting the mean of those labels "
               f"gave <strong>{ext['donor_mean']:.2f} points</strong>. The model’s error was {abs(donor_gap.delta_pp):.2f} "
               f"points {relative} (paired 95% interval for model minus mean {donor_gap.lower_95_pp:+.2f} to "
               f"{donor_gap.upper_95_pp:+.2f}). On held-out cells from familiar datasets, its error was "
               f"{abs(seen_gap.delta_pp):.2f} points {seen_direction} than the donor mean.")
    return f"""<section id="cross-cell"><h2>Can a different battery supply the health history?</h2>
    <p class="result">{outcome}</p>{compact}
    <p class="note">The familiar comparison has {int(totals.loc[('familiar', MACRO), 'queries']):,} queries from
    {int(totals.loc[('familiar', MACRO), 'cells'])} cells. The unseen comparison has
    {int(totals.loc[('external', MACRO), 'queries']):,} queries from {int(totals.loc[('external', MACRO), 'cells'])} cells.
    Each dataset contributes equally within its cohort.</p>
    <h3>Does Chronos-2 improve on the donor’s mean health?</h3><div class="plots">{donor_charts}</div>
    <p class="note">Each dot is the difference in mean absolute error on the same target cells.
    Values to the left of zero favor Chronos-2. Lines show 95% paired target-cell bootstrap intervals conditional
    on the assigned donors. KIT and Lyon each have a single familiar test cell.</p>
    <h3>What each prediction uses</h3>
    <p>Each prediction estimates the health of one finished 30-minute clip. Cross-cell LoRA receives its electrical
    measurements and 20 labeled clips from one other cell in the same dataset. The predictor sees no health
    measurements from the target cell. The donor is a previously characterized battery. Its 20 clips span its
    recorded lifetime, chosen by elapsed time independently of target age or health.</p>
    <p>The matched same-cell LoRA receives the same query and 20 earlier labeled clips from the target.
    Both arms were trained at K = 20 on the same development queries. The archived same-cell LoRA trained on
    mixed shot counts and is evaluated here at K = 20. The query-only MLP uses the query’s 12 electrical features.
    The donor mean and final SoH use only donor labels. The target’s last support SoH uses a measurement from the
    target itself.</p>
    <h3>Matched target errors</h3>
    <p>We averaged the five seed predictions for each donor, scored the absolute error, and then averaged the
    errors from three distinct donors. Each prediction uses 20 labels. We weighted clips equally within each cell,
    cells equally within each dataset, and the four datasets equally within each cohort.</p>
    <details><summary>Absolute errors for all seven methods by dataset</summary>{errors}</details><div class="plots">{charts}</div>
    <p class="note">Negative differences favor cross-cell LoRA. Each interval uses 5,000 paired resamples of
    target cells within each dataset with fixed donors and fitted models. Cells can share a donor. These intervals
    describe variability across sampled target cells conditional on the donor panel. KIT and Lyon each contribute
    one familiar target cell, so their intervals cannot estimate between-cell variability.</p>
    {differences}
    <h3>How much does the choice of donor matter?</h3>
    <p>Each target cell kept its same three donors for every query. The within-cell range is the difference between
    its highest and lowest MAE across the three donors, averaged over targets and datasets. Draw numbers index
    separate assignments for each target.</p>{donor_table}
    <h3 id="cross-cell-training">Training and validation of the matched models</h3>
    <p>Both rank-24 LoRA arms drew 240 distinct queries per development dataset per epoch from the same pool of
    28,132 training queries on 46 target cells. They used identical batches, query and value adapters with scale
    parameter α = 48, AdamW with a constant learning rate of 0.0002 and weight decay of 0.01, batch size 90,
    and Huber loss with a one-point threshold. Cross-cell training assigned eligible donors evenly across each
    training cell’s queries. Each of the six validation targets used one fixed training donor; 2,836 validation
    queries determined the best checkpoint separately for each fit.</p><p>Each arm trained for 100 epochs with
    seeds 282–286. The curves show the mean at each epoch and the shaded range across fits.</p>
    <div class="plots">{curves}</div><details><summary>Selected validation checkpoints</summary>{epochs}</details>
    <h3>What the comparison measures</h3>
    <p>Training used the five development datasets. The TUM highway cell supplied calibration data only for the
    TUM commuter training target. All 1,097 highway queries were excluded from every familiar-test comparison.
    The external datasets were held out of model fitting. In each one, donor cells came from outside the target’s
    fold and supplied labels at inference. This tests transfer to an unlabeled physical cell when characterized
    batteries from its dataset are available. A completely unlabeled new dataset is a different deployment setting.</p>
    <p>The paired LoRA arms measure the cost of replacing the target’s own history with another cell’s history
    during both fitting and prediction. The query-only MLP also changes model class, so that contrast alone cannot
    identify how much a learned LoRA model gains from donor labels. These external datasets were used in earlier
    project evaluations.</p><div class="downloads">{links}</div></section>"""


def score_run(out, archive_dir, query_dir):
    source = read_json(out / "inference_complete.json")
    protocol = read_json(out / "donor_pack_manifest.json")
    archived_manifest = read_json(archive_dir / "test_manifest.json")
    reference_hash = archived_manifest["training_pack"]
    if not source["complete"] or not archived_manifest["complete"] or list(SEEDS) != source["seeds"]:
        raise ValueError("Both experiments must be complete with the specified cross-cell seeds")
    if not all(value == reference_hash for value in (
            protocol["reference_packs"]["episodes"]["sha256"], source["training_pack"],
            read_json(query_dir / "selection.json")["training_pack"])):
        raise ValueError("Training query provenance differs across experiments")
    if source["cross_train_pack"] != protocol["packs"]["episodes"]["sha256"]:
        raise ValueError("Fitted models and scored protocol use different development packs")
    selection = read_json(out / "selection.json")
    if (not selection["complete"] or source["selection_sha256"] != sha256(out / "selection.json")
            or selection["training_history_sha256"] != sha256(out / "training_history.csv")):
        raise ValueError("Training selection or history changed after inference")
    history = pd.read_csv(out / "training_history.csv")
    retained = pd.read_csv(out / "validation_checkpoints.csv")
    check_history(history, retained)
    for filename, digest in protocol["inventory_sha256"].items():
        if sha256(out / filename) != digest:
            raise ValueError(f"Changed donor inventory: {filename}")
    inventory = pd.read_csv(out / "donor_assignments.csv", dtype={"cell": str, "donor_cell": str})
    grouped, archives_sha, query_sha = [], {}, {}
    for cohort in COHORTS:
        split = "seen_test" if cohort == "familiar" else "new_kind_test"
        path = out / f"{cohort}.parquet"
        if (source["predictions_sha256"][cohort] != sha256(path)
                or source["test_packs"][cohort] != protocol["packs"][cohort]["sha256"]
                or source["same_test_packs"][cohort] != protocol["reference_packs"][cohort]["sha256"]
                or source["same_test_packs"][cohort] != archived_manifest["test_packs"][cohort]):
            raise ValueError(f"Predictions or reference packs disagree with manifests for {cohort}")
        frame = pd.read_parquet(path)
        inv = inventory[inventory.split.eq(split)].copy()
        keys = [*CELL, "donor_cell", DRAW, "target_fold"]
        used = frame.groupby(keys).size().rename("n_queries").sort_index()
        pd.testing.assert_series_equal(used, inv.set_index(keys).n_queries.sort_index(), check_index_type=False)
        if cohort == "external" and inv.donor_fold.eq(inv.target_fold).any():
            raise ValueError("A target received a donor from the same held-out fold")
        archived_path = archive_dir / f"test_predictions_{cohort}.parquet"
        archived = load_reference(archived_path, cohort, "24__lora__", archived=True)
        query_path = query_dir / f"{cohort}.parquet"
        query_only = load_reference(query_path, cohort, "query_only_", archived=False)
        grouped.append(score_cohort(frame, archived, query_only, cohort))
        archives_sha[cohort], query_sha[cohort] = sha256(archived_path), sha256(query_path)
    hashes = {}
    for filename in ["training_history.csv", "validation_checkpoints.csv", "donor_pack_manifest.json",
                     *protocol["inventory_sha256"]]:
        hashes[filename] = sha256(out / filename)
    for table in grouped[0]:
        data = pd.concat([part[table] for part in grouped], ignore_index=True)
        data = data[["cohort", *data.columns.drop("cohort")]]
        path = out / f"{table}.csv"
        tmp = path.with_suffix(".csv.tmp")
        data.to_csv(tmp, index=False)
        tmp.replace(path)
        hashes[path.name] = sha256(path)
    manifest = dict(complete=True, original_training_pack=reference_hash, training_pack=reference_hash,
                    donor_training_pack=source["cross_train_pack"], files_sha256=hashes,
                    predictions_sha256=source["predictions_sha256"], inference_manifest_sha256=sha256(out / "inference_complete.json"),
                    archived_predictions_sha256=archives_sha, query_only_predictions_sha256=query_sha,
                    shots=20, donor_draws=3, seeds=list(SEEDS), rank=24, bootstrap_draws=BOOT_DRAWS,
                    bootstrap_seed=BOOT_SEED, contrast="cross minus reference", weighting=
                    "Average fitted seed predictions within donor; absolute error; average donors within query, "
                    "queries within target cell, cells within dataset, then datasets within cohort.")
    path = out / "score_manifest.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / CROSS_CELL_DIR)
    parser.add_argument("--archive", type=Path, default=RESULTS_DIR / "one_query_all_splits_75pct_100ep_rank2_comparison")
    parser.add_argument("--query-only", type=Path, default=RESULTS_DIR / "one_query_context_controls_75pct" / "query_only")
    parser.add_argument("--render-only", action="store_true", help="Rebuild HTML from the published scored CSV files")
    args = parser.parse_args()
    out = args.output
    manifest = read_json(out / "score_manifest.json") if args.render_only else score_run(out, args.archive, args.query_only)
    section = cross_cell_section(out, manifest)
    html = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Cross-cell battery health estimation</title><style>{STYLE_SHEET}</style></head>'
            f'<body><main><header class="hero"><h1>Cross-cell battery health estimation</h1></header>{section}</main></body></html>')
    path = out / "report.html"
    pending = path.with_suffix(".html.tmp")
    pending.write_text(html, encoding="utf-8")
    pending.replace(path)
    print(pd.read_csv(out / "paired_contrasts.csv").query("dataset == @MACRO").to_string(index=False))
    print(path)


if __name__ == "__main__":
    main()
