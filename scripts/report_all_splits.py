"""Build the cumulative single-query battery-health report from the saved experiments."""

import argparse
from base64 import b64encode
from html import escape
from math import ceil
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure

from battery_icl.paths import PROCESSED_DIR, RESULTS_DIR
from one_query_report_charts import GRID, METHODS, STYLE, _svg
from report_five_seed_shots import (
    KS, MODES, REFERENCES, SEED_COLORS, SEEDS, STYLE_SHEET, download_file, history_plot, name, read_histories, read_json,
)
from report_lora_ranks import rank_results
from report_context_controls import CONTEXT_DIR, context_section
from report_cross_cell_one_query import CROSS_CELL_DIR, cross_cell_section
from report_one_query_schedule import schedule_section
from report_query_fractions import fraction_section
from report_one_query_stability import render_table


SPLITS = {"train": "Training", "validation": "Validation", "seen_test": "Familiar test",
          "new_kind_test": "External test"}
COHORTS = {"familiar": "Familiar test", "external": "External test"}
METHOD_NAMES = {**MODES, **REFERENCES}


def workflow_section(folder):
    svg = folder / "one_query_workflow.svg"
    if not svg.is_file():
        return ""
    pdf = svg.with_suffix(".pdf")
    svg_bytes = svg.read_bytes()
    description = ET.fromstring(svg_bytes).findtext("{http://www.w3.org/2000/svg}desc")
    svg_url = "data:image/svg+xml;base64," + b64encode(svg_bytes).decode("ascii")
    pdf_url = "data:application/pdf;base64," + b64encode(pdf.read_bytes()).decode("ascii")
    return f"""<section id="workflow"><h2>Experiment workflow</h2>
    <figure><input type="checkbox" id="workflow-zoom" aria-controls="workflow-view">
    <label for="workflow-zoom">Enlarge diagram</label>
    <div id="workflow-view" role="region" aria-label="Experiment workflow diagram" tabindex="0">
    <img src="{svg_url}" alt="Current and voltage from one clip become 12 features. Chronos-2 estimates one
    health value using 20 labeled clips from the target cell or from a donor. Baselines use the query features
    alone or the donor’s mean health. Each method is scored against the same hidden query label."></div>
    <figcaption>{escape(description or "The matched models use identical query measurements and different health histories.")}</figcaption></figure>
    <p class="downloads"><a href="{svg_url}" download="{svg.name}">Download SVG</a>
    <a href="{pdf_url}" download="{pdf.name}">Download PDF</a></p></section>"""


def inventory_section(cells):
    primary = cells[cells.pack != "external_limited"].copy()
    if primary.duplicated(["dataset", "cell"]).any():
        raise ValueError("Primary cell inventory must have one assignment per physical cell")
    summaries = primary.groupby("split").agg(cells=("cell", "size"), eligible=("eligible_queries", "sum"),
                                              selected=("selected_queries", "sum"))
    rows = [(label, f"{summaries.loc[role, 'cells']:,}", f"{summaries.loc[role, 'eligible']:,}",
             f"{summaries.loc[role, 'selected']:,}") for role, label in SPLITS.items()]
    by_dataset = primary.groupby(["split", "dataset"]).agg(cells=("cell", "size"),
                eligible=("eligible_queries", "sum"), selected=("selected_queries", "sum"))
    detail = [(SPLITS[role], name(dataset), values.cells, f"{values.eligible:,}", f"{values.selected:,}")
              for role in SPLITS for dataset, values in by_dataset.loc[role].iterrows()]
    small = cells.loc[cells.pack.eq("external_limited"), ["dataset", "cell"]].drop_duplicates()
    limited = (f"<p>{len(small)} additional RWTH cells had too few earlier clips to supply all five "
               f"support counts. They contributed {cells.loc[cells.pack.eq('external_limited'), 'selected_queries'].sum():,} "
               "supplemental queries at their available support counts.</p>" if len(small) else "")
    return f"""<section id="split"><h2>Which clips were used?</h2>
    <p>Each physical battery retained its original assignment. Within each cell, 75% of eligible query clips
    were selected on an evenly spaced elapsed-time grid, rounding the count to the nearest whole clip.
    Each selected clip serves as one estimation task with one hidden SoH value.
    Queries from the same battery are repeated measurements.</p>
    {render_table(["Split", "Cells", "Eligible queries", "Selected queries"], rows, "Primary five-shot-count cohort")}
    <details><summary>Counts by source dataset and split</summary>
    {render_table(["Split", "Dataset", "Cells", "Eligible queries", "Selected queries"], detail,
    "Targets counted once, before expansion into support-count conditions")}</details>{limited}
    <p>Every primary query allowed 20 earlier clips in the first half of the elapsed time from the
    start of the cell recording through that query. With one support, the model received the latest clip
    in that early half. With more supports, clips spanned that interval. Each support supplied its measured
    electrical features and its retrospective SoH label. The completed query supplied electrical features,
    with its own SoH hidden.</p></section>"""


def score_panel(scores, cohort, upper):
    key = f"within-cell-{cohort}"
    with rc_context({**STYLE, "svg.hashsalt": key}):
        fig = Figure(figsize=(5.6, 3.2))
        ax = fig.subplots()
        fig.subplots_adjust(left=.13, right=.96, top=.95, bottom=.21)
        for mode in [*MODES, "frozen"]:
            row = scores.loc[(scores.cohort == cohort) & (scores.method == mode)].set_index("shots")
            values = row.loc[list(KS), "ensemble_mae_pp"]
            label, color, marker = METHODS[mode]
            ax.plot(range(len(KS)), values, marker=marker, label=label, color=color, ms=5, lw=1.8)
        ax.set(xticks=range(len(KS)), xticklabels=KS, xlabel="Earlier labeled clips (K)",
               ylabel="Mean absolute SoH error (points)", ylim=(0, upper))
        ax.grid(axis="y", color=GRID)
        return _svg(fig, key)


def score_table(group, caption, shot_counts=KS):
    rows = []
    for method, label in METHOD_NAMES.items():
        values = group.loc[group.method == method].set_index("shots").ensemble_mae_pp
        if len(values):
            rows.append([label, *[f"{v:.2f}" if pd.notna(v) else "—" for v in values.reindex(shot_counts)]])
    return render_table(["Model or baseline", *[f"K = {k}" for k in shot_counts]], rows, caption)


def results_section(scores, cells, selected_k):
    new = scores[scores.arm.isin(["current", "control"])]
    macro = new[new.dataset == "equal_dataset_mean"]
    eligible = macro[macro.cohort.isin(COHORTS)]
    curves = eligible[eligible.method.isin([*MODES, "frozen"])]
    if curves.duplicated(["cohort", "method", "shots"]).any() or len(curves) != len(COHORTS)*4*len(KS):
        raise ValueError("Missing or duplicate cohort, method, and shot scores")
    upper = max(curves.ensemble_mae_pp)*1.08
    legends = "".join(f'<span><i style="background:{METHODS[m][1]}"></i>{escape(METHOD_NAMES[m])}</span>'
                      for m in [*MODES, "frozen"])
    panels = "".join(f"<figure><h3>{label}</h3>{score_panel(curves, cohort, upper)}</figure>"
                     for cohort, label in COHORTS.items())
    macros = "".join(score_table(eligible.loc[eligible.cohort == c], f"{label}, dataset means weighted equally")
                     for c, label in COHORTS.items())
    detail = []
    for (cohort, dataset), group in new.loc[new.dataset != "equal_dataset_mean"].groupby(["cohort", "dataset"]):
        label = COHORTS.get(cohort, "Supplemental lower-shot test")
        detail.append(score_table(group, f"{label} · {name(dataset)}", sorted(group.shots.unique())))
    external = new[(new.cohort == "external") & (new.dataset != "equal_dataset_mean") &
                   (new.shots == selected_k)]
    ext_rows = []
    for dataset, group in external.groupby("dataset"):
        data = group.set_index("method")
        exp = cells[(cells["pack"] == "external") & (cells.dataset == dataset)]
        if len(exp) != int(data.cells.iloc[0]) or exp.selected_queries.sum() != int(data.queries.iloc[0]):
            raise ValueError(f"Test scores disagree with the split inventory for {dataset}")
        ext_rows.append([name(dataset), len(exp), f"{int(exp.selected_queries.sum()):,}",
                         *[f"{data.loc[m, 'ensemble_mae_pp']:.2f}" for m in [*MODES, "frozen"]]])
    return f"""<section id="test"><h2>Test error by support count</h2>
    <p>Each trained model averages its five seed predictions for the same query. The absolute error is averaged
    over queries within a cell, then equally over cells within each dataset and equally over datasets.
    The two panels share a linear scale. Lower values indicate more accurate SoH estimates.
    The label baselines copy the latest supplied SoH or average the supplied labels.</p>
    <p class="legend">{legends}</p><div class="plots">{panels}</div>
    {render_table(["External dataset", "Cells", "Queries", *[METHOD_NAMES[m] for m in [*MODES, "frozen"]]],
                  ext_rows, f"External ensemble MAE, SoH points, at the validation-selected LoRA K = {selected_k}")}
    <details><summary>All support counts and label baselines</summary>{macros}</details>
    <details><summary>Per-dataset errors and supplemental lower-shot results</summary>{''.join(detail)}</details></section>"""


def comparison_section(intervals, selected_k, earlier_k, selected_count, reference_count):
    rows = []
    for cohort, label in COHORTS.items():
        for mode, pretty in MODES.items():
            fixed = intervals[(intervals.cohort == cohort) & (intervals.method == mode) &
                              (intervals.contrast == "fixed_k") & (intervals.shots == selected_k)]
            if len(fixed) != 1:
                raise ValueError(f"Missing matched interval for {cohort}/{mode}/K={selected_k}")
            rec = fixed.iloc[0]
            rows.append([label, pretty, f"{rec.reference_mae_pp:.2f}", f"{rec.current_mae_pp:.2f}",
                         f"{rec.delta_pp:+.2f}", f"[{rec.lower_95_pp:+.2f}, {rec.upper_95_pp:+.2f}]"])
    selected = intervals[(intervals.cohort == "external") & (intervals.contrast == "validation_selected") &
                         (intervals.method == "lora")]
    if len(selected) != 1:
        raise ValueError("Expected one external comparison at independently selected support counts")
    row = selected.iloc[0]
    if int(row.shots) != selected_k or int(row.reference_shots) != earlier_k:
        raise ValueError("Locked support counts disagree with matched test contrasts")
    headline = (f"Using the support count chosen on validation for each run, LoRA’s external MAE "
                f"was <strong>{row.reference_mae_pp:.2f} points</strong> for the earlier model "
                f"(K = {earlier_k}) and <strong>{row.current_mae_pp:.2f} points</strong> for the "
                f"75% model (K = {selected_k}). The paired change was {row.delta_pp:+.2f} points "
                f"(95% cell-bootstrap interval {row.lower_95_pp:+.2f} to {row.upper_95_pp:+.2f}).")
    return f"""<section id="comparison"><h2>50% and 75% models on the same test queries</h2>
    <p>{headline}</p>
    <p>The reference checkpoints come from the 50% training-target, 100-epoch experiment.
    Both sets of checkpoints were scored on the 75% test queries shown here. The earlier training
    set comprised {reference_count:,} targets from a capped pool. This run used {selected_count:,}
    targets drawn from all eligible clips in the processed cell archives. Checkpoint selection also
    changed from one validation query per cell to 75% of the eligible queries per cell.
    The historical study's primary score used one final test query per cell.</p>
    {render_table(["Test cohort", "Method", "Earlier model", "75% model", "Change", "95% interval"], rows,
                  f"Fixed K = {selected_k} for both models, ensemble MAE in SoH points")}
    <p class="note">Negative changes favor the 75% model. The interval resamples paired physical cells
    within each dataset over 5,000 draws. Repeated queries from the same cell stay together.
    A familiar dataset represented by a single test cell contributes no within-dataset variation to this interval.</p></section>"""


def training_section(selection, history, checkpoints, lock, related=()):
    current_k = int(lock["selected_k"])
    rows = [(k, f"{lock['validation_mae_pp'][str(k)]:.2f}") for k in KS]
    plots = []
    for mode, label in MODES.items():
        figures = "".join(f"<figure><h4>{title}</h4>{history_plot(history,mode,metric)}</figure>"
                          for title, metric in [("Training Huber loss", "training_huber_pp"),
                                                ("Validation MAE", "validation_macro_mae_pp")])
        plots.append(f'<h3>{label}</h3><div class="plots">{figures}</div>')
    legends = "".join(f'<span><i style="background:{c}"></i>Seed {s}</span>'
                      for c, s in zip(SEED_COLORS, SEEDS, strict=True))
    epochs = int(selection["epochs"])
    per_epoch = selection["per_kind_per_epoch"] * len(selection["training_endpoints"])
    updates = epochs * ceil(per_epoch / selection["batch_size"])
    covered = selection.get("targets_by_shot_coverage", {})
    rotation = ""
    if covered:
        counts = ", ".join(f"{int(n):,} at {k}" for k, n in sorted(covered.items(), key=lambda x: int(x[0])))
        rotation = (f"<p>Training rotated support counts as each target was revisited. The per-target "
                    f"coverage was {counts} distinct support counts, out of five. Every primary evaluation "
                    "query was scored at all five support counts.</p>")
    links = " · ".join(f'<a href="#{anchor}">{label}</a>' for anchor, label in related)
    more_curves = f'<p class="note">Related learning curves</p><p>{links}</p>' if links else ""
    return f"""<section id="training"><h2>Training and validation by adaptation method</h2>{more_curves}
    <p>All three adaptations ran for {epochs} epochs with five seeds. Each epoch drew
    {selection["per_kind_per_epoch"]:,} targets per training dataset ({per_epoch:,} presentations in total).
    With batch size {selection["batch_size"]}, this yielded {updates:,} optimizer updates per fit.
    Each open circle on a validation curve marks the checkpoint retained at the lowest validation MAE.
    This score averages queries within each cell and support count, cells within each represented dataset,
    and then the datasets and five support counts equally.</p>
    {rotation}<p>At those checkpoints, the LoRA support count with the lowest validation error across
    the five seeds was <strong>K = {current_k}</strong>.</p>
    {render_table(["Earlier labeled clips (K)", "Mean validation MAE (SoH points)"], rows,
                  "LoRA support-count selection across five seeds")}
    <p class="legend">{legends}</p>{''.join(plots)}
    <details><summary>Checkpoint retained for each seed</summary>
    {render_table(["Method", "Seed", "Selected epoch", "Best validation MAE", "Last training loss"],
                  checkpoints, "Checkpoint selection across methods and seeds")}</details></section>"""


def timing_section(audit, scores, clear_scores, k):
    all_rows = pd.DataFrame(audit["by_split_k"])
    primary = all_rows[all_rows.shots == max(KS)].set_index("split").loc[list(SPLITS)]
    rows = [[SPLITS[role], f"{r.targets:,}", f"{r.flagged:,}", f"{100*r.flagged/r.targets:.1f}%"]
            for role, r in primary.iterrows()]
    shortened = all_rows[(all_rows.split == "external_limited") & (all_rows.shots == min(KS))]
    supplemental = ""
    if len(shortened):
        one = shortened.iloc[0]
        supplemental = (f" In the supplemental RWTH group, {one.flagged:,} of {one.targets:,} "
                        "one-support queries used a retrospective support label.")
    def selected(frame):
        return frame[(frame.arm == "current") & (frame.dataset == "equal_dataset_mean") &
                     (frame.shots == k) & frame.cohort.isin(COHORTS)].set_index(["cohort", "method"])

    all_queries, clear = selected(scores), selected(clear_scores)
    sensitivity = []
    for cohort, cohort_name in COHORTS.items():
        for mode, label in MODES.items():
            raw, audited = all_queries.loc[(cohort, mode)], clear.loc[(cohort, mode)]
            sensitivity.append([cohort_name, label, f"{raw.ensemble_mae_pp:.2f}", f"{audited.ensemble_mae_pp:.2f}",
                                f"{int(audited.queries):,}", int(audited.cells)])
    return f"""<section id="timing"><h2>When were support labels available?</h2>
    <p>The SoH labels come from capacity diagnostics. Even when the supporting electrical clip is earlier
    than its query, interpolation or normalization can use a later diagnostic. The audit checks whether
    a support label draws on a capacity measurement made after the query clip ended.</p>
    {render_table(["Split", "Selected queries", "Flagged queries", "Flagged share"], rows,
                  "Retrospective support-label timing at K = 20")}
    <p class="note">One query counts once regardless of the number of flagged supports or model seeds.
    The downloadable audit contains the breakdown by dataset and support count.{supplemental}</p>
    <details><summary>Test error after excluding timing-flagged queries</summary>
    {render_table(["Test cohort", "Model", "All queries", "Unflagged queries", "Unflagged targets", "Remaining cells"],
       sensitivity, f"Ensemble MAE in SoH points at K = {k}; the same fitted models predict each query")}
    <p class="note">The filtering applies to test queries. Training and checkpoint selection retain
    the originally prepared retrospective labels.</p></details></section>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, default=RESULTS_DIR / "one_query_all_splits_75pct_100ep")
    parser.add_argument("--packs", type=Path, help="Directory containing cells.csv and manifest.json")
    parser.add_argument("--reference", type=Path, default=RESULTS_DIR / "one_query_five_seed_50pct_100ep")
    parser.add_argument("--mirror", type=Path, help="Also publish this report at an existing report location")
    args = parser.parse_args()
    fit = args.fit
    packs = args.packs
    if packs is None:
        processed = PROCESSED_DIR / "one_query_all_splits_75pct"
        packs = processed if processed.is_dir() else fit / "sampling"
    selection = read_json(fit / "selection.json")
    if not selection.get("complete") or selection["seeds"] != list(SEEDS) or selection["shots"] != list(KS):
        raise ValueError("Expected all five seeds and support counts in a completed selection")
    history, checkpoints = read_histories(fit, selection)
    if len(history) != len(MODES)*len(SEEDS)*selection["epochs"]:
        raise ValueError("Missing epochs in the training history")
    lock = read_json(fit / "validation_lora_k.json")
    earlier = read_json(args.reference / "validation_lora_k.json")
    prior_plan = read_json(args.reference / "plan.json")
    cells = pd.read_csv(packs / "cells.csv", dtype={"cell": str})
    scores = pd.read_csv(fit / "test_scores.csv")
    clear_scores = pd.read_csv(fit / "timing_clear_scores.csv")
    paired = pd.read_csv(fit / "matched_intervals.csv")
    audit = read_json(fit / "label_timing_audit.json")
    selected_k = int(lock["selected_k"])
    primary_cells = cells[cells.pack != "external_limited"]
    counts = primary_cells.groupby("split").selected_queries.sum()
    if int(counts.train) != sum(selection["training_endpoints"].values()):
        raise ValueError("Fit selection and cell inventory disagree on the number of training targets")
    comparison = comparison_section(paired, selected_k, int(earlier["selected_k"]),
                                    counts.train, sum(prior_plan["training_endpoints"].values()))
    history_path = fit / "training_history.csv"
    history.to_csv(history_path, index=False)
    files = [(packs / "cells.csv", "Per-cell sampling counts"), (fit / "test_scores.csv", "Test errors"),
             (fit / "test_by_seed.csv", "Errors by seed"), (fit / "test_cells.csv", "Errors by cell"),
             (fit / "matched_intervals.csv", "Matched comparisons"), (history_path, "Training history"),
             (fit / "final_query_scores.csv", "Final-query sensitivity"),
             (fit / "timing_clear_scores.csv", "Timing sensitivity"),
             (fit / "label_timing_audit.json", "Support-label timing audit"),
             (packs / "manifest.json", "Sampling protocol")]
    downloads = "".join(download_file(path, label) for path, label in files)
    rank_dir = fit.with_name(f"{fit.name}_rank2_comparison")
    rank_manifest_path = rank_dir / "test_manifest.json"
    rank_sections = ""
    if rank_manifest_path.is_file():
        manifest = read_json(rank_manifest_path)
        if manifest["complete"]:
            if manifest["training_pack"] != selection["episode_pack_sha256"] or manifest["seeds"] != selection["seeds"]:
                raise ValueError("The LoRA rank comparison belongs to a different training split or seed set")
            rank_sections = rank_results(
                rank_dir, tuple(manifest["ranks"]), read_json(rank_dir / "validation_rank_selection.json"),
                pd.read_csv(rank_dir / "training_history.csv"), pd.read_csv(rank_dir / "validation_checkpoints.csv"),
                download_prefix="lora_ranks_",
            )
    rank_nav = '<a href="#lora-ranks">LoRA ranks</a>' if rank_sections else ""
    controls = ""
    control_dir = fit.parent / CONTEXT_DIR
    control_manifest_path = control_dir / "score_manifest.json"
    if control_manifest_path.is_file():
        control_manifest = read_json(control_manifest_path)
        if control_manifest["complete"] and control_manifest["training_pack"] == selection["episode_pack_sha256"]:
            controls = context_section(control_dir, control_manifest)
    control_nav = '<a href="#context-controls">Context controls</a>' if controls else ""
    cross_cell = ""
    cross_dir = fit.parent / CROSS_CELL_DIR
    cross_manifest_path = cross_dir / "score_manifest.json"
    if cross_manifest_path.is_file():
        cross_manifest = read_json(cross_manifest_path)
        if cross_manifest["complete"] and cross_manifest["original_training_pack"] == selection["episode_pack_sha256"]:
            cross_cell = cross_cell_section(cross_dir, cross_manifest)
    cross_nav = '<a href="#cross-cell">Cross-cell transfer</a>' if cross_cell else ""
    workflow = workflow_section(cross_dir) if cross_cell else ""
    workflow_nav = '<a href="#workflow">Workflow</a>' if workflow else ""
    scheduler = ""
    schedule_dir = fit.with_name(f"{fit.name}_lora_plateau")
    if (schedule_dir / "paired_validation.csv").is_file():
        scheduler = schedule_section(fit, schedule_dir, selection)
    schedule_nav = '<a href="#lr-schedule">Learning-rate schedule</a>' if scheduler else ""
    fractions = fraction_section(fit, args.reference)
    fraction_nav = '<a href="#training-data">Training data and epochs</a>' if fractions else ""
    curve_links = [(anchor, label) for available, anchor, label in (
        (cross_cell, "cross-cell-training", "same-cell and cross-cell models"),
        (controls and (control_dir / "query_only/training_history.csv").is_file(), "query-only-training", "query-only MLP"),
        (rank_sections, "rank-training", "LoRA ranks"), (scheduler, "lr-schedule", "learning-rate schedule"))
        if available]
    reference_name = escape(args.reference.name)
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Chronos-2 battery health · Single-query experiments</title>
    <style>{STYLE_SHEET}
    #workflow figure{{padding:12px}}#workflow-view{{overflow-x:auto}}
    #workflow-view img{{display:block;width:100%;height:auto}}
    #workflow-zoom:checked ~ #workflow-view img{{min-width:990px;width:150%;max-width:none}}
    #workflow label{{cursor:pointer;font-size:14px}}#workflow figcaption{{margin-top:8px}}
    @media print{{#workflow-zoom,#workflow label{{display:none}}#workflow-zoom:checked ~ #workflow-view img{{min-width:0;width:100%}}}}
    </style></head><body><header><nav aria-label="Report sections">
    <b>Battery health · Chronos-2</b>{workflow_nav}{cross_nav}{control_nav}<a href="#split">Data split</a>
    <a href="#test">Same-cell errors</a>{rank_nav}{schedule_nav}{fraction_nav}
    <a href="#comparison">Matched 50% and 75%</a><a href="#training">Learning curves</a>
    <a href="#timing">Label timing</a><a href="#files">Data</a></nav></header>
    <main><div class="hero"><h1>Estimating battery health from one 30-minute clip</h1>
    <p>How much does a battery’s own health history help, and how much transfers from another cell of the same kind?</p>
    </div>{workflow}{cross_cell}{controls}{inventory_section(cells)}
    {results_section(scores, cells, selected_k)}{rank_sections}{scheduler}{fractions}{comparison}
    {training_section(selection, history, checkpoints, lock, curve_links)}
    {timing_section(audit, scores, clear_scores, selected_k)}<section id="files"><h2>Data and earlier results</h2><div class="downloads">{downloads}</div>
    <p>The <a href="../{reference_name}/report.html">previous 100-epoch report</a> includes the one-final-query results
    and the earlier 10%, 25% and 50% training-target comparisons.</p></section>
    </main></body></html>"""
    destinations = [fit / "report.html"]
    if args.mirror:
        destinations.append(args.mirror)
    for dest in destinations:
        pending = dest.with_suffix(dest.suffix + ".tmp")
        pending.write_text(html, encoding="utf-8")
        pending.replace(dest)
        print(f"Saved {dest}", flush=True)


if __name__ == "__main__":
    main()
