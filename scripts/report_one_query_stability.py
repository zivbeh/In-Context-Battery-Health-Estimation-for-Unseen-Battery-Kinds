"""Build an offline HTML stability supplement from the locked experiment outputs."""

import argparse
import base64
from html import escape
import json
import math
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from battery_icl.paths import PROCESSED_DIR, RESULTS_DIR
from one_query_report_charts import GRID, METHODS, STYLE, _svg


MODES = ("head", "lora", "full")
COHORTS = {"seen_macro": "Held-out cells of the five training kinds",
           "nasa": "NASA Randomized Battery Usage", "stanford_nca": "Stanford Dynamic Cycling"}
SEEDS = (282, 283, 284)


def download(frame, name, title):
    contents = base64.b64encode(frame.to_csv(index=False).encode("utf-8")).decode("ascii")
    return f'<a class="download" href="data:text/csv;base64,{contents}" download="{name}.csv">{title} ↓</a>'


def render_table(headers, rows, caption):
    heading = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join("<tr>" + "".join(f'<td>{escape(str(x))}</td>' for x in row) + "</tr>" for row in rows)
    return (f'<div class="table-wrap"><table><caption>{escape(caption)}</caption>'
            f'<thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table></div>')


def loss_plot(data, mode, validation):
    column = "validation_macro_mae_pp" if validation else "training_huber_pp"
    key = f"{mode}-{column}"
    with rc_context({**STYLE, "svg.hashsalt": key}):
        fig = Figure(figsize=(5.1, 2.9))
        ax = fig.subplots()
        fig.subplots_adjust(left=.14, bottom=.18, right=.97, top=.85)
        histories = data[data["mode"] == mode]
        for seed, color, marker in zip(SEEDS, ["#396ba3", "#a45b23", "#177564"], ["o", "s", "^"]):
            q = histories[histories.seed == seed]
            ax.plot(q.epoch, q[column], color=color, marker=marker, ms=3.5, lw=1.7, label=str(seed))
            if validation:
                retained = q[q.selected]
                ax.scatter(retained.epoch, retained[column], s=85, marker="o", edgecolors=color,
                           facecolors="none", linewidths=1.6, zorder=5)
        max_epoch = int(histories.epoch.max())
        ticks = [1, *range(3, max_epoch + 1, 3)]
        if ticks[-1] != max_epoch:
            ticks.append(max_epoch)
        ax.set(xticks=ticks, xlabel="Epoch", ylabel="Validation MAE (SoH points)" if validation
               else "Training loss (Huber)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, frameon=False,
                  fontsize=8.6, handlelength=1.4, borderaxespad=0)
        return _svg(fig, key)


def delta_plot(summary, dataset, limits):
    lim_low, lim_high = limits
    key = f"change-{dataset}"
    with rc_context({**STYLE, "svg.hashsalt": key}):
        fig = Figure(figsize=(6.2, 3.4))
        ax = fig.subplots()
        fig.subplots_adjust(left=.14, bottom=.18, right=.97, top=.85)
        for offset, mode in zip([-.13, 0, .13], MODES):
            q = summary[(summary.dataset == dataset) & (summary["mode"] == mode)].sort_values("shots")
            label, color, marker = METHODS[mode]
            ax.errorbar(q.shots + offset, q.delta_vs_prior_pp, yerr=q.sd_mae_pp, color=color,
                        marker=marker, ms=5, lw=1.8, capsize=4, label=label)
        ax.axhline(0, lw=1.15, ls="--", color="#62716f")
        ax.set(xticks=[1, 5, 10], xlim=(.35, 10.65), ylim=(lim_low, lim_high),
               xlabel="Earlier labeled clips per battery (K)", ylabel="MAE change (SoH points)")
        ax.grid(axis="y", color=GRID)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, frameon=False,
                  fontsize=8.5, handlelength=1.4, columnspacing=1.2, borderaxespad=0)
        return _svg(fig, key)


def collect_runs(output, choice):
    histories, searches, chosen = [], [], []
    for mode, entry in choice["modes"].items():
        cid = entry["config"]["id"]
        for candidate in entry["screening"]:
            cfg = candidate["config"]
            searches.append({"mode": mode, "candidate": cfg["id"], "learning_rate": cfg["lr"],
                             "rank": cfg.get("rank") if mode == "lora" else None,
                             "screening_mae_pp": candidate["best_validation_mae_pp"],
                             "screening_epoch": candidate["best_epoch"], "selected": cfg["id"] == cid})
        for run in entry["runs"]:
            curve = pd.read_csv(output / run["dir"] / "curve.csv")
            curve["mode"] = mode
            curve["seed"] = int(run["seed"])
            curve["selected"] = curve.epoch == int(run["best_epoch"])
            histories.append(curve)
            best = float(run["best_validation_mae_pp"])
            first3 = curve.loc[curve.epoch <= 3, "validation_macro_mae_pp"].min()
            last = float(curve.validation_macro_mae_pp.iloc[-1])
            chosen.append({"mode": mode, "seed": run["seed"], "selected_epoch": run["best_epoch"],
                           "best_val_pp": best, "best_first3_pp": first3, "last_val_pp": last,
                           "gain_after_epoch3_pp": first3 - best, "last_minus_best_pp": last - best,
                           "epochs": len(curve), "train_loss_start": curve.training_huber_pp.iloc[0],
                           "train_loss_final": curve.training_huber_pp.iloc[-1]})
    return pd.concat(histories, ignore_index=True), pd.DataFrame(searches), pd.DataFrame(chosen)


def accuracy_section(output, scores):
    subset = scores[scores.dataset.isin(COHORTS)]
    upper = max(0, (subset.delta_vs_prior_pp + subset.sd_mae_pp).max())
    lower = min(0, (subset.delta_vs_prior_pp - subset.sd_mae_pp).min())
    margin = max((upper-lower)*.08, 0.3)
    figs, groups = [], []
    for dataset in ("nasa", "stanford_nca", "seen_macro"):
        title = COHORTS[dataset]
        q = subset[subset.dataset == dataset]
        figs.append(f'<figure><h3>{title}</h3><p>{int(q.cells.iloc[0])} cells</p>'
                    + delta_plot(subset, dataset, (lower-margin, upper+margin)) + '</figure>')
        rows = []
        for mode in MODES:
            for _, d in q[q["mode"] == mode].sort_values("shots").iterrows():
                rows.append((METHODS[mode][0], d.shots, f"{d.prior_mae_pp:.2f}",
                             f"{d.mean_mae_pp:.2f} ± {d.sd_mae_pp:.2f}", f"{d.delta_vs_prior_pp:+.2f}",
                             f"{d.seeds_improving}/{d.seeds}",f"{d.ensemble_mae_pp:.2f}",
                             f"{d.ensemble_delta_pp:+.2f}",f"{d.mean_cell_prediction_sd_pp:.2f}"))
        groups.append(render_table(["Method", "K", "Prior MAE", "New MAE ± SD", "Paired Δ", "Seeds improved",
                                    "Ensemble MAE","Ensemble Δ","Cell prediction SD"],
                                   rows, title))
    improved = int((subset.delta_vs_prior_pp < 0).sum())
    unanimous = int((subset.seeds_improving == subset.seeds).sum())
    sd_low, sd_high = subset.sd_mae_pp.min(), subset.sd_mae_pp.max()
    primary = subset[subset.primary].sort_values(["shots","dataset"])
    p_rows = []
    for k, group in primary.groupby("shots"):
        row = [int(k), METHODS[group["mode"].iloc[0]][0]]
        for c in COHORTS:
            d = group[group.dataset == c].iloc[0]
            row.extend([f"{d.mean_mae_pp:.2f} ± {d.sd_mae_pp:.2f}", f"{d.ensemble_mae_pp:.2f}"])
        p_rows.append(row)
    primary_table = render_table(["K","Method","Familiar mean ± SD","Ensemble","NASA mean ± SD","Ensemble",
                                  "Stanford mean ± SD","Ensemble"],p_rows,"Validation-selected method at each K")
    ten = primary[primary.shots == 10].set_index("dataset")
    kind10 = METHODS[ten["mode"].iloc[0]][0]
    nasa, stanford = ten.loc["nasa"], ten.loc["stanford_nca"]
    finding = (f"At ten shots, validation selected {kind10.lower()}. Its seed-to-seed MAE standard deviation "
               f"was {nasa.sd_mae_pp:.2f} points on NASA and {stanford.sd_mae_pp:.2f} on Stanford. "
               f"Against the earlier ten-shot fit, mean MAE changed by {nasa.delta_vs_prior_pp:+.2f} and "
               f"{stanford.delta_vs_prior_pp:+.2f} points, respectively.")
    intervals = pd.read_csv(output / "primary_paired_bootstrap.csv")
    ci_rows = [(COHORTS[row.dataset],row.shots,METHODS[row.mode][0],f"{row.ensemble_delta_pp:+.2f}",
                f"[{row.lower_95_pp:+.2f}, {row.upper_95_pp:+.2f}]") for row in intervals.itertuples()]
    ci_table = render_table(["Dataset","K","Primary method","Ensemble Δ","95% cell interval"], ci_rows,
                            "Paired change in ensemble MAE relative to the prior fit of the same method")
    filenames = ["predictions", "scores_by_seed", "scores","ensemble_predictions","primary_paired_bootstrap"]
    links = [download(pd.read_csv(output / f"{name}.csv"), name, title) for name, title in zip(
        filenames, ["Cell predictions", "Scores by seed", "Mean errors and seed SDs","Ensemble predictions",
                    "Paired cell intervals"])]
    return f"""
<section id="accuracy"><h2>Does the error decrease on the same batteries?</h2>
<p>For each K, the validation cells selected the method. The ensemble gives equal weight to the three fitted seeds' predictions before measuring error.</p>
{primary_table}
<p><strong>{finding}</strong></p>
<p>A negative change means the new fit reduced mean absolute error (MAE) relative to the previous fit of the same method.
Each marker averages three independent fits. The bars show one sample standard deviation across training seeds.
The earlier comparison used one seed. Each error is measured in state-of-health percentage points.</p>
<div class="plots">{''.join(figs)}</div>
<p>Across three cohorts, three methods and three shot counts, the mean improved in <strong>{improved} of {len(subset)}</strong> comparisons.
All three seeds improved in <strong>{unanimous}</strong>. Seed standard deviations ranged from {sd_low:.2f} to {sd_high:.2f} points.
These comparisons share cells and are descriptive.</p>
<details open><summary>Absolute errors and paired changes</summary>{''.join(groups)}</details>
<details><summary>Paired cell bootstrap for the primary comparisons</summary>{ci_table}
<p class="note">For each dataset, 5,000 bootstrap draws sampled its cells with replacement and kept both predictions
for every sampled cell. The bounds are the 2.5th and 97.5th percentiles of the mean change in absolute error.
They describe cell-sampling variability conditional on these fitted models within this dataset and are unadjusted
for the six comparisons. Seed variability appears separately in the mean ± SD columns.</p></details>
<p class="note">The five-dataset cohort uses equal weights for each dataset. NASA and Stanford use equal weights for each cell.
Within each seed, old and new errors refer to identical queries and support sets. Cell prediction SD is the typical spread in a battery's predicted health across seeds, averaged over cells with the same cohort weighting.</p>
<div class="links">{''.join(links)}</div></section>"""


def training_section(history, chosen):
    panels = []
    for mode in MODES:
        plots = "".join(f'<figure><h4>{name}</h4>{loss_plot(history, mode, validation)}</figure>'
                        for name, validation in [("Training objective", False), ("Validation error", True)])
        panels.append(f'<h3>{METHODS[mode][0]}</h3><div class="plots two">{plots}</div>')
    rows = []
    for r in chosen.itertuples():
        rows.append((METHODS[r.mode][0],r.seed,r.selected_epoch,f"{r.best_first3_pp:.2f}",
                     f"{r.best_val_pp:.2f}",f"{r.last_val_pp:.2f}",f"{r.last_minus_best_pp:+.2f}"))
    gain = int((chosen.gain_after_epoch3_pp > 1e-7).sum())
    words = f"The best validation epoch fell after epoch 3 in {gain} of {len(chosen)} runs."
    controls = render_table(["Method","Seed","Selected epoch","Best of first 3","Best overall","Final MAE","Final − best"],
                            rows,"Validation MAE in SoH points")
    return f"""<section id="training"><h2>Stability over epochs</h2>
<p>{words} Rings mark the validation-selected checkpoints used for test inference. Separate lines show independent training seeds.
The validation MAE averages within each dataset and shot count, then weights those groups equally.</p>
{''.join(panels)}
<details><summary>Selected, early, and final validation errors</summary>{controls}</details>
<div class="links">{download(history,"training_history","Training and validation history")}
{download(chosen,"checkpoint_stability","Early and late checkpoints")}</div></section>"""


def search_section(searches):
    rows = []
    for _, r in searches.iterrows():
        rows.append((METHODS[r["mode"]][0],r.candidate,f"{r.learning_rate:g}",
                     "—" if pd.isna(r["rank"]) else int(r["rank"]),f"{r.screening_mae_pp:.3f}",
                     int(r.screening_epoch),"Selected" if r.selected else ""))
    out = render_table(["Method","Candidate","Learning rate","LoRA rank","Validation MAE","Best epoch","Selection"],
                       rows,"Initial validation screen at seed 282")
    return f'<section id="search"><h2>Hyperparameter search</h2><p>Each method used the configuration with the lowest screening validation MAE. The reserved datasets contributed only to the final assessment.</p>{out}</section>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=RESULTS_DIR / "one_query_stability")
    parser.add_argument("--episodes",type=Path,required=True)
    args = parser.parse_args()
    selection = json.loads((args.output / "selection.json").read_text())
    if not selection["complete"]:
        raise ValueError("Finalize the validation selection before generating the test report.")
    scores = pd.read_csv(args.output / "scores.csv")
    history, searches, chosen = collect_runs(args.output, selection)
    with np.load(args.episodes, allow_pickle=False) as data:
        mask = (data["split"] == "train") & (data["shots"] == 1)
        cohort = pd.DataFrame({key: data[key][mask] for key in ["dataset","cell","query_index"]})
    training_cells = len(cohort[["dataset","cell"]].drop_duplicates())
    initial = pd.read_csv(PROCESSED_DIR / "one_query_final" / "cells.csv").query("split == 'train'")
    initial_targets = int(initial.selected_endpoints.sum())
    prior_fits = [json.loads((RESULTS_DIR / "one_query_adaptation" / f"{m}_fit.json").read_text()) for m in MODES]
    old_steps = math.ceil(prior_fits[0]["train_episodes"] / prior_fits[0]["batch_size"])
    new_steps = math.ceil(len(cohort)/selection["batch_size"])
    max_epochs = int(chosen.epochs.max())
    data_rows = list(cohort.groupby("dataset").agg(cells=("cell","nunique"), endpoints=("query_index","size"))
                     .itertuples(name=None))
    protocol = f"""<section><h2>Data and comparison</h2><p>Training expanded from {initial_targets:,} to
{len(cohort):,} distinct endpoints and from {len(initial)} to {training_cells} physical cells.
Each test battery contributed one final 30-minute clip. K counts earlier labeled clips of the same cell.
Each training endpoint cycles through the three K settings over three epochs. The larger training set, exposure schedule,
epoch count, and validation-selected hyperparameters changed together. A new fit ran {new_steps} optimizer updates per epoch for {max_epochs} epochs
({new_steps*max_epochs:,} updates). The earlier fit used {old_steps} updates per epoch and finished in {prior_fits[0]["epochs_run"]} epochs for
the embedding head, {prior_fits[1]["epochs_run"]} for LoRA and {prior_fits[2]["epochs_run"]} for full fine-tuning. The prior test results were previously reported, so this is a repeat evaluation.</p>
{render_table(["Training dataset","Cells","Distinct endpoints"],data_rows,"Expanded training data")}<p class="note">The same cell partition was used for every seed. The reported spread measures sensitivity to initialization and training order on that fixed partition.
The cells and datasets provide a separate source of sampling uncertainty.</p></section>"""
    styles = """*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f5f7f4;color:#193034;font:16px/1.55 'Inter','Segoe UI',Arial,sans-serif;font-variant-numeric:tabular-nums}main,nav{max-width:1190px;margin:auto;padding:0 clamp(18px,4vw,55px)}nav{min-height:57px;display:flex;gap:20px;align-items:center;flex-wrap:wrap}header{border-bottom:1px solid #c8d5d0}nav b{margin-right:auto}a{color:#146c60;text-underline-offset:3px}.hero,section{padding:32px 0;border-bottom:1px solid #c8d5d0}h1,h2{font-family:'STIX Two Text',Georgia,serif;letter-spacing:-.04em;font-weight:500;line-height:1.08}h1{font-size:clamp(40px,5vw,64px);max-width:820px;margin:5px 0 14px}h2{font-size:clamp(28px,3vw,39px);margin:0 0 12px}h3,h4{margin:14px 0 7px}p{max-width:90ch;margin:8px 0 16px}.plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}#accuracy .plots figure:last-child{grid-column:1/-1;max-width:calc(50% - 7px)}figure{margin:0;min-width:0;padding:12px 10px 4px;border:1px solid #c8d5d0;border-radius:5px;background:white}figure h3,figure h4,figure p{margin:2px 8px 4px}figure p,.note{color:#51655e;font-size:14px}.table-wrap{overflow-x:auto;margin-bottom:16px}table{font-size:14px;border-collapse:collapse;text-align:right;width:100%}caption{text-align:left;font-weight:650;margin:9px 0 3px}th,td{padding:5px 8px;border-bottom:1px solid #d6deda}td:first-child,th:first-child{text-align:left}summary{cursor:pointer;font-weight:650}details{padding:12px 0}.links{display:flex;flex-wrap:wrap;gap:7px 20px}.download{font-size:14px}@media(max-width:760px){.plots{grid-template-columns:1fr}#accuracy .plots figure:last-child{max-width:none}nav{gap:12px;font-size:13px}.hero,section{padding:22px 0}table{font-size:13px}}"""
    content = (accuracy_section(args.output, scores) + training_section(history, chosen)
               +search_section(searches)+protocol)
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Chronos-2 training stability</title><style>{styles}</style></head><body>
<header><nav><b>CS 282 · Battery health</b><a href="#accuracy">Test errors</a><a href="#training">Training curves</a><a href="#search">Search</a></nav></header>
<main><div class="hero"><h1>How stable are longer Chronos-2 fits?</h1><p>Three seeds, validation-selected hyperparameters and one matched end-of-record estimate per battery.</p></div>{content}</main></body></html>"""
    (args.output / "report.html").write_text(html, encoding="utf-8")
    for name, frame in [("checkpoint_stability",chosen),("training_history",history),("search_results",searches)]:
        frame.to_csv(args.output / f"{name}.csv",index=False)
    print(args.output / "report.html")


if __name__ == "__main__":
    main()
