"""Report the five-seed, validation-only LoRA learning-rate comparison."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure

from battery_icl.paths import RESULTS_DIR
from one_query_report_charts import GRID, STYLE, _svg
from report_five_seed_shots import SEED_COLORS, STYLE_SHEET
from report_one_query_stability import render_table


SEEDS = (282, 283, 284, 285, 286)
VALID = "validation_macro_mae_pp"
TRAIN = "training_huber_pp"
FIXED = "Fixed rate"
PLATEAU = "Plateau schedule"


def read_pair(baseline, scheduled, seed):
    relative = Path("runs/lora_r16_lr2e-4") / f"seed_{seed}"
    frames, fits = [], []
    for folder, arm in [(baseline, FIXED), (scheduled, PLATEAU)]:
        run = folder / relative
        metadata = json.loads((run / "fit.json").read_text(encoding="utf-8"))
        curve = pd.read_csv(run / "curve.csv")
        if (metadata["seed"] != seed or metadata["mode"] != "lora" or metadata["epochs_run"] != 100
                or curve.epoch.tolist() != list(range(1, 101))):
            raise ValueError(f"Incomplete fit in {run}")
        if arm == FIXED:
            curve["learning_rate"] = curve["next_learning_rate"] = metadata["learning_rate"]
        if not np.isfinite(curve[[TRAIN, VALID, "learning_rate", "next_learning_rate"]]).all().all():
            raise ValueError(f"Nonfinite measurements in {run}")
        best = curve.loc[curve[VALID].idxmin()]
        if int(best.epoch) != metadata["best_epoch"] or not np.isclose(best[VALID], metadata["best_validation_mae_pp"]):
            raise ValueError(f"Retained checkpoint differs from the validation curve in {run}")
        if not np.allclose(curve.learning_rate.iloc[1:], curve.next_learning_rate.iloc[:-1], rtol=1e-9, atol=0):
            raise ValueError(f"Recorded rates differ between consecutive epochs in {run}")
        frames.append(curve.assign(seed=seed, arm=arm))
        fits.append(metadata)
    invariants = ("rank", "learning_rate", "batch_size", "episode_pack_sha256", "training_endpoints_per_epoch",
                  "validation_episodes", "validation_cells", "optimizer", "beta_pp")
    if any(fits[0][key] != fits[1][key] for key in invariants):
        raise ValueError(f"Seed {seed} has unmatched fit settings")
    changes = frames[1].loc[frames[1].next_learning_rate < frames[1].learning_rate, "epoch"]
    fixed, adaptive = [frame.loc[frame[VALID].idxmin()] for frame in frames]
    summary = dict(seed=seed, fixed_best_epoch=int(fixed.epoch), plateau_best_epoch=int(adaptive.epoch),
                   fixed_best_validation_mae_pp=fixed[VALID], plateau_best_validation_mae_pp=adaptive[VALID],
                   paired_change_pp=adaptive[VALID] - fixed[VALID],
                   reductions_after_epoch=", ".join(map(str, changes)), last_epoch_learning_rate=frames[1].learning_rate.iloc[-1])
    return frames, summary


def curve_plot(history, field, ylabel):
    key = f"plateau-{field}"
    with rc_context({**STYLE, "svg.hashsalt": key}):
        figure = Figure(figsize=(6.2, 3.15))
        ax = figure.subplots()
        figure.subplots_adjust(left=.15, right=.98, top=.79, bottom=.19)
        for arm, style, color in [(FIXED, "--", "#525c68"), (PLATEAU, "-", "#16756c")]:
            data = history[history.arm == arm].pivot(index="epoch", columns="seed", values=field)
            avg = data.mean(axis=1)
            ax.plot(avg.index, avg, style, color=color, linewidth=2, label=arm)
            ax.fill_between(avg.index, data.min(axis=1), data.max(axis=1), color=color, alpha=.12)
        ax.set(xlim=(1, 100), xlabel="Epoch", ylabel=ylabel)
        ax.grid(axis="y", color=GRID)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
        return _svg(figure, key)


def rate_plot(history):
    key = "plateau-rates"
    with rc_context({**STYLE, "svg.hashsalt": key}):
        figure = Figure(figsize=(6.7, 3.2))
        ax = figure.subplots()
        figure.subplots_adjust(left=.15, right=.98, top=.78, bottom=.19)
        for seed, color in zip(SEEDS, SEED_COLORS, strict=True):
            d = history[(history.arm == PLATEAU) & (history.seed == seed)]
            ax.step(d.epoch, d.learning_rate * 1e4, where="post", color=color, linewidth=1.7, label=str(seed))
        ax.axhline(2, color="#525c68", ls="--", lw=1.3, label="Fixed")
        ax.set(xlim=(1, 100), ylim=(0, 2.13), xlabel="Epoch", ylabel="Learning rate (×10⁻⁴)")
        ax.grid(axis="y", color=GRID)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=6, frameon=False, fontsize=8.5)
        return _svg(figure, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=RESULTS_DIR / "one_query_all_splits_75pct_100ep")
    parser.add_argument("--scheduled", type=Path, default=RESULTS_DIR / "one_query_all_splits_75pct_100ep_lora_plateau")
    args = parser.parse_args()
    if args.baseline.resolve() == args.scheduled.resolve():
        raise ValueError("Specify distinct constant-rate and scheduled run directories")
    plan = json.loads((args.scheduled / "plan.json").read_text(encoding="utf-8"))
    expected = dict(name="ReduceLROnPlateau", metric=VALID, mode="min", factor=.5, patience=10,
                    threshold=.02, threshold_mode="abs", min_lr=2e-5)
    if plan.get("lr_scheduler") != expected or plan["seeds"] != list(SEEDS):
        raise ValueError("The recorded scheduler or seed list differs from this protocol")
    frames, summaries = [], []
    for seed in SEEDS:
        pair, summary = read_pair(args.baseline, args.scheduled, seed)
        frames.extend(pair)
        summaries.append(summary)
    curves, scores = pd.concat(frames, ignore_index=True), pd.DataFrame(summaries)
    fixed = scores.fixed_best_validation_mae_pp.mean()
    adaptive = scores.plateau_best_validation_mae_pp.mean()
    change = scores.paired_change_pp.mean()
    wins = int((scores.paired_change_pp < 0).sum())
    late = curves.loc[curves.epoch > 90].groupby(["arm", "seed"])[VALID].agg(["mean", "std"])
    late = late.groupby("arm").mean()
    rows = [(r.seed, r.fixed_best_epoch, r.plateau_best_epoch, f"{r.fixed_best_validation_mae_pp:.3f}",
             f"{r.plateau_best_validation_mae_pp:.3f}", f"{r.paired_change_pp:+.3f}",
             r.reductions_after_epoch or "None") for r in scores.itertuples()]
    rows.append(("Mean", "—", "—", f"{fixed:.3f}", f"{adaptive:.3f}", f"{change:+.3f}", "—"))
    table = render_table(["Seed", "Fixed best epoch", "Scheduled best epoch", "Fixed MAE", "Scheduled MAE",
                          "Change", "Rate reduced after epoch"], rows, "Lowest validation MAE per seed, in SoH points")
    csv = scores.to_csv(index=False, lineterminator="\n")
    payload = base64.b64encode(csv.encode("utf-8")).decode("ascii")
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>LoRA learning-rate comparison</title>
    <style>{STYLE_SHEET}</style></head><body><main><div class="hero"><h1>Does reducing LoRA’s learning rate improve validation error?</h1>
    <p>Chronos-2 · 75% of eligible query clips per cell · Five paired seeds · 100 epochs</p>
    <p class="result">Mean best validation MAE was <strong>{fixed:.3f}</strong> SoH points with the fixed rate and
    <strong>{adaptive:.3f}</strong> with the plateau schedule. The paired change was <strong>{change:+.3f}</strong>
    points. The scheduled run had lower error in {wins} of five seeds.</p></div>
    <section><h2>Validation checkpoints</h2><p>Each seed retained its lowest validation MAE over 100 epochs.
    The comparison averages those five paired differences. Negative changes favor the schedule.
    Validation covered 2,836 queries from six cells at five support counts. Each score gives equal weight
    to cells within each represented dataset, then to datasets and support counts.</p>{table}
    <div class="downloads"><a download="paired_validation.csv" href="data:text/csv;base64,{payload}">Download paired scores</a></div></section>
    <section><h2>Learning curves</h2><p>Lines show five-seed means. Shading spans the lowest and highest seed at each epoch.</p>
    <p>Over epochs 91–100, average validation MAE was {late.loc[FIXED, "mean"]:.3f} for the fixed rate and
    {late.loc[PLATEAU, "mean"]:.3f} for the schedule. The within-seed standard deviation over these ten
    epochs averaged {late.loc[FIXED, "std"]:.3f} and {late.loc[PLATEAU, "std"]:.3f} points, respectively.</p>
    <div class="plots"><figure><h3>Validation</h3>{curve_plot(curves, VALID, "MAE (SoH points)")}</figure>
    <figure><h3>Training</h3>{curve_plot(curves, TRAIN, "Huber loss (SoH points)")}</figure></div></section>
    <section><h2>Learning rate by seed</h2><p>Both runs started at 0.0002. After each validation pass,
    the scheduler checked for an improvement exceeding 0.02 SoH points. With patience 10, the next epoch’s
    rate was halved after 11 consecutive checks without that improvement, down to a floor of 0.00002.
    The chart shows the rate used for the optimizer updates in each epoch.</p>
    <figure class="epoch-contrast">{rate_plot(curves)}</figure>
    <p>Both runs used rank-16 LoRA, AdamW, batch size 90 and 1,400 updates per seed. All scores on this page use the validation cells.</p>
    </section></main></body></html>"""
    for name, content in [("paired_validation.csv", csv), ("report.html", html)]:
        outfile = args.scheduled / name
        pending = outfile.with_suffix(outfile.suffix + ".tmp")
        pending.write_text(content, encoding="utf-8")
        pending.replace(outfile)
    print(f"Best validation MAE: fixed {fixed:.4f}, plateau {adaptive:.4f}, change {change:+.4f}")
    print(args.scheduled / "report.html")


if __name__ == "__main__":
    main()
