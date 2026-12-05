"""Learning-rate schedule comparison for the combined 75% battery-health report."""

from base64 import b64encode
from pathlib import Path

import pandas as pd

from report_five_seed_shots import download_file, read_json
from report_lora_plateau import FIXED, PLATEAU, SEEDS, TRAIN, VALID, curve_plot, rate_plot, read_pair
from report_one_query_stability import render_table


def schedule_section(fit, schedule_dir, selection):
    fit, schedule_dir = Path(fit), Path(schedule_dir)
    scheduled = read_json(schedule_dir / "selection.json")
    plan = read_json(schedule_dir / "plan.json")
    expected = dict(name="ReduceLROnPlateau", metric=VALID, mode="min", factor=.5, patience=10,
                    threshold=.02, threshold_mode="abs", min_lr=2e-5)
    shared = ("episode_pack_sha256", "checkpoint", "seeds", "shots", "epochs", "batch_size",
              "per_kind_per_epoch", "training_endpoints", "schedule", "selection")
    if (not scheduled["complete"] or not selection["complete"] or "lr_scheduler" in selection
            or plan["lr_scheduler"] != expected or scheduled["lr_scheduler"] != expected
            or plan["seeds"] != list(SEEDS) or scheduled["configs"]["lora"] != selection["configs"]["lora"]
            or any(plan[k] != scheduled[k] or plan[k] != selection[k] for k in shared)):
        raise ValueError("Learning-rate arms require matching completed rank-16 fits on the same query pack")

    frames, pairs = [], []
    for seed in SEEDS:
        curves, summary = read_pair(fit, schedule_dir, seed)
        frames.extend(curves)
        pairs.append(summary)
    history = pd.concat(frames, ignore_index=True)
    scores = pd.DataFrame(pairs)
    saved = schedule_dir / "paired_validation.csv"
    pd.testing.assert_frame_equal(scores, pd.read_csv(saved), rtol=1e-10, atol=1e-12)

    fixed = scores.fixed_best_validation_mae_pp.mean()
    adaptive = scores.plateau_best_validation_mae_pp.mean()
    change = scores.paired_change_pp.mean()
    fixed_wins = int(scores.paired_change_pp.gt(0).sum())
    variability = history.loc[history.epoch > 90].groupby(["arm", "seed"])[VALID].std().groupby("arm").mean()
    rows = [[r.seed, f"{r.fixed_best_validation_mae_pp:.3f}", f"{r.plateau_best_validation_mae_pp:.3f}",
             f"{r.paired_change_pp:+.3f}", r.fixed_best_epoch, r.plateau_best_epoch, r.reductions_after_epoch]
            for r in scores.itertuples()]
    table = render_table(["Seed", "Fixed MAE", "Scheduled MAE", "Scheduled − fixed", "Best fixed epoch",
                          "Best scheduled epoch", "Rate reduced after epoch"], rows,
                         "Lowest validation MAE for each seed, in SoH percentage points")
    columns = ["arm", "seed", "epoch", TRAIN, VALID, "learning_rate", "next_learning_rate"]
    payload = b64encode(history[columns].to_csv(index=False, lineterminator="\n").encode("utf-8")).decode("ascii")
    downloads = download_file(saved, "Paired validation scores", prefix="lr_schedule_")
    downloads += f'<a href="data:text/csv;base64,{payload}" download="lr_schedule_history.csv">Epoch histories ↓</a>'
    downloads += download_file(schedule_dir / "plan.json", "Training settings", prefix="lr_schedule_")

    return f"""<section id="lr-schedule"><h2>Does lowering LoRA’s learning rate help?</h2>
    <p>With rank-16 LoRA, mean best validation MAE was <strong>{fixed:.3f}</strong> SoH points
    at a fixed rate and <strong>{adaptive:.3f}</strong> with the plateau schedule.
    The paired change was {change:+.3f} points. The fixed rate reached a lower error in
    {fixed_wins} of {len(SEEDS)} seeds.</p>
    <p>Both arms started at 0.0002 and used the same training clips, sample order, five seeds,
    AdamW settings and 1,400 updates per seed over 100 epochs. The schedule halved the rate after
    11 consecutive validation checks without an improvement greater than 0.02 SoH points, down to
    0.00002. A reduction took effect in the next epoch.</p>
    <p>Each checkpoint was selected on 2,836 validation clips from six held-out cells. Errors were averaged
    within cells, then across cells in each dataset, with equal weights for the datasets and the five
    support counts (1, 2, 5, 10 and 20). This comparison reports validation performance.</p>
    <div class="plots"><figure><h3>Training loss</h3>{curve_plot(history, TRAIN, "Huber loss (SoH points)")}</figure>
    <figure><h3>Validation error</h3>{curve_plot(history, VALID, "MAE (SoH points)")}</figure></div>
    <p class="note">Lines show the five-seed mean. Shading spans the lowest and highest seed in each epoch.
    Across epochs 91–100, the within-seed standard deviation of validation MAE averaged
    {variability[FIXED]:.3f} points with the fixed rate and {variability[PLATEAU]:.3f} with the schedule.</p>
    <figure class="epoch-contrast"><h3>Learning rate used in each epoch</h3>{rate_plot(history)}</figure>
    <details><summary>Paired validation checkpoints and rate reductions</summary>{table}</details>
    <div class="downloads">{downloads}</div></section>"""
