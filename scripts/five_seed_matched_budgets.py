"""Compare 10%, 25%, and 50% training-target pools at fixed compute."""

import json
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure

from battery_icl.paths import PROCESSED_DIR
from five_seed_data_comparison import (
    DATASET_NAMES, KEY, SUMMARY_KEY, _load_arm, _pair_final_queries, _summarize, _verify_arm,
)
from one_query_report_charts import GRID, METHODS, STYLE, TRAINED, _svg
from report_one_query_stability import render_table


FRACTIONS = (10, 25, 50)
STYLES = {10: ("#a74c22", "s", "-."), 25: ("#146960", "o", "--"), 50: ("#195681", "D", "-")}
ROTATING_SCHEDULES = {
    "Shuffled cyclic queue per kind, rotate K each visit, all complete endpoints see every K",
    "Shuffled cyclic queue per kind; rotate K each visit within the fixed epoch budget",
}


def _verify_pool(pool, plan, check, parent):
    counts = {name: values["selected_endpoints"] for name, values in pool["training_datasets"].items()}
    if (pool["source_sha256"] != parent["source_sha256"] or pool["source_csv_sha256"] != parent["source_csv_sha256"]
            or pool["subset_sha256"] != check["training_pack"] or counts != plan["training_endpoints"]
            or pool["selected_training_endpoints"] != sum(counts.values())
            or pool["complete_training_endpoints"] != parent["complete_training_endpoints"]
            or pool["preserved_nontrain_rows"] != parent["preserved_nontrain_rows"] or pool["shots"] != parent["shots"]):
        raise ValueError("The scored training pool does not match the common parent archive and held-out splits")
    return int(pool.get("target_percent", round(100 * sum(counts.values()) / pool["complete_training_endpoints"])))


def _paired_lora_intervals(cells, expected):
    """Apply the same 5,000 within-dataset cell draws to both contrasts and both K values."""
    keys = pd.MultiIndex.from_product([[10, 20], [10, 25]], names=["shots", "reference_pct"])
    counts, strata, means = {}, [], []
    rng = np.random.default_rng(28250)
    for dataset, group in cells.groupby("dataset", sort=True):
        differences = group.pivot(index="cell", columns=["shots", "reference_pct"], values="delta_pp").reindex(columns=keys)
        if differences.isna().any().any():
            raise ValueError("Every external cell needs both paired LoRA contrasts at K = 10 and 20")
        n = len(differences)
        counts[dataset] = n
        values = differences.to_numpy()
        indices = rng.integers(n, size=(5000, n))
        strata.append(values[indices].mean(axis=1))
        means.append(values.mean(axis=0))
    if counts != expected:
        raise ValueError("Paired bootstrap cells differ from the scored external cohort")
    result = keys.to_frame(index=False)
    result["delta_pp"] = np.mean(means, axis=0)
    result["lower_95_pp"], result["upper_95_pp"] = np.quantile(np.mean(strata, axis=0), [.025, .975], axis=0)
    result["primary_pct"] = 50
    result["cells"], result["draws"], result["bootstrap_seed"] = sum(counts.values()), 5000, 28250
    return result


def _panels(macro, shots):
    panels = []
    upper = 1.08 * macro.ensemble_mae_pp.max()
    x = np.arange(len(shots))
    for method in TRAINED:
        key = f"matched-compute-{method}"
        with rc_context({**STYLE, "svg.hashsalt": key}):
            fig = Figure(figsize=(5.4, 3.15))
            ax = fig.subplots()
            fig.subplots_adjust(left=.14, right=.97, bottom=.21, top=.97)
            for pct, (color, marker, ls) in STYLES.items():
                curve = macro[(macro.method == method) & (macro.target_pct == pct)].set_index("shots").loc[shots]
                ax.plot(x, curve.ensemble_mae_pp, color=color, marker=marker, ls=ls, lw=1.9, ms=4.5)
            frozen = macro[(macro.method == "frozen") & (macro.target_pct == 50)].set_index("shots").loc[shots]
            ax.plot(x, frozen.ensemble_mae_pp, color="#65757b", marker="x", ls=":", lw=1.3, ms=4.5)
            ax.set(xticks=x, xticklabels=shots, xlabel="Earlier labeled clips (K)", ylabel="Ensemble MAE (SoH points)",
                   xlim=(-.2, len(shots) - .8), ylim=(0, upper))
            ax.grid(axis="y", color=GRID)
            panels.append(f"<figure><h4>{METHODS[method][0]}</h4>{_svg(fig, key)}</figure>")
    return "".join(panels)


def compare_matched_budgets(scores, ensemble, manifest, subset, selection, k_lock, kinds, reference_folders):
    """Return HTML and downloadable tables for the three budget-matched experiments."""
    _verify_arm(selection, manifest, selection, manifest, k_lock)
    shots = manifest["shots"]
    epochs, quota, batch = (selection[k] for k in ("epochs", "per_kind_per_epoch", "batch_size"))
    examples = quota * len(selection["training_endpoints"])
    updates = ceil(examples / batch) * epochs
    if (_verify_pool(subset, selection, manifest, subset) != 50 or epochs != 50 or
            updates != 700 or examples * epochs != 60_000 or len(manifest["seeds"]) != 5):
        raise ValueError("Expected the five-seed 50% study at 700 updates and 60,000 training presentations")

    locks, pools = {50: k_lock}, {50: subset}
    summaries, pairs = [], []
    for folder in map(Path, reference_folders):
        plan, check, lock = _load_arm(folder)
        _verify_arm(plan, check, selection, manifest, lock)
        if (any(plan[k] != selection[k] for k in ("epochs", "per_kind_per_epoch", "attention"))
                or not {plan["schedule"], selection["schedule"]}.issubset(ROTATING_SCHEDULES)):
            raise ValueError("A reference uses a different update budget, scheduling rule or attention method")
        pct = round(100 * sum(plan["training_endpoints"].values()) / subset["complete_training_endpoints"])
        if pct not in (10, 25) or pct in pools:
            raise ValueError("Provide the 10% and 25% reference fits once each")
        path = folder / "subset_manifest.json"
        if not path.exists():
            path = PROCESSED_DIR / f"one_query_five_seed_{pct}pct" / "subset_manifest.json"
        pool = json.loads(path.read_text(encoding="utf-8"))
        if _verify_pool(pool, plan, check, subset) != pct:
            raise ValueError("A reference fit's recorded percentage differs from the training pool")
        pools[pct], locks[pct] = pool, lock

        # The existing pair checker names its first and second fit for the earlier
        # 10%-vs-100% study. Translate those fields to the actual fractions here.
        paired = _pair_final_queries(ensemble, pd.read_csv(folder / "ensemble_predictions.csv"))
        checked = _summarize(paired, scores, pd.read_csv(folder / "test_scores.csv"))
        for fraction, field in [(pct, "mae_100pct_pp"), (50, "mae_10pct_pp")]:
            if fraction == 50 and len(pools) > 2:
                continue
            record = checked[SUMMARY_KEY + [field]].rename(columns={field: "ensemble_mae_pp"}).assign(target_pct=fraction)
            summaries.append(record)
        sample = paired.query("cohort == 'external' and method == 'lora' and shots in [10, 20]").copy()
        sample = sample.rename(columns={"prediction_10pct": "prediction_50pct", "ae_10pct_pp": "ae_50pct_pp",
                                        "prediction_100pct": "prediction_reference", "ae_100pct_pp": "ae_reference_pp"})
        pairs.append(sample.assign(primary_pct=50, reference_pct=pct))
    if set(pools) != set(FRACTIONS):
        raise ValueError("Both 10% and 25% references are required")

    table = pd.concat(summaries, ignore_index=True).sort_values([*SUMMARY_KEY, "target_pct"])
    cells = pd.concat(pairs, ignore_index=True).sort_values(["shots", "dataset", "cell", "reference_pct"])
    intervals = _paired_lora_intervals(cells, manifest["external_cells"])
    macro = table.query("cohort == 'external' and dataset == 'equal_dataset_mean'")
    ext = table.query("cohort == 'external' and method == 'lora'")
    macro_lora = macro[macro.method == "lora"].pivot(index="shots", columns="target_pct", values="ensemble_mae_pp")
    for entry in intervals.itertuples():
        if not np.isclose(entry.delta_pp, macro_lora.loc[entry.shots, 50] - macro_lora.loc[entry.shots, entry.reference_pct]):
            raise ValueError("Bootstrap point estimate disagrees with matched ensemble scores")
    headline = " and ".join(
        f"<strong>{macro_lora.loc[k, 10]:.2f}, {macro_lora.loc[k, 25]:.2f}, "
        f"{macro_lora.loc[k, 50]:.2f}</strong> points at K = {k}" for k in (10, 20))
    interval_rows = [(x.shots, f"50% − {x.reference_pct}%", f"{x.delta_pp:+.2f}",
                      f"[{x.lower_95_pp:+.2f}, {x.upper_95_pp:+.2f}]") for x in intervals.itertuples()]
    doubling = intervals.loc[intervals.reference_pct == 25]
    uncertainty_note = (" At both K = 10 and K = 20 the paired interval spans zero, so the test cells "
                        "give no clear evidence of a gain from doubling the training pool."
                        if ((doubling.lower_95_pp <= 0) & (doubling.upper_95_pp >= 0)).all() else "")
    macro_rows, details, selected_rows = [], [], []
    for method in (*TRAINED, "frozen"):
        for pct in FRACTIONS if method != "frozen" else (50,):
            curve = macro[(macro.method == method) & (macro.target_pct == pct)].set_index("shots").loc[shots]
            arm = f"{pct}%" if method != "frozen" else "All pools"
            macro_rows.append([METHODS[method][0], arm, *[f"{v:.2f}" for v in curve.ensemble_mae_pp]])
    for kind in kinds:
        for pct in FRACTIONS:
            row = ext[(ext.dataset == kind) & (ext.target_pct == pct)].set_index("shots").loc[shots]
            details.append([DATASET_NAMES[kind], f"{pct}%", *[f"{v:.2f}" for v in row.ensemble_mae_pp]])
    for pct in FRACTIONS:
        lock = locks[pct]
        k = lock["selected_k"]
        selected_rows.append([f"{pct}%", f'{pools[pct]["selected_training_endpoints"]:,}', k,
                              f'{lock["validation_mae_pp"][str(k)]:.2f}', f"{macro_lora.loc[k, pct]:.2f}"])
    shared = {}
    for pct, count_key in [(10, "ten_percent_endpoints"), (25, "twenty_five_percent_endpoints")]:
        overlap = subset[f"overlap_with_{pct}pct"]
        n = pools[pct]["selected_training_endpoints"]
        shared[pct] = overlap["shared_training_endpoints"]
        if overlap[count_key] != n or not 0 <= shared[pct] <= n:
            raise ValueError("Recorded target overlap differs from the comparator's training-pool count")
    headings = [f"K = {k}" for k in shots]
    coverage = selection["targets_by_shot_coverage"]
    if sum(coverage.values()) != subset["selected_training_endpoints"] or set(coverage) - {"4", "5"}:
        raise ValueError("Unexpected support-count coverage in the final 50% schedule")
    section = f"""<section id="data-volume"><h2>Does doubling the 25% training pool improve accuracy?</h2>
    <p>With 10%, 25% and 50% of eligible training targets, respectively, the five-seed LoRA ensemble
    had external MAEs of {headline}. Each comparison uses the same completed final query on each battery,
    the same support count, and equal weights for the four datasets.{uncertainty_note}</p>
    <p>Each run had {epochs} epochs, {examples * epochs:,} training presentations and {updates:,} optimizer
    updates per seed, with up to {batch} examples per batch. Checkpoints were selected separately on validation.
    Enlarging the target pool changed the clips used in training and how often they appeared.
    The 50% pool shared {shared[25]:,} of the {pools[25]["selected_training_endpoints"]:,} targets in the 25% pool
    and {shared[10]:,} of the {pools[10]["selected_training_endpoints"]:,} targets in the 10% pool. By the end of
    training, {coverage.get("5", 0):,} targets in the 50% pool had appeared at all five K values and
    {coverage.get("4", 0):,} at four K values.</p>
    <p class="note">Orange squares show 10%, dashed green circles 25%, and blue diamonds 50%. The gray dotted
    line shows frozen Chronos-2. All panels use the same linear scale. Lower MAE is better.</p>
    <div class="plots">{_panels(macro, shots)}</div>
    {render_table(["K", "Training-pool contrast", "MAE change (pp)", "95% cell interval"], interval_rows,
                  "Paired LoRA error change (50% minus the comparison pool)")}
    <p>The intervals use 5,000 resamples of physical cells within each dataset. All budgets and both K values
    remain paired for each cell. These intervals describe cell-sampling uncertainty for the fitted ensembles
    and the four tested datasets.</p>
    {render_table(["Model", "Training targets", *headings], macro_rows, "Final-query ensemble MAE in SoH points, equal dataset weights")}
    <h3>LoRA by dataset</h3>
    {render_table(["Dataset", "Training targets", *headings], details, "Final-query ensemble MAE in SoH points")}
    <h3>LoRA at its validation-selected K</h3>
    {render_table(["Training pool", "Distinct targets", "Selected K", "Mean validation MAE", "External ensemble MAE"], selected_rows,
                  "Each fit group chose its support count on validation before external scoring")}
    </section>"""
    for export in (table, cells, intervals):
        export["epochs"], export["updates_per_fit"], export["presentations_per_fit"] = epochs, updates, examples * epochs
    downloads = [(table, "matched_budget_scores", "Scores for 10%, 25% and 50%"),
                 (intervals, "matched_budget_intervals", "Paired LoRA intervals"),
                 (cells, "matched_budget_cells", "Matched LoRA predictions at K = 10 and 20")]
    return section, downloads
