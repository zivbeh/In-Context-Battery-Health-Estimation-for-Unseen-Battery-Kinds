"""Compare five-seed training budgets on the same final battery queries."""

import json
from math import ceil

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure

from battery_icl.paths import PROCESSED_DIR
from one_query_report_charts import GRID, METHODS, STYLE, TRAINED, _svg
from report_one_query_stability import render_table


KEY = ["cohort", "dataset", "cell", "query_index", "shots", "method"]
SUMMARY_KEY = ["cohort", "dataset", "method", "shots"]
CONDITIONS = (*TRAINED, "frozen")
DATASET_NAMES = {"nasa": "NASA Randomized Battery Usage", "stanford_nca": "Stanford Dynamic Cycling",
                 "stanford_lg": "Stanford LG M50T", "rwth": "RWTH Drive Cycle"}


def _pair_final_queries(reduced, full):
    def indexed(frame):
        keep = frame.position.eq(100) & frame.method.isin(CONDITIONS)
        return frame.loc[keep, KEY + ["true_soh", "prediction"]].set_index(KEY, verify_integrity=True).sort_index()

    subset, original = indexed(reduced), indexed(full)
    if not subset.index.equals(original.index) or not np.array_equal(subset.true_soh, original.true_soh):
        raise ValueError("Training volumes scored different final queries or labels")
    paired = subset.join(original[["prediction"]], lsuffix="_10pct", rsuffix="_100pct").reset_index()
    frozen = paired[paired.method == "frozen"]
    if frozen.empty or not np.allclose(frozen.prediction_10pct, frozen.prediction_100pct, atol=1e-6, rtol=0):
        raise ValueError("Frozen baseline predictions differ between training volumes")
    for pct in ["10pct", "100pct"]:
        paired[f"ae_{pct}_pp"] = (paired[f"prediction_{pct}"] - paired.true_soh).abs() * 100
    paired["delta_pp"] = paired.ae_10pct_pp - paired.ae_100pct_pp
    return paired


def _summarize(paired, reduced_scores, full_scores):
    measurements = ["ae_10pct_pp", "ae_100pct_pp", "delta_pp"]
    details = paired.groupby(SUMMARY_KEY, as_index=False)[measurements].mean()
    macro = details.groupby(["cohort", "method", "shots"], as_index=False)[measurements].mean()
    macro["dataset"] = "equal_dataset_mean"
    table = pd.concat([details, macro], ignore_index=True).rename(
        columns={"ae_10pct_pp": "mae_10pct_pp", "ae_100pct_pp": "mae_100pct_pp"})
    indexed = table.set_index(SUMMARY_KEY).sort_index()
    for scores, field in [(reduced_scores, "mae_10pct_pp"), (full_scores, "mae_100pct_pp")]:
        saved = scores[scores.scope.eq("final") & scores.method.isin(CONDITIONS)].set_index(SUMMARY_KEY).sort_index()
        if not saved.index.equals(indexed.index) or not np.allclose(saved.ensemble_mae_pp, indexed[field], atol=1e-5, rtol=0):
            raise ValueError("Recomputed matched-cell MAEs disagree with published ensemble scores")
    return table


def _macro_plot(table, method, frozen, shots, ymax):
    group = table[table.method == method].set_index("shots").loc[shots]
    x = np.arange(len(shots))
    key = f"training-budget-{method}"
    with rc_context({**STYLE, "svg.hashsalt": key}):
        fig = Figure(figsize=(5.4, 3.15))
        ax = fig.subplots()
        fig.subplots_adjust(left=.14, right=.97, bottom=.21, top=.97)
        if "mae_25pct_pp" in group:
            ax.plot(x, group.mae_25pct_pp, color="#165778", marker="D", ms=5, lw=2.4)
        ax.plot(x, group.mae_10pct_pp, color="#a74c22", marker="s", ms=4.4, lw=2.1)
        if "mae_10pct_short_pp" in group:
            ax.plot(x, group.mae_10pct_short_pp, color="#60539a", marker="^", ms=4.4, lw=1.85, ls="-.")
        ax.plot(x, group.mae_100pct_pp, color="#146960", marker="o", ms=4.4, lw=1.85, ls="--")
        ax.plot(x, frozen, color="#65757b", marker="x", ms=4.4, lw=1.25, ls=":")
        ax.set(xticks=x, xticklabels=shots, xlabel="Earlier labeled clips (K)", ylabel="Ensemble MAE (SoH points)",
               xlim=(-.2, len(shots) - .8), ylim=(0, ymax))
        ax.grid(axis="y", color=GRID)
        return _svg(fig, key)


def _load_arm(folder):
    files = ("selection.json", "test_manifest.json", "validation_lora_k.json")
    return tuple(json.loads((folder / f).read_text(encoding="utf-8")) for f in files)


def _verify_arm(selection, manifest, reference_selection, reference_checks, lock):
    if not selection["complete"]:
        raise ValueError("Training-budget comparison requires a complete five-seed selection")
    if any(manifest[field] != reference_checks[field] for field in
           ["external_pack", "seeds", "shots", "external_cells", "familiar_cells", "primary_position",
            "secondary_positions", "prior_selection"]):
        raise ValueError("Scored cohorts, shot counts or seeds differ between training budgets")
    if any(selection[field] != reference_selection[field] for field in
           ["configs", "checkpoint", "batch_size", "seeds", "shots"]):
        raise ValueError("Training-budget comparison requires the same adaptation settings")
    if lock["selection_sha256"] != manifest["selection"] or selection["episode_pack_sha256"] != manifest["training_pack"]:
        raise ValueError("Validation-selected shots or training archives do not correspond to scored fits")


def _verify_subset(subset, selection, manifest, original, checks):
    if manifest["training_pack"] != subset["subset_sha256"] or checks["training_pack"] != subset["source_sha256"]:
        raise ValueError("Subset provenance does not identify the two scored training archives")
    if (int(subset["selected_training_endpoints"]) != sum(selection["training_endpoints"].values()) or
            int(subset["complete_training_endpoints"]) != sum(original["training_endpoints"].values())):
        raise ValueError("Trained endpoint counts disagree with subset manifest")


def compare_training_data(scores, ensemble, manifest, full_folder, subset, selection, k_lock, kinds,
                          short_folder=None, other_subset_folder=None):
    """Verify the matched examples before comparing dataset size and training duration."""
    original, checks, full_k = _load_arm(full_folder)
    _verify_arm(selection, manifest, original, checks, k_lock)
    _verify_arm(original, checks, original, checks, full_k)
    _verify_subset(subset, selection, manifest, original, checks)
    full_predictions = pd.read_csv(full_folder / "ensemble_predictions.csv")
    full_scores = pd.read_csv(full_folder / "test_scores.csv")
    primary_percent = subset.get("target_percent", round(100 * subset["selected_training_endpoints"] /
                                                         subset["complete_training_endpoints"]))
    extra = other_subset_folder is not None
    if extra:
        if primary_percent != 25:
            raise ValueError("The controlled 25% versus 10% comparison requires a 25% primary subset")
        quarter, quarter_lock = selection, k_lock
        quarter_paired = _pair_final_queries(ensemble, full_predictions)
        quarter_table = _summarize(quarter_paired, scores, full_scores)
        selection, manifest, k_lock = _load_arm(other_subset_folder)
        _verify_arm(selection, manifest, original, checks, k_lock)
        ten_manifest = other_subset_folder / "subset_manifest.json"
        if not ten_manifest.exists():
            ten_manifest = PROCESSED_DIR / "one_query_five_seed_10pct" / "subset_manifest.json"
        ten_subset = json.loads(ten_manifest.read_text(encoding="utf-8"))
        _verify_subset(ten_subset, selection, manifest, original, checks)
        if (round(100 * ten_subset["selected_training_endpoints"] / ten_subset["complete_training_endpoints"]) != 10
                or quarter["epochs"] != selection["epochs"]
                or quarter["per_kind_per_epoch"] != selection["per_kind_per_epoch"]
                or quarter["training_endpoints"].keys() != selection["training_endpoints"].keys()):
            raise ValueError("The matched data-size comparison requires 10% training with identical epochs and quotas")
        ensemble = pd.read_csv(other_subset_folder / "ensemble_predictions.csv")
        scores = pd.read_csv(other_subset_folder / "test_scores.csv")
    elif primary_percent != 10:
        raise ValueError("The 25% report also needs its matched 10% comparator")
    paired = _pair_final_queries(ensemble, full_predictions)
    table = _summarize(paired, scores, full_scores)
    reduced_label = f'10%, {selection["epochs"]} epochs'
    full_label = f'100%, {original["epochs"]} epochs'
    arms = [(reduced_label, "mae_10pct_pp", selection, k_lock)]
    contrasts = [("delta_pp", reduced_label, full_label, "lower_95_pp", "upper_95_pp")]
    duration_lead = ""
    if short_folder is not None:
        short, short_checks, short_lock = _load_arm(short_folder)
        _verify_arm(short, short_checks, original, checks, short_lock)
        if (short_checks["training_pack"] != manifest["training_pack"] or
                short["per_kind_per_epoch"] != selection["per_kind_per_epoch"] or
                short["training_endpoints"] != selection["training_endpoints"] or
                short["epochs"] != original["epochs"] or short["epochs"] >= selection["epochs"]):
            raise ValueError("Short fit must use the identical 10% subset and quota with the full-data epoch budget")
        short_label = f'10%, {short["epochs"]} epochs'
        short_paired = _pair_final_queries(pd.read_csv(short_folder / "ensemble_predictions.csv"), full_predictions)
        short_table = _summarize(short_paired, pd.read_csv(short_folder / "test_scores.csv"), full_scores)
        paired = paired.merge(short_paired[KEY + ["prediction_10pct", "ae_10pct_pp", "delta_pp"]].rename(
            columns={"prediction_10pct": "prediction_10pct_short", "ae_10pct_pp": "ae_10pct_short_pp",
                     "delta_pp": "short_minus_full_pp"}), on=KEY, validate="one_to_one")
        paired["long_minus_short_pp"] = paired.ae_10pct_pp - paired.ae_10pct_short_pp
        table = table.merge(short_table[SUMMARY_KEY + ["mae_10pct_pp", "delta_pp"]].rename(
            columns={"mae_10pct_pp": "mae_10pct_short_pp", "delta_pp": "short_minus_full_pp"}),
            on=SUMMARY_KEY, validate="one_to_one")
        table["long_minus_short_pp"] = table.mae_10pct_pp - table.mae_10pct_short_pp
        same_k = int(short_lock["selected_k"])
        k_source = ("selected by both runs on validation" if same_k == int(k_lock["selected_k"])
                    else f"selected on validation by the {short['epochs']}-epoch run")
        at_k = table[(table.cohort == "external") & (table.method == "lora") & (table.shots == same_k)]
        macro_k = at_k.loc[at_k.dataset == "equal_dataset_mean"].iloc[0]
        n_higher = int(at_k.loc[at_k.dataset.isin(kinds), "long_minus_short_pp"].gt(0).sum())
        old_val, new_val = [lock["validation_mae_pp"][str(same_k)] for lock in (short_lock, k_lock)]
        duration_lead = (
            f"<p><strong>On the same 10% subset at K = {same_k}</strong> ({k_source}), extending the budget "
            f"from {short['epochs']} to {selection['epochs']} epochs changed mean LoRA validation MAE "
            f"from {old_val:.2f} to {new_val:.2f} SoH points. On identical external cells, five-seed "
            f"ensemble MAE went from {macro_k.mae_10pct_short_pp:.2f} to {macro_k.mae_10pct_pp:.2f} "
            f"points. Error increased in {n_higher} of {len(kinds)} datasets.</p>")
        arms.append((short_label, "mae_10pct_short_pp", short, short_lock))
        contrasts.extend([("short_minus_full_pp", short_label, full_label, "short_full_lower95_pp", "short_full_upper95_pp"),
                          ("long_minus_short_pp", reduced_label, short_label, "long_short_lower95_pp", "long_short_upper95_pp")])
    arms.append((full_label, "mae_100pct_pp", original, full_k))
    heading = f"What changed with {primary_percent}% of the training targets?"
    extra_legend = ""
    overlap_note = ""
    if extra:
        quarter_label = f'25%, {quarter["epochs"]} epochs'
        arms.insert(0, (quarter_label, "mae_25pct_pp", quarter, quarter_lock))
        paired = paired.merge(quarter_paired[KEY + ["prediction_10pct", "ae_10pct_pp"]].rename(
            columns={"prediction_10pct": "prediction_25pct", "ae_10pct_pp": "ae_25pct_pp"}),
            on=KEY, validate="one_to_one")
        table = table.merge(quarter_table[SUMMARY_KEY + ["mae_10pct_pp"]].rename(
            columns={"mae_10pct_pp": "mae_25pct_pp"}), on=SUMMARY_KEY, validate="one_to_one")
        paired["pct25_minus_pct10_pp"] = paired.ae_25pct_pp - paired.ae_10pct_pp
        table["pct25_minus_pct10_pp"] = table.mae_25pct_pp - table.mae_10pct_pp
        contrasts.insert(0, ("pct25_minus_pct10_pp", quarter_label, reduced_label,
                             "pct25_minus_pct10_lower95_pp", "pct25_minus_pct10_upper95_pp"))
        controlled = table.query("cohort == 'external' and dataset == 'equal_dataset_mean' "
                                 "and method == 'lora'").set_index("shots")
        heading = "Does a larger training pool help at the same update budget?"
        per_epoch = ceil(quarter["per_kind_per_epoch"] * len(quarter["training_endpoints"]) / quarter["batch_size"])
        duration_lead = (f"<p>The 25% and 10% fits each ran {quarter['epochs']} epochs with "
                         f"{per_epoch * quarter['epochs']:,} optimizer updates per seed. For the same final query "
                         f"on each external battery, LoRA ensemble MAE changed from "
                         f"<strong>{controlled.loc[10, 'mae_10pct_pp']:.2f} to {controlled.loc[10, 'mae_25pct_pp']:.2f} "
                         f"SoH points at K = 10</strong> and from <strong>{controlled.loc[20, 'mae_10pct_pp']:.2f} "
                         f"to {controlled.loc[20, 'mae_25pct_pp']:.2f} at K = 20</strong> when moving from "
                         f"10% to 25% of eligible training targets.</p>")
        overlap = subset["overlap_with_10pct"]
        ten_count = ten_subset["selected_training_endpoints"]
        shared = overlap["shared_training_endpoints"]
        if overlap["ten_percent_endpoints"] != ten_count or not 0 <= shared <= ten_count:
            raise ValueError("Subset overlap disagrees with the recorded 10% target count")
        overlap_note = (f"The 25% pool reused {shared:,} of the {ten_count:,} targets in the 10% pool. "
                        f"Recomputing each cell’s time grid introduced {subset['selected_training_endpoints'] - shared:,} "
                        f"targets and left out {ten_count - shared:,} that the smaller pool used.")
        extra_legend = f"Blue diamonds show {quarter_label}. "
    contrast_shots = (10, 20) if extra else (20,)
    paired_cells = paired[paired.cohort.eq("external") & paired.method.eq("lora") & paired.shots.isin(contrast_shots)].copy()
    rng = np.random.default_rng(28210)
    interval_rows = []
    for k in contrast_shots:
        at_k = paired_cells[paired_cells.shots == k]
        if at_k.duplicated(["dataset", "cell"]).any() or at_k.groupby("dataset").size().to_dict() != manifest["external_cells"]:
            raise ValueError("A final query is missing or duplicated in a paired LoRA contrast")
        requested = contrasts[:1] if k == 10 else contrasts
        draws = []
        for _, group in at_k.groupby("dataset", sort=True):
            deltas = group[[col for col, *_ in requested]].to_numpy()
            samples = rng.integers(len(deltas), size=(5000, len(deltas)))
            draws.append(deltas[samples].mean(axis=1))
        limits = np.quantile(np.mean(draws, axis=0), [.025, .975], axis=0).T
        target = (table.cohort.eq("external") & table.dataset.eq("equal_dataset_mean") &
                  table.method.eq("lora") & table.shots.eq(k))
        for (column, lhs, rhs, low_key, high_key), (lower, upper) in zip(requested, limits, strict=True):
            table.loc[target, [low_key, high_key]] = [lower, upper]
            delta = table.loc[target, column].item()
            interval_rows.append([k, lhs, rhs, f"{delta:+.2f}", f"[{lower:+.2f}, {upper:+.2f}]"])
    macro = table.query("cohort == 'external' and dataset == 'equal_dataset_mean'")
    shots = manifest["shots"]
    frozen = macro[macro.method == "frozen"].set_index("shots").loc[shots, "mae_10pct_pp"].to_numpy()
    ymax = max(macro[field].max() for _, field, _, _ in arms) * 1.08
    panels, rows, by_kind = [], [], []
    for method in TRAINED:
        label = METHODS[method][0]
        chart = _macro_plot(macro, method, frozen, shots, ymax)
        panels.append(f"<figure><h4>{label}</h4>{chart}</figure>")
        selected = macro[macro.method == method].set_index("shots").loc[shots]
        for arm, field, _, _ in arms:
            rows.append([label, arm, *[f"{v:.2f}" for v in selected[field]]])
        for column, lhs, rhs, _, _ in contrasts:
            rows.append([label, f"{lhs} − {rhs}", *[f"{v:+.2f}" for v in selected[column]]])
    rows.append(["Frozen Chronos-2", "All budgets", *[f"{v:.2f}" for v in frozen]])
    for kind in kinds:
        items = table[(table.cohort == "external") & (table.dataset == kind) & (table.method == "lora")]
        items = items.set_index("shots").loc[shots]
        for label, field, _, _ in arms:
            by_kind.append([DATASET_NAMES[kind], label, *[f"{v:.2f}" for v in items[field]]])
    locks, steps = [], []
    for label, field, plan, lock in arms:
        k = int(lock["selected_k"])
        ext = macro.loc[macro.method.eq("lora") & macro.shots.eq(k), field].item()
        locks.append([label, str(k), f'{lock["validation_mae_pp"][str(k)]:.2f}', f"{ext:.2f}"])
        examples = plan["per_kind_per_epoch"] * len(plan["training_endpoints"])
        per_epoch = ceil(examples / plan["batch_size"])
        steps.append([label, f'{sum(plan["training_endpoints"].values()):,}', plan["epochs"],
                      f'{examples * plan["epochs"]:,}', per_epoch,
                      f'{per_epoch * plan["epochs"]:,}'])
    for export in (table, paired_cells):
        export["epochs_10pct"], export["epochs_100pct"] = selection["epochs"], original["epochs"]
        export["budget_10pct"], export["budget_100pct"] = reduced_label, full_label
        if short_folder is not None:
            export["epochs_10pct_short"] = short["epochs"]
            export["budget_10pct_short"] = short_label
        if extra:
            export["epochs_25pct"], export["budget_25pct"] = quarter["epochs"], quarter_label
            export.rename(columns={"delta_pp":"pct10_long_minus_pct100_pp", "lower_95_pp":"pct10_long_full_lower95_pp",
                                   "upper_95_pp":"pct10_long_full_upper95_pp", "short_minus_full_pp":"pct10_short_minus_pct100_pp",
                                   "long_minus_short_pp":"pct10_long_minus_pct10_short_pp"}, inplace=True)
    short_legend = (f", dot-dashed purple triangles show {short_label}" if short_folder is not None else "")
    duration = (f" Comparing {reduced_label} with {short_label} holds the target pool and batch schedule fixed "
                "and extends training and checkpoint selection over more epochs." if short_folder is not None else "")
    interpretation = ("The 25% and 10% runs at the longer budget match on epochs, presentations, and optimizer "
                      "updates. Changing their training pools changes which targets appear and how often each is "
                      "revisited. The 100% reference has a different number of updates per epoch and a shorter "
                      "training horizon." if extra else "At a fixed epoch count the smaller pool yields fewer "
                      "optimizer updates, so differences between dataset sizes combine the effects of fewer "
                      "distinct targets and fewer gradient updates.")
    column_labels = [f"K = {k}" for k in shots]
    section = f"""<section id="data-volume"><h2>{heading}</h2>
    {duration_lead}
    <p>From {subset["complete_training_endpoints"]:,} eligible target clips, the reduced run used
    {subset["selected_training_endpoints"]:,}. Each dataset contributed approximately {primary_percent}% of its targets.
    Within a dataset, cell quotas were proportional to the number of eligible targets, with leftover slots
    assigned by largest remainder. Times were evenly spaced across each cell and matched to distinct
    target clips. Each selected target retained its complete earlier support histories at all five K values. {overlap_note}</p>
    <p>The same final query and labeled support clips were used at every training budget. Each line
    shows the error after averaging the five seed predictions for each clip, then weighting the four
    external datasets equally. Lower values indicate more accurate health estimates.</p>
    <p class="note">{extra_legend}Orange squares show {reduced_label}{short_legend}, dashed green circles show {full_label}, and dotted gray
    crosses frozen Chronos-2. Each panel uses the same linear error scale.</p>
    <div class="plots">{''.join(panels)}</div>
    {render_table(["K", "Fit", "Reference fit", "MAE change (pp)", "Paired 95% interval"], interval_rows,
                  "LoRA final queries, external ensemble MAE difference (fit minus reference)")}
    <p>The intervals come from 5,000 resamples of physical cells within each dataset.
    All predictions for a cell stay paired. These intervals describe
    uncertainty from sampling cells in these four datasets, conditional on these fits.</p>
    {render_table(["Model", "Training budget or contrast", *column_labels], rows, "External ensemble MAE and change in SoH points")}
    <h3>LoRA across the four datasets</h3>
    {render_table(["Dataset", "Training budget", *column_labels], by_kind, "Dataset-level ensemble MAE in SoH points")}
    <h3>LoRA at the shot count selected on validation</h3>
    {render_table(["Training data", "Selected K", "Mean validation MAE", "External ensemble MAE"], locks,
                  "Each run selected K using its own five validation curves before external scoring; errors are in SoH points")}
    {render_table(["Training budget", "Distinct targets", "Epochs", "Examples per fit", "Updates per epoch", "Updates per fit"],
                  steps, "Optimizer budget per seed")}
    <p>All budgets used batches of up to {selection["batch_size"]} examples. The update counts describe each
    full training run. Validation could retain checkpoints at different epochs. {interpretation}{duration}</p></section>"""
    score_label = "25%, 10% and 100% scores" if extra else "10% versus 100% scores"
    cell_label = "Paired K = 10 and 20 LoRA errors" if extra else "Paired K = 20 LoRA errors"
    downloads = [(table.sort_values(SUMMARY_KEY), "data_volume_comparison", score_label),
                 (paired_cells.sort_values(["shots", "dataset", "cell"]), "data_volume_paired_cells", cell_label)]
    return section, downloads
