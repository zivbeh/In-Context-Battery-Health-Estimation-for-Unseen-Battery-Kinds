"""Summarize matched training-data and duration comparisons from published score tables."""

import base64
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from report_five_seed_shots import KS, SEEDS, read_json
from report_one_query_stability import download, render_table


HISTORICAL = {
    "matched_budget_scores": "Training-pool scores",
    "matched_budget_intervals": "Training-pool intervals",
    "matched_epoch_scores": "Epoch-budget scores",
    "matched_epoch_intervals": "Epoch-budget intervals",
}


class ArchivedTables(HTMLParser):
    """The released historical HTML ships these CSVs as offline downloads."""

    def __init__(self):
        super().__init__()
        self.tables = {}

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        attrs = dict(attrs)
        stem = Path(attrs.get("download") or "").stem
        if stem in HISTORICAL:
            prefix, data = attrs["href"].split(",", 1)
            if prefix != "data:text/csv;base64" or stem in self.tables:
                raise ValueError(f"Invalid archived CSV download for {stem}")
            self.tables[stem] = pd.read_csv(BytesIO(base64.b64decode(data, validate=True)))


def fraction_section(fit, reference):
    fit, reference = Path(fit), Path(reference)
    if all((reference / f"{name}.csv").is_file() for name in HISTORICAL):
        tables = {name: pd.read_csv(reference / f"{name}.csv") for name in HISTORICAL}
    elif (reference / "report.html").is_file():
        archive = ArchivedTables()
        archive.feed((reference / "report.html").read_text(encoding="utf-8"))
        tables = archive.tables
    else:
        return ""
    if not tables:
        return ""
    if set(tables) != set(HISTORICAL):
        raise ValueError("The archived training-data comparison is missing a published CSV")
    plans = {arm: read_json(folder / "plan.json") for arm, folder in (("current", fit), ("reference", reference))}
    dense = read_json(fit / "test_manifest.json")
    if not dense["complete"] or dense["seeds"] != list(SEEDS):
        raise ValueError("The 75% comparison requires five scored seeds")
    for arm, plan in plans.items():
        if (plan["epochs"] != 100 or plan["seeds"] != list(SEEDS) or plan["configs"]["lora"]["rank"] != 16
                or dense["training_packs"][arm] != plan["episode_pack_sha256"]):
            raise ValueError(f"The matched 75% comparison disagrees with the {arm} training plan")
    macro = "cohort == 'external' and dataset == 'equal_dataset_mean' and method == 'lora'"
    budgets = tables["matched_budget_scores"].query(macro)
    if (set(budgets.epochs) != {50} or set(budgets.updates_per_fit) != {700}
            or set(budgets.presentations_per_fit) != {60000}):
        raise ValueError("Training fractions have incompatible update budgets")
    volume = budgets.pivot(index="target_pct", columns="shots", values="ensemble_mae_pp").loc[[10, 25, 50], list(KS)]
    duration = tables["matched_epoch_scores"].query(macro).set_index("shots").loc[list(KS)]
    np.testing.assert_allclose(volume.loc[50], duration.mae_50ep_pp)
    matches = pd.read_csv(fit / "matched_intervals.csv").query(
        "cohort == 'external' and method == 'lora' and contrast == 'fixed_k'").set_index("shots").loc[list(KS)]
    dense_scores = pd.read_csv(fit / "test_scores.csv").query(macro).pivot(
        index="shots", columns="arm", values="ensemble_mae_pp").loc[list(KS)]
    np.testing.assert_allclose(matches[["reference_mae_pp", "current_mae_pp"]], dense_scores[["reference", "current"]])
    cohort = dense["cohorts"]["external"]
    historical_cells = tables["matched_epoch_intervals"].cells.unique()
    if historical_cells.tolist() != [cohort["cells"]]:
        raise ValueError("Expected the same external cell count for final and within-cell queries")

    def score_row(pool, epochs, values):
        return [f"{pool}%", epochs, *[f"{v:.2f}" for v in values]]

    headings = ["Training fraction", "Epochs", *[f"K = {k}" for k in KS]]
    final_rows = [score_row(pct, 50, volume.loc[pct]) for pct in volume.index]
    final_rows.append(score_row(50, 100, duration.mae_100ep_pp))
    dense_rows = [score_row(50, 100, matches.reference_mae_pp), score_row(75, 100, matches.current_mae_pp)]
    budget_ci = tables["matched_budget_intervals"].query("shots == 20").set_index("reference_pct")
    epoch_ci = tables["matched_epoch_intervals"].query("method == 'lora' and shots == 20").squeeze()
    comparisons = [
        (f"50% vs. {pct}%, 50 epochs", volume.loc[50, 20] - volume.loc[pct, 20], budget_ci.loc[pct])
        for pct in (10, 25)
    ] + [("100 vs. 50 epochs, 50% pool", duration.loc[20, "delta_pp"], epoch_ci),
         ("75% vs. 50%, 100 epochs", matches.loc[20, "current_mae_pp"] - matches.loc[20, "reference_mae_pp"], matches.loc[20])]
    contrast_rows = []
    for label, change, interval in comparisons:
        np.testing.assert_allclose(change, interval.delta_pp, atol=1e-8)
        contrast_rows.append([label, f"{change:+.2f}", f"[{interval.lower_95_pp:+.2f}, {interval.upper_95_pp:+.2f}]"])
    links = "".join(download(tables[name], f"training_fraction_{name}", label) for name, label in HISTORICAL.items())
    return f"""<section id="training-data"><h2>How much training data and how many epochs?</h2>
    <p>Rank-16 LoRA predicted SoH using the target cell’s own earlier labeled clips. Both evaluations cover the same
    {cohort['cells']} external cells across four datasets. We averaged the five seed predictions before computing
    absolute error and gave each cell equal weight within its dataset and each dataset equal weight overall.</p>
    <h3>One final query per cell</h3>
    <p>The 10%, 25% and 50% runs drew from the same capped pool of eligible training targets. At 50 epochs each seed
    saw 60,000 examples in 700 updates. With 20 supports, increasing the training fraction from 10% to 50% changed
    MAE from {volume.loc[10, 20]:.2f} to {volume.loc[50, 20]:.2f} points. Allowing 100 epochs on that same 50% pool
    gave {duration.loc[20, 'mae_100ep_pp']:.2f} points. Both paired 95% intervals include zero.</p>
    {render_table(headings, final_rows, "One final query per cell · External MAE in SoH percentage points")}
    <h3>Queries throughout each cell’s recording</h3>
    <p>We re-scored the 50% model on all {cohort['queries']:,} selected external queries and compared it with a
    model trained on 75% of all eligible targets in the processed archives. Training targets rose from
    {sum(plans['reference']['training_endpoints'].values()):,} to {sum(plans['current']['training_endpoints'].values()):,}.
    This comparison also changed validation from one final query per cell to 75% of its eligible queries.
    Within each test cell, its queries receive equal weight.</p>
    {render_table(headings, dense_rows, "75% of eligible test queries per cell · External MAE in SoH percentage points")}
    <details><summary>Paired intervals at K = 20 and downloadable results</summary>
    {render_table(["Comparison", "MAE change (points)", "95% interval"], contrast_rows,
                  "First setting minus second · The first three contrasts use final queries, the last uses queries throughout each recording")}
    <p class="note">Each interval uses 5,000 paired resamples of physical cells within each external dataset.</p>
    <div class="downloads">{links}</div></details></section>"""
