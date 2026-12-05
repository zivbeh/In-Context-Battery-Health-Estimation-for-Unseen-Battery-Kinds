"""Draw the matched battery-health experiment using one scored NASA query."""

import json
import re
from xml.etree import ElementTree as ET

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from battery_icl.paths import PROCESSED_DIR, RESULTS_DIR


OUT = RESULTS_DIR / "one_query_cross_cell_75pct"
PACKS = PROCESSED_DIR / "one_query_all_splits_75pct"
W, H = 790, 990
INK, MUTED, RULE = "#173538", "#405c61", "#b9cbc7"
TEAL, OCHRE, BLUE = "#066954", "#924a24", "#285887"
MINT, SAND, PALE = "#ecf5f1", "#fbf1e9", "#f1f5f8"


def load_example():
    # A reproducible illustration: first tested RW1 query and its first assigned donor.
    panel = pd.read_parquet(OUT / "external.parquet", filters=[("dataset", "=", "nasa"), ("cell", "=", "RW1")])
    row = panel.sort_values(["query_index", "donor_draw"]).iloc[0]
    i = int(row.query_index)
    with np.load(PROCESSED_DIR / "clips" / "nasa.npz", allow_pickle=False) as archive:
        trace = archive["clips"][i].copy()
        times, ids = archive["time_s"], archive["cell"]
        np.testing.assert_allclose(archive["health"][i], row.true_soh)
    with np.load(PACKS / "external.npz", allow_pickle=False) as pack:
        hit, = np.flatnonzero((pack["dataset"] == "nasa") & (pack["cell"] == row.cell)
                              & (pack["query_index"] == i) & (pack["shots"] == 20))
        own = pack["support_indices"][hit]
        np.testing.assert_allclose(trace.reshape(2, 6, 30).mean(-1).ravel(), pack["features"][hit, 20])
    bank = pd.read_csv(OUT / "donor_library.csv").set_index(["dataset", "cell"])
    donor = np.array([int(s) for s in bank.loc[("nasa", row.donor_cell), "support_indices"].split(",")])
    if not ((ids[own] == row.cell).all() and (ids[donor] == row.donor_cell).all() and row.cell != row.donor_cell):
        raise ValueError("History indices must identify the assigned physical cells")
    start = times[ids == row.cell].min()
    own_age = (times[own] - start) / (times[i] - start)
    donor_age = (times[donor] - times[donor[0]]) / (times[donor[-1]] - times[donor[0]])
    if own_age.max() > .5 or len(own) != 20 or len(donor) != 20:
        raise ValueError("Unexpected support window")
    return row, trace, own_age, donor_age


def render():
    row, signal, own_age, donor_age = load_example()
    plan = json.loads((OUT / "fit_plan.json").read_text())
    scores = pd.read_csv(OUT / "scores.csv").query("cohort == 'external' and dataset == 'equal_dataset_mean'").set_index("method")
    adaptation = pd.read_csv(RESULTS_DIR / "one_query_all_splits_75pct_100ep" / "test_scores.csv").query(
        "cohort == 'external' and dataset == 'equal_dataset_mean' and shots == 20 and arm in ['current', 'control']"
    ).set_index("method").ensemble_mae_pp
    controls = pd.read_csv(RESULTS_DIR / "one_query_context_controls_75pct" / "condition_scores.csv")
    ordered = controls.loc[(controls["slice"] == "all") & (controls.cohort == "external")
                           & (controls.dataset == "equal_dataset_mean") & (controls["rank"] == 24)
                           ].set_index("condition").ensemble_mae_pp
    paired = pd.read_csv(OUT / "paired_contrasts.csv").query("dataset == 'equal_dataset_mean'").set_index(["cohort", "reference"])
    own_gap = paired.loc[("external", "same"), "delta_pp"]
    donor_gap = paired.loc[("external", "donor_mean")]
    familiar_gain = -paired.loc[("familiar", "donor_mean"), "delta_pp"]
    ext = scores.loc["cross"]
    fig = Figure(figsize=(W / 72, H / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.set_axis_off()

    def text(x, y, value, size=12, color=INK, weight="normal", ha="left", **kwargs):
        return ax.text(x, y, value, fontsize=size, color=color, weight=weight, ha=ha, va="center", **kwargs)

    def line(x1, y1, x2, y2, color=RULE, lw=1, **kw):
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle="round", **kw)

    def arrow(x1, y1, x2, y2, color=MUTED):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                     shrinkA=0, shrinkB=0, lw=1.25, color=color))

    def box(x, y, w, h, color, edge=RULE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=7",
                                    fc=color, ec=edge, lw=.85))

    def stage(num, y, title):
        ax.add_patch(Circle((38, y), 10.2, fc=INK, ec="none"))
        text(38, y+.2, num, 11, "white", "bold", ha="center")
        text(58, y, title, 17, weight="bold")

    text(26, 32, "From a battery recording to one health estimate", 24, weight="bold")
    text(27, 59, "Three studies on four unseen datasets  ·  20 labeled clips per test query  ·  errors in SoH percentage points", 12, MUTED)
    line(27, 75, 763, 75)
    text(27, 91, "Same-cell model comparison", 12, weight="bold")
    text(27, 111, f"Frozen {adaptation.frozen:.2f}  ·  Rank-16 LoRA {adaptation.lora:.2f}", 10.2, MUTED)
    text(27, 126, f"Full tuning {adaptation.full:.2f}  ·  Trained head {adaptation['head']:.2f}", 10.2, MUTED)
    arrow(214, 104, 237, 104)
    text(253, 91, "Same-cell context controls", 12, weight="bold")
    text(253, 111, f"Rank-24 LoRA scored {ordered['A']:.2f} in time order", 10.2, MUTED)
    text(253, 126, f"and {ordered['C']:.2f} after shuffling 19 older pairs.", 10.2, MUTED)
    arrow(477, 104, 503, 104)
    text(519, 91, "Cross-cell transfer test", 12, TEAL, "bold")
    text(519, 111, "Two rank-24 models trained at 20 supports.", 10.2, MUTED)
    text(519, 126, f"Own history {scores.loc['same', 'mae_pp']:.2f}  ·  Donor history {scores.loc['cross', 'mae_pp']:.2f}", 10.2, MUTED)
    line(27, 140, 763, 140)

    stage("1", 164, "Convert the target clip into 12 electrical features")
    text(28, 190, f"NASA {row.cell}  ·  archive clip {int(row.query_index)}  ·  readings every 10 seconds", 11.3, MUTED)
    # Draw two independent strips with true values and their own labeled scales.
    mins = np.arange(signal.shape[1]) / 6
    for series, name, bounds, top, color in zip(signal, ("Current (C-rate)", "Scaled voltage"),
                                                ((.6, 1.), (.75, 1.)), (213, 253), (TEAL, BLUE), strict=True):
        lo, hi = bounds
        text(28, top+13, name, 10.8, color, "bold")
        x0, x1, bottom = 140, 342, top+25
        for j in range(6):
            ax.add_patch(Rectangle((x0+(x1-x0)*j/6, top), (x1-x0)/6, 25,
                                   fc="#f1f5f4" if j % 2 == 0 else "#fafbfa", ec="none"))
        text(x0-5, top, f"{hi:.2f}", 8, MUTED, ha="right")
        text(x0-5, bottom, f"{lo:.2f}", 8, MUTED, ha="right")
        ax.plot(x0 + mins / 30 * (x1-x0), bottom-(series-lo)/(hi-lo)*25, color=color, lw=1.45)
    for j in range(7):
        text(140+(342-140)*j/6, 290, str(j*5), 8.5, MUTED, ha="center")
    text(241, 305, "Time in clip (min)", 9, MUTED, ha="center")
    arrow(354, 246, 382, 246)
    text(397, 206, "Mean in each 5-minute window", 12, weight="bold")
    cols = np.linspace(455, 741, 6)
    features = signal.reshape(2, 6, 30).mean(-1)
    for j, x in enumerate(cols):
        text(x, 230, f"{5*j}–{5*j+5}", 10.1, MUTED, ha="center")
        for i, color in enumerate((TEAL, BLUE)):
            box(x-22, 243+i*27, 44, 21, MINT if i == 0 else PALE, "none")
            text(x, 253+i*27, f"{features[i,j]:.2f}", 10.2, color, ha="center")
    text(397, 230, "min", 10, MUTED)
    text(397, 253, "I", 12, TEAL, "bold")
    text(397, 280, "V", 12, BLUE, "bold")
    text(397, 305, "The query’s state of health (SoH) stays hidden.", 11.2, weight="bold")
    line(27, 321, 763, 321)

    stage("2", 345, "Pair the same query with two alternative histories")
    text(395, 372, "Identical 12 query features", 11.5, MUTED, ha="center")
    line(395, 382, 395, 389)
    line(207, 389, 582, 389)
    arrow(207, 389, 207, 402, TEAL)
    arrow(582, 389, 582, 402, OCHRE)
    for x, label, cell, ages, tint, color, body in (
        (27, "Same-cell history", row.cell, own_age, MINT, TEAL, "20 earlier clips from the target cell"),
        (407, "Cross-cell history", row.donor_cell, donor_age, SAND, OCHRE, "20 clips from one archived cell of the same kind")):
        box(x, 404, 356, 116, tint)
        text(x+13, 425, f"{label}  ·  {cell}", 14.5, color, "bold")
        text(x+13, 449, body, 10.7)
        a, b = x+16, x+340
        line(a, 477, b, 477, color, .8)
        for t in ages:
            line(a+(b-a)*t, 470, a+(b-a)*t, 482, color, 1.15)
        text(a, 501, "First clip", 9.8, MUTED)
        if x == 27:
            mid = (a+b)/2
            line(mid, 466, mid, 487, MUTED, .8, ls="--")
            text(mid, 501, "Halfway", 9.8, MUTED, ha="center")
            ax.plot(b, 477, "D", ms=5, color=TEAL)
            text(b, 501, "Query", 9.8, MUTED, ha="right")
        else:
            text(b, 501, "Last donor clip", 9.8, MUTED, ha="right")
    arrow(207, 520, 207, 537, TEAL)
    arrow(582, 520, 582, 537, OCHRE)
    text(395, 551, "Each tick supplies 12 electrical features and one known SoH label.", 11.7, ha="center")
    line(27, 568, 763, 568)

    stage("3", 592, "Fit on development cells, then predict the held-out query")
    text(28, 619, f"Rank-{plan['rank']} LoRA  ·  {sum(plan['training_endpoints'].values()):,} training queries across five datasets  ·  {len(plan['seeds'])} seeds  ·  {plan['epochs']} epochs", 12.1)
    text(28, 642, f"Select each checkpoint on {plan['validation_targets']:,} validation queries. Freeze its weights for testing.", 11.5, MUTED)
    text(28, 668, "20 labeled supports + query features", 11.2, weight="bold")
    arrow(275, 668, 302, 668)
    text(317, 668, "Chronos-2 native median head", 11.2, weight="bold")
    arrow(525, 668, 551, 668)
    text(566, 668, "One SoH per query", 11.2, weight="bold")
    seed_cols = [str(s) for s in plan["seeds"]]
    for x, label, prefix, color, fill in (
        (27, f"With {row.cell} history", "same_", TEAL, MINT), (279, f"With {row.donor_cell} history", "cross_", OCHRE, SAND),
        (531, "Hidden reference", None, INK, PALE)):
        val = row.true_soh if prefix is None else row[[prefix+s for s in seed_cols]].mean()
        box(x, 687, 232, 37, fill, "none")
        text(x+10, 706, label, 10.9)
        text(x+222, 706, f"{100*val:.2f}%", 14, color, "bold", ha="right")
    text(28, 743, "Example estimates average the five fitted seeds. The reference comes from capacity diagnostics.", 10.4, MUTED)
    line(27, 759, 763, 759)

    stage("4", 783, "Repeat on held-out cells and compare errors")
    text(28, 807, f"Unseen datasets  ·  {int(ext.cells)} target cells  ·  {int(ext.queries):,} distinct queries  ·  mean absolute error in SoH points", 11.6)
    for j, (name, key, color) in enumerate((("Same-cell LoRA", "same", TEAL), ("Cross-cell LoRA", "cross", OCHRE),
                                          ("Donor-label mean", "donor_mean", INK), ("Query-only MLP", "query_only", BLUE))):
        x = 28+j*186
        if j:
            line(x-10, 827, x-10, 865)
        text(x, 834, name, 10.7, color, "bold")
        text(x, 855, f"{scores.loc[key, 'mae_pp']:.2f}", 18, color, "bold")
    text(28, 883, "Each donor prediction uses one battery. Errors are averaged over three donor choices and weighted equally across datasets.",
         9.3, MUTED)
    summary = [
        f"Using the target cell’s own history lowered error by {own_gap:.2f} SoH points on unseen datasets.",
        f"Averaging the donor’s labels beat cross-cell LoRA by {donor_gap.delta_pp:.2f} points "
        f"(paired 95% interval {donor_gap.lower_95_pp:.2f}–{donor_gap.upper_95_pp:.2f}).",
        f"On familiar datasets, cross-cell LoRA improved on the donor mean by {familiar_gain:.2f} points.",
    ]
    box(27, 902, 736, 76, MINT, "none")
    text(40, 921, summary[0], 12.8, TEAL, "bold")
    text(40, 944, summary[1], 11.2)
    text(40, 962, summary[2], 11.2)
    return fig, " ".join(summary)


if __name__ == "__main__":
    with mpl.rc_context({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42,
                         "svg.hashsalt": "one-query-experiment-workflow"}):
        figure, summary = render()
        base = OUT / "one_query_workflow"
        figure.savefig(base.with_suffix(".png"), dpi=190)
        figure.savefig(base.with_suffix(".pdf"), metadata={"Title": "Battery-health experiment workflow"})
        svg = base.with_suffix(".svg")
        figure.savefig(svg, metadata={"Date": None, "Title": "Battery-health experiment workflow",
                                    "Description": "One NASA query clip is processed, paired with same-cell or donor histories, and scored."})
        # Scope SVG references so the figure can sit beside the other report charts.
        source = svg.read_text(encoding="utf-8")
        source = re.sub(r'\bid="([^"]+)"', r'id="one-query-workflow-\1"', source)
        source = re.sub(r'(href="#|url\(#)([\w.-]+)', r'\g<1>one-query-workflow-\2', source)
        source = source.replace('xmlns:xlink=', 'role="img" aria-labelledby="one-query-wf-title one-query-wf-desc" xmlns:xlink=', 1)
        source = source.replace('<metadata>', '<title id="one-query-wf-title">Battery-health experiment workflow</title>'
                                '<desc id="one-query-wf-desc">A real 30-minute target clip supplies 12 features. Two '
                                'matched Chronos-2 models use labeled histories from the same or another battery. '
                                f'{summary}</desc><metadata>', 1)
        ET.fromstring(source)
        svg.write_text(source, encoding="utf-8")
