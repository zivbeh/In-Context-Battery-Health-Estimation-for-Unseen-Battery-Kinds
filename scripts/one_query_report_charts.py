"""Render the reserved-test and training-history charts as self-contained SVG."""

from io import StringIO
import re

from matplotlib import rc_context
from matplotlib.figure import Figure


METHODS = {
    "head": ("Embedding head", "#b85b23", "s"),
    "lora": ("LoRA", "#16756c", "D"),
    "full": ("Full fine-tuning", "#644d94", "^"),
    "frozen": ("Frozen Chronos-2", "#38679a", "o"),
    "last_label": ("Last observed SoH", "#697477", "o"),
    "support_mean": ("Support mean", "#85918e", "o"),
}
TRAINED = ("head", "lora", "full")
GRID = "#e4e9e7"
INK = "#273632"
LABEL = "#43534e"
STYLE = {
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 10,
    "text.color": INK,
    "xtick.color": LABEL,
    "ytick.color": LABEL,
    "axes.labelcolor": LABEL,
    "axes.edgecolor": "#cbd3cf",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.linewidth": 0.7,
}


def _svg(fig, key):
    buffer = StringIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None}, facecolor="white")
    raw = buffer.getvalue()
    raw = raw[raw.index("<svg"):]
    # Multiple plots share one DOM. Scope the backend's IDs and local references.
    raw = re.sub(r'\bid="([^"]+)"', rf'id="{key}-\1"', raw)
    raw = re.sub(r'(href="#|url\(#)([\w.-]+)', rf'\g<1>{key}-\2', raw)
    return re.sub(r' width="[^"]+" height="[^"]+"', ' style="width:100%;height:auto;display:block"',
                  raw, count=1)


def test_chart(dataset, scores, shot):
    """Create a six-method MAE panel at one fixed number of support clips."""
    values = {row["method"]: float(row["mae_pp"]) for row in scores
              if row["dataset"] == dataset and int(row["shots"]) == shot}
    key = f"test-{dataset}-{shot}"
    with rc_context({**STYLE, "svg.hashsalt": key}):
        fig = Figure(figsize=(5.9, 3.3))
        ax = fig.subplots()
        fig.subplots_adjust(left=0.30, right=0.935, bottom=0.21, top=0.98)
        for i, (method, (_, color, marker)) in enumerate(METHODS.items()):
            value = values[method]
            baseline = method in ("last_label", "support_mean")
            ax.plot([0, value], [i, i], color=color, lw=1.5 if baseline else 2.5,
                    linestyle=(0, (2.2, 2.2)) if baseline else "-", solid_capstyle="round")
            ax.plot(value, i, marker=marker, markersize=6.5, color=color,
                    markerfacecolor="white" if baseline else color, markeredgewidth=1.3)
            ax.annotate(f"{value:.2f}", (value, i), xytext=(7, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=10, color=INK, annotation_clip=False)
        ax.set(xlim=(0, 30), ylim=(5.55, -0.55), xticks=range(0, 31, 5),
               xlabel="Mean absolute SoH error (percentage points)")
        ax.set_yticks(range(6), [style[0] for style in METHODS.values()])
        ax.tick_params(axis="both", length=0, pad=5)
        ax.xaxis.labelpad = 8
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        return _svg(fig, key)


def history_chart(curves, fits, validation=False):
    """Show every logged epoch and ring the selected validation checkpoints."""
    metric = "validation_macro_mae_pp" if validation else "training_huber_pp"
    key = "history-validation" if validation else "history-training"
    with rc_context({**STYLE, "svg.hashsalt": key}):
        fig = Figure(figsize=(5.9, 3.5))
        ax = fig.subplots()
        fig.subplots_adjust(left=0.145, right=0.97, bottom=0.19, top=0.83)
        for method in TRAINED:
            label, color, marker = METHODS[method]
            history = curves[method]
            epochs = [int(row["epoch"]) for row in history]
            values = [float(row[metric]) for row in history]
            ax.plot(epochs, values, color=color, marker=marker, markersize=4.8,
                    linewidth=2, label=label, clip_on=False)
            if validation:
                selected = int(fits[method]["best_epoch"])
                ax.plot(selected, values[epochs.index(selected)], color=color, marker="o",
                        markersize=10.8, markerfacecolor="none", markeredgewidth=1.7,
                        linestyle="none", clip_on=False)
        max_epoch = max(int(row["epoch"]) for method in TRAINED for row in curves[method])
        ax.set(xlim=(0.87, max_epoch + 0.13), xticks=range(1, max_epoch + 1), xlabel="Epoch")
        ax.set_ylabel("Validation MAE (SoH points)" if validation else "Training loss (Huber)")
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="both", length=0, pad=5)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(loc="lower left", bbox_to_anchor=(-0.065, 1.04), borderaxespad=0, ncols=3,
                  frameon=False, handlelength=1.5, handletextpad=0.5,
                  columnspacing=1.2, fontsize=9)
        return _svg(fig, key)
