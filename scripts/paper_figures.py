"""The paper's figures and its table of kinds.

    python scripts/paper_figures.py data       # from data/life: paper/figures/kinds.csv and figures 1, 2, 4, 9, 10, 11
    python scripts/paper_figures.py results    # from results/: figures 5, 6, 7, 12, 13, 14, 15

Each figure is written as .png (300 dpi) and .pdf to paper/figures/. Figure 8 is scripts/example_band.py.

Style (as the Transducers 2027 abstracts' make_figures.py): Times serif at one font size, thin axes without top and
right spines, Berkeley Blue and California Gold as the two main colours with Founders Rock, grey, black (measured) and
one red accent; panels titled "(a) ..." at their top left, and lines labelled where they are drawn instead of legends.
This work is blue, Wang et al. [2] and the lab cells are gold.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

import protocol  # noqa: E402

_savefig = plt.Figure.savefig
def _save_both(self, path, *a, **k):
    k.setdefault("dpi", 300); k.setdefault("bbox_inches", "tight"); k.setdefault("pad_inches", 0.02)
    _savefig(self, path, *a, **k)
    if str(path).endswith(".png"):
        _savefig(self, str(path)[:-4] + ".pdf", *a, **k)
plt.Figure.savefig = _save_both

OUT = ROOT / "paper" / "figures"
BLUE, GOLD = "#002676", "#FDB515"                         # Berkeley Blue, California Gold
ROCK, GREY, RED, INK = "#3B7EA1", "#7f7f7f", "#c0142a", "#000000"   # Founders Rock, grey, accent, measured
BAND = "0.92"                                             # light grey band (what the lab test sees)
PALE_BLUE, PALE_GOLD = "#C7CEE3", "#FEE3A8"               # tints of the two
HEALTH_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("new_to_old", [GOLD, ROCK, BLUE])
# kept for scripts that import the old names
BASE, OURS, DARK, LIGHT = GOLD, BLUE, INK, PALE_BLUE
W = 5.5                                                   # text width, inches
FS = 8.5                                                  # the font size of every glyph in every figure
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": FS,
                     "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
                     "legend.fontsize": FS, "font.weight": "normal", "axes.titleweight": "normal",
                     "axes.linewidth": 0.6, "lines.linewidth": 0.9, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "savefig.dpi": 300})

POOL = ("calce_cs2 calce_cx2 cmu hnei isu_ilcc kit lg_m50t_imperial lg_mj1_tum lishen_lr1865sz_sdu mich mich_exp na_ion "
        "nasa rwth_sanyo samsung_25r samsung_30q sdu snl_nca snl_nmc sony_vtc5a "
        "sony_vtc6_snu stanford_formation stanford_nca tongji1 tongji2 tongji3 ul_pur xjtu_all").split()
KNEE = ["mich", "stanford_formation", "sdu", "isu_ilcc", "lg_mj1_tum", "lg_m50t_imperial"]
INFO = {  # cell model, chemistry, source
    "calce_cs2": ("CALCE CS2 prismatic", "LCO", "CALCE"), "calce_cx2": ("CALCE CX2 prismatic", "LCO", "CALCE"),
    "cmu": ("Sony VTC6 18650", "NCA/Si-Gr", "CMU"), "hnei": ("18650, 2.8 Ah", "NMC/LCO", "HNEI"),
    "isu_ilcc": ("Pouch, 0.25 Ah", "NMC", "Iowa State"), "kit": ("18650, 3.0 Ah", "NMC/C-SiO", "KIT"),
    "lg_m50t_imperial": ("LG M50T 21700", "NMC811/Si-Gr", "Imperial"), "lg_mj1_tum": ("LG MJ1 18650", "NMC811/Si-Gr", "TU Munich"),
    "lishen_lr1865sz_sdu": ("Lishen LR1865SZ 18650", "NMC532", "Shandong"), "mich": ("Pouch, 2.4 Ah", "NMC111", "Michigan"),
    "mich_exp": ("Pouch, 5 Ah", "NMC111", "Michigan"), "na_ion": ("18650", "Na-ion", "BatteryLife/NA"),
    "nasa": ("18650", "LCO", "NASA"), "rwth_sanyo": ("Sanyo UR18650E", "NMC", "RWTH"),
    "samsung_25r": ("Samsung 25R 18650", "NMC/NCA", "SNU"), "samsung_30q": ("Samsung 30Q 18650", "NCA/Si-Gr", "SNU"),
    "sdu": ("18650, 2.4 Ah", "NMC", "SDU"), "snl_nca": ("Panasonic NCR18650B", "NCA", "Sandia"),
    "snl_nmc": ("LG HG2 18650", "NMC", "Sandia"), "sony_vtc5a": ("Sony VTC5A 18650", "NMC", "TU Munich"),
    "sony_vtc6_snu": ("Sony VTC6 18650", "NCA/Si-Gr", "SNU"), "stanford_formation": ("Pouch, 0.24 Ah", "NMC532", "Stanford"),
    "stanford_nca": ("18650", "NCA/SiOx", "Stanford"), "tongji1": ("18650, 3.5 Ah", "NCA", "Tongji"),
    "tongji2": ("18650, 3.5 Ah", "NCM", "Tongji"), "tongji3": ("18650, 2.5 Ah", "NCM+NCA", "Tongji"),
    "ul_pur": ("Panasonic NCR18650B", "NCA", "UL–Purdue"), "xjtu_all": ("Lishen 18650, 2.0 Ah", "NCM523", "XJTU"),
}
LABEL_S, LABEL_O = "Wang et al. [2], cells drained", "this work, lab cells to 95%"


def label(kind: str) -> str:
    model, chem, source = INFO[kind]
    return f"{model}, {chem} ({source})"


def tag(ax, t: str, pad: float = 3) -> None:
    """A panel's title at its top left, as "(a) ..." in the Transducers figures."""
    ax.set_title(t, loc="left", pad=pad)


def knee_marks(ax, kinds: list, axis: str = "y") -> None:
    """A Berkeley Blue dot after the tick label of each kind whose cells turn sharply."""
    ticks = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    for t, k in zip(ticks, kinds):
        if k in KNEE:
            t.set_color(BLUE)


def moments() -> pd.DataFrame:
    m = pd.read_parquet(protocol.LIFE / "moments.parquet")
    m = m[m.kind.isin(POOL)]
    return m[m.health.ge(protocol.BREAK_IN).groupby([m.kind, m.cell]).cummax()]


def kinds_table(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for kind, k in m.groupby("kind"):
        d95, d80, d70, cells, life = [], [], [], 0, []
        for _, c in k.groupby("cell"):
            cells += 1
            h, t = c.health.to_numpy(), c.days.to_numpy() - c.days.iloc[0]
            life.append(t[-1])
            for level, out in [(0.95, d95), (0.80, d80), (0.70, d70)]:
                i = protocol.crossing(h, level)
                if i is not None:
                    out.append(t[i])
        rows.append(dict(kind=kind, cell_model=INFO[kind][0], chemistry=INFO[kind][1], source=INFO[kind][2],
                         cells=cells, days95=np.median(d95) if d95 else np.nan,
                         days80=np.median(d80) if d80 else np.nan, days70=np.median(d70) if d70 else np.nan,
                         days_life=np.median(life),
                         knee=kind in KNEE))
    t = pd.DataFrame(rows).sort_values(["knee", "kind"], ascending=[False, True])
    t.to_csv(OUT / "kinds.csv", index=False)
    return t


def fig_setting(m: pd.DataFrame, kind: str = "mich", k: int = 4) -> None:
    """(a) every cell of one kind: k lab cells (gold) stop at 95%; the others (grey) are test cells.
    (b) one test cell's charge curves at several ages, gold when new to blue at 70% health."""
    km = m[m.kind == kind]
    cut = {c: g.efc.iloc[i] for c, g in km.groupby("cell") if (i := protocol.crossing(g.health.to_numpy(), 0.95)) is not None}
    lab = sorted(cut)[:: max(1, len(cut) // k)][:k]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.15), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.32})
    ax = axes[0]
    ax.axhspan(95, 101, color=BAND, lw=0, zorder=0)
    for c, g in km.groupby("cell"):
        if c not in lab:
            ax.plot(g.efc, 100 * g.health, color=GREY, lw=0.45, alpha=0.55, zorder=1)
    for c in lab:
        g = km[(km.cell == c) & (km.efc <= cut[c])]
        ax.plot(g.efc, 100 * g.health, color=GOLD, lw=1.4, zorder=3)
        ax.plot(g.efc.iloc[-1], 100 * g.health.iloc[-1], "o", color=GOLD, mec=INK, mew=0.4, ms=3.2, zorder=4)
    ax.axhline(95, color=INK, lw=0.6, ls="--", zorder=2)
    ax.text(295, 96.6, "lab test: to 95% health", va="bottom", ha="left")
    ax.text(15, 89, f"{k} lab cells", color="#B07D00", ha="left", va="center")
    ax.text(15, 75, "test cells, no labels", color=GREY, ha="left", va="center")
    ax.set(xlabel="charge passed (full equivalent cycles)", ylabel="health (%)", ylim=(68, 101))
    tag(ax, "(a) lab cells and test cells")
    curves = protocol.load_curves(m)
    cv = curves[curves.kind == kind]
    field = [c for c in cv.cell.unique() if c not in lab]
    g = cv[cv.cell == field[len(field) // 2]].sort_values("efc")
    g = g[g.health >= 0.7]
    ax = axes[1]
    levels = [1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70]          # one curve near each health level, new to old
    picks = g.loc[[(g.health - lv).abs().idxmin() for lv in levels]].drop_duplicates()
    grid = np.linspace(float(g.v_low.iloc[0]), float(g.v_high.iloc[0]), 40)
    norm = plt.Normalize(70, 100)
    cmap = HEALTH_CMAP.reversed()                               # 100% gold (new) to 70% blue
    for _, r in picks.iterrows():
        q = r[[f"qc{i}" for i in range(40)]].to_numpy(float) / float(r.nominal)
        ax.plot(q, grid, color=cmap(norm(100 * r.health)), lw=1.0)
    ax.set(xlabel="charge taken (fraction of nominal)", ylabel="voltage (V)")
    cax = ax.inset_axes([0.80, 0.08, 0.05, 0.33])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[70, 85, 100])
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(width=0.6, length=2)
    cax.set_title("health (%)", loc="left", pad=3)
    tag(ax, "(b) charge curves of one test cell")
    fig.savefig(OUT / "fig1_setting.png"); plt.close(fig)


def fig_lab_time(t: pd.DataFrame) -> None:
    t = t[t.days95.notna()].sort_values("days95")
    fig, ax = plt.subplots(figsize=(W, 4.4))
    y = np.arange(len(t))
    ax.barh(y, t.days_life, color=PALE_BLUE, height=0.72, lw=0)
    ax.barh(y, t.days95, color=GOLD, height=0.72, lw=0)
    ax.set_yticks(y, [label(k) + (" ●" if k in KNEE else "") for k in t.kind])
    knee_marks(ax, list(t.kind))
    ax.set_xscale("log"); ax.set_xlabel("days of testing (median over cells)")
    ax.set_xticks([1, 3, 10, 30, 100, 300, 1000], ["1", "3", "10", "30", "100", "300", "1000"])
    ax.set_ylim(-0.7, len(t) - 0.3)
    top = len(t) - 1
    ax.text(t.days95.iloc[top] * 0.92, top, "lab test: to 95% health", ha="right", va="center")
    ax.text(t.days_life.iloc[top] * 1.08, top, "full ageing test", ha="left", va="center", color=BLUE)
    ax.tick_params(axis="y", length=0)
    fig.savefig(OUT / "fig2_lab_time.png"); plt.close(fig)


def fig_trajectories(m: pd.DataFrame) -> None:
    show = ["mich", "stanford_formation", "lg_mj1_tum", "tongji1", "snl_nca", "samsung_30q"]
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.7), sharey=True, gridspec_kw={"hspace": 0.62, "wspace": 0.12})
    for n, (ax, kind) in enumerate(zip(axes.ravel(), show)):
        k = m[m.kind == kind]
        lab = {}
        for cell, c in k.groupby("cell"):
            i = protocol.crossing(c.health.to_numpy(), 0.95)
            if i is not None:
                lab[cell] = c.efc.iloc[i]
        s = np.median(list(lab.values()))
        ax.axhspan(95, 101, color=BAND, lw=0, zorder=0)
        col = BLUE if kind in KNEE else GOLD
        for cell, c in k.groupby("cell"):
            ax.plot(c.efc / s, 100 * c.health, color=col, lw=0.4, alpha=0.45 if kind in KNEE else 0.7, zorder=1)
        ax.axhline(95, color=INK, lw=0.6, ls="--", zorder=2); ax.axvline(1, color=INK, lw=0.6, ls=":", zorder=2)
        ax.set_xlim(0, min(12, np.nanpercentile(k.efc / s, 99))); ax.set_ylim(68, 101)
        model, chem, source = INFO[kind]
        tag(ax, f"({'abcdef'[n]}) {model}\n{chem}, {source}")
    fig.supxlabel("lab clock $u$ = charge passed / lab cells' charge passed at 95% health", fontsize=FS, y=0.01)
    for ax in axes[:, 0]:
        ax.set_ylabel("health (%)")
    axes[1, 0].text(4.0, 96.4, "lab test", va="bottom", ha="left")
    fig.savefig(OUT / "fig4_trajectories.png"); plt.close(fig)


SOTA_COLOR = GOLD


def sota_figures(paper: Path, sota_csv: Path) -> None:
    """Result figures against Wang et al. 2024 trained on fully drained cells (gold); this work (blue)."""
    d = pd.read_csv(paper / "by_draw.csv")
    d = d[d.k.isin([1, 2, 4, 8]) & d.kind.isin(POOL) & (d.method == "ours")]
    s = pd.read_csv(sota_csv)
    ours = lambda b: d[d.band.isin(b)].groupby(["kind", "band"]).mae.mean().groupby("kind").mean()
    sota = lambda b: s[s.band.isin(b)].groupby(["kind", "band", "cell"]).mae.mean().groupby(["kind", "band"]).mean().groupby("kind").mean()
    kinds = sorted(sota(["100-70"]).index, key=lambda k: (k not in KNEE, INFO[k][0]))
    # per kind
    fig, axes = plt.subplots(1, 2, figsize=(W, 0.19 * len(kinds) + 0.95), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    y = np.arange(len(kinds))
    for ax, (title, bands) in zip(axes, [("(a) 100% to 70% health", ["100-70"]), ("(b) below 85% health", ["85-80", "80-70"])]):
        ax.barh(y - 0.2, sota(bands).reindex(kinds), 0.38, color=SOTA_COLOR, lw=0)
        ax.barh(y + 0.2, ours(bands).reindex(kinds), 0.38, color=BLUE, lw=0)
        ax.set_xlabel("MAE (health points)"); tag(ax, title)
    axes[0].set_yticks(y, [label(k) + (" ●" if k in KNEE else "") for k in kinds]); axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", length=0)
    knee_marks(axes[0], kinds)
    axes[1].text(0.97, 0.06, LABEL_S, color="#B07D00", transform=axes[1].transAxes, ha="right", va="bottom")
    axes[1].text(0.97, 0.01, LABEL_O, color=BLUE, transform=axes[1].transAxes, ha="right", va="bottom")
    fig.savefig(OUT / "fig5_error_by_kind.png"); plt.close(fig)
    # by health band, two groups
    bands = [("100–70%", ["100-70"]), ("85–80%", ["85-80"]), ("80–70%", ["80-70"])]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.1), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (title, group) in zip(axes, [("(a) kinds whose cells turn sharply", [k for k in kinds if k in KNEE]),
                                         ("(b) other kinds", [k for k in kinds if k not in KNEE])]):
        x = np.arange(len(bands))
        vs = [sota(b).reindex(group).mean() for _, b in bands]
        vo = [ours(b).reindex(group).mean() for _, b in bands]
        ax.bar(x - 0.2, vs, 0.38, color=SOTA_COLOR, lw=0)
        ax.bar(x + 0.2, vo, 0.38, color=BLUE, lw=0)
        for xi, a, b in zip(x, vs, vo):
            ax.text(xi - 0.2, a + 0.05, f"{a:.1f}", ha="center", va="bottom")
            ax.text(xi + 0.2, b + 0.05, f"{b:.1f}", ha="center", va="bottom")
        ax.set_xticks(x, [t for t, _ in bands]); ax.set_xlabel(f"true health ({len(group)} kinds)")
        ax.tick_params(axis="x", length=0)
        tag(ax, title)
    axes[0].set_ylabel("MAE (health points)"); axes[0].set_ylim(0, 4.4)
    axes[1].text(0.02, 0.98, LABEL_S, color="#B07D00", transform=axes[1].transAxes, ha="left", va="top")
    axes[1].text(0.02, 0.88, LABEL_O, color=BLUE, transform=axes[1].transAxes, ha="left", va="top")
    fig.savefig(OUT / "fig6_error_by_health.png"); plt.close(fig)
    # lab cells
    fig, ax = plt.subplots(figsize=(W * 0.6, 1.9))
    x = d[(d.band == "100-70") & d.kind.isin(kinds)].groupby(["kind", "k"]).mae.mean().groupby("k").mean()
    ref = sota(["100-70"]).reindex(kinds).mean()
    ax.axhline(ref, color=GOLD, lw=1.2, ls="--")
    ax.plot(x.index, x.values, "o-", color=BLUE, lw=1.2, ms=3.5)
    ax.text(8, ref - 0.004, LABEL_S, color="#B07D00", ha="right", va="top")
    ax.set_ylim(ref - 0.03, x.values.max() + 0.01)
    ax.set_yticks(np.arange(1.88, x.values.max() + 0.01, 0.04))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax.text(1.12, x.values[0], LABEL_O, color=BLUE, ha="left", va="center")
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"]); ax.minorticks_off()
    ax.set_xlabel("lab cells"); ax.set_ylabel("MAE, 100% to 70%\n(health points)")
    fig.savefig(OUT / "fig7_lab_cells.png"); plt.close(fig)
    print("sota figures written")


DARK_GOLD = "#B07D00"                                     # gold for text and thin marks on white
SEVEN = {"c_win": ("window charge", BLUE), "c_vshift": ("half-charge voltage", ROCK),
         "c_cc": ("constant-current share", GOLD), "c_mid": ("mid-window charge", DARK_GOLD),
         "c_q8": ("charge by $V_8$", GREY), "c_q20": ("charge by $V_{20}$", RED), "c_q32": ("charge by $V_{32}$", INK)}


def box(ax, x, y, w, h, text, edge=GREY, face="#F3F5F9", lw=0.6):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                                   fc=face, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", linespacing=1.15)


def arrow(ax, a, b, color=INK, ls="-", text=None, side=0.08):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=7, ls=ls,
                                          shrinkA=0, shrinkB=0))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + side, text, color=color, ha="center", va="bottom")


def fig_method() -> None:
    """The method as a block diagram (the Transducers board figure's style): the lab path in gold, the test cell's
    charge path in blue, training on the old kinds dashed."""
    fig, ax = plt.subplots(figsize=(W, 2.75))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.4); ax.axis("off")
    # lab path (gold)
    box(ax, 0.0, 3.95, 2.3, 1.0, "lab cells of the\nnew kind ($k$ = 1–8)", edge=GOLD)
    box(ax, 3.1, 3.95, 2.5, 1.0, "lab clock $u$, and $u$\nadjusted to usage", edge=GOLD)
    arrow(ax, (2.3, 4.45), (3.1, 4.45), GOLD)
    # test-cell path (blue)
    box(ax, 0.0, 2.05, 2.3, 1.2, "test cell:\nthroughput, usage\nand full charges", edge=BLUE)
    box(ax, 3.1, 2.05, 2.5, 1.2, "7 charge quantities\nat 8 points of life\n(vs. its first charge)", edge=BLUE)
    arrow(ax, (2.3, 2.65), (3.1, 2.65), BLUE)
    arrow(ax, (1.15, 3.25), (3.1, 4.05), GOLD)                 # throughput onto the lab clock
    box(ax, 6.3, 2.05, 1.4, 1.2, "GRU\n16 units", edge=BLUE)
    arrow(ax, (5.6, 2.65), (6.3, 2.65), BLUE)
    box(ax, 8.3, 2.05, 1.4, 2.9, "MLP\n2 × 32\nunits", edge=INK)
    arrow(ax, (7.7, 2.65), (8.3, 2.65), BLUE)
    arrow(ax, (5.6, 4.45), (8.3, 4.45), GOLD, text="clocks + curve flag")
    box(ax, 10.0, 2.95, 1.0, 1.1, "health\n(SoH)", edge=INK, face="white")
    arrow(ax, (9.7, 3.5), (10.0, 3.5), INK)
    # training (old kinds)
    box(ax, 0.6, 0.05, 8.7, 1.1, "old kinds, labelled over their whole life, each playing the new kind\n"
        "(8 lab-cell draws per $k$); Huber loss, early stopping on a fifth of them", edge=GREY, face="white")
    arrow(ax, (7.0, 1.15), (7.0, 2.05), GREY, ls="--")
    arrow(ax, (9.0, 1.15), (9.0, 2.05), GREY, ls="--")
    ax.text(7.1, 1.6, "train", color=GREY, ha="left", va="center")
    ax.text(10.5, 2.75, "running\nminimum", ha="center", va="top", color=GREY, linespacing=1.0)
    fig.savefig(OUT / "fig9_method.png"); plt.close(fig)


def kind_scale(k: pd.DataFrame) -> float:
    """The lab clock's unit for a kind's figure: the median throughput at 95% over every cell that reaches it."""
    at = [c.efc.iloc[i] for _, c in k.groupby("cell") if (i := protocol.crossing(c.health.to_numpy(), 0.95)) is not None]
    return float(np.median(at))


def median_curve(k: pd.DataFrame, x: str, grid: np.ndarray) -> np.ndarray:
    """A kind's median health over its cells at each grid point (cells are interpolated within their own span;
    a point counts where at least three cells reach it)."""
    rows = []
    for _, c in k.groupby("cell"):
        xv, h = c[x].to_numpy(float), c.health.to_numpy(float)
        rows.append(np.where((grid >= xv.min()) & (grid <= xv.max()), np.interp(grid, xv, h), np.nan))
    a = np.array(rows)
    n = np.isfinite(a).sum(0)
    with np.errstate(all="ignore"):
        return np.where(n >= 3, np.nanmedian(a, 0), np.nan)


def fig_clock(m: pd.DataFrame) -> None:
    """(a) each kind's median health against raw throughput; (b) the same on its lab clock u: at u = 1 every kind is
    at 95% by construction, and the kinds stay close for a while after it."""
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True, gridspec_kw={"wspace": 0.1})
    g_raw, g_u = np.logspace(0, 4.2, 160), np.linspace(0, 6, 160)
    for kind, k in m.groupby("kind"):
        k = k.assign(u=k.efc / kind_scale(k))
        col = BLUE if kind in KNEE else GOLD
        axes[0].plot(g_raw, 100 * median_curve(k, "efc", g_raw), color=col, lw=0.8, alpha=0.85)
        axes[1].plot(g_u, 100 * median_curve(k, "u", g_u), color=col, lw=0.8, alpha=0.85)
    axes[0].set_xscale("log"); axes[0].set(xlabel="charge passed (full equivalent cycles)", ylabel="median health (%)",
                                           ylim=(68, 101), xlim=(1, 1.6e4))
    axes[1].set(xlabel="lab clock $u$", xlim=(0, 6))
    for ax in axes:
        ax.axhline(95, color=INK, lw=0.6, ls="--")
    axes[1].axvline(1, color=INK, lw=0.6, ls=":")
    tag(axes[0], "(a) raw throughput"); tag(axes[1], "(b) lab clock")
    axes[0].text(1.5, 73, "kinds that turn sharply", color=BLUE, ha="left")
    axes[0].text(1.5, 70, "other kinds", color=DARK_GOLD, ha="left")
    fig.savefig(OUT / "fig10_clock.png"); plt.close(fig)


def example_cell(m: pd.DataFrame, curves: pd.DataFrame, kind: str = "mich", k: int = 4) -> pd.DataFrame:
    """The test cell of Figure 1 (b): its curves, in throughput order, down to 70% health."""
    km = m[m.kind == kind]
    cut = {c: g.efc.iloc[i] for c, g in km.groupby("cell") if (i := protocol.crossing(g.health.to_numpy(), 0.95)) is not None}
    lab = sorted(cut)[:: max(1, len(cut) // k)][:k]
    cv = curves[curves.kind == kind]
    field = [c for c in cv.cell.unique() if c not in lab]
    g = cv[cv.cell == field[len(field) // 2]].sort_values("efc")
    return g[g.health >= 0.7].reset_index(drop=True)


def fig_charges(m: pd.DataFrame) -> None:
    """The charge inputs on Figure 1's test cell: (a) its first charge and one at about 80% health, with the window
    between the voltages where it was 20% and 80% charged when new and the three grid voltages; (b) the seven
    quantities over its life against its health; (c) the network's input at its last reading: 7 quantities x 8 points."""
    from curve_features import HISTORY_CHANNELS, car_history, car_series
    curves = protocol.load_curves(m)
    g = example_cell(m, curves)
    s = car_series(g)
    grid = np.linspace(float(g.v_low.iloc[0]), float(g.v_high.iloc[0]), 40)
    qc = g[[f"qc{i}" for i in range(40)]].to_numpy(float) / float(g.nominal.iloc[0])
    fig = plt.figure(figsize=(W, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.1, 0.75], wspace=0.45)
    a, b, c = (fig.add_subplot(gs[0, i]) for i in range(3))
    new, old = 0, int((g.health - 0.80).abs().idxmin())
    q0 = qc[new]
    ok = np.isfinite(q0)
    tot = np.nanmax(q0)
    v20, v50, v80 = np.interp([0.2 * tot, 0.5 * tot, 0.8 * tot], q0[ok], grid[ok])
    a.axhspan(v20, v80, color=BAND, lw=0, zorder=0)
    a.plot(q0, grid, color=GOLD, lw=1.1)
    a.plot(qc[old], grid, color=BLUE, lw=1.1)
    for j in (8, 20, 32):
        a.plot(qc[old][j], grid[j], "o", ms=2.8, color=INK, zorder=4)
        a.text(qc[old][j] - 0.02, grid[j], f"$V_{{{j}}}$", ha="right", va="bottom")
    a.text(0.22, 3.3, "grey: window\n20–80% charged\nwhen new", ha="left", va="center", linespacing=1.0)
    a.text(np.nanmax(q0), grid[-1] + 0.03, "new", color=DARK_GOLD, ha="right", va="bottom")
    a.text(np.nanmax(qc[old]) - 0.03, grid[-1] + 0.03, f"{100 * g.health[old]:.0f}%", color=BLUE, ha="right", va="bottom")
    a.set(xlabel="charge taken (fraction of nominal)", ylabel="voltage (V)")
    tag(a, "(a) charge curves", pad=9)
    h = 100 * g.health.to_numpy()
    for f, (name, col) in SEVEN.items():
        v = s[f].to_numpy(float) - (1.0 if f in ("c_win", "c_mid") else 0.0)
        b.plot(h, v, color=col, lw=0.8)
    b.invert_xaxis(); b.axhline(0, color=GREY, lw=0.4)
    b.set(xlabel="health (%)", ylabel="change from first charge")
    tag(b, "(b) seven quantities", pad=9)
    last = g.iloc[[-1]][["cell", "efc"]]
    hist = car_history({g.cell.iloc[0]: g}, last).to_numpy(float, copy=True).reshape(8, len(HISTORY_CHANNELS)).T.copy()
    for i, f in enumerate(HISTORY_CHANNELS):
        hist[i] -= 1.0 if f in ("c_win", "c_mid") else 0.0
    lim = np.nanmax(np.abs(hist))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("gold_white_blue", [GOLD, "white", BLUE])
    im = c.imshow(hist, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    c.yaxis.tick_right()
    c.set_yticks(range(7), [SEVEN[f][0] for f in HISTORY_CHANNELS], fontsize=FS - 1.5)
    for tl, f in zip(c.get_yticklabels(), HISTORY_CHANNELS):
        tl.set_color(SEVEN[f][1])
    c.set_xticks(range(8), [f"{t + 1}" for t in range(8)])
    c.set_xlabel("point of life (eighths)")
    c.tick_params(length=0)
    for sp in c.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=c, orientation="horizontal", fraction=0.06, pad=0.32, aspect=12)
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(width=0.6, length=2)
    cb.set_ticks([-0.3, 0, 0.3]); cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    tag(c, f"(c) input at {100 * g.health.iloc[-1]:.0f}% health", pad=9)
    fig.savefig(OUT / "fig11_charges.png"); plt.close(fig)


def family(chem: str) -> str:
    """Cathode family of a chemistry string, for the dataset figure."""
    if chem.startswith("Na"):
        return "Na-ion"
    if chem in ("LCO", "NMC/LCO"):
        return chem
    if chem in ("NMC/NCA", "NCM+NCA"):
        return "NMC + NCA"
    return "NCA" if chem.startswith("NCA") else "NMC"


def fig_dataset(t: pd.DataFrame, with_curves: set) -> None:
    """(a) cells per kind, blue where the kind has charge or discharge curves, grey where not; (b) cells per cathode
    family; (c) each kind's lab test against its full test (days, log-log)."""
    fig = plt.figure(figsize=(W, 4.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1, 1], hspace=0.75, wspace=0.45)
    a, b, c = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    t = t.sort_values("cells", ascending=False).reset_index(drop=True)
    x = np.arange(len(t))
    a.bar(x, t.cells, color=[BLUE if k in with_curves else GREY for k in t.kind], width=0.75, lw=0)
    a.set_xticks(x, [INFO[k][2] for k in t.kind], rotation=90, fontsize=FS - 1)
    a.set_xlim(-0.6, len(t) - 0.4)
    a.tick_params(axis="x", length=0)
    for xi, k in zip(x, t.kind):
        if k in KNEE:
            a.text(xi, t.cells[xi] + 3, "●", color=BLUE, ha="center", va="bottom", fontsize=FS - 3)
    a.set_ylabel("cells")
    a.text(0.97, 0.95, f"{len(t)} kinds, {int(t.cells.sum()):,} cells", transform=a.transAxes, ha="right", va="top")
    a.text(0.97, 0.82, "with charge curves", color=BLUE, transform=a.transAxes, ha="right", va="top")
    a.text(0.97, 0.71, "capacity only", color=GREY, transform=a.transAxes, ha="right", va="top")
    tag(a, "(a) cells per kind")
    fam = t.assign(f=t.chemistry.map(family)).groupby("f").cells.sum().sort_values()
    b.barh(np.arange(len(fam)), fam.values, color=[BLUE, ROCK, GOLD, DARK_GOLD, GREY, PALE_BLUE][: len(fam)][::-1], lw=0)
    b.set_yticks(np.arange(len(fam)), fam.index); b.tick_params(axis="y", length=0)
    for i, v in enumerate(fam.values):
        b.text(v + 15, i, f"{v}", va="center", ha="left")
    b.set_xlabel("cells"); b.set_xlim(0, fam.max() * 1.35)
    tag(b, "(b) cathode family")
    c.loglog(t.days95, t.days_life, "o", ms=3, color=GOLD, mec="none")
    kn = t.kind.isin(KNEE)
    c.loglog(t.days95[kn], t.days_life[kn], "o", ms=3, color=BLUE, mec="none")
    lim = (1, 1500)
    for r, ls in ((1, "-"), (10, "--"), (100, ":")):
        c.plot(lim, [lim[0] * r, lim[1] * r], color=GREY, lw=0.5, ls=ls)
    c.set(xlim=(1, 200), ylim=(2, 1500), xlabel="lab test (days)", ylabel="full test (days)")
    c.text(2.2, 40, "10×", color=GREY); c.text(2.2, 400, "100×", color=GREY); c.text(100, 45, "1×", color=GREY)
    tag(c, "(c) test length")
    fig.savefig(OUT / "fig12_dataset.png"); plt.close(fig)


def fig_cell_errors(d: pd.DataFrame, s: pd.DataFrame, kinds: list) -> None:
    """(a) the distribution of the per-cell MAE (100% to 70%) over the test cells of the kinds with charge data:
    this work (mean over k and draws per cell) and Wang et al. [2] (each cell scored once, from its fold);
    (b) the spread of the kind's MAE over the five lab-cell draws, against the number of lab cells."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.1), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.35})
    oc = d[(d.band == "cell") & d.kind.isin(kinds)].groupby(["kind", "cell"]).mae.mean()
    sc = s[(s.band == "100-70") & s.kind.isin(kinds)].groupby(["kind", "cell"]).mae.mean()
    for v, col, lb in ((sc, GOLD, LABEL_S), (oc, BLUE, LABEL_O)):
        x = np.sort(v.to_numpy())
        a.plot(x, np.arange(1, len(x) + 1) / len(x) * 100, color=col, lw=1.1)
        med = np.median(x)
        a.plot([med, med], [0, 50], color=col, lw=0.6, ls=":")
    a.set(xscale="log", xlabel="MAE per test cell (health points)", ylabel="test cells (%)", ylim=(0, 101))
    a.set_xticks([0.3, 1, 3, 10], ["0.3", "1", "3", "10"])
    a.text(0.98, 0.22, f"Wang et al. [2]: median {np.median(sc):.1f}", color=DARK_GOLD, transform=a.transAxes, va="top", ha="right")
    a.text(0.98, 0.12, f"this work: median {np.median(oc):.1f}", color=BLUE, transform=a.transAxes, va="top", ha="right")
    tag(a, f"(a) every test cell ({len(oc):,} and {len(sc):,} cells)")
    w = d[(d.band == "100-70")].groupby(["kind", "k"]).mae
    spread = (w.max() - w.min()).groupby("k").mean()
    sd = w.std().groupby("k").mean()
    b.bar(np.arange(4) - 0.18, spread.values, 0.34, color=PALE_BLUE, lw=0)
    b.bar(np.arange(4) + 0.18, sd.values, 0.34, color=BLUE, lw=0)
    b.set_xticks(np.arange(4), [str(k) for k in spread.index]); b.tick_params(axis="x", length=0)
    b.set(xlabel="lab cells", ylabel="health points")
    b.text(0.97, 0.95, "range over 5 draws", color=ROCK, transform=b.transAxes, ha="right", va="top")
    b.text(0.97, 0.85, "standard deviation", color=BLUE, transform=b.transAxes, ha="right", va="top")
    tag(b, "(b) draw to draw")
    fig.savefig(OUT / "fig13_cell_errors.png"); plt.close(fig)


def fig_bands(d: pd.DataFrame) -> None:
    """(a) MAE in each health band, mean over the held-out kinds, for 1, 2, 4 and 8 lab cells; (b) the spread over
    kinds in each band (mean over k): box = middle half, whiskers = 10th to 90th percentile."""
    order = ["100-95", "95-90", "90-85", "85-80", "80-70"]
    names = ["100–95", "95–90", "90–85", "85–80", "80–70"]
    per = d[d.band.isin(order)].groupby(["kind", "k", "band"]).mae.mean()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.1), sharey=True, gridspec_kw={"wspace": 0.1})
    for i, k in enumerate([1, 2, 4, 8]):
        v = per.xs(k, level="k").groupby("band").mean().reindex(order)
        col = HEALTH_CMAP(i / 3)
        a.plot(range(5), v.values, "o-", color=col, lw=1.0, ms=3)
        a.text(0.27 + 0.07 * i, 0.95, f"{k}", color=col, transform=a.transAxes, ha="left", va="top")
    a.text(0.03 + 0.22, 0.95, "lab cells:", transform=a.transAxes, ha="right", va="top")
    a.set_xticks(range(5), names); a.set_xlim(-0.3, 4.3)
    a.set(xlabel="true health (%)", ylabel="MAE (health points)")
    a.axvspan(-0.3, 0.5, color=BAND, lw=0, zorder=0)
    a.text(0.1, 2.6, "lab\ntest", ha="center", va="bottom", linespacing=1.0)
    tag(a, "(a) mean over kinds")
    kk = per.groupby(["kind", "band"]).mean().unstack("band").reindex(columns=order)
    data = [kk[c].dropna().to_numpy() for c in order]
    bp = b.boxplot(data, positions=range(5), widths=0.5, whis=(10, 90), showfliers=False, patch_artist=True,
                   medianprops=dict(color=GOLD, lw=1.2), boxprops=dict(fc=PALE_BLUE, ec=BLUE, lw=0.6),
                   whiskerprops=dict(color=BLUE, lw=0.6), capprops=dict(color=BLUE, lw=0.6))
    b.set_xticks(range(5), names); b.set_xlabel("true health (%)")
    b.text(0.03, 0.95, "median over kinds", color=DARK_GOLD, transform=b.transAxes, va="top")
    tag(b, f"(b) spread over {kk.shape[0]} kinds")
    fig.savefig(OUT / "fig14_bands.png"); plt.close(fig)


def fig_kind_scatter(ours: pd.Series, sota: pd.Series, days95: pd.Series) -> None:
    """(a) this work against Wang et al. [2] per kind (100% to 70%); (b) this work's MAE against the kind's lab-test
    length. Blue: kinds whose cells turn sharply; gold: other kinds."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"wspace": 0.35})
    both = [k for k in sota.index if k in ours.index]
    cols = [BLUE if k in KNEE else GOLD for k in both]
    a.plot([0, 5.2], [0, 5.2], color=GREY, lw=0.6, ls="--")
    a.scatter(sota[both], ours[both], s=14, c=cols, edgecolors="none", zorder=3)
    a.set(xlim=(0, 5.2), ylim=(0, 5.2), xlabel="Wang et al. [2], cells drained", ylabel="this work, lab cells to 95%")
    better = int((ours[both] < sota[both]).sum())
    a.text(4.9, 0.4, f"this work lower:\n{better} of {len(both)} kinds", ha="right", va="bottom", linespacing=1.0)
    a.text(2.25, 5.1, f"Wang et al. lower:\n{len(both) - better} of {len(both)} kinds", ha="left", va="top",
           linespacing=1.0)
    a.set_aspect("equal")
    tag(a, "(a) MAE per kind (health points)")
    k = list(ours.index)
    b.scatter(days95[k], ours[k], s=14, c=[BLUE if x in KNEE else GOLD for x in k], edgecolors="none")
    b.set(xscale="log", xlabel="lab test to 95% health (days)", ylabel="MAE, this work (health points)", ylim=(0, 5.2))
    b.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    b.text(0.97, 0.95, "turn sharply", color=BLUE, transform=b.transAxes, ha="right", va="top")
    b.text(0.97, 0.85, "other kinds", color=DARK_GOLD, transform=b.transAxes, ha="right", va="top")
    tag(b, f"(b) all {len(k)} kinds")
    fig.savefig(OUT / "fig15_kind_scatter.png"); plt.close(fig)


def more_result_figures(paper: Path, sota_csv: Path) -> None:
    d = pd.read_csv(paper / "by_draw.csv")
    d = d[d.k.isin([1, 2, 4, 8]) & d.kind.isin(POOL) & (d.method == "ours")]
    s = pd.read_csv(sota_csv)
    kinds_csv = pd.read_csv(OUT / "kinds.csv").set_index("kind")
    ours = d[d.band == "100-70"].groupby(["kind", "band"]).mae.mean().groupby("kind").mean()
    sota = s[s.band == "100-70"].groupby(["kind", "cell"]).mae.mean().groupby("kind").mean()
    fig_dataset(kinds_csv.reset_index(), set(s.kind))
    fig_cell_errors(d, s, sorted(set(s.kind)))
    fig_bands(d)
    fig_kind_scatter(ours, sota, kinds_csv.days95)
    print("more figures written")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "data":
        m = moments()
        t = kinds_table(m)
        fig_setting(m); fig_lab_time(t); fig_trajectories(m)
        fig_method(); fig_clock(m); fig_charges(m)
        print(t[["kind", "cells", "days95", "days80", "days70", "knee"]].round(0).to_string(index=False))
        print("cells", t.cells.sum(), "median lab days", round(t.days95.median()))
    else:
        sota_figures(ROOT / "results", ROOT / "results" / "sota_per_cell.csv")
        more_result_figures(ROOT / "results", ROOT / "results" / "sota_per_cell.csv")
