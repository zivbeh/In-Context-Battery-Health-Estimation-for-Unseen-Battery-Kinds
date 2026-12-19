"""The paper's figures and its table of kinds.

    python scripts/paper_figures.py data       # from data/life: paper/figures/kinds.csv and figures 1, 2, 4, 9, 10, 11
    python scripts/paper_figures.py results    # from results/: figures 5, 6, 7, 12, 13, 14, 15

Each figure is written as .png (300 dpi) and .pdf to paper/figures/. Figure 8 is scripts/example_band.py.

Style (as the Transducers 2027 abstracts' make_figures.py): Times serif at one font size, thin axes without top and
right spines, Berkeley Blue and California Gold as the two main colours with Founders Rock, grey, black (measured) and
one red accent; panels titled "(a) ..." at their top left, and lines labelled where they are drawn instead of legends.
This work is blue, Wang et al. [1] and the lab cells are gold.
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
SHARP, OTHER = "#ED4E33", "#8a8a8a"                     # Golden Gate: kinds that turn sharply; grey: other kinds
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
        "nasa rwth_sanyo samsung_25r samsung_30q snl_nca snl_nmc sony_vtc5a "
        "sony_vtc6_snu stanford_formation stanford_nca tongji1 tongji2 tongji3 ul_pur").split()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from knees import knee_kinds  # noqa: E402
KNEE = knee_kinds()          # kinds where at least half of the cells have a knee (scripts/knees.py)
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
    "tongji2": ("18650, 3.5 Ah", "NMC", "Tongji"), "tongji3": ("18650, 2.5 Ah", "NMC+NCA", "Tongji"),
    "ul_pur": ("Panasonic NCR18650B", "NCA", "UL–Purdue"), "xjtu_all": ("Lishen 18650, 2.0 Ah", "NMC532", "XJTU"),
}
LABEL_S, LABEL_O = "Wang et al. [1], full ageing test", "this work, lab cells to 95%"


def label(kind: str) -> str:
    model, chem, source = INFO[kind]
    return f"{model}, {chem} ({source})"


def tag(ax, t: str, pad: float = 3) -> None:
    """A panel's title at its top left, as "(a) ..." in the Transducers figures."""
    ax.set_title(t, loc="left", pad=pad)


def knee_marks(ax, kinds: list, axis: str = "y") -> None:
    """A Golden Gate dot after the tick label of each kind whose cells turn sharply."""
    ticks = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    for t, k in zip(ticks, kinds):
        if k in KNEE:
            t.set_color(SHARP)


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
        start = max(int(np.argmax(q > 0.002)) - 1, 0)          # from where the charge starts to rise
        ax.plot(q[start:], grid[start:], color=cmap(norm(100 * r.health)), lw=1.0)
    ax.set(xlabel="charge taken (fraction of nominal)", ylabel="voltage (V)")
    cax = ax.inset_axes([0.80, 0.08, 0.05, 0.33])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[70, 85, 100])
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(width=0.6, length=2)
    cax.text(-1.2, 0.5, "health (%)", rotation=90, transform=cax.transAxes, ha="right", va="center")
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
    ax.text(980, 5, "lab test, to 95%", color=DARK_GOLD, ha="right", va="center")
    ax.text(980, 4, "full ageing test", color="#8E9BC6", ha="right", va="center")
    ax.tick_params(axis="y", length=0)
    fig.savefig(OUT / "fig2_lab_time.png"); plt.close(fig)


def fig_trajectories(m: pd.DataFrame) -> None:
    show = ["mich", "stanford_formation", "isu_ilcc", "snl_nca", "lg_mj1_tum", "sony_vtc6_snu"]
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
        col = SHARP if kind in KNEE else OTHER
        for cell, c in k.groupby("cell"):
            ax.plot(c.efc / s, 100 * c.health, color=col, lw=0.4, alpha=0.45 if kind in KNEE else 0.7, zorder=1)
        ax.axhline(95, color=INK, lw=0.6, ls="--", zorder=2); ax.axvline(1, color=INK, lw=0.6, ls=":", zorder=2)
        ax.set_xlim(0, min(12, np.nanpercentile(k.efc / s, 99))); ax.set_ylim(68, 101)
        model, chem, source = INFO[kind]
        tag(ax, f"({'abcdef'[n]}) {model}\n{chem}, {source}")
    fig.supxlabel("relative throughput $u$ = charge passed / median charge passed at 95% health", fontsize=FS, y=0.01)
    for ax in axes[:, 0]:
        ax.set_ylabel("health (%)")
    axes[1, 0].text(4.0, 96.4, "lab test", va="bottom", ha="left")
    fig.savefig(OUT / "fig4_trajectories.png"); plt.close(fig)


SOTA_COLOR = GOLD


def sota_figures(paper: Path, sota_csv: Path) -> None:
    """Result figures against Wang et al. 2024 trained on the full ageing test (gold); this work (blue)."""
    d = pd.read_csv(paper / "by_draw.csv")
    d = d[d.k.isin([1, 2, 4, 8]) & d.kind.isin(POOL) & (d.method == "ours")]
    s = pd.read_csv(sota_csv)
    s = s[s.kind.isin(POOL)]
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
        ax.set_xlim(0, 1.08 * max(sota(bands).reindex(kinds).max(), ours(bands).reindex(kinds).max()))
    axes[0].set_yticks(y, [label(k) + (" ●" if k in KNEE else "") for k in kinds]); axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", length=0)
    knee_marks(axes[0], kinds)
    fig.text(0.62, -0.02, LABEL_S, color="#B07D00", ha="right", va="top")
    fig.text(0.66, -0.02, LABEL_O, color=BLUE, ha="left", va="top")
    fig.savefig(OUT / "fig5_error_by_kind.png"); plt.close(fig)
    # (6) cells that turn sharply and the other cells; the bands below 85%
    allm = pd.read_csv(paper / "by_draw.csv")
    allm = allm[allm.k.isin([1, 2, 4, 8]) & allm.kind.isin(kinds)]
    oc = d[(d.band == "cell") & d.kind.isin(kinds)].groupby(["kind", "cell"]).mae.mean()
    sc = s[(s.band == "100-70") & s.kind.isin(kinds)].groupby(["kind", "cell"]).mae.mean()
    com = oc.index.intersection(sc.index)
    knees = pd.read_csv(OUT / "knees.csv").set_index(["kind", "cell"])
    kc = pd.DataFrame({"o": oc.loc[com], "s": sc.loc[com]}).join(knees[["knee"]], how="inner")
    groups = [("turn sharply", kc[kc.knee == True]), ("other cells", kc[kc.knee == False])]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.1), gridspec_kw={"wspace": 0.3})
    for ax, (title, rows) in zip(axes, [("(a) test cells, 100% to 70%", [(n, g.groupby(level=0).s.mean().mean(),
                                                                          g.groupby(level=0).o.mean().mean(), len(g))
                                                                         for n, g in groups]),
                                         ("(b) below 85%, kinds with charge data", [(b.replace("-", "–") + "%", sota([b]).reindex(kinds).mean(),
                                                                       ours([b]).reindex(kinds).mean(), None)
                                                                      for b in ["85-80", "80-70"]])]):
        x = np.arange(len(rows))
        vs, vo = [r[1] for r in rows], [r[2] for r in rows]
        ax.bar(x - 0.2, vs, 0.38, color=SOTA_COLOR, lw=0)
        ax.bar(x + 0.2, vo, 0.38, color=BLUE, lw=0)
        for xi, a, b in zip(x, vs, vo):
            ax.text(xi - 0.2, a + 0.05, f"{a:.1f}", ha="center", va="bottom")
            ax.text(xi + 0.2, b + 0.05, f"{b:.1f}", ha="center", va="bottom")
        ax.set_xticks(x, [r[0] + (f"\n({r[3]:,} cells)" if r[3] else "") for r in rows])
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, max(vs + vo) * 1.6)
        tag(ax, title)
    axes[0].set_ylabel("MAE (health points)")
    axes[1].text(0.98, 0.98, LABEL_S, color="#B07D00", transform=axes[1].transAxes, ha="right", va="top")
    axes[1].text(0.98, 0.88, LABEL_O, color=BLUE, transform=axes[1].transAxes, ha="right", va="top")
    fig.savefig(OUT / "fig6_error_by_health.png"); plt.close(fig)
    # (7) lab cells, with 95% intervals over kinds
    rng = np.random.default_rng(0)
    ci = lambda v: np.percentile(v[rng.integers(len(v), size=(5000, len(v)))].mean(1), [2.5, 97.5])
    fig, a = plt.subplots(figsize=(0.55 * W, 2.2))
    per = d[(d.band == "100-70") & d.kind.isin(kinds)].groupby(["kind", "k"]).mae.mean().unstack()
    ref = sota(["100-70"]).reindex(kinds).mean()
    a.axhline(ref, color=GOLD, lw=1.2, ls="--")
    for i, k in enumerate([1, 2, 4, 8]):
        v = per[k].dropna().to_numpy()
        lo, hi = ci(v)
        a.plot([i, i], [lo, hi], color=BLUE, lw=0.8)
        a.plot(i, v.mean(), "o", color=BLUE, ms=3.5)
    a.plot(range(4), per.mean().reindex([1, 2, 4, 8]).values, color=BLUE, lw=1.0)
    a.set_xticks(range(4), ["1", "2", "4", "8"]); a.set_xlim(-0.4, 3.4)
    a.set(xlabel="lab cells", ylabel="MAE, 100% to 70%\n(health points)", ylim=(0, None))
    a.text(0.08, 0.30, "this work, with 95%\ninterval over kinds", color=BLUE, transform=a.transAxes, ha="left", linespacing=1.0)
    a.text(0.08, 0.06, "Wang et al. [1], full\nageing test (dashed)", color="#B07D00", transform=a.transAxes, ha="left", linespacing=1.0)
    fig.savefig(OUT / "fig7_lab_cells.png"); plt.close(fig)
    print("sota figures written")


DARK_GOLD = "#B07D00"                                     # gold for text and thin marks on white
SEVEN = {"c_win": ("window charge", BLUE), "c_vshift": ("half-charge voltage", ROCK),
         "c_cc": ("constant-current share", GOLD), "c_mid": ("mid-window charge", DARK_GOLD),
         "c_q8": ("charge by $v_8$", GREY), "c_q20": ("charge by $v_{20}$", RED), "c_q32": ("charge by $v_{32}$", INK)}


def box(ax, x, y, w, h, text, edge=GREY, face="#F3F5F9", lw=0.6):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                                   fc=face, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", linespacing=1.15, fontsize=FS - 0.8)


def arrow(ax, a, b, color=INK, ls="-", text=None, side=0.08):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=7, ls=ls,
                                          shrinkA=0, shrinkB=0))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + side, text, color=color, ha="center", va="bottom")


FIRE, FACE_GOLD, FACE_BLUE, PANEL = "#D7263D", "#FFF1CC", "#E3E8F4", "#F1F1F1"


def block(ax, x, y, w, h, text, edge, face, fs=FS - 0.5):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.25",
                                                   fc=face, ec=edge, lw=1.0, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", linespacing=1.2, fontsize=fs, zorder=3)


def bars(ax, x, y, n, h, face, edge, w=0.22, gap=0.1):
    """A feature vector drawn as thin bars, FoundationStereo style; returns the right edge."""
    for i in range(n):
        ax.add_patch(matplotlib.patches.Rectangle((x + i * (w + gap), y), w, h, fc=face, ec=edge, lw=0.6, zorder=2))
    return x + n * (w + gap) - gap


def line(ax, pts, color, head=True):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys, color=color, lw=0.9, solid_capstyle="butt", zorder=1)
    if head:
        ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=7,
                                                          shrinkA=0, shrinkB=0), zorder=1)


def icon(ax, x, y, kind, r=0.36):
    """A round badge: a flame (trained on the old kinds) or a flask (fitted on the new kind's lab cells)."""
    P = matplotlib.path.Path
    col = FIRE if kind == "fire" else DARK_GOLD
    ax.add_patch(matplotlib.patches.Circle((x, y), r, fc=col, ec="white", lw=0.6, zorder=4))
    if kind == "fire":
        v = [(.08, .66), (.05, .4), (.45, .25), (.42, -.15), (.4, -.45), (.2, -.58), (0, -.58),
             (-.2, -.58), (-.42, -.45), (-.42, -.15), (-.42, .08), (-.28, .2), (-.22, .3),
             (-.18, .12), (-.1, .08), (-.05, .12), (-.02, .3), (.08, .45), (.08, .66), (.08, .66),
             (0, .12), (.05, -.05), (.2, -.15), (.18, -.3), (.16, -.45), (.08, -.5), (0, -.5),
             (-.08, -.5), (-.18, -.42), (-.18, -.3), (-.18, -.15), (-.05, -.05), (0, .12), (0, .12)]
        codes = ([P.MOVETO] + [P.CURVE4] * 18 + [P.CLOSEPOLY]) + ([P.MOVETO] + [P.CURVE4] * 12 + [P.CLOSEPOLY])
    else:
        v = [(-.13, .58), (.13, .58), (.13, .18), (.46, -.5), (-.46, -.5), (-.13, .18), (-.13, .58)]
        codes = [P.MOVETO] + [P.LINETO] * 5 + [P.CLOSEPOLY]
    v = [(x + r * a, y + r * b) for a, b in v]
    ax.add_patch(matplotlib.patches.PathPatch(P(v, codes), fc="white", ec="none", zorder=5))


def thumb(fig, rect, U=(22, 12.8)):
    a = fig.add_axes([rect[0] / U[0], rect[1] / U[1], rect[2] / U[0], rect[3] / U[1]])
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.6)
    return a


def fig_method(m: pd.DataFrame, kind: str = "mich", k: int = 4) -> None:
    """The method in the style of the FoundationStereo overview: the data at the input and output as thumbnails,
    the blocks fitted on the lab cells (flask) and trained on the old kinds (flame), features as bars."""
    from curve_features import HISTORY_CHANNELS, car_history
    km = m[m.kind == kind]
    cut = {c: g.efc.iloc[i] for c, g in km.groupby("cell") if (i := protocol.crossing(g.health.to_numpy(), 0.95)) is not None}
    lab = sorted(cut)[:: max(1, len(cut) // k)][:k]
    curves = protocol.load_curves(m)
    g = example_cell(m, curves, kind, k)
    pred = pd.read_parquet(ROOT / "data" / "predictions" / f"pred_{kind}.parquet")
    pred = pred[(pred.cell == g.cell.iloc[0]) & (pred.health >= 0.7)].sort_values("efc")

    U = (22, 12.8)
    fig = plt.figure(figsize=(W, W * U[1] / U[0]))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, U[0]); ax.set_ylim(0, U[1]); ax.axis("off")
    title = dict(fontsize=FS, fontweight="bold", ha="center", va="bottom")
    small = FS - 2

    # inputs: the new kind's lab cells (to 95%) and one unlabelled test cell's charges
    ax.text(2.2, 11.55, "Lab cells (new kind)", **title)
    a = thumb(fig, (0.5, 7.6, 3.4, 3.8))
    for c in lab:
        q = km[(km.cell == c) & (km.efc <= cut[c])]
        a.plot(q.efc, 100 * q.health, color=GOLD, lw=1.1)
    a.axhline(95, color=INK, lw=0.5, ls="--")
    a.set_ylim(94.3, 100.4)
    a.set_xlabel("throughput", fontsize=small, labelpad=1); a.set_ylabel("health", fontsize=small, labelpad=1)
    a.text(0.04, 0.07, "95%", transform=a.transAxes, ha="left", va="center", fontsize=small)

    ax.text(2.2, 5.25, "Test cell (no labels)", **title)
    a = thumb(fig, (0.5, 2.0, 3.4, 3.1))
    grid = np.linspace(float(g.v_low.iloc[0]), float(g.v_high.iloc[0]), 40)
    norm, cmap = plt.Normalize(70, 100), HEALTH_CMAP.reversed()
    for lv in [1.0, 0.9, 0.8, 0.7]:
        r = g.loc[(g.health - lv).abs().idxmin()]
        q = r[[f"qc{i}" for i in range(40)]].to_numpy(float) / float(r.nominal)
        st = max(int(np.argmax(q > 0.002)) - 1, 0)
        a.plot(q[st:], grid[st:], color=cmap(norm(100 * r.health)), lw=1.0)
    a.set_xlabel("charge", fontsize=small, labelpad=1); a.set_ylabel("voltage", fontsize=small, labelpad=1)
    a.text(0.97, 0.06, "new to old", transform=a.transAxes, ha="right", va="bottom", fontsize=small)

    # lab path: the two scales of the new kind, fitted on its lab cells
    block(ax, 5.3, 9.6, 4.4, 1.8, "time scale\n$u = Q/\\tilde{Q}_{95}$\n$u$\u2032$\\,= Q/\\hat{Q}_{95}(\\mathbf{z})$", GOLD, FACE_GOLD)
    block(ax, 5.3, 6.9, 4.4, 1.8, "charge scale\n$h - 1 = b\\,(x - x_{\\mathrm{new}})$\nfor 4 quantities $x$", GOLD, FACE_GOLD)
    icon(ax, 9.7, 11.4, "flask"); icon(ax, 9.7, 8.7, "flask")
    line(ax, [(3.9, 10.85), (5.3, 10.85)], DARK_GOLD)
    line(ax, [(3.9, 8.15), (4.33, 8.15)], DARK_GOLD, head=False)                 # hop over the blue line
    ax.add_patch(matplotlib.patches.Arc((4.45, 8.15), 0.24, 0.3, theta1=0, theta2=180, color=DARK_GOLD, lw=0.9))
    line(ax, [(4.57, 8.15), (5.3, 8.15)], DARK_GOLD)
    line(ax, [(3.9, 4.6), (4.45, 4.6), (4.45, 9.95)], BLUE, head=False)
    line(ax, [(4.45, 9.95), (5.3, 9.95)], BLUE); line(ax, [(4.45, 7.3), (5.3, 7.3)], BLUE)
    ax.text(4.55, 10.0, "$Q, \\mathbf{z}$", color=BLUE, fontsize=small, ha="left", va="bottom")
    ax.text(4.6, 7.35, "$x$", color=BLUE, fontsize=small, ha="left", va="bottom")
    e1 = bars(ax, 10.3, 9.95, 2, 1.1, FACE_GOLD, GOLD)
    e2 = bars(ax, 10.3, 7.25, 4, 1.1, FACE_GOLD, GOLD)
    ax.text(10.6, 11.15, "$u$, $u$\u2032", fontsize=small, ha="center", va="bottom")
    ax.text(10.72, 8.45, "4 healths", fontsize=small, ha="center", va="bottom")
    line(ax, [(9.7, 10.5), (10.3, 10.5)], DARK_GOLD); line(ax, [(9.7, 7.8), (10.3, 7.8)], DARK_GOLD)

    # test-cell path: seven charge quantities at eight points of life
    block(ax, 5.3, 2.6, 2.9, 1.8, "charge\nquantities", BLUE, FACE_BLUE)
    line(ax, [(3.9, 3.5), (5.3, 3.5)], BLUE)
    a = thumb(fig, (8.9, 2.45, 1.9, 2.1))
    last = g.iloc[[-1]][["cell", "efc"]]
    hist = car_history({g.cell.iloc[0]: g}, last).to_numpy(float, copy=True).reshape(8, len(HISTORY_CHANNELS)).T.copy()
    for i, f in enumerate(HISTORY_CHANNELS):
        hist[i] -= 1.0 if f in ("c_win", "c_mid") else 0.0
    lim = np.nanmax(np.abs(hist))
    a.imshow(hist, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("rwr", [RED, "white", ROCK]),
             vmin=-lim, vmax=lim, aspect="auto")
    ax.text(9.85, 4.65, "7 × 8 points of life", fontsize=small, ha="center", va="bottom")
    line(ax, [(8.2, 3.5), (8.9, 3.5)], BLUE)

    # the network, trained on the old kinds only
    ax.add_patch(matplotlib.patches.FancyBboxPatch((11.5, 1.15), 7.5, 8.05, boxstyle="round,pad=0,rounding_size=0.4",
                                                   fc=PANEL, ec="#BDBDBD", lw=1.2, zorder=0))
    ax.text(15.25, 1.45, "Network (3,057 parameters)", fontsize=FS, fontweight="bold", ha="center", va="bottom")
    block(ax, 12.0, 2.6, 2.0, 1.8, "GRU\n16 units", BLUE, FACE_BLUE)
    icon(ax, 14.0, 4.4, "fire")
    line(ax, [(10.8, 3.5), (12.0, 3.5)], BLUE)
    bars(ax, 14.63, 2.4, 1, 2.2, FACE_BLUE, BLUE, w=0.34)
    line(ax, [(14.0, 3.5), (14.63, 3.5)], BLUE)
    cx, cy, cr = 14.8, 6.6, 0.38
    ax.add_patch(matplotlib.patches.Circle((cx, cy), cr, fc="white", ec=INK, lw=0.8, zorder=3))
    ax.text(cx, cy, "C", ha="center", va="center", fontsize=FS - 1, zorder=4)
    line(ax, [(14.8, 4.6), (14.8, cy - cr)], BLUE)
    line(ax, [(e1, 10.5), (14.8, 10.5), (14.8, cy + cr)], DARK_GOLD)
    line(ax, [(e2, 7.8), (14.8, 7.8)], DARK_GOLD, head=False)
    bars(ax, 12.9, 6.3, 1, 0.6, "white", GREY)
    ax.text(13.01, 6.98, "flag", fontsize=small, ha="center", va="bottom", color=GREY)
    line(ax, [(13.12, 6.6), (cx - cr, 6.6)], GREY)
    block(ax, 15.75, 5.5, 2.0, 2.2, "MLP\n2 × 32", INK, FACE_BLUE)
    icon(ax, 17.75, 7.7, "fire")
    line(ax, [(cx + cr, cy), (15.75, cy)], INK)

    # output: the estimate against the measured health, which the method never sees
    ax.text(20.65, 8.55, "Health", **title)
    a = thumb(fig, (19.45, 4.9, 2.4, 3.5))
    a.plot(pred.u, 100 * pred.health, color=INK, lw=0.8)
    a.plot(pred.u, 100 * pred.ours, color=BLUE, lw=1.1)
    a.axhline(95, color=INK, lw=0.5, ls="--")
    a.set_xlabel("$u$", fontsize=small, labelpad=1)
    a.text(0.05, 0.25, "estimate", color=BLUE, transform=a.transAxes, fontsize=small, ha="left")
    a.text(0.05, 0.1, "measured", color=INK, transform=a.transAxes, fontsize=small, ha="left")
    line(ax, [(17.75, cy), (19.45, cy)], INK)

    # legend strip
    ax.add_patch(matplotlib.patches.FancyBboxPatch((0.4, 0.12), 21.3, 0.8, boxstyle="round,pad=0,rounding_size=0.15",
                                                   fc=PANEL, ec="#BDBDBD", lw=0.8, zorder=0))
    ly = 0.52
    ax.add_patch(matplotlib.patches.Circle((1.0, ly), 0.27, fc="white", ec=INK, lw=0.7, zorder=3))
    ax.text(1.0, ly, "C", ha="center", va="center", fontsize=small, zorder=4)
    ax.text(1.45, ly, "concatenate", va="center", fontsize=FS - 1)
    icon(ax, 4.6, ly, "fire", r=0.3); ax.text(5.05, ly, "trained on the old kinds", va="center", fontsize=FS - 1)
    icon(ax, 10.0, ly, "flask", r=0.3); ax.text(10.45, ly, "fitted on the new kind's lab cells", va="center", fontsize=FS - 1)
    line(ax, [(16.6, ly), (17.4, ly)], DARK_GOLD); ax.text(17.55, ly, "lab path", va="center", fontsize=FS - 1)
    line(ax, [(19.1, ly), (19.9, ly)], BLUE); ax.text(20.05, ly, "test cell", va="center", fontsize=FS - 1)
    fig.savefig(OUT / "fig9_method.png", bbox_inches=None, pad_inches=0); plt.close(fig)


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
    with np.errstate(all="ignore"):     # only where at least half of the kind's cells are still recorded
        med = np.where((n >= 3) & (n >= 0.5 * len(a)), np.nanmedian(a, 0), np.nan)
    ok = np.isfinite(med)                    # health does not rise: hold the median non-increasing
    med[ok] = np.minimum.accumulate(med[ok])
    return med


def fig_clock(m: pd.DataFrame) -> None:
    """(a) each kind's median health against raw throughput; (b) the same on its lab clock u: at u = 1 every kind is
    at 95% by construction, and the kinds stay close for a while after it."""
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True, gridspec_kw={"wspace": 0.1})
    g_raw, g_u = np.logspace(0, 4.2, 160), np.linspace(0, 6, 160)
    for kind, k in m.groupby("kind"):
        k = k.assign(u=k.efc / kind_scale(k))
        col = SHARP if kind in KNEE else OTHER
        axes[0].plot(g_raw, 100 * median_curve(k, "efc", g_raw), color=col, lw=0.8, alpha=0.85)
        axes[1].plot(g_u, 100 * median_curve(k, "u", g_u), color=col, lw=0.8, alpha=0.85)
    axes[0].set_xscale("log"); axes[0].set(xlabel="charge passed (full equivalent cycles)", ylabel="median health (%)",
                                           ylim=(68, 101), xlim=(1, 2.5e3))
    axes[1].set(xlabel="relative throughput $u$", xlim=(0, 6))
    for ax in axes:
        ax.axhline(95, color=INK, lw=0.6, ls="--")
    axes[1].axvline(1, color=INK, lw=0.6, ls=":")
    tag(axes[0], "(a) raw throughput"); tag(axes[1], "(b) relative throughput")
    axes[0].text(1.5, 73, "kinds that turn sharply", color=SHARP, ha="left")
    axes[0].text(1.5, 70, "other kinds", color=OTHER, ha="left")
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
    fig = plt.figure(figsize=(W, 3.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.1, 0.75], wspace=0.6, bottom=0.33)
    a, b, c = (fig.add_subplot(gs[0, i]) for i in range(3))
    new, old = 0, int((g.health - 0.80).abs().idxmin())
    q0 = qc[new]
    ok = np.isfinite(q0)
    tot = np.nanmax(q0)
    v20, v50, v80 = np.interp([0.2 * tot, 0.5 * tot, 0.8 * tot], q0[ok], grid[ok])
    a.axhspan(v20, v80, color=BAND, lw=0, zorder=0)
    for q, col in ((q0, GOLD), (qc[old], BLUE)):
        st = max(int(np.argmax(q > 0.002)) - 1, 0)          # from where the charge starts to rise
        a.plot(q[st:], grid[st:], color=col, lw=1.1)
    for j in (8, 20, 32):
        a.plot(qc[old][j], grid[j], "o", ms=2.8, color=INK, zorder=4)
        a.text(qc[old][j] + (-0.02 if j == 32 else 0.04), grid[j] - (0.0 if j != 20 else 0.02), f"$v_{{{j}}}$",
               ha="right" if j == 32 else "left", va="bottom" if j != 20 else "top")
    a.text(0.22, 3.43, "grey: 20–80%\ncharged when\nnew", ha="left", va="center", linespacing=1.0)
    a.text(np.nanmax(q0), grid[-1] + 0.03, "new", color=DARK_GOLD, ha="right", va="bottom")
    a.text(np.nanmax(qc[old]) - 0.03, grid[-1] + 0.03, f"{100 * g.health[old]:.0f}%", color=BLUE, ha="right", va="bottom")
    a.set(xlabel="charge taken (fraction of nominal)", ylabel="voltage (V)")
    tag(a, "(a) charge curves", pad=9)
    h = 100 * g.health.to_numpy()
    for f, (name, col) in SEVEN.items():
        v = s[f].to_numpy(float) - (1.0 if f in ("c_win", "c_mid") else 0.0)
        b.plot(h, v, color=col, lw=0.8, label=name, ls=":" if f == "c_q8" else ("--" if f == "c_mid" else "-"))
    b.set_xticks([100, 90, 80, 70]); b.invert_xaxis(); b.axhline(0, color=GREY, lw=0.4)
    b.set(xlabel="health (%)", ylabel="change from first charge")
    fig.legend(*b.get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.6, columnspacing=1.2, fontsize=FS - 0.5)
    tag(b, "(b) seven quantities", pad=9)
    last = g.iloc[[-1]][["cell", "efc"]]
    hist = car_history({g.cell.iloc[0]: g}, last).to_numpy(float, copy=True).reshape(8, len(HISTORY_CHANNELS)).T.copy()
    for i, f in enumerate(HISTORY_CHANNELS):
        hist[i] -= 1.0 if f in ("c_win", "c_mid") else 0.0
    lim = np.nanmax(np.abs(hist))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("red_white_rock", [RED, "white", ROCK])
    im = c.imshow(hist, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    c.yaxis.tick_right()
    c.set_yticks(range(7), [SEVEN[f][0] for f in HISTORY_CHANNELS], fontsize=FS - 1.5)
    c.set_xticks(range(8), [f"{t + 1}" for t in range(8)])
    c.set_xlabel("point of life (eighths)")
    c.tick_params(length=0)
    for sp in c.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=c, orientation="horizontal", fraction=0.06, pad=0.32, aspect=12)
    cb.outline.set_linewidth(0.4); cb.ax.tick_params(width=0.6, length=2)
    cb.set_label("change from first charge, as in (b)", fontsize=FS - 1.5); cb.set_ticks([-lim, 0, lim]); cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    tag(c, f"(c) input at {100 * g.health.iloc[-1]:.0f}% health", pad=9)
    fig.savefig(OUT / "fig11_charges.png"); plt.close(fig)


def family(chem: str) -> str:
    """Cathode family of a chemistry string, for the dataset figure."""
    if chem.startswith("Na"):
        return "Na-ion"
    if chem in ("LCO", "NMC/LCO"):
        return chem
    if chem in ("NMC/NCA", "NMC+NCA"):
        return "NMC/NCA"
    return "NCA" if chem.startswith("NCA") else "NMC"


def fig_dataset(t: pd.DataFrame, with_curves: set) -> None:
    """(a) cells per kind, blue where the kind has charge or discharge curves, grey where not; (b) cells per cathode
    family; (c) each kind's lab test against its full test (days, log-log)."""
    fig = plt.figure(figsize=(W, 6.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.5, 1], width_ratios=[1, 1], hspace=2.0, wspace=0.45)
    a, b, c = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    t = t.sort_values("cells", ascending=False).reset_index(drop=True)
    x = np.arange(len(t))
    col = [SHARP if k in KNEE else OTHER for k in t.kind]
    a.bar(x, t.cells, color=[c if k in with_curves else "white" for c, k in zip(col, t.kind)], edgecolor=col,
          width=0.75, lw=0.8)
    names = [label(k) for k in t.kind]
    a.set_xticks(x, names, rotation=90, fontsize=FS - 1.5)
    knee_marks(a, list(t.kind), axis="x")
    a.set_xlim(-0.6, len(t) - 0.4)
    a.tick_params(axis="x", length=0)
    a.set_ylabel("cells")
    a.text(0.97, 0.95, f"{len(t)} kinds, {int(t.cells.sum()):,} cells", transform=a.transAxes, ha="right", va="top")
    a.text(0.97, 0.82, "red: cells turn sharply; grey: other kinds", transform=a.transAxes, ha="right", va="top")
    a.text(0.97, 0.69, "filled: charge curves; open: capacity only", transform=a.transAxes, ha="right", va="top")
    tag(a, "(a) cells per kind")
    fam = t.assign(f=t.chemistry.map(family)).groupby("f").cells.sum().sort_values()
    b.barh(np.arange(len(fam)), fam.values, color=ROCK, lw=0)
    b.set_yticks(np.arange(len(fam)), fam.index); b.tick_params(axis="y", length=0)
    for i, v in enumerate(fam.values):
        b.text(v + 15, i, f"{v}", va="center", ha="left")
    b.set_xlabel("cells"); b.set_xlim(0, fam.max() * 1.35)
    tag(b, "(b) cathode family")
    c.loglog(t.days95, t.days_life, "o", ms=3, color=OTHER, mec="none")
    kn = t.kind.isin(KNEE)
    c.loglog(t.days95[kn], t.days_life[kn], "o", ms=3, color=SHARP, mec="none")
    lim = (1, 1500)
    for r, ls in ((1, "-"), (10, "--"), (100, ":")):
        c.plot(lim, [lim[0] * r, lim[1] * r], color=GREY, lw=0.5, ls=ls)
    c.set(xlim=(1, 200), ylim=(2, 1500), xlabel="lab test (days)", ylabel="full test (days)")
    c.text(1.15, 16, "10×", color=GREY); c.text(1.15, 160, "100×", color=GREY); c.text(100, 45, "1×", color=GREY)
    r = (t.days_life / t.days95).median()
    c.text(0.97, 0.04, f"median ratio {r:.0f}×", transform=c.transAxes, ha="right", va="bottom")
    tag(c, "(c) test length")
    fig.savefig(OUT / "fig12_dataset.png"); plt.close(fig)


def fig_cell_errors(d: pd.DataFrame, s: pd.DataFrame, kinds: list) -> None:
    """(a) the distribution of the per-cell MAE (100% to 70%) over the test cells of the kinds with charge data:
    this work (mean over k and draws per cell) and Wang et al. [1] (each cell scored once, from its fold);
    (b) the spread of the kind's MAE over the five lab-cell draws, against the number of lab cells."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.1), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.35})
    oc = d[(d.band == "cell") & d.kind.isin(kinds)].groupby(["kind", "cell"]).mae.mean()
    sc = s[(s.band == "100-70") & s.kind.isin(kinds)].groupby(["kind", "cell"]).mae.mean()
    com = oc.index.intersection(sc.index)              # the same test cells for both
    oc, sc = oc.loc[com], sc.loc[com]
    for v, col, lb in ((sc, GOLD, LABEL_S), (oc, BLUE, LABEL_O)):
        x = np.sort(v.to_numpy())
        a.plot(x, np.arange(1, len(x) + 1) / len(x) * 100, color=col, lw=1.1)
        med = np.median(x)
        a.plot([med, med], [0, 50], color=col, lw=0.6, ls=":")
    a.set(xscale="log", xlabel="MAE per test cell (health points)", ylabel="test cells (%)", ylim=(0, 101))
    a.set_xticks([0.3, 1, 3, 10], ["0.3", "1", "3", "10"])
    a.text(0.03, 0.97, f"Wang et al. [1]: median {np.median(sc):.1f}", color=DARK_GOLD, transform=a.transAxes, va="top", ha="left")
    a.text(0.03, 0.87, f"this work: median {np.median(oc):.1f}", color=BLUE, transform=a.transAxes, va="top", ha="left")
    tag(a, f"(a) the same {len(oc):,} test cells")
    w = d[(d.band == "100-70")].groupby(["kind", "k"]).mae
    spread = (w.max() - w.min()).groupby("k").mean()
    sd = w.std().groupby("k").mean()
    b.bar(np.arange(4) - 0.18, spread.values, 0.34, color=ROCK, lw=0)
    b.bar(np.arange(4) + 0.18, sd.values, 0.34, color=BLUE, lw=0)
    b.set_xticks(np.arange(4), [str(k) for k in spread.index]); b.tick_params(axis="x", length=0)
    b.set(xlabel="lab cells", ylabel="health points")
    b.set_ylim(0, max(spread.max(), sd.max()) * 1.45)
    b.text(0.97, 0.98, "range over 5 draws", color=ROCK, transform=b.transAxes, ha="right", va="top")
    b.text(0.97, 0.88, "standard deviation", color=BLUE, transform=b.transAxes, ha="right", va="top")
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
        a.plot(range(5), v.values, "-", marker="osD^"[i], color=col, lw=1.0, ms=3.5)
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


def fig_kind_scatter(ours: pd.Series, sota: pd.Series, cells: pd.Series) -> None:
    """(a) this work against Wang et al. [1] per kind (100% to 70%); (b) both against the number of cells of the kind.
    Red: kinds whose cells turn sharply; grey: other kinds."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"wspace": 0.35})
    both = [k for k in sota.index if k in ours.index]
    cols = [SHARP if k in KNEE else OTHER for k in both]
    a.plot([0, 5.2], [0, 5.2], color=GREY, lw=0.6, ls="--")
    a.scatter(sota[both], ours[both], s=14, c=cols, edgecolors="none", zorder=3)
    a.set(xlim=(0, 5.2), ylim=(0, 5.2), xlabel="Wang et al. [1], full ageing test\n(MAE, health points)", ylabel="this work, lab cells to 95%\n(MAE, health points)")
    better = int((ours[both] < sota[both]).sum())
    a.text(4.9, 0.4, f"this work lower:\n{better} of {len(both)} kinds", ha="right", va="bottom", linespacing=1.0)
    a.text(2.25, 5.1, f"Wang et al. lower:\n{len(both) - better} of {len(both)} kinds", ha="left", va="top",
           linespacing=1.0)
    a.set_aspect("equal")
    tag(a, "(a) MAE per kind (health points)")
    k = [x for x in both if x in cells.index]
    for x in k:                                        # each kind's pair of errors, joined
        b.plot([cells[x], cells[x]], [sota[x], ours[x]], color=GREY, lw=0.4, zorder=1)
    b.scatter(cells[k], sota[k], s=14, color=GOLD, edgecolors="none", zorder=3)
    b.scatter(cells[k], ours[k], s=14, color=BLUE, edgecolors="none", zorder=4)
    b.set(xscale="log", xlabel="cells of the kind", ylabel="MAE (health points)", ylim=(0, 6.2))
    b.set_xticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"])
    b.text(0.97, 0.95, "Wang et al. [1], full ageing test", color=DARK_GOLD, transform=b.transAxes, ha="right", va="top")
    b.text(0.97, 0.85, "this work", color=BLUE, transform=b.transAxes, ha="right", va="top")
    tag(b, "(b) MAE against the size of the kind")
    fig.savefig(OUT / "fig15_kind_scatter.png"); plt.close(fig)


def more_result_figures(paper: Path, sota_csv: Path) -> None:
    d = pd.read_csv(paper / "by_draw.csv")
    d = d[d.k.isin([1, 2, 4, 8]) & d.kind.isin(POOL) & (d.method == "ours")]
    s = pd.read_csv(sota_csv)
    s = s[s.kind.isin(POOL)]
    kinds_csv = pd.read_csv(OUT / "kinds.csv").set_index("kind")
    ours = d[d.band == "100-70"].groupby(["kind", "band"]).mae.mean().groupby("kind").mean()
    sota = s[s.band == "100-70"].groupby(["kind", "cell"]).mae.mean().groupby("kind").mean()
    fig_dataset(kinds_csv.reset_index(), set(s.kind))
    fig_cell_errors(d, s, sorted(set(s.kind)))
    curves = sorted(set(s.kind))                       # results on the kinds with charge data
    fig_bands(d[d.kind.isin(curves)])
    fig_kind_scatter(ours.reindex(curves), sota, kinds_csv.cells)
    print("more figures written")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "data":
        m = moments()
        t = kinds_table(m)
        fig_setting(m); fig_lab_time(t); fig_trajectories(m)
        fig_method(m); fig_clock(m); fig_charges(m)
        print(t[["kind", "cells", "days95", "days80", "days70", "knee"]].round(0).to_string(index=False))
        print("cells", t.cells.sum(), "median lab days", round(t.days95.median()))
    else:
        sota_figures(ROOT / "results", ROOT / "results" / "sota_per_cell.csv")
        more_result_figures(ROOT / "results", ROOT / "results" / "sota_per_cell.csv")
