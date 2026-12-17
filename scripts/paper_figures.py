"""The paper's figures and its table of kinds.

    python scripts/paper_figures.py data       # from data/life: paper/figures/kinds.csv and figures 1, 2, 4
    python scripts/paper_figures.py results    # from results/: figures 5, 6, 7

Each figure is written as .png and .pdf to paper/figures/. Figure 8 is scripts/example_band.py.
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
    k.setdefault("dpi", 200); k.setdefault("bbox_inches", "tight")
    _savefig(self, path, *a, **k)
    if str(path).endswith(".png"):
        _savefig(self, str(path)[:-4] + ".pdf", *a, **k)
plt.Figure.savefig = _save_both

OUT = ROOT / "paper" / "figures"
BASE, OURS, GREY, DARK, LIGHT = "#f47230", "#257de0", "#9c9c9c", "#222222", "#cfd8e3"
W = 5.5                                                   # text width, inches
INK, GRIDC = "#1f1f1f", "#e4e4e4"
# the submitted paper's figure style (make_figures.py): default sans font, 9 pt, grey axes, no top/right spines
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "grid.color": GRIDC, "grid.linewidth": 0.6, "legend.frameon": False})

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


def label(kind: str) -> str:
    model, chem, source = INFO[kind]
    return f"{model}, {chem} ({source})"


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


def panel(ax, letter: str) -> None:
    ax.text(-0.13, 1.04, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def fig_setting(m: pd.DataFrame, kind: str = "mich", k: int = 4) -> None:
    """(a) every cell of one kind: k lab cells (orange) stop at 95%; the others (grey) are the field.
    (b) what the field cell's charger records: its charge curves at several ages, lighter = newer."""
    import pickle
    km = m[m.kind == kind]
    cut = {c: g.efc.iloc[i] for c, g in km.groupby("cell") if (i := protocol.crossing(g.health.to_numpy(), 0.95)) is not None}
    lab = sorted(cut)[:: max(1, len(cut) // k)][:k]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    for c, g in km.groupby("cell"):
        if c in lab:
            g = g[g.efc <= cut[c]]
            ax.plot(g.efc, 100 * g.health, color=BASE, lw=1.3, zorder=3)
            ax.plot(g.efc.iloc[-1], 100 * g.health.iloc[-1], "o", color=BASE, ms=3, zorder=4)
        else:
            ax.plot(g.efc, 100 * g.health, color=GREY, lw=0.5, alpha=0.5)
    ax.axhline(95, color=DARK, lw=0.6, ls="--")
    ax.set_xlabel("charge passed (full equivalent cycles)"); ax.set_ylabel("health (%)"); ax.set_ylim(68, 101)
    ax.grid(); panel(ax, "(a)")
    ax.plot([], [], color=BASE, lw=1.3, label=f"{k} lab cells, stopped at 95%"); ax.plot([], [], color=GREY, lw=0.8, label="field cells")
    ax.legend(frameon=False, loc="lower left")
    curves = protocol.load_curves(m)
    cv = curves[curves.kind == kind]
    field = [c for c in cv.cell.unique() if c not in lab]
    g = cv[cv.cell == field[len(field) // 2]].sort_values("efc")
    g = g[g.health >= 0.7]
    ax = axes[1]
    picks = g.iloc[np.linspace(0, len(g) - 1, 6).astype(int)]
    shades = plt.cm.Blues(np.linspace(0.35, 1.0, len(picks)))
    grid = np.linspace(float(g.v_low.iloc[0]), float(g.v_high.iloc[0]), 40)
    for (_, r), col in zip(picks.iterrows(), shades):
        q = r[[f"qc{j}" for j in range(40)]].to_numpy(float)
        ax.plot(q / float(r.nominal), grid, color=col, lw=1.1, label=f"{100 * r.health:.0f}% health")
    ax.set_xlabel("charge taken (fraction of nominal)"); ax.set_ylabel("voltage (V)"); ax.grid(); panel(ax, "(b)")
    ax.legend(frameon=False, loc="lower right", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_setting.png"); plt.close(fig)


def fig_lab_time(t: pd.DataFrame) -> None:
    t = t[t.days95.notna()].sort_values("days95")
    fig, ax = plt.subplots(figsize=(W, 4.6))
    y = np.arange(len(t))
    ax.barh(y, t.days_life, color=LIGHT, height=0.7, label="full ageing test")
    ax.barh(y, t.days95, color=BASE, height=0.7, label="lab test: to 95% health")
    ax.set_yticks(y, [label(k) + (" ●" if kn else "") for k, kn in zip(t.kind, t.knee)])
    ax.set_xscale("log"); ax.set_xlabel("days of testing (median over cells, log scale)")
    ax.set_xticks([1, 3, 10, 30, 100, 300, 1000], ["1", "3", "10", "30", "100", "300", "1000"])
    ax.grid(axis="x"); ax.legend(loc="lower right", frameon=False)
    fig.savefig(OUT / "fig2_lab_time.png"); plt.close(fig)


def fig_trajectories(m: pd.DataFrame) -> None:
    show = ["mich", "stanford_formation", "lg_mj1_tum", "tongji1", "snl_nca", "samsung_30q"]
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.0), sharey=True)
    for ax, kind in zip(axes.ravel(), show):
        k = m[m.kind == kind]
        lab = {}
        for cell, c in k.groupby("cell"):
            i = protocol.crossing(c.health.to_numpy(), 0.95)
            if i is not None:
                lab[cell] = c.efc.iloc[i]
        s = np.median(list(lab.values()))
        for cell, c in k.groupby("cell"):
            ax.plot(c.efc / s, 100 * c.health, color=OURS if kind in KNEE else GREY, lw=0.4, alpha=0.35)
        ax.axhline(95, color=BASE, lw=0.8, ls="--"); ax.axvline(1, color=BASE, lw=0.8, ls=":")
        ax.set_xlim(0, min(12, np.nanpercentile(k.efc / s, 99))); ax.set_ylim(68, 101)
        model, chem, source = INFO[kind]
        ax.set_title(f"{model}\n{chem}, {source}" + (" (knee)" if kind in KNEE else ""), fontsize=7.5)
        ax.grid(alpha=0.25)
    fig.supxlabel("lab clock u = charge passed / lab cells' charge passed at 95% health", fontsize=8.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("health (%)")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_trajectories.png"); plt.close(fig)


SOTA_COLOR = BASE


def sota_figures(paper: Path, sota_csv: Path) -> None:
    """Result figures against Wang et al. 2024 trained on fully drained cells (orange); ours (blue)."""
    d = pd.read_csv(paper / "by_draw.csv")
    d = d[d.k.isin([1, 2, 4, 8]) & d.kind.isin(POOL) & (d.method == "ours")]
    s = pd.read_csv(sota_csv)
    ours = lambda b: d[d.band.isin(b)].groupby(["kind", "band"]).mae.mean().groupby("kind").mean()
    sota = lambda b: s[s.band.isin(b)].groupby(["kind", "band", "cell"]).mae.mean().groupby(["kind", "band"]).mean().groupby("kind").mean()
    kinds = sorted(sota(["100-70"]).index, key=lambda k: (k not in KNEE, INFO[k][0]))
    label_s, label_o = "Wang et al. [2], cells drained", "this work, lab cells to 95%"
    # per kind
    fig, axes = plt.subplots(1, 2, figsize=(W, 0.2 * len(kinds) + 0.9), sharey=True)
    y = np.arange(len(kinds))
    for ax, (title, bands) in zip(axes, [("100% to 70% health", ["100-70"]), ("below 85% health", ["85-80", "80-70"])]):
        ax.barh(y - 0.2, sota(bands).reindex(kinds), 0.38, color=SOTA_COLOR, label=label_s)
        ax.barh(y + 0.2, ours(bands).reindex(kinds), 0.38, color=OURS, label=label_o)
        ax.set_xlabel(f"MAE, {title} (health points)"); ax.grid(axis="x")
    axes[0].set_yticks(y, [label(k) + (" ●" if k in KNEE else "") for k in kinds]); axes[0].invert_yaxis()
    axes[1].legend(loc="lower right")
    fig.savefig(OUT / "fig5_error_by_kind.png"); plt.close(fig)
    # by health band, two groups
    bands = [("100–70%", ["100-70"]), ("85–80%", ["85-80"]), ("80–70%", ["80-70"])]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True)
    for ax, (title, group) in zip(axes, [("kinds whose cells turn sharply", [k for k in kinds if k in KNEE]),
                                         ("other kinds", [k for k in kinds if k not in KNEE])]):
        x = np.arange(len(bands))
        ax.bar(x - 0.2, [sota(b).reindex(group).mean() for _, b in bands], 0.38, color=SOTA_COLOR, label=label_s)
        ax.bar(x + 0.2, [ours(b).reindex(group).mean() for _, b in bands], 0.38, color=OURS, label=label_o)
        ax.set_xticks(x, [t for t, _ in bands]); ax.set_xlabel(f"true health, {title} ({len(group)})"); ax.grid(axis="y")
    axes[0].set_ylabel("MAE (health points)"); axes[0].legend(loc="upper left")
    fig.savefig(OUT / "fig6_error_by_health.png"); plt.close(fig)
    # lab cells
    fig, ax = plt.subplots(figsize=(W * 0.6, 2.3))
    x = d[(d.band == "100-70") & d.kind.isin(kinds)].groupby(["kind", "k"]).mae.mean().groupby("k").mean()
    ax.plot(x.index, x.values, "o-", color=OURS, lw=1.4, ms=3, label=label_o)
    ax.axhline(sota(["100-70"]).reindex(kinds).mean(), color=SOTA_COLOR, lw=1.4, ls="--", label=label_s)
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.set_xlabel("lab cells"); ax.set_ylabel("MAE, 100% to 70% (health points)"); ax.grid(); ax.legend()
    fig.savefig(OUT / "fig7_lab_cells.png"); plt.close(fig)
    print("sota figures written")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "data":
        m = moments()
        t = kinds_table(m)
        fig_setting(m); fig_lab_time(t); fig_trajectories(m)
        print(t[["kind", "cells", "days95", "days80", "days70", "knee"]].round(0).to_string(index=False))
        print("cells", t.cells.sum(), "median lab days", round(t.days95.median()))
    else:
        sota_figures(ROOT / "results", ROOT / "results" / "sota_per_cell.csv")
