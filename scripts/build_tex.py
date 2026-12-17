"""Writes paper/main.tex from paper/main_template.tex, with every number and table filled from the results.

    python scripts/build_tex.py        # reads results/by_draw.csv, results/sota_per_cell.csv, paper/figures/kinds.csv

Compile paper/main.tex with neurips_2025.sty and paper/figures/ (PDF).
"""

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
RESULTS = ROOT / "results"
KNEE = ["mich", "stanford_formation", "sdu", "isu_ilcc", "lg_mj1_tum", "lg_m50t_imperial"]
OURS = "ours"
STUDY = {"calce_cs2": "CALCE", "calce_cx2": "CALCE", "cmu": "CMU", "hnei": "HNEI", "isu_ilcc": "ISU", "kit": "KIT",
         "lg_m50t_imperial": "Imperial", "lg_mj1_tum": "TUM-Kroger", "lishen_lr1865sz_sdu": "Shandong",
         "mich": "Michigan formation", "mich_exp": "Michigan expansion", "na_ion": "Na-ion", "nasa": "NASA",
         "rwth_sanyo": "RWTH", "samsung_25r": "SNU-Jeong", "sony_vtc6_snu": "SNU-Jeong", "samsung_30q": "SNU-Kim",
         "sdu": "SDU", "snl_nca": "Sandia", "snl_nmc": "Sandia", "sony_vtc5a": "Wildfeuer",
         "stanford_formation": "Stanford formation", "stanford_nca": "Stanford Geslin", "tongji1": "Tongji",
         "tongji2": "Tongji", "tongji3": "Tongji", "ul_pur": "UL-Purdue", "xjtu_all": "XJTU"}




def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def main() -> None:
    kinds = pd.read_csv(PAPER / "figures" / "kinds.csv")
    d = pd.read_csv(RESULTS / "by_draw.csv")
    d = d[d.k.isin([1, 2, 4, 8]) & d.kind.isin(kinds.kind) & (d.method == OURS)]
    err = lambda bands: d[d.band.isin(bands)].groupby(["kind", "band"]).mae.mean().groupby("kind").mean()
    whole, below = err(["100-70"]), err(["85-80", "80-70"])
    scored = list(whole.index)
    knee = [k for k in scored if k in KNEE]
    by_k = d[d.band == "100-70"].groupby(["kind", "k"]).mae.mean().groupby("k").mean()
    V = {
        "NKINDS": str(len(kinds)), "NCELLS": f"{int(kinds.cells.sum()):,}", "NSTUDIES": str(kinds.kind.map(STUDY).nunique()),
        "NSCORED": str(len(scored)), "NKNEE": str(len(knee)),
        "LABDAYS": str(int(round(kinds.days95.median()))),
        "LABMIN": str(int(round(kinds.days95.min()))), "LABMAX": str(int(round(kinds.days95.max()))),
        "ALL_O": f1(whole.loc[scored].mean()),
        "K1_O": f1(by_k.loc[1]), "K2_O": f1(by_k.loc[2]), "K4_O": f1(by_k.loc[4]), "K8_O": f1(by_k.loc[8]),
    }
    name = kinds.set_index("kind")
    # Table 2: kinds
    rows = []
    for _, r in kinds.sort_values(["knee", "kind"], ascending=[False, True]).iterrows():
        mark = r"$\bullet$ " if r.knee else ""
        dl = "--" if pd.isna(r.days_life) else f"{r.days_life:.0f}"
        rows.append(f"{mark}{r.cell_model} & {r.chemistry} & {r.source} & {r.cells} & {r.days95:.0f} & {dl} \\\\")
    V["KINDROWS"] = "\n".join(rows).replace("_", r"\_")
    # Wang et al. [2], trained on the kind's own cells tested until drained
    sraw = pd.read_csv(RESULTS / "sota_per_cell.csv")
    sraw = sraw[sraw.kind.isin(scored)]
    sband = lambda bands: sraw[sraw.band.isin(bands)].groupby(["kind", "band", "cell"]).mae.mean().groupby(
        ["kind", "band"]).mean().groupby("kind").mean()
    sota, sota85 = sband(["100-70"]), sband(["85-80", "80-70"])
    both = [k for k in sota.index if k in whole.index]
    kb, ob = [k for k in both if k in KNEE], [k for k in both if k not in KNEE]
    V.update({"SOTA_N": str(len(both)), "SOTA_MEAN": f1(sota.loc[both].mean()), "OURS_SOTA_MEAN": f1(whole.loc[both].mean()),
              "SOTA_BETTER": str(int((whole.loc[both] < sota.loc[both]).sum())),
              "S85_S": f1(sota85.reindex(both).mean()), "S85_O": f1(below.reindex(both).mean()),
              "KS_N": str(len(kb)), "KS_S": f1(sota.loc[kb].mean()), "KS_O": f1(whole.loc[kb].mean()),
              "KS85_S": f1(sota85.reindex(kb).mean()), "KS85_O": f1(below.reindex(kb).mean()),
              "OS_N": str(len(ob)), "OS_S": f1(sota.loc[ob].mean()), "OS_O": f1(whole.loc[ob].mean()),
              "OS85_S": f1(sota85.reindex(ob).mean()), "OS85_O": f1(below.reindex(ob).mean())})
    V["SOTA_ROWS"] = "\n".join(f"{name.loc[k, 'cell_model']} ({name.loc[k, 'source']}) & {f2(sota.loc[k])} & "
                                f"{f2(whole.loc[k])} \\\\" for k in sorted(both, key=lambda k: name.loc[k, "cell_model"]))
    # Table A1: per kind
    rows = []
    for k in sorted(scored, key=lambda k: (k not in KNEE, name.loc[k, "cell_model"])):
        g = lambda ser: "--" if k not in ser.index or pd.isna(ser.get(k)) else f2(ser.loc[k])
        rows.append(f"{name.loc[k, 'cell_model']} ({name.loc[k, 'source']}) & {'yes' if k in KNEE else 'no'} & "
                    f"{g(sota)} & {f2(whole.loc[k])} & {g(sota85)} & {g(below)} \\\\")
    V["KINDERRORS"] = "\n".join(rows)
    # Figures 13-15 (per test cell, draw to draw, health bands), computed as in scripts/paper_figures.py
    oc = d[(d.band == "cell") & d.kind.isin(both)].groupby(["kind", "cell"]).mae.mean()
    sc = sraw[(sraw.band == "100-70") & sraw.kind.isin(both)].groupby(["kind", "cell"]).mae.mean()
    sd = d[d.band == "100-70"].groupby(["kind", "k"]).mae.std().groupby("k").mean()
    band = d.groupby(["kind", "k", "band"]).mae.mean().groupby(["kind", "band"]).mean().groupby("band").mean()
    V.update({"CELL_MED_O": f1(oc.median()), "CELL_MED_S": f1(sc.median()), "CELL_N_O": f"{len(oc):,}",
              "CELL_N_S": f"{len(sc):,}", "SD_K1": f2(sd.loc[1]), "SD_K8": f2(sd.loc[8]),
              "B95_O": f1(band.loc["100-95"]), "B90_O": f1(band.loc["95-90"]), "B70_O": f1(band.loc["80-70"]),
              "NNOCURVE": str(len(kinds) - len(both)), "CELLMIN": str(int(kinds.cells.min())),
              "CELLMAX": str(int(kinds.cells.max()))})
    tex = (PAPER / "main_template.tex").read_text()
    for key, val in V.items():
        tex = tex.replace(f"<<{key}>>", val)
    left = re.findall(r"<<[A-Z0-9_]+>>", tex)
    assert not left, left
    (PAPER / "main.tex").write_text(tex)
    print("wrote paper/main.tex")


if __name__ == "__main__":
    main()
