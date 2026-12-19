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
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from knees import knee_kinds  # noqa: E402
KNEE = knee_kinds()          # kinds where at least half of the cells have a knee (scripts/knees.py)
OURS = "ours"
STUDY = {"calce_cs2": "CALCE", "calce_cx2": "CALCE", "cmu": "CMU", "hnei": "HNEI", "isu_ilcc": "ISU", "kit": "KIT",
         "lg_m50t_imperial": "Imperial", "lg_mj1_tum": "TUM-Kroger", "lishen_lr1865sz_sdu": "Shandong",
         "mich": "Michigan formation", "mich_exp": "Michigan expansion", "na_ion": "Na-ion", "nasa": "NASA",
         "rwth_sanyo": "RWTH", "samsung_25r": "SNU-Jeong", "sony_vtc6_snu": "SNU-Jeong", "samsung_30q": "SNU-Kim",
         "snl_nca": "Sandia", "snl_nmc": "Sandia", "sony_vtc5a": "Wildfeuer",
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
    _xj = sraw[(sraw.kind == "xjtu_all") & (sraw.band == "100-70")].groupby("cell").mae.mean().mean()   # its own data
    sraw = sraw[sraw.kind.isin(scored)]
    sband = lambda bands: sraw[sraw.band.isin(bands)].groupby(["kind", "band", "cell"]).mae.mean().groupby(
        ["kind", "band"]).mean().groupby("kind").mean()
    sota, sota85 = sband(["100-70"]), sband(["85-80", "80-70"])
    both = [k for k in sota.index if k in whole.index]
    kb, ob = [k for k in both if k in KNEE], [k for k in both if k not in KNEE]
    by_k = d[(d.band == "100-70") & d.kind.isin(both)].groupby(["kind", "k"]).mae.mean().groupby("k").mean()
    V.update({"K1_O": f2(by_k.loc[1]), "K2_O": f2(by_k.loc[2]), "K4_O": f2(by_k.loc[4]), "K8_O": f2(by_k.loc[8]),
              "SOTA_MEAN2": f2(sota.loc[both].mean()), "XJTU_S": f2(_xj), "CAP_O": f1(whole.drop(both).mean()), "NCAP": str(len(whole.drop(both)))})
    V.update({"SOTA_N": str(len(both)), "SOTA_MEAN": f2(sota.loc[both].mean()), "OURS_SOTA_MEAN": f2(whole.loc[both].mean()),
              "SOTA_BETTER": str(int((whole.loc[both] < sota.loc[both]).sum())),
              "S85_S": f2(sota85.reindex(both).mean()), "S85_O": f2(below.reindex(both).mean()),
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
        dup = (name.cell_model == name.loc[k, "cell_model"]).sum() > 1 and (name.source == name.loc[k, "source"]).sum() > 1
        model = f"{name.loc[k, 'cell_model']}, {name.loc[k, 'chemistry']}" if dup else name.loc[k, "cell_model"]
        ntest = d[(d.kind == k) & (d.band == "100-70") & (d.k == 4)].cells.mean()
        rows.append(f"{model} ({name.loc[k, 'source']}) & {ntest:.0f} & {'yes' if k in KNEE else 'no'} & "
                    f"{g(sota)} & {f2(whole.loc[k])} & {g(sota85)} & {g(below)} \\\\")
    V["KINDERRORS"] = "\n".join(rows)
    # Figures 13-15 (per test cell, draw to draw, health bands), computed as in scripts/paper_figures.py
    oc = d[(d.band == "cell") & d.kind.isin(both)].groupby(["kind", "cell"]).mae.mean()
    sc = sraw[(sraw.band == "100-70") & sraw.kind.isin(both)].groupby(["kind", "cell"]).mae.mean()
    sd = d[d.band == "100-70"].groupby(["kind", "k"]).mae.std().groupby("k").mean()
    band = d[d.kind.isin(both)].groupby(["kind", "k", "band"]).mae.mean().groupby(["kind", "band"]).mean().groupby("band").mean()
    common = oc.index.intersection(sc.index)
    _all = pd.read_csv(RESULTS / "by_draw.csv")
    _all = _all[_all.k.isin([1, 2, 4, 8]) & (_all.band == "100-70") & (_all.method == "clock_lookup")]
    lookup_cap = _all.groupby(["kind", "k"]).mae.mean().groupby("kind").mean().reindex(whole.drop(both).index).mean()
    V.update({"CAP_LOOKUP": f2(lookup_cap), "CELL_MED_O": f1(oc.loc[common].median()), "CELL_MED_S": f1(sc.loc[common].median()), "CELL_N_O": f"{len(oc):,}",
              "CELL_N_S": f"{len(sc):,}", "SD_K1": f2(sd.loc[1]), "SD_K8": f2(sd.loc[8]),
              "B95_O": f1(band.loc["100-95"]), "B90_O": f1(band.loc["95-90"]), "B70_O": f1(band.loc["80-70"]),
              "NNOCURVE": str(len(kinds) - len(both)), "CELLMIN": str(int(kinds.cells.min())),
              "CELLMAX": str(int(kinds.cells.max()))})
    # paired comparison over kinds, the same test cells, cells that turn sharply, inputs, test length
    import numpy as np
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(0)
    diff = (whole.loc[both] - sota.loc[both]).to_numpy()
    boot = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(1)
    com = oc.index.intersection(sc.index)
    same = pd.DataFrame({"o": oc.loc[com], "s": sc.loc[com]}).groupby(level=0).mean()
    knees = pd.read_csv(PAPER / "figures" / "knees.csv").set_index(["kind", "cell"])
    kc = pd.DataFrame({"o": oc.loc[com], "s": sc.loc[com]}).join(knees[["knee"]], how="inner")
    kk = kc[kc.knee == True].groupby(level=0)[["o", "s"]].mean()
    ni = [k for k in both if k != "lg_m50t_imperial"]                  # only kind whose release has discharge curves only
    V.update({"NI_P": (lambda q: "$<$ 0.001" if q < 0.001 else f"= {q:.3f}")(wilcoxon(diff - 1.0, alternative="less").pvalue),
              "NODIS_O": f2(whole.loc[ni].mean()), "NODIS_S": f2(sota.loc[ni].mean())})
    from scipy.stats import spearmanr
    ncell = kinds.set_index("kind").cells.reindex(both)
    big = [k for k in both if ncell[k] >= 40]; small = [k for k in both if ncell[k] < 40]
    rs, ps = spearmanr(ncell, sota.loc[both]); ro, po = spearmanr(ncell, whole.loc[both])
    V.update({"SIZE_RHO_S": f2(rs).replace("-", "$-$"), "SIZE_P_S": f"{ps:.3f}", "SIZE_RHO_O": f2(ro).replace("-", "$-$"),
              "SIZE_P_O": f"{po:.2f}", "NBIG": str(len(big)), "NSMALL": str(len(small)),
              "BIG_O": f2(whole.loc[big].mean()), "BIG_S": f2(sota.loc[big].mean()),
              "SMALL_O": f2(whole.loc[small].mean()), "SMALL_S": f2(sota.loc[small].mean()),
              "CELLW_O": f2(oc.loc[com].mean()), "CELLW_S": f2(sc.loc[com].mean())})
    kk_d = (kk.o - kk.s).to_numpy()
    kk_b = kk_d[rng.integers(len(kk_d), size=(10000, len(kk_d)))].mean(1)
    V.update({"KC_D": f2(kk_d.mean()).replace("-", "$-$"), "KC_LO": f1(np.percentile(kk_b, 2.5)).replace("-", "$-$"),
              "KC_HI": f2(np.percentile(kk_b, 97.5))})
    V.update({"DIFF": f2(diff.mean()).replace("-", "$-$"), "DIFF_LO": f1(np.percentile(boot, 2.5)).replace("-", "$-$"), "DIFF_HI": f1(np.percentile(boot, 97.5)),
              "PVAL": f2(wilcoxon(diff).pvalue), "SAME_O": f2(same.o.mean()), "SAME_S": f2(same.s.mean()),
              "SAME_N": f"{len(com):,}", "KC_N": f"{int((kc.knee == True).sum()):,}", "KC_K": str(len(kk)),
              "KC_O": f2(kk.o.mean()), "KC_S": f2(kk.s.mean()), "KC_BETTER": str(int((kk.o < kk.s).sum())),
              "NJUDGED": f"{int(knees.loc[knees.index.get_level_values(0).isin(kinds.kind)].judged.sum()):,}",
              "NKNEECELLS": f"{int(knees.loc[knees.index.get_level_values(0).isin(kinds.kind)].knee.sum()):,}",
              "RATIO_MED": str(int(round((kinds.days_life / kinds.days95).median()))), "RATIO_ORD": {2: "half", 3: "third", 4: "quarter", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth"}[int(round((kinds.days_life / kinds.days95).median()))],
              "LIFE_MED": str(int(round(kinds.days_life.median()))), "R70": f1((kinds.days70 / kinds.days95).dropna().median()), "N70": str(int((kinds.days70 / kinds.days95).notna().sum())), "LIFEMAX": f"{int(round(kinds.days_life.max())):,}"})
    allm = pd.read_csv(RESULTS / "by_draw.csv")
    allm = allm[allm.k.isin([1, 2, 4, 8]) & allm.kind.isin(both)]
    for key, method in [("AB_OURS", OURS), ("AB_NOCAL", "no_lab_calibration"), ("AB_CHG", "charges_only"), ("AB_NOUSE", "no_usage_clock"),
                        ("AB_CLOCK", "clock_only"), ("AB_LOOKUP", "clock_lookup"), ("AB_WIN", "window_ratio"),
                        ("AB_WINLAB", "window_lab_fit"), ("AB_Q32", "q32_ratio")]:
        e = allm[(allm.method == method) & (allm.band == "100-70")].groupby(["kind", "k"]).mae.mean().groupby("kind").mean()
        e85 = allm[(allm.method == method) & allm.band.isin(["85-80", "80-70"])].groupby(["kind", "band"]).mae.mean() \
            .groupby("kind").mean()
        V[key] = f2(e.reindex(both).mean()) if len(e) else "--"
        V[key + "85"] = f1(e85.reindex(both).mean()) if len(e85) else "--"
    V = {k: v.replace("–", "--") if isinstance(v, str) else v for k, v in V.items()}   # en dash for LaTeX
    allk = pd.read_csv(RESULTS / "by_draw.csv")
    allk = allk[allk.k.isin([1, 2, 4, 8]) & allk.kind.isin(scored)]
    zs = allk[(allk.band == "100-70") & allk.method.isin([OURS, "charges_only"])].groupby(["method", "kind", "k"]).mae.mean() \
        .groupby(["method", "kind"]).mean().unstack(0).reindex(scored)
    V["ZS_CAP"] = f1(zs["charges_only"].drop(both).mean())
    gain = (zs["charges_only"] - zs[OURS]).to_numpy()
    gboot = gain[rng.integers(len(gain), size=(10000, len(gain)))].mean(1)
    V.update({"ZS_GAIN": f2(gain.mean()), "ZS_LO": f2(np.percentile(gboot, 2.5)), "ZS_HI": f2(np.percentile(gboot, 97.5)),
              "ZS_BETTER": str(int((gain > 0).sum()))})
    g20 = (zs["charges_only"] - zs[OURS]).reindex(both).to_numpy()          # the kinds with charge data
    b20 = g20[rng.integers(len(g20), size=(10000, len(g20)))].mean(1)
    V.update({"ZS20_GAIN": f2(g20.mean()), "ZS20_LO": f2(np.percentile(b20, 2.5)), "ZS20_HI": f2(np.percentile(b20, 97.5)),
              "ZS20_BETTER": str(int((g20 > 0).sum()))})
    lab_out = RESULTS / "leave_lab_out" / "by_draw.csv"
    if lab_out.exists():
        lo = pd.read_csv(lab_out)
        lo = lo[lo.k.isin([1, 2, 4, 8]) & (lo.band == "100-70")].groupby(["kind", "k"]).mae.mean().groupby("kind").mean()
        ld = (lo.reindex(both) - sota.loc[both]).to_numpy()
        lb = ld[rng.integers(len(ld), size=(10000, len(ld)))].mean(1)
        lw = (lo.reindex(both) - whole.loc[both]).sort_values(ascending=False)
        V.update({"LABOUT_D": f2(ld.mean()).replace("-", "$-$"), "LABOUT_LO": f2(np.percentile(lb, 2.5)).replace("-", "$-$"),
                  "LABOUT_HI": f2(np.percentile(lb, 97.5)), "LABOUT_BETTER": str(int((ld < 0).sum())),
                  "LABOUT_VTC6": f2(lo.get("sony_vtc6_snu", np.nan)), "LABOUT_VTC6_0": f2(whole.get("sony_vtc6_snu", np.nan))})
        V.update({"LABOUT": f2(lo.reindex(both).mean()), "LABOUT_ALL": f2(lo.reindex(scored).mean()),
                  "OURS_ALL2": f2(whole.loc[scored].mean())})
    transfer = RESULTS / "sota_transfer.csv"
    if transfer.exists():
        tr = pd.read_csv(transfer)
        tr = tr[tr.band == "100-70"].groupby(["method", "kind", "draw", "cell"]).mae.mean().groupby(
            ["method", "kind", "draw"]).mean().groupby(["method", "kind"]).mean().unstack(0).reindex(both)
        o4 = d[(d.band == "100-70") & (d.k == 4)].groupby("kind").mae.mean().reindex(both)
        for key, m in [("ZS", "wang_zero_shot"), ("FT", "wang_fine_tuned")]:
            g = (tr[m] - o4).to_numpy()
            gb = g[rng.integers(len(g), size=(10000, len(g)))].mean(1)
            V.update({f"TR_{key}": f2(tr[m].mean()), f"TR_{key}_BETTER": str(int((o4 < tr[m]).sum())),
                      f"TR_{key}_D": f2(g.mean()), f"TR_{key}_LO": f2(np.percentile(gb, 2.5)),
                      f"TR_{key}_HI": f2(np.percentile(gb, 97.5))})
        V["TR_OURS"] = f2(o4.mean())
    tex = (PAPER / "main_template.tex").read_text()
    for key, val in V.items():
        tex = tex.replace(f"<<{key}>>", val)
    left = re.findall(r"<<[A-Z0-9_]+>>", tex)
    assert not left, left
    (PAPER / "main.tex").write_text(tex)
    print("wrote paper/main.tex")


if __name__ == "__main__":
    main()
