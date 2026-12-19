# A Short Lab Test Is Enough to Estimate the Health of Every Cell of a New Battery Kind

Code, data pipeline and paper source for the paper of the same title.

[[Paper source](paper/main.tex)] [[Figures](paper/figures/)] [[Results](results/)]

Authors: Ziv Behar, Junbo Fu, Jørgen Rokne Dahle, Kasper Andreas Haugaard

# Abstract

New battery kinds enter service before their ageing tests finish, and a full laboratory ageing test can take years. We ask how short the laboratory test of a new kind can be while still letting us estimate the state of health (SoH) of its cells in service, over their whole life. We test a few lab cells of the new kind only until they reach 95% health. Each cell's charge throughput divided by the lab cells' throughput at 95% health, its relative throughput, gives the new kind its own time scale, the lab cells calibrate the cell's charge quantities to the kind's health, and each other cell's own charges show where it is on that scale. One network, trained only on other kinds, turns the two into the cell's health. On 26 cell kinds from 21 published studies (1,180 cells), each held out of training in turn, it estimated the other cells' health from 100% down to 70% with a mean absolute error of 1.76 points on the 20 kinds with charge data, as low as the 2.00 of our re-implementation of Wang et al. [2] trained on the full ageing test of the same kind, and less than a third of the 6.12 of that estimator when it is given the same lab cells. The lab cells reached 95% health in a median of 12 days. On the 379 test cells that turn sharply late in life, a turn a test stopping at 95% never sees, the error was 1.5 points, against 2.0 for that estimator. The XJTU release is not used: its first recorded charges are outliers, so its charge curves do not follow its health.

<p align="center"><img src="paper/figures/fig1_setting.png" width="800"/></p>

Figure 1 of the paper, on the Michigan pouch cells. Left: four lab cells (orange) are tested only until their health falls below 95%; every other cell (grey) is a test cell with no labels. Right: one test cell's charge curve, from new (light) to 70% health (dark).

# Installation

```bash
conda env create -f environment.yml
conda activate battery_lab_test
```

Everything runs on CPU.

# Reproduce the paper

```bash
bash scripts/reproduce.sh            # all three steps below
```

| Step | Command | What it does | Writes |
|---|---|---|---|
| 1 | `bash scripts/reproduce.sh data` | Downloads the datasets and reduces each cell to its capacity measurements, charge throughput and voltage curves | `data/` |
| 2 | `bash scripts/reproduce.sh evaluate` | Holds out each kind in turn, trains the network on the other kinds and scores it; trains and scores Wang et al. [2] on each kind's own cells | `results/by_draw.csv`, `results/sota_per_cell.csv` |
| 3 | `bash scripts/reproduce.sh paper` | Figures, tables and every number in the paper | `paper/figures/`, `paper/main.tex` |

The results of step 2 used in the paper are stored in `results/`, so step 3 can be run after step 1 alone.
Compile `paper/main.tex` with `paper/neurips_2025.sty` and `paper/figures/` (for example on Overleaf).

# Data

Step 1 reads every dataset from its public source. The BatteryLife collection and the other published studies are
streamed and reduced in memory; only the reduced tables are written to `data/`. KIT, CMU, Stanford NCA and NASA are
downloaded to `data/raw/` and standardized by `scripts/data/preprocess.py`.

| Source | Kinds | Script |
|---|---|---|
| BatteryLife (Tan et al. 2025): CALCE, HNEI, Iowa State ILCC, Michigan formation and expansion, RWTH, Sandia, Stanford formation, Tongji, UL–Purdue, sodium-ion | calce_cs2, calce_cx2, hnei, isu_ilcc, mich, mich_exp, rwth_sanyo, snl_nca, snl_nmc, stanford_formation, tongji1–3, ul_pur, na_ion | `scripts/data/extract_batterylife.py` (BatteryLife's SDU kind is not used: it is the same 86 cells as the Shandong release; nor is XJTU, whose first recorded charges are outliers) |
| Stroebl et al. 2024, Samsung INR21700-50E (Figshare 10.6084/m9.figshare.25975315) | samsung_50e (training only) | `scripts/data/extract_stroebl.py` |
| Wildfeuer et al. 2023, Sony VTC5A (mediaTUM 10.14459/2023MP1713382) | sony_vtc5a | `scripts/data/extract_wildfeuer.py` |
| Kirkaldy et al. 2022, LG M50T (Zenodo 10.5281/zenodo.7235858) | lg_m50t_imperial | `scripts/data/extract_imperial_sigr.py` |
| Kröger et al. 2024, LG MJ1 (mediaTUM 10.14459/2024mp1745519) | lg_mj1_tum | `scripts/data/extract_tum_mj1.py` |
| Kim et al., Seoul National University, Samsung 30Q (Mendeley 10.17632/zn82y35zr8.2) | samsung_30q | `scripts/data/extract_snu_30q.py` |
| Jeong, Seoul National University, Sony VTC6 and Samsung 25R (Mendeley 10.17632/npjy7vdgky.1) | sony_vtc6_snu, samsung_25r | `scripts/data/extract_snu_markov.py` |
| Wang et al., Shandong University, Lishen LR1865SZ (Zenodo 10.5281/zenodo.14859405) | lishen_lr1865sz_sdu | `scripts/data/extract_shandong.py` |
| KIT (Luh and Blank 2024), CMU (Bills et al. 2023), Stanford NCA (Geslin et al. 2025), NASA Randomized Battery Usage | kit, cmu, stanford_nca, nasa | `scripts/data/download_data.sh`, `scripts/data/preprocess.py`, `scripts/data/extract_processed.py` |

`core/life.py` joins them into one table of labelled moments and voltage curves, `data/life/`.

# Repository layout

```
configs/
  methods.json        the network's settings
  datasets.yaml       datasheet facts of KIT, CMU, Stanford NCA and NASA
core/
  life.py             every source -> data/life/ (moments, cells, curves)
  extra.py            the common format of the extract scripts
  protocol.py         lab-cell draws, the 95% cut, the inputs of each reading, scoring
  curve_features.py   the charge-curve quantities and their history
  models.py           the network (fit_sequence) and its training
scripts/
  reproduce.sh        steps 1-3
  data/               download and reduce the datasets
  run.py              hold out each kind in turn -> results/by_draw.csv
  sota_pinn.py        Wang et al. [2] trained on each kind's own cells -> results/sota_per_cell.csv
  paper_figures.py    figures 1, 2, 4-7, 9-15 and paper/figures/kinds.csv (Berkeley blue and gold)
  example_band.py     figure 8 (from the stored estimates of run.py)
  knees.py            the cells that turn sharply (two-segment fit): paper/figures/knees.csv
  build_tex.py        paper/main_template.tex + results -> paper/main.tex
results/              the results used in the paper
paper/                main.tex, main_template.tex, neurips_2025.sty, figures/
```

# BibTeX

```bibtex
@misc{behar2026shortlabtest,
  title  = {A Short Lab Test Is Enough to Estimate the Health of Every Cell of a New Battery Kind},
  author = {Behar, Ziv and Fu, Junbo and Dahle, J{\o}rgen Rokne and Haugaard, Kasper Andreas},
  year   = {2026},
  url    = {https://github.com/zivbeh/In-Context-Battery-Health-Estimation-for-Unseen-Battery-Kinds}
}
```

# Acknowledgement

The data come from the BatteryLife collection and the studies listed under Data. The estimator of Wang et al. [2]
is re-implemented from the authors' code (github.com/wang-fujin/PINN4SOH).
