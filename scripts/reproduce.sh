#!/usr/bin/env bash
# Rebuild every number, table and figure of the paper from the public datasets.
#
#   bash scripts/reproduce.sh            # all steps
#   bash scripts/reproduce.sh data       # 1. download and reduce the datasets into data/
#   bash scripts/reproduce.sh evaluate   # 2. hold out each kind in turn: results/by_draw.csv, results/sota_per_cell.csv
#   bash scripts/reproduce.sh paper      # 3. figures, tables and paper/main.tex from data/ and results/
#
# Step 3 alone rebuilds the paper from the results stored in results/ (it needs data/ from step 1).
set -euo pipefail
cd "$(dirname "$0")/.."

# The 27 kinds scored in the paper, and the 28 kinds the network is trained on (the 27 and samsung_50e). BatteryLife's
# "SDU" kind is left out: it is the same 86 Shandong cells as lishen_lr1865sz_sdu.
SCORED="calce_cs2 calce_cx2 cmu hnei isu_ilcc kit lg_m50t_imperial lg_mj1_tum lishen_lr1865sz_sdu mich mich_exp na_ion
nasa rwth_sanyo samsung_25r samsung_30q snl_nca snl_nmc sony_vtc5a sony_vtc6_snu stanford_formation stanford_nca
tongji1 tongji2 tongji3 ul_pur"
TRAINING="$SCORED samsung_50e"

data() {
    # BatteryLife collection (Tan et al. 2025), streamed and reduced to one row per cycle plus voltage curves
    python scripts/data/extract_batterylife.py CALCE HNEI ISU_ILCC MICH MICH_EXP NA-ion RWTH SDU SNL Stanford_2 Tongji UL_PUR
    python scripts/data/extract_batterylife.py XJTU --source zenodo
    # other published studies, streamed and reduced to one row per capacity measurement
    python scripts/data/extract_stroebl.py
    python scripts/data/extract_wildfeuer.py
    python scripts/data/extract_imperial_sigr.py
    python scripts/data/extract_tum_mj1.py
    python scripts/data/extract_snu_30q.py
    python scripts/data/extract_snu_markov.py
    python scripts/data/extract_shandong.py
    # KIT, CMU, Stanford NCA and NASA: download, standardize, reduce
    bash scripts/data/download_data.sh
    python scripts/data/preprocess.py
    python scripts/data/extract_processed.py
    # one table of labelled moments and voltage curves for every cell: data/life/
    python core/life.py
}

evaluate() {
    python scripts/run.py --methods configs/methods.json --only $SCORED --train-kinds $TRAINING --out results
    python scripts/sota_pinn.py $SCORED --out results/sota_per_cell.csv
    # Wang et al. given the same information: trained on the old kinds, zero-shot and fine-tuned on 4 lab cells
    python scripts/sota_transfer.py --out results/sota_transfer.csv
    # the same, also leaving out every kind of the held-out kind's laboratory (configs/labs.json)
    python scripts/run.py --methods configs/ours_only.json --labs configs/labs.json --only $SCORED --train-kinds $TRAINING --out results/leave_lab_out
}

paper() {
    python scripts/knees.py                      # paper/figures/knees.csv: the cells that turn sharply
    python scripts/paper_figures.py data         # paper/figures/kinds.csv, figures 1, 2, 4, 9-11
    python scripts/paper_figures.py results      # figures 5-7, 12-15
    python scripts/example_band.py mich          # figure 8 (from the estimates stored by run.py)
    python scripts/build_tex.py                  # paper/main.tex
}

steps=("$@"); [[ $# -eq 0 ]] && steps=(data evaluate paper)
for step in "${steps[@]}"; do echo "== $step"; "$step"; done
