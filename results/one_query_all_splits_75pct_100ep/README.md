# Chronos-2 battery health estimation using 75% of eligible clips per cell

[Open the HTML report](report.html) for the error by support count, training and validation curves, and matched comparisons with the previous checkpoints. The [LoRA rank comparison](report.html#lora-ranks) includes ranks 2, 4, 8, 16, and 24 on the same 75% split.

The experiment keeps the original physical cells in training, validation and testing. Within each cell, it selects 75% of eligible query clips, rounded to the nearest whole clip with halves rounded up. The selection spans the recording on an evenly spaced time grid. The denominator is the eligible query clips in the project's processed archives. Earlier experiments used a capped training pool and scored one final query per cell for their primary result.

| Split | Cells | Eligible queries | Selected queries |
|---|---:|---:|---:|
| Training | 46 | 37,505 | 28,132 |
| Validation | 6 | 3,780 | 2,836 |
| New cells from the five training datasets | 9 | 6,146 | 4,612 |
| Cells from four external datasets | 156 | 70,266 | 52,732 |
| Supplemental RWTH cells with shorter histories | 2 | 134 | 100 |

Each primary query is a single 30-minute target clip with enough earlier same-cell clips to test 1, 2, 5, 10 and 20 supports. At each query, eligible supports lie in the first half of the elapsed time between that cell's earliest clip and the query. One-shot uses the latest eligible support. Larger support counts span the early period on an evenly spaced time grid. Each prediction uses observed earlier labels and the query's electrical features. Its own health label is hidden. SoH values are retrospective estimates from capacity diagnostics.

The three adaptations use the previous optimizer settings, seeds 282–286, 100 epochs and 240 training samples per dataset per epoch. Each fit therefore sees 120,000 examples and performs 1,400 updates. All 28,132 selected training targets appear during the run. The balanced sampler gives each target two to five distinct support counts, depending on its dataset's size.

Checkpoint selection uses all 2,836 validation queries at all five support counts after every epoch. Errors are averaged within each cell at each support count, then across cells in each represented dataset. The four represented validation datasets and the five support counts receive equal weight. LoRA's support count is selected from those validation scores across the five retained seed checkpoints. On test data the primary ensemble averages the five seed predictions before computing absolute error, then weights each cell equally within its dataset and each dataset equally within its cohort.

## Results

Both the current and previous LoRA runs selected 20 earlier labels per query on their respective validation sets. On the same 52,732 external queries, ensemble MAE fell from 1.511 to 1.454 SoH points, a change of −0.057 points (paired 95% cell-bootstrap interval −0.085 to −0.030). On the 4,612 same-kind test queries, LoRA MAE rose from 1.587 to 1.674. Full fine-tuning at the same support count yielded 1.612 on same-kind cells and 1.633 on external cells, compared with 1.619 and 1.420 for the earlier checkpoints.

Among the external queries, 858 used retrospective support labels that drew on diagnostics measured after the query. Excluding these queries gave the current LoRA ensemble an external MAE of 1.462 points. The training pool and validation coverage both changed between experiments.

## Rebuild the figures and tables

From the root of a fresh checkout of the `Junbo` branch, run the following in a Python environment. The renderer uses the published error tables, per-seed learning curves and [sampling counts](sampling/cells.csv). It writes `report.html` in this result folder and runs on CPU.

```sh
python -m pip install -e .
python scripts/report_all_splits.py --packs results/one_query_all_splits_75pct_100ep/sampling --mirror results/one_query_reserved/report.html
```

## Retrain and score

For a full rerun, use the project's CUDA environment, the processed clip archives and their original cell assignments, the diagnostic data used by the timing audit, and the previous hyperparameter selection. The matched comparison also uses the 50% training pack and all 15 trained reference checkpoints from the [previous 100-epoch experiment](../one_query_five_seed_50pct_100ep/report.html), along with its saved validation curves and final-query predictions. Supply the path to your local `amazon/chronos-2` snapshot at revision `29ec3766d36d6f73f0696f85560a422f50e8498c`, the KIT diagnostic tarball and the extracted TUM recordings in the three environment variables below. Run from the repository root in PowerShell. A separate fit directory lets the training script start fresh while preserving the published selection.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$checkpoint = $env:CHRONOS2_CHECKPOINT
$packs = 'data/processed/one_query_all_splits_75pct'
$fit = 'results/one_query_all_splits_75pct_100ep_rerun'
python scripts/prepare_dense_one_query.py --percent 75 --output $packs
python scripts/run_five_seed.py --episodes "$packs/episodes.npz" --checkpoint $checkpoint --output $fit --epochs 100 --quota 240 --batch-size 90 --min-shot-conditions 2 --equal-validation-cell-weight
python scripts/audit_dense_one_query.py --packs $packs --kit-tar $env:KIT_DIAGNOSTIC_TAR --tum-raw $env:TUM_RAW --output "$fit/label_timing_audit.json"
python scripts/score_all_splits_75pct.py --fit $fit --pack-dir $packs
python scripts/report_all_splits.py --fit $fit --packs $packs
```
