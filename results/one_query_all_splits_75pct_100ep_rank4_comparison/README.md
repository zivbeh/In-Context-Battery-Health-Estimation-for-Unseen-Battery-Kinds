# LoRA rank 4 on the 75% battery-health split

[Open the four-rank report](report.html) for the validation and test scores, paired comparisons, and training loss histories.

The [five-rank comparison](../one_query_all_splits_75pct_100ep_rank2_comparison/report.html) adds rank 2 on the same cells and seeds.

Rank 4 used 294,912 trainable parameters. With 20 earlier labeled clips, its external MAE was 1.322 SoH points, compared with 1.347 at rank 8. The paired difference (rank 4 minus rank 8) was −0.025 points, with a 95% cell-bootstrap interval of −0.051 to +0.001. The largest drop was on RWTH (1.364 to 1.253). Error increased on Stanford NCA (0.706 to 0.749).

On new cells from the training datasets, ranks 4 and 8 scored 1.797 and 1.800 at 20 clips, while rank 24 scored 1.577. Validation selected rank 24 overall. When validation selected the support count separately for each rank, it chose 10 clips for both ranks 4 and 8, yielding external errors of 1.5124 and 1.5116. Rank 16 at its selected 20 clips gave the lowest external error under that rule (1.454).

## Experimental setup

The new experiment trains a rank-4 adapter for the Chronos-2 attention query and value projections. The comparison reuses the [rank 8, 16 and 24 experiments](../one_query_all_splits_75pct_100ep_rank_comparison/README.md). The adapter scaling factor is 2 for every rank. All ranks start from the same pretrained model and use the same five seeds (282–286), batch order, learning rate (AdamW at 0.0002), and budget (100 epochs, 1,400 updates per seed).

The 75% split supplies 28,132 training targets. Each epoch draws 240 targets per training dataset, 1,200 total. The cell-disjoint validation set supplies 2,836 targets. Each seed retains the checkpoint with the lowest validation MAE averaged across the five support counts (1, 2, 5, 10, and 20 earlier labeled clips). The mean of these five checkpoint scores determines the validation-selected rank.

The primary held-out comparison uses 20 supports at all ranks. A second comparison lets validation select the support count separately for each rank. Test MAE averages the five predictions for a query before computing absolute error, then weights cells equally within each dataset and datasets equally within each cohort. The familiar test comprises 4,612 queries from nine new cells drawn from the five training datasets. The external test comprises 52,732 queries from 156 cells in NASA, RWTH, Stanford LG, and Stanford NCA. Two additional RWTH cells with short support histories are reported separately.

The paired 95% intervals use 5,000 cell-bootstrap draws within these datasets. Rank 4 was proposed after results for the larger ranks on these same datasets were available, so its external comparison is exploratory.

## Reproduce

From the repository root in a CUDA Python environment, use the existing processed 75% data, pretrained checkpoint, and [completed three-rank comparison](../one_query_all_splits_75pct_100ep_rank_comparison/README.md).

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$baseline = 'results/one_query_all_splits_75pct_100ep'
$checkpoint = (Get-Content "$baseline/plan.json" -Raw | ConvertFrom-Json).checkpoint
python scripts/run_five_seed.py --episodes data/processed/one_query_all_splits_75pct/episodes.npz --checkpoint $checkpoint --output "${baseline}_lora_r4" --epochs 100 --quota 240 --batch-size 90 --min-shot-conditions 2 --equal-validation-cell-weight --lora-rank 4
python scripts/score_lora_ranks.py --include-rank4
python scripts/report_lora_ranks.py --include-rank4
```
