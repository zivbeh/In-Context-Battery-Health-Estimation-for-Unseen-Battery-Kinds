# LoRA ranks 2, 4, 8, 16 and 24 on the 75% battery-health split

[Open the five-rank comparison](report.html) for test errors at each support count, training and validation curves, per-seed results, and paired uncertainty intervals.

At 20 earlier labeled clips, rank 2 had the lowest external MAE (1.260 SoH percentage points) and the highest MAE on new cells from familiar datasets (1.866). Compared with rank 4, rank 2 reduced external MAE by 0.061 points (95% paired cell-bootstrap interval for the reduction, 0.026 to 0.094). The largest improvement came from RWTH, where error fell from 1.253 to 1.004 points. Error also fell on Stanford LG and rose slightly on NASA and Stanford NCA.

Rank 2 used 147,456 trainable parameters. Its validation error averaged 3.108 points, higher than rank 4 on every paired seed. Rank 24 had the lowest validation error overall (2.910). Validation selected 10 supports for ranks 2 and 4, yielding external errors of 1.417 and 1.512, respectively.

## Protocol

The new fits use rank-2 LoRA on the Chronos-2 query and value attention projections. All ranks use a scaling factor of 2 (alpha equals twice the rank), seeds 282–286, a fixed AdamW learning rate of 0.0002, batch size 90, and 100 epochs. Each epoch draws 240 targets per training dataset and updates the model 14 times. The sampling order is shared across ranks for each seed. The 75% development split supplies 28,132 training targets and 2,836 targets from separate validation cells.

Each seed retains the checkpoint with the lowest validation mean absolute error (MAE) averaged across 1, 2, 5, 10, and 20 earlier labeled clips. Rank selection uses the mean of these five checkpoint errors. The primary test comparison fixes the support count at 20. A second comparison uses the count chosen for each rank on validation.

The familiar test comprises 4,612 query clips from nine new cells across the five training datasets. The external test comprises 52,732 query clips from 156 cells in NASA, RWTH, Stanford LG, and Stanford NCA. Two additional RWTH cells with shorter histories are evaluated separately. The test ensemble first averages the five seed predictions for a query. We compute the absolute error in state-of-health percentage points, average within each cell, then weight cells equally within each dataset and datasets equally within each cohort. The paired 95% intervals use 5,000 cell-bootstrap draws within datasets. The rank-2 follow-up reuses external datasets already examined for the other ranks.

## Reproduce

From the repository root in the project's CUDA Python environment, use the processed 75% data, the original pretrained checkpoint, and the [completed four-rank comparison](../one_query_all_splits_75pct_100ep_rank4_comparison/README.md). The scorer checks that the held-out query rows, supporting labels, model weights, and archived scores match the previous comparison.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$baseline = 'results/one_query_all_splits_75pct_100ep'
$checkpoint = (Get-Content "$baseline/plan.json" -Raw | ConvertFrom-Json).checkpoint
python scripts/run_five_seed.py --episodes data/processed/one_query_all_splits_75pct/episodes.npz --checkpoint $checkpoint --output "${baseline}_lora_r2" --epochs 100 --quota 240 --batch-size 90 --min-shot-conditions 2 --equal-validation-cell-weight --lora-rank 2
python scripts/score_lora_ranks.py --include-rank2
python scripts/report_lora_ranks.py --include-rank2
```
