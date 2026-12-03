# LoRA rank comparison for same-cell battery health estimation

The [five-rank comparison](../one_query_all_splits_75pct_100ep_rank2_comparison/report.html) includes ranks 2, 4, 8, 16, and 24 on the same cells and seeds.

Rank 24 had the lowest validation MAE on each of the five seeds. With 20 earlier labeled clips, it also had the lowest error on held-out cells from the training datasets (1.577 SoH points). Rank 8 gave the lowest error on each of the four external datasets, averaging 1.347 points versus 1.454 for rank 16 and 1.608 for rank 24. The external error difference between ranks 24 and 8 was 0.262 points (95% paired cell-bootstrap interval 0.178 to 0.350).

Choosing the support count separately on validation gives 10 clips for rank 8 and 20 clips for ranks 16 and 24. Under that rule, rank 16 has the lowest external MAE (1.454 points), followed by rank 8 (1.512) and rank 24 (1.608). [Open the plots, training histories and score tables](report.html).

This experiment varies the rank of the low-rank updates to Chronos-2's query and value projections. Ranks 8, 16 and 24 use the same frozen pretrained weights, the same five training seeds (282–286), and the same batches and support-count order. The LoRA scaling factor stays at 2 because alpha equals twice the rank. The reference is the [original fixed-rate rank-16 experiment](../one_query_all_splits_75pct_100ep/README.md).

Each rank uses 100 epochs, 1,400 optimizer steps per seed, batch size 90 and AdamW at a constant learning rate of 0.0002. The same 75% query pack supplies 28,132 training targets and 2,836 validation targets. Each epoch draws 240 targets from each of five datasets. When the sampler revisits a target, it rotates the number of earlier labeled clips. At each epoch, validation MAE gives equal weight to cells within a dataset, then to datasets and support counts. Each seed retains its lowest validation MAE checkpoint. Rank selection compares the mean of those five minima across all support counts. Each rank's support count is also selected on validation at the retained checkpoints.

The test grid includes 4,612 queries on nine new cells from the training datasets and 52,732 queries on 156 cells from four external datasets. Every primary test query is scored at 1, 2, 5, 10 and 20 supports. Two shorter RWTH histories are scored separately. Each ensemble averages the predictions of its five seeds before computing absolute error. Queries are averaged within cell, cells within dataset, and datasets equally for each cohort. Comparing all ranks at 20 supports holds the inputs fixed. Comparing validation-selected support counts measures performance when both hyperparameters are chosen on validation.

## Reproduce

Use the 75% data and the local pretrained Chronos-2 snapshot from the original run. These commands use PowerShell from the repository root and a CUDA Python environment.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$baseline = 'results/one_query_all_splits_75pct_100ep'
$checkpoint = (Get-Content "$baseline/plan.json" -Raw | ConvertFrom-Json).checkpoint
foreach ($rank in 8, 24) {
    python scripts/run_five_seed.py --episodes data/processed/one_query_all_splits_75pct/episodes.npz --checkpoint $checkpoint --output "${baseline}_lora_r$rank" --epochs 100 --quota 240 --batch-size 90 --min-shot-conditions 2 --equal-validation-cell-weight --lora-rank $rank
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
python scripts/score_lora_ranks.py
python scripts/report_lora_ranks.py
```
