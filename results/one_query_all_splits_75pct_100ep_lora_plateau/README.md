# Does lowering LoRA’s learning rate on a validation plateau help?

The fixed rate reached lower validation MAE in all five seeds. Mean best validation MAE was 2.954 SoH points for fixed-rate LoRA and 3.068 for the plateau schedule, a paired increase of 0.114 points. The scheduled curves fluctuated less over the final ten epochs, with mean within-seed standard deviation falling from 0.095 to 0.031 points. First rate reductions followed epochs 27, 27, 34, 43 and 63 for seeds 282–286. Each seed exactly reproduced its baseline training loss and validation errors through that first reduction.

[View the report and learning curves](report.html) or [download the paired validation scores](paired_validation.csv).

This paired experiment starts rank-16 LoRA from the same pretrained Chronos-2 revision and uses the same 75% train and validation query pack, five seeds (282–286), balanced sample order, AdamW settings, batch size of 90 and 100 epochs as the [constant-rate experiment](../one_query_all_splits_75pct_100ep/README.md). Each seed trains for 1,400 optimizer steps. The primary comparison is the difference in the lowest validation MAE reached by each seed over the full training budget, in SoH percentage points. A negative difference favors the schedule.

The baseline uses a fixed learning rate of 0.0002. In the scheduled run, PyTorch's `ReduceLROnPlateau` starts at the same rate and monitors the cell- and dataset-balanced validation MAE averaged across 1, 2, 5, 10 and 20 support clips. It halves the rate after more than 10 consecutive validation epochs without a reduction greater than 0.02 points relative to the scheduler's best score, with a floor of 0.00002. A rate reduction at the end of epoch *e* first affects optimizer updates in epoch *e* + 1. Checkpoint selection always uses the lowest measured validation MAE, even when a smaller improvement falls below the scheduler threshold.

Every epoch scores the same 2,836 validation queries from six held-out cells at all five support counts. The test cohorts are outside this comparison.

## Reproduce

From the repository root in the project's CUDA environment, set `CHRONOS2_CHECKPOINT` to the same local pretrained snapshot as the baseline.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$fit = 'results/one_query_all_splits_75pct_100ep_lora_plateau'
python scripts/run_five_seed.py --episodes data/processed/one_query_all_splits_75pct/episodes.npz --checkpoint $env:CHRONOS2_CHECKPOINT --output $fit --epochs 100 --quota 240 --batch-size 90 --min-shot-conditions 2 --equal-validation-cell-weight --lora-plateau
python scripts/report_lora_plateau.py
```
