# Does same-cell context improve a one-step health estimate?

[Open the experiment report](report.html) for errors, paired intervals, and per-dataset results. The [combined 75% report](../one_query_reserved/report.html#context-controls) includes this experiment alongside the earlier adaptation and rank studies.

## Results

On the four external datasets, shuffling intact pairs raised MAE by 3.642 SoH points for rank 24 and 0.875 for rank 2. Breaking the pairing after shuffling had a much smaller effect. For the validation-selected rank 24, the external mean change was −0.019 points (95% paired cell-bootstrap interval −0.086 to +0.038). Intact pairing helped on RWTH and both Stanford datasets, while the change on NASA went in the opposite direction. The exploratory rank 2 gained 0.011 points from intact pairing (95% interval +0.002 to +0.021). The timing-clear analysis gave the same conclusions.

On new cells from familiar datasets, intact pairing improved error by 0.085 points at rank 24 and 0.017 at rank 2. With the original chronology on the external datasets, rank 24 achieved 1.210 points with SoH history alone and 1.608 with the electrical inputs included. For comparison, copying the most recent SoH scored 4.609 and the separately trained query-only MLP scored 10.415. These results support the value of ordered same-cell history. Evidence that the models use the individual electrical clip–label correspondences is smaller and varies across ranks and datasets. The pairing test compares two shuffled histories, so it measures pairing in that setting.

## Design

We used the saved five-seed LoRA ensembles at rank 24 (selected on validation) and rank 2 (an exploratory comparison after the rank sweep). Each input contained 20 earlier clips from the query cell. For every condition, the model estimated the hidden health of one completed query clip with its weights fixed. The familiar cohort comprises 4,612 queries on 9 new cells from the training datasets. The external cohort comprises 52,732 queries on 156 cells across NASA, RWTH, Stanford LG, and Stanford NCA.

| Condition | Earlier inputs | Query input |
|---|---|---|
| A. Correct context | Chronological electrical clips and their measured SoH values | Electrical features |
| B. SoH history only | Same 20 chronological SoH values in a single series | Hidden SoH only |
| C. Shuffled intact pairs | Shuffle the 19 older clips and their labels together. Keep the latest pair fixed. | Identical to A |
| D. Broken pairs | Use the exact SoH order from C. Reassign all 19 older electrical vectors so each has a different label. Keep the latest pair fixed. | Identical to A |

We drew three independent shuffle orders per query (seeds 74021, 91367, and 137119). Each electrical clip moved as a whole vector of 12 features. Both ranks and all five model seeds received the same permutations. A reuses the saved original predictions with numerical replays against the checkpoints. B uses Chronos-2 in univariate mode with the same weights. C and D average the five seed predictions for each draw before computing absolute error, then average errors across draws. We give equal weight to cells within each dataset and to datasets within each cohort.

The primary comparison is D minus C. Positive values mean that intact clip–label pairing lowered error under shuffling. C minus A measures the value of chronological order with intact pairs. B minus A measures the combined contribution of past and query electrical inputs relative to health history alone. Each interval uses 5,000 paired bootstrap draws of cells within their source datasets. Separate timing-clear estimates keep queries for which none of the support labels used a capacity measurement later than the end of the query clip.

The query-only reference is a separate supervised MLP. It consumes the 12 query features without cell identity, earlier clips, or labels at inference. It uses two 64-unit GELU hidden layers, training-only input standardization, a centered SoH target, and a Huber loss with a threshold of one SoH point. Its cell splits, training batch order, five seeds, and 100-epoch budget match the LoRA runs. AdamW uses a fixed learning rate of 0.001 and weight decay of 0.01. For each seed we selected the epoch with the lowest validation MAE before scoring test cells. A second reference predicts the latest support SoH.

## Reproduce

Use the project's CUDA Python environment, the processed 75% packs, and the [completed five-rank study](../one_query_all_splits_75pct_100ep_rank2_comparison/README.md) with the retained checkpoints and predictions. From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python scripts/run_context_controls.py
python scripts/run_query_only_reference.py
python scripts/score_context_controls.py
python scripts/report_context_controls.py
python scripts/report_all_splits.py --packs results/one_query_all_splits_75pct_100ep/sampling --mirror results/one_query_reserved/report.html
```
