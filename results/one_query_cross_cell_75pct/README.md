# Estimating health with labels from another battery

For each 30-minute query clip, the model estimates one state-of-health (SoH) value. In the cross-cell experiment, the target battery contributes only its current and voltage during the clip. One previously characterized battery from the same dataset supplies the 20 labeled examples. The [report](report.html) contains the matched test errors, uncertainty intervals, donor sensitivity, and training histories.

## Results

The [workflow figure](one_query_workflow.png) follows NASA cell RW1 from a 30-minute recording to a health estimate. The same figure is available as a [vector PDF](one_query_workflow.pdf) and an [editable SVG](one_query_workflow.svg).

| Method | Familiar cells | Cells from unseen datasets |
| --- | ---: | ---: |
| Chronos-2 with 20 clips from another cell | 5.70 | 5.74 |
| Mean of those 20 donor SoH labels | 6.57 | 5.51 |
| Query-only MLP | 5.98 | 10.41 |
| Matched Chronos-2 with 20 earlier clips from the target | 1.25 | 2.11 |

Values are mean absolute errors in SoH percentage points. On unseen datasets, predicting the donor's mean health gave 0.23 points lower error than cross-cell Chronos-2 (paired 95% interval 0.05 to 0.41). On held-out cells from familiar datasets, Chronos-2 improved on the donor mean by 0.87 points (0.66 to 1.05). The benefit over a simple donor average did not carry over to the four unseen datasets.

NASA showed the largest gap between the two Chronos-2 arms, with 13.00 points of error using another cell and 4.83 using the target's own earlier measurements. The [per-dataset scores](scores.csv) and [paired intervals](paired_contrasts.csv) cover all methods.

## Data and controls

| Role | Datasets | Target cells | Distinct query clips |
| --- | ---: | ---: | ---: |
| Training | 5 | 46 | 28,132 |
| Validation | 4 | 6 | 2,836 |
| Held-out cells from development datasets | 4 | 8 | 3,515 |
| External datasets | 4 | 156 | 52,732 |

The five development datasets are CMU, KIT, Lyon, TUM and XJTU. The local TUM archive has two cells. Highway supplies calibration labels exclusively for commuter training. All 1,097 highway queries from the historical familiar test are excluded for every method here. The four external datasets are NASA, RWTH, Stanford LG and Stanford NCA. Two short RWTH records outside the primary K = 20 cohort are excluded from both roles. The target clips come from the existing 75% sample of eligible endpoints. Eligibility requires enough earlier clips for the matched same-cell control, so this comparison does not cover the beginning of a new cell's recording.

Each clip supplies six five-minute mean currents and six five-minute mean voltages. All donor histories use 20 clips chosen by elapsed time across the donor's entire recorded life, including the endpoints. This assumes the donor archive and its retrospective diagnostic labels are available before deployment. The donor and target can have different ages and recording dates. The predictor receives the ordered donor features and SoH labels along with the electrical features of the completed query. It receives no explicit target age.

Training assignments balance the other eligible donor cells for each target cell. Held-out cells from the development datasets draw from training donors. Each external dataset has three target folds. A target can draw only from cells outside its fold. Each test target cell keeps three distinct donors across all of its queries. Three separate predictions assess sensitivity to donor choice. Each prediction uses a single donor's 20 labels.

The primary control retrains the same rank-24 LoRA model with the same queries, training schedule and seeds. In that arm the target cell supplies its own 20 earlier labeled clips. The electrical features and hidden target value for each test query are identical across arms. The report also includes the earlier mixed-shot same-cell LoRA model, the query-only MLP, the donor's mean or final calibration label, and the target's most recent support label. The query-only MLP has a different architecture, which limits attribution of performance differences to donor information.

## Reproduce

To rebuild the cross-cell report from the published scores on CPU, run `python scripts/report_cross_cell_one_query.py --render-only`. The workflow renderer also uses the processed NASA clips and the 75% same-cell external query pack.

From the repository root, use the project's Python environment with the package on the Python path, the 75% processed query archives, and the cached pretrained Chronos-2 weights. The scoring script also reads the project's archived query-only and mixed-shot predictions. The fit requires a BF16-capable CUDA GPU.

```console
python scripts/prepare_cross_cell_one_query.py
python scripts/run_cross_cell_one_query.py
python scripts/report_cross_cell_one_query.py
python scripts/plot_one_query_workflow.py
python scripts/report_all_splits.py --packs results/one_query_all_splits_75pct_100ep/sampling --mirror results/one_query_reserved/report.html
```

Use the fit command's `--checkpoint` option to supply the local path to the same pretrained revision on another machine. The [donor assignments](donor_assignments.csv) and [calibration clip indices](donor_library.csv) identify the support set for every test cell and donor draw. The [pack manifest](donor_pack_manifest.json) records input and output checksums.

Both arms use seeds 282–286, 100 epochs and 240 queries per development dataset per epoch. Each fit retains the epoch with the lowest validation MAE, giving equal weight to each validation cell within its dataset and each dataset in the validation cohort. Model selection finishes before test inference. These external cohorts have been examined in earlier project experiments.

Test MAE is expressed in SoH percentage points. Average the five seed predictions for a fixed query and donor, take the absolute error, and then average those errors over donors. Average queries within a target cell, cells within a dataset and datasets within a cohort. The paired 95% intervals resample target cells within a dataset, keeping the fitted models and donor assignments fixed.
