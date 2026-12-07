# Setting 2: health of a new battery kind from a short lab test

## The problem

A maker puts a new kind of battery cell on the market. Cars with it are on the road from day one, but nobody yet
knows how this kind wears. A lab can test a few cells of it (k = 1, 2, 4 or 8), and only briefly. How well can we
estimate the health (capacity relative to new) of every other cell of the kind, the "cars", which never get a
label, from their own charging data plus that short lab test? And how many lab cells does it take?

Two lab budgets:

- **Budget 95**: each lab cell is labelled until its health first falls below 95%.
- **Budget 50**: each lab cell gives only its first 50 labelled stretches (before its 95% cut), the same amount for
  every kind.

The test is leave-one-kind-out over five kinds (kit, xjtu, cmu, stanford_lg, stanford_nca). The held kind plays the
new kind; the other four are "old kinds", labelled over their whole life, and are the only data used to train or to
choose any setting. From the held kind, k lab cells are drawn, 5 draws per k; every other cell of it is a car. NASA,
the locked test kind, is never read.

## The method in three steps

All of it works on **stretches**: the use between two rests of a cell. At the end of a rest the voltage settles to
the resting voltage, which tells how full the cell is; the charge counted between two rests (dq) is what moved the
cell from resting voltage v1 to v2. A stretch is known at the end of its second rest.

1. **Charge measurement, no training** (`charge_measurement.py`). A new cell of the kind would take a certain charge
   a between v1 and v2; dq / a is the car's capacity ratio, its health. The new-cell curve Qfull(V) is fitted for
   each car on the lab cells' labelled charges (within the budget, each divided by its label) plus the first N
   charges of every *other* car, taken as new (every car was new once). A car never enters its own reference. Only
   charges that raise the resting voltage are used. Health at a moment = sum(a dq) / sum(a^2) over the car's last W
   charges known by then, kept within [0.3, 1.2], then a running minimum (health only falls).
   N in {0, 10, 30} and W in {20, 50} are chosen per held kind and k **on the old kinds only**: each old kind plays
   the new kind (same k, draws 0-4), its 100-70 error is averaged over draws, and the (N, W) with the lowest median
   over the old kinds wins (`choose_n_and_w`, written to `choices.csv`; mostly N = 10, W = 20).
2. **Wear speed from the lab cells** (`network.py`). The lab cells' median charge throughput at the end of their lab
   data (at the 95% cut, or at their 50th labelled stretch) is the new kind's own time scale; a car's throughput
   divided by it puts the car on that scale (`scaled_throughput`). Budget 50 also gives the lab fade curve: the lab
   cells' median health drop over their 50 stretches, divided by its end value, plus that end value and its spread
   (52 numbers).
3. **A small network joins them** (`network.py`). Inputs per moment: the charge measurement, the scaled throughput,
   the spread and count of the window's charges, their voltage swing relative to the lab cells' (and the 52 lab
   numbers in budget 50). MLP 2 x 32 (ReLU), Huber loss (delta 0.02), Adam (lr 1e-3, weight decay 1e-4), 40 epochs,
   batch 1024 with each old kind a quarter, seed 0. No setting is chosen on results: the network after the last
   epoch is reported. It trains on episodes of the four old kinds (each plays the new kind with k = 1, 2, 4, 8, draws
   100-107, at most 3000 labelled moments per episode, with the held kind's N and W). Its output is kept within
   [0.3, 1.0], then a running minimum per car. In budget 50 the input scaling uses the same number of moments from
   every old kind.

Baselines and checks, all on the same moments:

| name in the CSVs | what it is |
|---|---|
| `network` | the method (steps 1-3) |
| `network_without_charge` | the same network without the car's charge inputs (scaled throughput, plus the lab curve in budget 50) |
| `charge_measurement` | step 1 alone |
| `clock` | old kinds' median health per 25 full cycles of throughput, no lab cell, no measurement (`clock.py`) |
| `predict_100` | always 100% |
| `*_swapped` (swap.csv) | each car's charge inputs replaced by the next car's; if the error does not rise, the method is not reading the car |

**Scoring** (`protocol.py`). Moments are every labelled stretch of every car with health >= 70%. The error is the
mean absolute error in points of health, averaged within each cell first, then over cells; per health band; then the
mean over the 5 draws. The one-line answer (`blanks.csv`): the smallest k whose error, averaged over kinds, is within
0.1 points of the best k.

## Running it

Data (not in git): the processed per-cell tables `data/processed/<kind>/<cell>.parquet`, made by
`scripts/download_data.sh` and `scripts/preprocess.py`. Point `BATTERY_DATA` at the data folder (default: `data/`).

```
BATTERY_DATA=/path/to/data python short_lab_test/stretches.py   # once: short_lab_test/data/{stretches,cells}.csv
python short_lab_test/run.py --budget 95 --workers 8
python short_lab_test/run.py --budget 50 --workers 8
```

Outputs go to `short_lab_test/results/budget_95/` and `budget_50/`: `results.csv` (per kind, k, method and band, mean
and std over draws), `by_draw.csv`, `swap.csv`, `blanks.csv`, `choices.csv` (N and W) and `curves.csv` (training loss
per epoch, and the held kind's draw-0 error per epoch for the plot only), plus `training_curves.png`.
CPU only. On a 12-thread machine with 8 workers: about 1 minute for the stretch table and 3-4 minutes per budget.
Used: Python 3.12, numpy 2.5, pandas 3.1, torch 2.15, pyarrow, matplotlib.

| file | what it holds |
|---|---|
| `protocol.py` | the kinds, k, draws, health bands, the cell-weighted error |
| `stretches.py` | builds and loads the stretch table; per-kind data and the two lab budgets |
| `charge_measurement.py` | step 1, and the choice of N and W on the old kinds |
| `clock.py` | the clock baseline |
| `network.py` | steps 2 and 3: the inputs per moment, training and the output rule |
| `run.py` | the entry point: builds every episode in parallel, trains per held kind, scores, writes the CSVs |

## Results

Error in points of health, 100% to 70% band, mean over the 5 draws (from `results.csv`). Predicting 100% always
gives about 10 points.

Mean over the 5 kinds:

| budget | k | network | without charge inputs | charge measurement alone | clock |
|---|---|---|---|---|---|
| 95 | 1 | 3.08 | 2.04 | 4.05 | 4.06 |
| 95 | 2 | 2.79 | 1.94 | 4.06 | 4.07 |
| 95 | 4 | 2.58 | 1.90 | 3.92 | 4.06 |
| 50 | 1 | 3.09 | 3.10 | 4.12 | 4.06 |
| 50 | 2 | 3.02 | 2.98 | 4.17 | 4.07 |
| 50 | 4 | 2.99 | 2.87 | 4.07 | 4.06 |

Per kind at k = 4:

| budget | kind | network | without charge inputs | charge measurement alone | clock |
|---|---|---|---|---|---|
| 95 | kit | 3.16 | 3.21 | 3.26 | 5.89 |
| 95 | xjtu | 3.63 | 3.52 | 5.94 | 3.13 |
| 95 | cmu | 2.17 | 1.13 | 3.36 | 2.64 |
| 95 | stanford_lg | 1.06 | 0.76 | 1.75 | 2.37 |
| 95 | stanford_nca | 2.85 | 0.89 | 5.31 | 6.27 |
| 50 | kit | 3.01 | 4.28 | 3.10 | 5.89 |
| 50 | xjtu | 5.51 | 4.91 | 5.93 | 3.13 |
| 50 | cmu | 1.43 | 1.44 | 3.68 | 2.64 |
| 50 | stanford_lg | 0.94 | 1.19 | 1.96 | 2.37 |
| 50 | stanford_nca | 4.05 | 2.55 | 5.69 | 6.27 |

One-line answers (`blanks.csv`; the smallest k within 0.1 of the best k):

- Budget 95: over 5 kinds, **4 lab cells give 2.58 points** (charge measurement alone 3.92, clock 4.06); over 4 kinds
  (no xjtu, k up to 8), 4 lab cells give 2.31 (clock 4.29).
- Budget 50: over 5 kinds, **2 lab cells give 3.02 points** (charge measurement alone 4.17, clock 4.07); over 4
  kinds, 4 lab cells give 2.36 (clock 4.29).

Reading them: the network beats the charge measurement alone and the clock on average, but the same network
*without* the car's charge inputs is as good or better (budget 95: 1.90 against 2.58 at k = 4). Most of the gain comes
from putting the old kinds' typical fade on the new kind's own time scale. The swap test (k = 4) shows the network
reads the car's own charges on cmu (+0.30 points in budget 95, +0.49 in budget 50) and stanford_nca (+0.46, +0.27),
barely on stanford_lg and xjtu, and not on kit.

## Details carried over from the original run

These are kept on purpose so that the numbers stay the same:

- N and W are always chosen with the budget-95 lab data, also for budget 50 (the original run reused that choice).
  Only old kinds enter the choice either way.
- In budget 50 the charge measurement uses the 50-stretch lab reference, so its numbers differ from budget 95's.
- The spread input keeps each charge's ratio dq / a within [0.3, 1.5]; the estimate itself is kept within [0.3, 1.2].
- The held kind's N and W for each k also build the old kinds' training episodes. xjtu has no car at k = 8 (it has 8
  cells), so its k = 8 choice only builds training episodes.
- The held kind's error per epoch (`held_error_plot_only` in `curves.csv`) is computed for the plot only.

## Reproduction check

This folder is a clean rewrite of the original experiment scripts (budget 95 and budget 50, plus the parts they
call: stretch table, charge measurement and its N/W choice, clock), which are not in the repository. Run on the
same CPU machine as the original runs, it gives:

- the same stretch table (206,907 stretches, every value identical) and the same N and W for every held kind and k;
- budget 50: every row of `results`, `by_draw`, `swap`, `blanks` and `curves` identical to the original run;
- budget 95: every row identical, except the `network_without_charge` rows of held cmu and stanford_nca, which differ
  by at most 0.007 points in `results.csv` (0.009 in `by_draw.csv`); no number in the tables above changes. The
  original script rerun today gives exactly this folder's numbers, so the difference is in the stored run, not in
  the rewrite. That network has a single input, and its training depends at the last digit on how many CPU threads
  split its sums: the stored kit, xjtu and stanford_lg rows match the default thread count, the stored cmu and
  stanford_nca rows match 2 threads. The stored run's thread use varied, and no fixed setting reproduces all of its
  rows at once. Every other network gives the same numbers under every thread count tried.

On a different machine or library version the network's numbers may move in the last digits (float32 training on a
multithreaded CPU); the charge measurement, the clock and the N/W choice involve no training.
