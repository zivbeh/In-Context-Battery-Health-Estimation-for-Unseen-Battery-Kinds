"""Setting 2: the health of a new battery kind's cells from a short lab test and the cars' own charges.

    python short_lab_test/run.py --budget 95 [--workers 8]   # lab cells labelled until they first reach 95% health
    python short_lab_test/run.py --budget 50                 # lab cells give only their first 50 labelled stretches

Needs the stretch table (python short_lab_test/stretches.py). Writes short_lab_test/results/budget_<budget>/:
results.csv (mean over the 5 draws per kind, k, method and band), by_draw.csv, swap.csv, blanks.csv, choices.csv
(N and W) and curves.csv, plus training_curves.png. Takes a few minutes on 8 CPU workers.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from charge_measurement import FIRST_CHARGES, build_episode, candidate_errors, choose_n_and_w
from clock import clock
from network import FROM_CHARGES, INPUTS, WITHOUT_CHARGES, moment_inputs, to_health, train
from protocol import KINDS, LAB_CELL_COUNTS, LOWEST_HEALTH, TEST_DRAWS, TRAINING_DRAWS, band_errors, cell_mae
from stretches import kind_data, load_table

OUT = Path(__file__).resolve().parent / "results"
MOMENTS_PER_TRAINING_EPISODE = 3000
METHODS = ["network", "network_without_charge", "charge_measurement", "clock", "predict_100"]
SWAP_METHODS = ["network", "network_swapped", "charge_measurement", "charge_measurement_swapped"]
KIND_DATA = {}                       # every kind's stretches, loaded once in each worker process


def load_kinds() -> None:
    table = load_table()
    KIND_DATA.update({name: kind_data(table, name) for name in KINDS})


def choice_job(job: tuple) -> list[dict]:
    kind, k, draw, first_charges = job
    return candidate_errors(KIND_DATA[kind], k, draw, first_charges)


def episode_job(job: tuple) -> tuple:
    """One episode -> the inputs of its moments. A test episode keeps every moment and adds the swapped inputs; a training
    episode keeps at most 3000 labelled moments >= 70%, drawn once with a seed of its own."""
    kind, k, draw, first_charges, window, budget, is_test = job
    ep = build_episode(KIND_DATA[kind], k, draw, first_charges, budget)
    if ep is None or not ep.cars:
        return job, None
    f = moment_inputs(KIND_DATA[kind], ep, window, budget).assign(k=k, lab_cells=" ".join(ep.lab))
    if is_test:
        swapped = moment_inputs(KIND_DATA[kind], ep, window, budget, swap=True)
        f[[c + "_swapped" for c in FROM_CHARGES]] = swapped[FROM_CHARGES].to_numpy()
        return job, f
    f = f[f.health >= LOWEST_HEALTH]
    rng = np.random.default_rng([KINDS.index(kind), k, draw, first_charges, window])
    return job, f.iloc[np.sort(rng.choice(len(f), min(len(f), MOMENTS_PER_TRAINING_EPISODE), replace=False))]


def build_everything(budget: int, workers: int) -> tuple[dict, dict]:
    """Chooses N and W on the old kinds, then builds every test and training episode. Returns (choice, episodes)."""
    with ProcessPoolExecutor(workers, initializer=load_kinds) as pool:
        jobs = [(kind, k, d, n) for kind in KINDS for k in LAB_CELL_COUNTS for d in TEST_DRAWS for n in FIRST_CHARGES]
        choice = choose_n_and_w(pd.DataFrame([row for rows in pool.map(choice_job, jobs) for row in rows]))
        jobs = {(held, k, d, *choice[held, k], budget, True)
                for held in KINDS for k in LAB_CELL_COUNTS for d in TEST_DRAWS}
        jobs |= {(old, k, d, *choice[held, k], budget, False)             # the held kind's N and W for that k
                 for held in KINDS for old in KINDS if old != held for k in LAB_CELL_COUNTS for d in TRAINING_DRAWS}
        episodes = dict(pool.map(episode_job, sorted(jobs), chunksize=1))
    return choice, episodes


def test_held_kind(held: str, budget: int, choice: dict, episodes: dict, table: pd.DataFrame) -> tuple:
    """Trains both networks on the four old kinds, then scores every method on the held kind's test episodes.
    Returns (by_draw rows, swap rows, curve rows)."""
    n_w = {k: choice[held, k] for k in LAB_CELL_COUNTS}
    frames = {}
    for old in KINDS:
        if old != held:
            parts = [episodes[old, k, d, *n_w[k], budget, False] for k in LAB_CELL_COUNTS for d in TRAINING_DRAWS]
            frames[old] = pd.concat([p for p in parts if p is not None], ignore_index=True)
    tests = {(k, d): episodes[held, k, d, *n_w[k], budget, True] for k in LAB_CELL_COUNTS for d in TEST_DRAWS}
    tests = {key: f for key, f in tests.items() if f is not None}
    draw0 = pd.concat([f for (k, d), f in tests.items() if d == 0], ignore_index=True)

    def held_error(predict) -> float:                     # for the training plot only
        health = to_health(predict(draw0), [draw0.k.to_numpy(), draw0.cell.to_numpy()])
        scored = draw0.health.to_numpy() >= LOWEST_HEALTH
        return cell_mae(draw0.health.to_numpy()[scored], health[scored], draw0.cell.to_numpy()[scored])

    network, curve = train(frames, INPUTS[budget], budget == 50, held_error)
    without, curve_without = train(frames, WITHOUT_CHARGES[budget], budget == 50, held_error)
    print(held, "last epoch:", curve[-1], curve_without[-1], flush=True)
    curves = [dict(r, held=held, model="network") for r in curve]
    curves += [dict(r, held=held, model="network_without_charge") for r in curve_without]
    clock_of = clock(table, held)
    by_draw, swap = [], []
    for (k, d), f in tests.items():
        cell = f.cell.to_numpy()
        f = f.assign(network=to_health(network(f), cell), network_without_charge=to_health(without(f), cell),
                     clock=clock_of(f.throughput.to_numpy()), predict_100=1.0)
        swapped = f.copy()                                # the car's own throughput and lab inputs stay
        swapped[FROM_CHARGES] = f[[c + "_swapped" for c in FROM_CHARGES]].to_numpy()
        f["network_swapped"] = to_health(network(swapped), cell)
        scored = f[f.health >= LOWEST_HEALTH]
        info = {"kind": held, "k": k, "draw": d, "lab_cells": f.lab_cells.iloc[0]}
        by_draw += [dict(r, **info) for r in band_errors(scored, METHODS)]
        swap += [dict(r, **info) for r in band_errors(scored, SWAP_METHODS)]
    return by_draw, swap, curves


def over_draws(rows: list) -> pd.DataFrame:
    return (pd.DataFrame(rows).groupby(["kind", "k", "method", "band"], sort=False)
            .agg(mae=("mae", "mean"), mae_std=("mae", "std"), cells=("cells", "mean"), moments=("moments", "mean"))
            .reset_index())


def blanks(results: pd.DataFrame) -> pd.DataFrame:
    """The paper's one-line answer: the fewest lab cells k whose error (100-70, mean over kinds) is within 0.1 points
    of the best k, with every baseline at that k."""
    table = results[results.band == "100-70"].pivot_table(index=["kind", "k"], columns="method", values="mae")
    rows = []
    without_xjtu = [kind for kind in KINDS if kind != "xjtu"]
    for rule, kinds, ks in [("5 kinds, k = 1, 2, 4", KINDS, [1, 2, 4]),
                            ("4 kinds (no xjtu), k = 1, 2, 4, 8", without_xjtu, LAB_CELL_COUNTS)]:
        per_k = table.loc[[(kind, k) for kind in kinds for k in ks]].groupby(level="k").mean()
        k_rule = min(k for k in ks if per_k.network[k] <= per_k.network.min() + 0.1)
        row = {"rule": rule, "error": per_k.network[k_rule], "cells": k_rule}
        for method in ["charge_measurement", "network_without_charge", "clock", "predict_100"]:
            row[method] = per_k[method][k_rule]
        row["per_k"] = "; ".join(f"k={k}: network {per_k.network[k]:.2f} charge {per_k.charge_measurement[k]:.2f}"
                                 f" without charge {per_k.network_without_charge[k]:.2f} clock {per_k.clock[k]:.2f}"
                                 for k in ks)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_training(curves: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for held, c in curves[curves.model == "network"].groupby("held", sort=False):
        ax[0].plot(c.epoch, c.train_loss, label=held)
        ax[1].plot(c.epoch, c.held_error_plot_only, label=held)
    ax[0].set(xlabel="epoch", ylabel="training loss (Huber, old kinds)", yscale="log")
    ax[1].set(xlabel="epoch", ylabel="held kind's error, draw 0 (points; plot only)")
    ax[1].legend(frameon=False, title="held kind")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budget", type=int, choices=[95, 50], required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    choice, episodes = build_everything(args.budget, args.workers)
    print("episodes built:", sum(f is not None for f in episodes.values()), "of", len(episodes), flush=True)
    table = load_table()                                  # the clock reads every labelled stretch of the old kinds
    by_draw, swap, curves = [], [], []
    for held in KINDS:
        held_by_draw, held_swap, held_curves = test_held_kind(held, args.budget, choice, episodes, table)
        by_draw += held_by_draw
        swap += held_swap
        curves += held_curves

    results, curves = over_draws(by_draw), pd.DataFrame(curves)
    swap = over_draws(swap).pivot_table(index=["kind", "k", "band"], columns="method", values="mae").reset_index()
    swap["rise_network"] = swap.network_swapped - swap.network
    swap["rise_charge_measurement"] = swap.charge_measurement_swapped - swap.charge_measurement
    choices = pd.DataFrame([{"held": held, "k": k, "N": n, "W": w} for (held, k), (n, w) in choice.items()])
    out = OUT / f"budget_{args.budget}"
    out.mkdir(parents=True, exist_ok=True)
    for name, t in [("results", results), ("by_draw", pd.DataFrame(by_draw)), ("swap", swap),
                    ("blanks", blanks(results)), ("choices", choices), ("curves", curves)]:
        t.round(5).to_csv(out / f"{name}.csv", index=False)
    plot_training(curves, out / "training_curves.png")
    pd.set_option("display.width", 200)
    print(results[results.band == "100-70"].pivot_table(index=["kind", "k"], columns="method", values="mae").round(2))
    print(blanks(results).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
