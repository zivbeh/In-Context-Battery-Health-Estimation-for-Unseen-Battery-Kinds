"""Steps 2 and 3: the new kind's wear speed from its lab cells, and the network that joins it with the charge
measurement.

Inputs per moment of a car (never the kind's name):
  charge_measurement   step 1's estimate
  scaled_throughput    the car's charge throughput over the lab cells' (median) throughput at the end of their lab
                       data: at the 95% cut (budget 95) or at their 50th labelled stretch (budget 50); within [0, 20].
                       It puts the car on the new kind's own clock.
  spread, count        the spread of the window's per-charge ratios dq / a, and log(1 + how many charges it holds)
  span                 the window's mean voltage swing over the lab cells' mean charge swing
  lab curve (budget 50 only, 52 numbers)   the lab cells' median health drop over their 50 stretches, divided by the
                       drop at the 50th, plus that drop and its spread over the lab cells
The network (2 x 32 ReLU) is trained on episodes of the four old kinds; its output is kept within [0.3, 1.0], then
a running minimum per car.
"""

import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn

from charge_measurement import Episode, charge_estimate, running_min, swap_charges, windows
from stretches import Kind

LAB_CURVE_POINTS = 50
LAB_CURVE = [f"lab_{i:02d}" for i in range(LAB_CURVE_POINTS)] + ["lab_drop", "lab_drop_sd"]
FROM_CHARGES = ["charge_measurement", "spread", "count", "span"]     # what the swap test replaces
INPUTS = {95: ["charge_measurement", "scaled_throughput", "spread", "count", "span"]}
INPUTS[50] = INPUTS[95] + LAB_CURVE
WITHOUT_CHARGES = {95: ["scaled_throughput"], 50: ["scaled_throughput"] + LAB_CURVE}
READING_RANGE = (0.3, 1.5)          # each charge's own ratio dq / a, before its spread is taken
HIDDEN, EPOCHS, BATCH, LEARNING_RATE, WEIGHT_DECAY, HUBER_DELTA, SEED = 32, 40, 1024, 1e-3, 1e-4, 0.02, 0


def lab_time_scale(kind: Kind, ep: Episode, in_lab: np.ndarray) -> float:
    """The median over the lab cells of their throughput at their last lab stretch: the new kind's own time scale."""
    throughput, cell = kind.table.throughput.to_numpy(), kind.table.cell.to_numpy()
    return max(np.median([throughput[in_lab & (cell == c)].max() for c in ep.lab]), 1e-6)


def lab_curve(kind: Kind, ep: Episode) -> np.ndarray:
    """Budget 50's 52 lab numbers: the lab cells' median drop 1 - h_i / h_1 over their lab stretches (resampled to
    50 points), divided by its value at the end; then that end value and its spread over the lab cells."""
    health, cell = kind.table.health.to_numpy(), kind.table.cell.to_numpy()
    drops = []
    for c in ep.lab:
        h = health[(cell == c) & kind.lab_rows[50]]
        h = h[np.isfinite(h)]
        if len(h) >= 2:
            drop = 1 - h / h[0]
            drops.append(np.interp(np.linspace(0, len(drop) - 1, LAB_CURVE_POINTS), np.arange(len(drop)), drop))
    if not drops:
        return np.zeros(len(LAB_CURVE))
    curve = np.median(drops, axis=0)
    end = curve[-1]
    shape = curve / end if end > 1e-4 else np.zeros(LAB_CURVE_POINTS)
    return np.r_[np.clip(shape, -5, 5), end, np.std([d[-1] for d in drops])]


def moment_inputs(kind: Kind, ep: Episode, window: int, budget: int, swap: bool = False) -> pd.DataFrame:
    """Every stretch of the episode's cars, in order: the network inputs, the health label, cell and throughput.
    swap: the window reads the next car's charges (swap test)."""
    t = kind.table
    rows, valid = windows(swap_charges(ep.usable) if swap else ep.usable, ep.seen, window)
    with np.errstate(divide="ignore", invalid="ignore"):
        reading = np.clip(t.dq.to_numpy() / ep.new_charge, *READING_RANGE)
    swing = t.v2.to_numpy() - t.v1.to_numpy()
    in_lab = t.cell.isin(ep.lab).to_numpy() & kind.lab_rows[budget]
    moments, throughput = ep.moment_rows, t.throughput.to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # windows that hold no charge yet
        lab_swing = swing[in_lab & (t.direction.to_numpy() == 1)].mean()
        f = pd.DataFrame({
            "charge_measurement": charge_estimate(kind, ep, rows, valid),
            "scaled_throughput": np.clip(throughput[moments] / lab_time_scale(kind, ep, in_lab), 0, 20),
            "spread": np.nan_to_num(np.nanstd(np.where(valid, reading[rows], np.nan), 1)),
            "count": np.log1p(valid.sum(1)),
            "span": np.nan_to_num(np.nanmean(np.where(valid, swing[rows], np.nan), 1) / lab_swing),
            "health": t.health_known.to_numpy()[moments], "cell": t.cell.to_numpy()[moments],
            "throughput": throughput[moments]})
    if budget == 50:
        f[LAB_CURVE] = np.broadcast_to(lab_curve(kind, ep), (len(f), len(LAB_CURVE)))
    return f


def train(frames: dict, inputs: list, equal_scaling: bool, held_error) -> tuple:
    """Trains the network on the old kinds' moments ({kind: frame}); every batch is a quarter from each old kind.
    equal_scaling: the input scaling comes from the same number of moments of every old kind (budget 50).
    held_error(predict) -> the held kind's error after each epoch, kept for the training plot only; it never
    chooses anything (the reported network is the one after the last epoch). Returns (predict, curve)."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    x = {kind: torch.tensor(f[inputs].to_numpy(np.float32)) for kind, f in frames.items()}
    y = {kind: torch.tensor(f.health.to_numpy(np.float32)) for kind, f in frames.items()}
    everything = torch.cat(list(x.values()))
    scaling = everything
    if equal_scaling:
        n = min(len(v) for v in x.values())
        scaling = torch.cat([v[torch.tensor(rng.choice(len(v), n, replace=False))] for v in x.values()])
    mean, std = scaling.mean(0), scaling.std(0).clamp_min(1e-6)
    net = nn.Sequential(nn.Linear(len(inputs), HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                        nn.Linear(HIDDEN, 1))
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    huber, per_kind = nn.HuberLoss(delta=HUBER_DELTA), BATCH // len(x)

    @torch.no_grad()
    def predict(f: pd.DataFrame) -> np.ndarray:
        return net((torch.tensor(f[inputs].to_numpy(np.float32)) - mean) / std).squeeze(1).numpy()

    curve = []
    for epoch in range(1, EPOCHS + 1):
        losses = []
        for _ in range(len(everything) // BATCH):
            pick = {kind: rng.integers(len(v), size=per_kind) for kind, v in x.items()}
            batch_x = torch.cat([x[kind][i] for kind, i in pick.items()])
            batch_y = torch.cat([y[kind][i] for kind, i in pick.items()])
            loss = huber(net((batch_x - mean) / std).squeeze(1), batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        curve.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                      "held_error_plot_only": held_error(predict)})
    return predict, curve


def to_health(raw: np.ndarray, groups) -> np.ndarray:
    """Network output -> health: kept within [0.3, 1.0], then a running minimum per car (health only falls)."""
    return running_min(np.clip(raw, 0.3, 1.0), groups)
