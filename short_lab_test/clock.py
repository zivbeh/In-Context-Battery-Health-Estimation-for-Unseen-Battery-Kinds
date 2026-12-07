"""Baseline: the clock. Health read off charge throughput alone, from the old kinds' typical fade. It needs no lab
cell and no measurement of the car, so a method that cannot beat it has learned nothing about the car."""

import numpy as np
import pandas as pd

CYCLES_PER_BIN, MIN_LABELS = 25.0, 10


def clock(table: pd.DataFrame, held: str):
    """From every labelled stretch of the old kinds: each kind's median health per 25 full cycles of throughput
    (bins with >= 10 labels), the mean over the kinds that reach the bin, then a running minimum from 100% at
    throughput 0. Returns a function throughput -> health (linear between the bin centres)."""
    old = table[(table.kind != held) & table.health_known.notna()]
    cycle_bin = (old.throughput // CYCLES_PER_BIN).astype(int)
    per_kind = old.groupby([old.kind, cycle_bin]).health_known.agg(["median", "size"])
    curve = per_kind[per_kind["size"] >= MIN_LABELS]["median"].groupby(level=1).mean().sort_index()
    at = np.r_[0.0, (curve.index.to_numpy() + 0.5) * CYCLES_PER_BIN]
    level = np.minimum.accumulate(np.minimum(np.r_[1.0, curve.to_numpy()], 1.0))
    return lambda throughput: np.interp(throughput, at, level)
