"""Throughput and health moments of KIT, CMU, Stanford NCA and NASA from their processed per-cell tables.

    python scripts/data/extract_processed.py      # data/processed/<kind>/*.parquet -> data/processed_moments.csv

The processed tables are written by scripts/data/preprocess.py. A processed table has time_s, current_c (C-rate),
temperature_c and the interpolated health label at every 10 s sample. Moments are taken every 0.5 full equivalent
cycles of throughput, with the label known then (rows without a label are skipped), and with how the cell has been
used so far: the charge-weighted mean discharge and charge C-rate and the charge-weighted mean temperature.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KINDS = ["kit", "cmu", "stanford_nca", "nasa"]
SAMPLE_HOURS = 10 / 3600
STEP_EFC = 0.5


def moments(path: Path) -> pd.DataFrame:
    t = pd.read_parquet(path, columns=["time_s", "current_c", "temperature_c", "health"])
    i = t.current_c.to_numpy(np.float64)
    moved = np.abs(i) * SAMPLE_HOURS
    efc = np.cumsum(moved) / 2
    marks = np.searchsorted(efc, np.arange(0, efc[-1], STEP_EFC)).clip(0, len(t) - 1)
    out_q, in_q = np.cumsum(np.where(i < 0, moved, 0)), np.cumsum(np.where(i > 0, moved, 0))
    temp = t.temperature_c.to_numpy(np.float64)
    has_t = np.isfinite(temp)
    with np.errstate(divide="ignore", invalid="ignore"):
        usage = {"c_dis": np.cumsum(np.where(i < 0, -i * moved, 0)) / out_q,
                 "c_ch": np.cumsum(np.where(i > 0, i * moved, 0)) / in_q,
                 "temp": np.cumsum(np.where(has_t, temp * moved, 0)) / np.cumsum(np.where(has_t, moved, 0))}
    out = pd.DataFrame({"cell": path.stem, "efc": efc[marks], "days": (t.time_s.to_numpy()[marks] - t.time_s.iloc[0])
                        / 86400, "health": t.health.to_numpy()[marks],
                        **{name: value[marks] for name, value in usage.items()}})
    return out[np.isfinite(out.health)]


def main() -> None:
    frames = []
    for kind in KINDS:
        folder = ROOT / "data" / "processed" / kind
        frames += [moments(p).assign(kind=kind) for p in sorted(folder.glob("*.parquet"))]
    pd.concat(frames).round(6).to_csv(ROOT / "data" / "processed_moments.csv", index=False)


if __name__ == "__main__":
    main()
