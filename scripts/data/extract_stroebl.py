"""Reduce the Stroebl et al. (2024) multi-stage ageing study (Samsung INR21700-50E, Figshare 10.6084/m9.figshare.25975315,
CC BY 4.0) to one row per measurement file per cell.

    python scripts/data/extract_stroebl.py [--workers 6]

Only the cycled cells (type "z", 150 cells over 23-45 C, 5-60% depth of discharge, 0.2-2 C) are read; the calendar
cells (type "k") never pass charge, so they have no throughput clock. Each cell's zip (about 60 MB) is read from the
Hugging Face mirror bsebench-org/imperial-multistage-aging-2024-raw into memory. Its files alternate cycling (ZYK)
with check-ups (CU, exCU) and an initial characterisation (ET). Per file we keep the charge counted in and out, its
duration, and the largest charge removed in one continuous discharge: in a check-up that is the capacity measurement.
Output: data/stroebl/<cell>.parquet, plus meta.csv (the study's test matrix).
"""

import argparse
import io
import re
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

MIRROR = ("https://huggingface.co/datasets/bsebench-org/imperial-multistage-aging-2024-raw/resolve/main/"
          "data/original/Multi-Stage_Aging_Study/")
OUT = Path(__file__).resolve().parents[2] / "data" / "stroebl"


def seconds(run_time: pd.Series) -> np.ndarray:
    """'HH:MM:SS.sss' (hours may exceed 24) -> seconds; anything else through pandas' timedelta parser."""
    parts = run_time.astype(str).str.split(":", expand=True)
    if parts.shape[1] == 3:
        parts = parts.apply(pd.to_numeric, errors="coerce")
        return (parts[0] * 3600 + parts[1] * 60 + parts[2]).to_numpy(float)
    return pd.to_timedelta(run_time, errors="coerce").dt.total_seconds().to_numpy(float)


def summarise(name: str, raw: bytes) -> dict:
    table = pd.read_csv(io.BytesIO(raw), usecols=["run_time", "c_cur", "c_vol"]).dropna(subset=["run_time"])
    if len(table) < 2:
        raise ValueError("fewer than 2 samples")
    time, current = seconds(table.run_time), table.c_cur.to_numpy(float)
    dt = np.clip(np.diff(time), 0, 60)                   # gaps longer than a minute are pauses, not current flow
    i_mid = (current[1:] + current[:-1]) / 2
    ah_in = float((np.clip(i_mid, 0, None) * dt).sum() / 3600)
    ah_out = float((np.clip(-i_mid, 0, None) * dt).sum() / 3600)
    # Largest charge removed in one continuous discharge (current < -0.05 A, short zero-current blips ignored).
    discharging = i_mid < -0.05
    segment = np.cumsum(np.r_[0, np.diff(discharging.astype(int)) != 0])
    out = pd.Series(np.where(discharging, -i_mid * dt / 3600, 0.0)).groupby(segment).sum()
    stem = Path(name).stem
    index, part = re.match(r".*_(\d+)_([A-Za-z]+)", stem).groups()
    return {"file": stem, "index": int(index), "part": part, "duration_s": float(time[-1] - time[0]),
            "ah_in": ah_in, "ah_out": ah_out, "largest_discharge_ah": float(out.max()) if len(out) else 0.0,
            "v_min": float(table.c_vol.min()), "v_max": float(table.c_vol.max())}


def one_cell(job: tuple) -> str:
    serial, stage = job
    path = OUT / f"{serial}_s{stage}.parquet"   # stage 2 reuses stage 1's serials, and internal serials repeat
    if path.exists():
        return f"{serial} skipped"
    for attempt in range(4):
        try:
            raw = urllib.request.urlopen(f"{MIRROR}Stage_{stage}/{serial}.zip", timeout=300).read()
            break
        except Exception as error:
            if attempt == 3:
                return f"FAILED {serial}: {error}"
    rows = []
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".csv")):
            try:
                rows.append(summarise(name, z.read(name)))
            except Exception as error:      # an empty or malformed file: recorded, not fatal
                print(f"  skipped {name}: {error!r}", flush=True)
    pd.DataFrame(rows).sort_values("index").to_parquet(path, index=False)
    return f"{serial} {len(rows)} files {len(raw) / 1e6:.0f} MB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(MIRROR + "experiments_meta.csv")
    meta.columns = meta.columns.str.strip()
    meta.to_csv(OUT / "meta.csv", index=False)
    jobs = [(r.serial, r.stage) for r in meta.itertuples() if r.type == "z"]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, msg in enumerate(pool.map(one_cell, jobs), 1):
            print(f"[{i}/{len(jobs)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
