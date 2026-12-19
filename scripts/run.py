"""Leave-one-kind-out evaluation: each kind (with its cell-model group) is held out in turn as the new kind.

    python scripts/run.py --methods configs/methods.json --only <kinds> --train-kinds <kinds> --out results

The held kind's test episodes (k = 1, 2, 4, 8 lab cells, 5 draws each) are scored with methods trained on the other
kinds (never a kind of the same cell model). Episodes are built once from data/life and cached in data/episodes_95/.
Writes <out>/by_draw.csv (error per kind, method, k, draw and health band), <out>/summary.csv and <out>/methods.json.
"""

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))

import protocol  # noqa: E402
from models import FITTERS  # noqa: E402

TRAINING_MOMENTS = 1000              # labelled moments >= 70% kept per training episode
STATE = {}


def compact(f: pd.DataFrame) -> pd.DataFrame:
    floats = f.select_dtypes("float64").columns
    return f.astype({c: "float32" for c in floats})


def build_episodes(cut: float) -> dict:
    """Builds every episode once and stores it in data/episodes_<cut>/: meta.pkl (groups, useful kinds), train.parquet
    (every kind's training episodes, at most TRAINING_MOMENTS labelled moments >= 70% each) and test_<kind>.pkl (its 5
    draws per k). A worker loads the training table and only the test episodes of the kind it holds out."""
    folder = protocol.DATA / f"episodes_{int(cut * 100)}"
    life = protocol.LIFE / "moments.parquet"
    if (folder / "meta.pkl").exists() and (folder / "meta.pkl").stat().st_mtime > life.stat().st_mtime:
        return {**pickle.loads((folder / "meta.pkl").read_bytes()), "folder": str(folder)}
    folder.mkdir(parents=True, exist_ok=True)
    moments, cells = protocol.load()
    kinds = sorted(moments.kind.unique())    # episodes for every kind; the useful ones are listed in meta
    train, groups = [], {}
    with ProcessPoolExecutor(BUILD_WORKERS, initializer=_build_init) as pool:     # one kind per worker
        for name, group, test, kind_train in pool.map(_kind_episodes, [(name, cut) for name in kinds]):
            groups[name] = group
            (folder / f"test_{name}.pkl").write_bytes(pickle.dumps(test))
            train += kind_train
    pd.concat(train, ignore_index=True).to_parquet(folder / "train.parquet", index=False)
    meta = {"folder": str(folder), "groups": groups, "useful": protocol.useful_kinds(cells)}
    (folder / "meta.pkl").write_bytes(pickle.dumps(meta))
    return meta


BUILD_WORKERS = int(__import__("os").environ.get("BUILD_WORKERS", 10))   # each loads the life table: mind memory
BUILD = {}


def _build_init() -> None:
    BUILD["moments"], _ = protocol.load()
    BUILD["curves"] = protocol.load_curves(BUILD["moments"])


def _kind_episodes(job: tuple) -> tuple:
    """One kind's test episodes (5 draws per k) and training episodes (8 draws per k, thinned)."""
    name, cut = job
    kind = protocol.kind_data(BUILD["moments"], name, BUILD["curves"])
    test, train = {}, []
    for k in protocol.LAB_CELL_COUNTS:
        for d in protocol.TEST_DRAWS:
            f = protocol.episode(kind, cut, k, d)
            if f is not None:
                test[k, d] = compact(f)
        for d in protocol.TRAINING_DRAWS:
            f = protocol.episode(kind, cut, k, d)
            if f is not None:
                f = f[f.health >= protocol.LOWEST_HEALTH]
                if "is_lab" in f:
                    f = f[f.is_lab == 0]           # lab rows are for checking a method on the new kind, not training
                rng = np.random.default_rng([k, d, len(f)])
                train.append(compact(f.iloc[np.sort(rng.choice(len(f), min(len(f), TRAINING_MOMENTS),
                                                               replace=False))]))
    return name, kind.group, test, train


def needed_columns(methods: dict, available: list) -> list | None:
    """The training columns the methods use (each worker holds the training table in memory: loading only these keeps
    several workers within a laptop's memory). None = all."""
    from curve_features import HISTORY_COLUMNS, LAB_SCALED_HISTORY
    cols = {"kind", "cell", "k", "draw", "health", "efc", "days", "u"}
    def walk(cfg):
        if not isinstance(cfg, dict):
            return
        cols.update(cfg.get("inputs", []))
        cols.update(cfg.get("features", []))
        if cfg.get("x"):
            cols.add(cfg["x"])
        if cfg.get("fit") == "sequence":
            cols.update(LAB_SCALED_HISTORY if cfg.get("history") == "lab" else HISTORY_COLUMNS)
        for v in cfg.values():
            if isinstance(v, dict):
                walk(v)
            elif isinstance(v, list):
                for x in v:
                    walk(x)
    for cfg in methods.values():
        walk(cfg)
    cols.update(c[:-2] for c in list(cols) if c.endswith("_d"))      # a derived input needs its source column
    return [c for c in available if c in cols]


def with_derived(f: pd.DataFrame) -> pd.DataFrame:
    """The lab-calibrated healths as offsets from 1 (h_win -> h_win_d), 0 when the lab cells give no calibration."""
    for c in ["h_win", "h_mid", "h_vshift", "h_cc"]:
        if c in f and c + "_d" not in f:
            f[c + "_d"] = np.nan_to_num(f[c].to_numpy(float) - 1.0, nan=0.0).astype("float32")
    return f


def init(cut: float, methods: dict | None = None, labs: dict | None = None) -> None:
    torch.set_num_threads(int(__import__("os").environ.get("TORCH_THREADS", 1)))   # one worker: give it every core
    meta = build_episodes(cut)
    path = Path(meta["folder"]) / "train.parquet"
    columns = None
    if methods is not None:
        import pyarrow.parquet as pq
        columns = needed_columns(methods, pq.ParquetFile(path).schema.names)
    STATE.update(meta, cut=cut, labs=labs, post_variants=bool(__import__("os").environ.get("POST_VARIANTS")),
                 train=with_derived(pd.read_parquet(path, columns=columns)))


def held_kind(job: tuple) -> list[dict]:
    held, methods, train_kinds = job
    groups, cut = STATE["groups"], STATE["cut"]
    pool = train_kinds or STATE["useful"]
    old = [k for k in pool if groups[k] != groups[held]]       # never a kind of the held kind's cell model
    labs = STATE.get("labs")
    if labs:                                                    # leave one lab out: no kind of the held kind's lab
        old = [k for k in old if labs.get(k, k) != labs.get(held, held)]
    train = STATE["train"][STATE["train"].kind.isin(old)].reset_index(drop=True)
    fitted = {name: FITTERS[cfg["fit"]](train, cfg) for name, cfg in methods.items()}
    rows = []
    test = pickle.loads((Path(STATE["folder"]) / f"test_{held}.pkl").read_bytes())
    for (k, d), f in test.items():
        f = with_derived(f.copy())
        estimates = {method: predict(f) for method, predict in fitted.items()}   # lab rows included, for self-checks
        if "is_lab" in f:
            cars = (f.is_lab == 0).to_numpy()
            f = f[cars].reset_index(drop=True)
            estimates = {m: e[cars] for m, e in estimates.items()}
        for method, estimate in estimates.items():
            f[method] = np.clip(estimate, 0.3, 1.0)       # no running minimum: it held low estimates and biased them low
            if STATE.get("post_variants"):                 # the same estimates without, or with a smoothed, minimum
                f[method + "_raw"] = np.clip(estimate, 0.3, 1.0)
                f[method + "_smooth"] = protocol.smoothed_min(estimate, f)
        scored = f[f.health >= protocol.LOWEST_HEALTH]
        scored_methods = list(methods) + ([m + v for m in methods for v in ("_raw", "_smooth")]
                                          if STATE.get("post_variants") else [])
        rows += [dict(r, kind=held, k=k, draw=d) for r in protocol.band_errors(scored, scored_methods, cut)]
        for lo, hi in [("sc_q10", "sc_q90"), ("sc_q25", "sc_q75"), ("band_10", "band_90"), ("band_25", "band_75")]:
            if lo in f and hi in f:
                inside = ((scored.health >= scored[lo]) & (scored.health <= scored[hi])).groupby(
                    scored.cell.to_numpy()).mean()
                width = (scored[hi] - scored[lo]).groupby(scored.cell.to_numpy()).mean() * 100
                rows += [{"band": "coverage", "method": f"{lo}-{hi}", "mae": float(inside.mean()), "cells": len(inside),
                          "kind": held, "k": k, "draw": d},
                         {"band": "width", "method": f"{lo}-{hi}", "mae": float(width.mean()), "cells": len(width),
                          "kind": held, "k": k, "draw": d}]
        if k == 4 and d == 0:                   # one episode's estimates per reading, for figures
            keep = ["kind", "cell", "efc", "u", "health"] + list(methods)
            (protocol.DATA / "predictions").mkdir(exist_ok=True)
            f[[c for c in keep if c in f]].to_parquet(protocol.DATA / "predictions" / f"pred_{held}.parquet",
                                                      index=False)
        lab = str(f.lab_cells.iloc[0]) if "lab_cells" in f else ""
        for method in methods:                # per car (band "cell"), for analyses by car, e.g. by protocol
            err = (scored[method] - scored.health).abs().groupby(scored.cell.to_numpy()).mean() * 100
            rows += [{"band": "cell", "method": method, "mae": float(v), "cells": 1, "kind": held, "k": k, "draw": d,
                      "cell": c, "lab_cells": lab} for c, v in err.items()]
    return rows


def summarise(by_draw: pd.DataFrame) -> pd.DataFrame:
    per_kind = by_draw.groupby(["kind", "k", "method", "band"]).mae.mean().reset_index()
    main = per_kind[per_kind.band == "100-70"]
    table = main.pivot_table(index="method", columns="k", values="mae", aggfunc="mean")
    common = main[main.k.isin([1, 2, 4])].pivot_table(index=["method", "kind"], columns="k", values="mae")
    table["k124"] = common.dropna().mean(axis=1).groupby(level=0).mean()
    table["kinds"] = main[main.k == 4].groupby("method").kind.nunique()
    return table.sort_values("k124")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", required=True, help="json file: method name -> config")
    parser.add_argument("--cut", type=float, default=0.95)
    parser.add_argument("--out", default=str(ROOT / "results"), help="folder for the result files")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--only", nargs="*", help="hold out only these kinds (default: every useful kind)")
    parser.add_argument("--train-kinds", nargs="*", help="train only on these kinds (default: every useful kind)")
    parser.add_argument("--labs", help="json kind -> lab: also leave out every kind of the held kind's lab")
    args = parser.parse_args()
    methods = json.loads(Path(args.methods).read_text())
    episodes = build_episodes(args.cut)
    held = args.only or episodes["useful"]
    print(f"{len(held)} held kinds: {' '.join(held)}", flush=True)
    rows = []
    labs = json.loads(Path(args.labs).read_text()) if args.labs else None
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.cut, methods, labs)) as pool:
        for r in pool.map(held_kind, [(h, methods, args.train_kinds) for h in held]):
            rows += r
            print("  done", r[0]["kind"] if r else "(none)", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    by_draw = pd.DataFrame(rows)
    by_draw.to_csv(out / "by_draw.csv", index=False)
    table = summarise(by_draw)
    table.round(3).to_csv(out / "summary.csv")
    (out / "methods.json").write_text(json.dumps({"cut": args.cut, "only": held, "train_kinds": args.train_kinds,
                                                  "methods": methods}, indent=1))
    pd.set_option("display.width", 200)
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
