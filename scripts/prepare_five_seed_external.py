"""Construct fixed one-query episodes for external, cross-cell generalization estimates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from battery_icl.paths import PROCESSED_DIR
from expand_one_query_archives import digest
from prepare_one_query import make_episodes


SHOTS = (1, 2, 5, 10, 20)
POSITIONS = (50, 75, 100)


def query_choices(rows, times, eligible):
    """Always retain the last clip when eligible; reserve earlier, distinct matches."""
    if not len(eligible):
        return []
    if eligible[-1] != rows[-1]:
        raise ValueError("Eligibility must increase monotonically")
    selected = [(100, rows[-1])]
    before = eligible[:-1]
    for pos in (75,50):
        if not len(before):
            continue
        target = times[rows[0]] + (times[rows[-1]] - times[rows[0]])*pos/100
        index = int(np.argmin(np.abs(times[before]-target)))
        if pos == 75 and len(before) >= 2:
            index = max(1,index)
        selected.append((pos, before[index]))
        before = before[:index]
    return sorted(selected)


def save(folder, cases):
    if not cases:
        return 0
    folder.mkdir(parents=True, exist_ok=True)
    xs, ys, records = zip(*cases, strict=True)
    frame = pd.DataFrame(records)
    frame.to_csv(folder/"episodes.csv", index=False)
    arr = {key: frame[key].to_numpy(dtype=str) for key in ("split","dataset","cell")}
    arr.update({key: frame[key].to_numpy() for key in ("shots","query_index","position","achieved_pct","complete_3")})
    np.savez_compressed(folder/"episodes.npz", **arr, features=np.stack(xs), support_health=np.stack(ys),
                        target=frame.true_soh.to_numpy(dtype=np.float32))
    return len(frame)


def verify_repeat(output, prior):
    keys = ["dataset","cell","shots","query_index"]
    old_csv = pd.read_csv(prior/"episodes.csv")
    new_csv = pd.read_csv(output/"episodes.csv")
    new_csv = new_csv[new_csv.position.eq(100)].copy()
    new_csv["array_row"] = new_csv.index
    old_csv["prior_row"] = old_csv.index
    matched = old_csv.merge(new_csv,on=keys,validate="one_to_one",how="left",suffixes=("_old","_new"))
    if matched.array_row.isna().any() or not matched.support_indices_old.eq(matched.support_indices_new).all():
        raise ValueError("Previously scored targets or support index lists changed")
    with np.load(output/"episodes.npz") as new, np.load(prior/"episodes.npz") as old:
        for k, group in matched.groupby("shots"):
            o, n = group.prior_row.to_numpy(), group.array_row.to_numpy(dtype=int)
            if not (np.array_equal(new["features"][n,:k+1],old["features"][o,:k+1])
                    and np.array_equal(new["support_health"][n,:k],old["support_health"][o,:k])
                    and np.array_equal(new["target"][n],old["target"][o])):
                raise ValueError("Old and new reserved inputs disagree")
    return len(matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, default=PROCESSED_DIR/"clips")
    parser.add_argument("--rwth", type=Path, default=PROCESSED_DIR/"five_seed_sources"/"rwth"/"rwth.npz")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR/"five_seed_external")
    parser.add_argument("--prior", type=Path, default=PROCESSED_DIR/"one_query_reserved")
    args = parser.parse_args()
    sources = {k:args.clips/f"{k}.npz" for k in ("nasa","stanford_nca","stanford_lg")}
    sources["rwth"] = args.rwth
    cases, partial, census = [], [], []
    for kind, path in sources.items():
        with np.load(path,allow_pickle=False) as arr:
            clips, health, cells, times = (arr[k] for k in ("clips","health","cell","time_s"))
        means = clips.reshape(-1,2,6,30).mean(axis=-1).reshape(-1,12)
        if not (np.isfinite(means).all() and np.isfinite(health).all() and np.isfinite(times).all()):
            raise ValueError(f"Nonfinite input in {kind}")
        for cell in np.unique(cells):
            rows = np.flatnonzero(cells==cell)
            rows = rows[np.argsort(times[rows],kind="stable")]
            t = times[rows]
            if (np.diff(t) < 1799).any():
                raise ValueError(f"Overlapping clips: {kind}/{cell}")
            counts = np.searchsorted(t, t[0]+(t-t[0])/2, side="right")
            maximum = int(counts[-1])
            matched = maximum >= max(SHOTS)
            choices = query_choices(rows,times,rows[counts>=max(SHOTS)]) if matched else [(100,rows[-1])]
            complete = matched and len(choices)==len(POSITIONS)
            census.append(dict(dataset=kind,cell=cell,clips=len(t),early_at_final=maximum,
                               matched_final=matched,complete_3=complete,
                               reason="" if matched else "Fewer than 20 early-half supports at final query"))
            condition = SHOTS if matched else tuple(k for k in SHOTS if k<=maximum)
            for pos,q in choices:
                achieved = 100*(times[q]-t[0])/(t[-1]-t[0])
                for x,y,record in make_episodes(kind,cell,"new_kind_test",rows,q,means,health,times,
                                               shots=condition,pad_shots=max(SHOTS)):
                    record.update(position=pos,achieved_pct=achieved,complete_3=complete)
                    (cases if matched else partial).append((x,y,record))
    matched_rows=save(args.output,cases)
    partial_rows=save(args.output/"limited_support",partial)
    inventory=pd.DataFrame(census)
    inventory.to_csv(args.output/"cells.csv",index=False)
    repeats=verify_repeat(args.output,args.prior)
    info=dict(shots=SHOTS,positions=POSITIONS,cells=len(census),matched_final_cells=int(inventory.matched_final.sum()),
              complete_3_cells=int(inventory.complete_3.sum()),matched_rows=matched_rows,limited_rows=partial_rows,
              legacy_rows_verified=repeats,sha256={k:digest(p) for k,p in sources.items()},
              external_pack_sha256=digest(args.output/"episodes.npz"),
              selection="Latest recorded eligible clip for primary; nearest distinct 50% and 75% elapsed-time "
                        "targets with at least 20 support clips in their early half for secondary. Actual elapsed "
                        "positions stored per row. The order is fixed and none of the query labels is used for selection.")
    (args.output/"protocol.json").write_text(json.dumps(info,indent=2)+"\n")
    print(inventory.groupby("dataset").agg(available=("cell","size"),matched=("matched_final","sum"),
          complete_3=("complete_3","sum")).to_string(),flush=True)
    print(f"Matched {matched_rows} episodes, {partial_rows} supplemental lower-K rows, "
          f"{repeats} legacy inputs verified exactly.")


if __name__=="__main__":
    main()
