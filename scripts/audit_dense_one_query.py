"""Measure support-label availability at the end of every selected dense query."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat, whosmat

from audit_five_seed_subset_timing import (
    cmu_diagnostics, kit_diagnostics, lyon_diagnostics, tum_diagnostics, xjtu_diagnostics,
)
from battery_icl.datasets import nasa, stanford_lg, stanford_nca
from battery_icl.datasets.common import discharged_ah
from battery_icl.paths import RAW_DIR, PROCESSED_DIR, REPO_ROOT, RESULTS_DIR
from expand_one_query_archives import digest


def nasa_references(path):
    steps = np.atleast_1d(loadmat(path, squeeze_me=True, struct_as_record=False)["data"].step)
    refs = []
    for step in steps:
        if step.comment == "reference discharge" and nasa._reached_cutoff(step):
            t = np.atleast_1d(step.time).astype(float)
            i = -np.atleast_1d(step.current).astype(float)
            refs.append((t[0], discharged_ah(t, i), t[-1]))
    return refs


def nca_references(raw, cell, capacities):
    # A sample after both diagnostic cycles gives a conservative availability bound.
    path = raw / f"raw_data_{cell}.csv"
    data = pd.read_csv(path, usecols=["Cyc#", "Test (Sec)"], engine="pyarrow")
    starts = data.groupby("Cyc#")["Test (Sec)"].first().sort_index()
    caps = capacities.loc[cell, stanford_nca.CAPACITY_COLUMN].dropna()
    refs = []
    for cycle, cap in caps.items():
        cycle = int(cycle)
        if cycle in starts.index:
            i = starts.index.searchsorted(cycle + 1, side="right")
            end = starts.iloc[i] if i < len(starts) else data["Test (Sec)"].max()
            refs.append((starts.loc[cycle], cap, end))
    return refs


def lg_references(raw, cell):
    # Preserve the reconstructed clock of stanford_lg.load_cell; current samples
    # are unnecessary when deriving only a campaign's boundary time.
    caps = stanford_lg._diagnostic_capacities(raw, cell)
    refs, clock = [], 0.0
    last = None
    for n, p in sorted(stanford_lg._campaign_files(raw, cell).items()):
        names = {name.split("_full_vec")[0]: name for name, _, _ in whosmat(p) if "_full_vec" in name}
        mat = loadmat(p, squeeze_me=True, variable_names=[names["t"], names["V"]])
        ts = mat[names["t"]][mat[names["V"]] > 0]
        if n in caps:
            refs.append((clock, caps[n], clock))
        grid_length = int(np.ceil(ts[-1] - ts[0]))
        clock += grid_length - 1 + stanford_lg.GAP_BETWEEN_CAMPAIGNS_S
        if n + 1 in caps:
            last = (clock, caps[n + 1], clock)
    if last and refs and last[0] > refs[-1][0]:
        refs.append(last)
    return refs


def count_group(kind, cell, role, k, final, interpolated, peak):
    flagged = interpolated | peak
    return dict(dataset=kind, cell=cell, split=role, shots=k, targets=len(final),
                interpolation=int(interpolated.sum()), peak=int(peak.sum()), flagged=int(flagged.sum()),
                final_queries=int(final.sum()), final_flagged=int(flagged[final].sum()))


def audit(args):
    from pyarrow import set_cpu_count
    set_cpu_count(2)
    inventory = pd.read_csv(args.packs / "cells.csv")
    manifest = json.loads((args.packs / "manifest.json").read_text())
    if digest(args.packs / "cells.csv") != manifest["cells_sha256"]:
        raise ValueError("The cell and query inventory differs from the manifest")
    kit = kit_diagnostics(args.kit_tar, inventory.loc[inventory.dataset == "kit", "cell"])
    lyon = lyon_diagnostics([REPO_ROOT.parent / "output/original_training_xshot_inputs/lyon/provenance.json",
                            *sorted(args.processed.rglob("lyon*provenance.json"))])
    raw = args.raw
    nasa_files = nasa._cell_files(raw / "nasa")
    stanford_caps = pd.read_pickle(raw / "stanford_nca/diagnostic_capacities.pkl")
    rwth = pd.read_csv(args.processed / "five_seed_sources/rwth/references.csv")
    readers = {"cmu": lambda c: cmu_diagnostics(raw, c), "kit": kit.__getitem__, "lyon": lyon.__getitem__,
               "tum": lambda c: tum_diagnostics(args.tum_raw, c), "xjtu": lambda c: xjtu_diagnostics(raw, c),
               "nasa": lambda c: nasa_references(nasa_files[c]),
               "stanford_nca": lambda c: nca_references(raw / "stanford_nca", c, stanford_caps),
               "stanford_lg": lambda c: lg_references(raw / "stanford_lg", c),
               "rwth": lambda c: rwth.loc[rwth.cell == c, ["time_s", "capacity_ah", "end_s"]].to_numpy()}
    packs = {}
    for name, meta in manifest["packs"].items():
        path = args.packs / f"{name}.npz"
        if digest(path) != meta["sha256"]:
            raise ValueError(f"Episode pack {name} changed")
        with np.load(path, allow_pickle=False) as a:
            packs[name] = {k: a[k] for k in ("dataset", "cell", "split", "query_index", "query_time_s", "target",
                                             "support_indices", "support_health", "shots", "is_final")}
    masks = {name: np.zeros(len(p["shots"]), dtype=np.int8) for name, p in packs.items()}
    counted = []
    for kind, group in inventory.groupby("dataset"):
        meta = manifest["sources"][kind]
        if digest(Path(meta["path"])) != meta["sha256"]:
            raise ValueError(f"Clip source differs for {kind}")
        with np.load(meta["path"], allow_pickle=False) as clip:
            t, health, cells = (clip[k] for k in ("time_s", "health", "cell"))
        for cell_row in group.itertuples():
            cell, name, split = cell_row.cell, cell_row.pack, cell_row.split
            p = packs[name]
            rows = np.flatnonzero((p["dataset"] == kind) & (p["cell"] == cell))
            query = p["query_index"][rows]
            if len(rows) != cell_row.selected_queries * len(str(cell_row.shots).split(",")):
                raise ValueError(f"Missing packed rows for {kind}/{cell}")
            refs = np.unique(np.asarray(readers[kind](cell), dtype=float), axis=0)
            tr, cap, available = refs.T
            if np.any(np.diff(tr) <= 0) or not np.isfinite(refs).all() or len(tr) < 2:
                raise ValueError(f"Invalid diagnostic series in {kind}/{cell}")
            idx = np.flatnonzero(cells == cell)
            predicted_labels = np.interp(t[idx], tr, cap / cap.max(), left=np.nan, right=np.nan)
            np.testing.assert_allclose(predicted_labels, health[idx], rtol=0, atol=3e-6)
            np.testing.assert_array_equal(p["target"][rows], health[query])
            np.testing.assert_array_equal(p["query_time_s"][rows], t[query])
            peak_time = available[cap == cap.max()].min()
            for k in np.unique(p["shots"][rows]):
                sub = rows[p["shots"][rows] == k]
                support = p["support_indices"][sub, :k]
                s = t[support]
                np.testing.assert_array_equal(health[support], p["support_health"][sub, :k])
                end = p["query_time_s"][sub] + 900
                if not np.all(cells[support] == cell) or not np.all(s < p["query_time_s"][sub, None]):
                    raise ValueError(f"Nonhistorical support or foreign cell in {kind}/{cell}")
                interpolation = np.any(available[np.searchsorted(tr, s)] > end[:, None], axis=1)
                peak = peak_time > end
                masks[name][sub] = 1 + interpolation.astype(np.int8) + 2 * peak.astype(np.int8)
                role = "external_limited" if name == "external_limited" else split
                counted.append(count_group(kind, cell, role, int(k), p["is_final"][sub], interpolation, peak))
        print(f"Audited {kind}: {len(group)} cells", flush=True)
    if any(np.any(values == 0) for values in masks.values()):
        raise ValueError("Some episodes were not audited")
    frame = pd.DataFrame(counted)
    measures = ["targets", "interpolation", "peak", "flagged", "final_queries", "final_flagged"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    maskfile = args.output.with_name("label_timing_flags.npz")
    np.savez_compressed(maskfile, **{k: v-1 for k,v in masks.items()})
    report = dict(definition="Count an episode if a support's right-hand interpolation diagnostic is available after the query clip ends (midpoint + 900 s), or the earliest first attainment of the cell's global peak reference capacity occurs after the query ends. Hidden query labels used solely for scoring are excluded. NCA uses the first sample after the two diagnostic cycles as a conservative availability bound; Stanford LG uses reconstructed campaign boundaries.",
                  mask_codes="Per input pack in archived row order: 0 clear, 1 interpolation, 2 peak, 3 both.",
                  mask_sha256=digest(maskfile), packs_sha256={k:v["sha256"] for k,v in manifest["packs"].items()},
                  by_split_k=frame.groupby(["split", "shots"], as_index=False)[measures].sum().to_dict("records"),
                  by_dataset_k=frame.groupby(["dataset", "split", "shots"], as_index=False)[measures].sum().to_dict("records"))
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(report["by_split_k"]).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--packs", type=Path, default=PROCESSED_DIR / "one_query_all_splits_75pct")
    parser.add_argument("--kit-tar", type=Path, required=True)
    parser.add_argument("--tum-raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "one_query_all_splits_75pct_100ep/label_timing_audit.json")
    audit(parser.parse_args())
