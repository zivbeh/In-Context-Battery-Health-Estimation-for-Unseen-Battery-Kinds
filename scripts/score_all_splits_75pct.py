"""Evaluate two validation-selected training runs on identical within-cell query grids."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from battery_icl.episode_attention import enable_episode_attention
from battery_icl.paths import PROCESSED_DIR, RESULTS_DIR
from run_one_query_adaptation import Episodes, cache_embeddings, evaluate, load_selected, make_components, pack_digest
from run_one_query_stability import atomic_json, publish_snapshot
from score_five_seed_shots import KS, MODES, SEEDS, open_selection


CELL = ["cohort", "dataset", "cell"]
QUERY = [*CELL, "query_index"]
COHORTS = {"familiar": ("familiar.npz", "seen_test"), "external": ("external.npz", "new_kind_test"),
           "external_limited": ("external_limited.npz", "new_kind_test")}
CONTROL = ("frozen", "last_label", "support_mean")
ARMS = ("current", "reference")


def lock_lora(fit, runs):
    """Lock the support count from validation before opening any test inputs."""
    scores = []
    for mode, _, _, path in runs:
        if mode == "lora":
            curve = pd.read_csv(path.parent / "curve.csv")
            best = curve.loc[curve.validation_macro_mae_pp.idxmin()]
            scores.append([best[f"validation_k{k}_mae_pp"] for k in KS])
    means = np.mean(scores, axis=0)
    if len(scores) != len(SEEDS) or not np.isfinite(means).all():
        raise ValueError(f"Missing validation scores for {fit}")
    rule = {"criterion": "Lowest mean per-K validation MAE over five seeds at the retained epochs; ties use smaller K",
            "selected_k": int(KS[means.argmin()]), "validation_mae_pp": dict(zip(map(str, KS), means.tolist())),
            "selection_sha256": pack_digest(fit / "selection.json")}
    lock = fit / "validation_lora_k.json"
    if lock.exists():
        if json.loads(lock.read_text()) != rule:
            raise ValueError(f"Saved validation K differs from fit curves in {fit}")
    else:
        atomic_json(lock, rule)
    return rule


def roles_from_pack(pack):
    with np.load(pack, allow_pickle=False) as arrays:
        roles = pd.DataFrame({c: arrays[c] for c in ["dataset", "cell", "split"]}).drop_duplicates()
    roles = roles[roles.split.isin(["train", "validation"])]
    if roles.duplicated(["dataset", "cell"]).any() or set(roles.split) != {"train", "validation"}:
        raise ValueError(f"Invalid training and validation cell roles in {pack}")
    return roles.set_index(["dataset", "cell"]).split.sort_index()


def cohort_frame(pack, cohort, data, development_cells):
    if set(data.split) != {COHORTS[cohort][1]}:
        raise ValueError(f"Unexpected split in {pack}")
    with np.load(pack, allow_pickle=False) as arrays:
        frame = pd.DataFrame({"cohort": cohort, "dataset": data.kind, "cell": data.cell, "shots": data.shots,
                              "query_index": data.query, "query_time_s": arrays["query_time_s"],
                              "is_final": arrays["is_final"], "true_soh": data.y.cpu().numpy()})
    held = set(zip(frame.dataset, frame.cell))
    development_kinds = set(development_cells.index.get_level_values("dataset"))
    if held.intersection(development_cells.index) or (cohort.startswith("external") and
                                                     set(frame.dataset).intersection(development_kinds)):
        raise ValueError(f"Test cohort overlaps model development: {cohort}")
    if frame.duplicated([*QUERY, "shots"]).any():
        raise ValueError(f"Duplicate query per support count in {pack}")
    group = frame.groupby(QUERY, sort=False)
    if not (group.true_soh.nunique().eq(1).all() and group.query_time_s.nunique().eq(1).all()
            and group.is_final.nunique().eq(1).all()):
        raise ValueError(f"Shot variants use different targets in {pack}")
    if not group.shots.size().groupby(level=CELL).nunique().eq(1).all():
        raise ValueError(f"Support-count grid changes across a cell in {pack}")
    if cohort != "external_limited" and (set(frame.shots) != set(KS) or not group.shots.size().eq(len(KS)).all()):
        raise ValueError(f"Matched cohort has incomplete shot grid: {pack}")
    if not frame[frame.is_final].groupby(CELL).query_index.nunique().reindex(
            frame.groupby(CELL).size().index).eq(1).all():
        raise ValueError(f"Missing or duplicate final query for {pack}")
    return frame


def prediction_columns(arm, mode):
    if arm == "control":
        return [f"control__{mode}"]
    return [f"{arm}__{mode}__{s}" for s in SEEDS]


def score_cohort(pack, output, cohort, models, checkpoint, batch_size, development_cells):
    data = Episodes(pack)
    frame = cohort_frame(pack, cohort, data, development_cells)
    frame["control__last_label"] = data.health[:, -1].cpu().numpy()
    frame["control__support_mean"] = data.health.nanmean(dim=1).cpu().numpy()
    indices = np.arange(len(frame))
    output_path = output / f"test_predictions_{cohort}.parquet"
    last_method = None
    model = head = None
    cache = None
    # Atomically persist each completed model column. On interruption, the immutable
    # plan, episode keys and observed labels bind earlier predictions to this run.
    if output_path.is_file():
        saved = pd.read_parquet(output_path)
        if not saved[frame.columns].equals(frame):
            raise ValueError(f"Test inputs differ from prior predictions in {output_path}")
        frame = saved
    for arm, mode, seed, rank, weight in models:
        column = f"control__{mode}" if arm == "control" else f"{arm}__{mode}__{seed}"
        if column in frame:
            if not np.isfinite(frame[column]).all():
                raise ValueError(f"Nonfinite retained predictions for {column}")
            continue
        if last_method != (mode, rank):
            cache = None
            del model, head
            model, head = make_components(checkpoint, mode, rank)
            enable_episode_attention(model)
            last_method = (mode, rank)
            if mode == "head":
                cache = cache_embeddings(model, data, indices, batch_size)
        if weight is not None:
            load_selected(mode, model, head, weight)
        frame[column] = evaluate(mode, model, head, data, indices, batch_size, cache)
        tmp = output_path.with_suffix(".parquet.tmp")
        frame.to_parquet(tmp, index=False, compression="snappy")
        publish_snapshot(tmp, output_path)
        print(f"{cohort}: {column} scored {len(frame):,} episodes", flush=True)
    return frame


def verify_reference_finals(frame, reference_fit):
    """Repeat the archived external final predictions, originally scored with dense attention."""
    keys = ["dataset", "cell", "query_index", "shots"]
    finals = frame.loc[frame.is_final].set_index(keys).sort_index()
    prior = pd.read_csv(reference_fit / "test_predictions.csv")
    prior = prior.loc[(prior.cohort == "external") & (prior.position == 100)]
    differences = {}
    for method in ("frozen", *MODES):
        arm = "control" if method == "frozen" else "reference"
        subset = prior.loc[prior.method == method]
        prior_predictions = subset.pivot(index=keys, columns="seed", values="prediction").sort_index()
        if not finals.index.equals(prior_predictions.index):
            raise ValueError("The historical external final queries differ from the expanded query grid")
        old_truth = subset.groupby(keys).true_soh.first().reindex(finals.index)
        np.testing.assert_allclose(old_truth, finals.true_soh, rtol=0, atol=1e-7)
        arr = finals[prediction_columns(arm, method)].to_numpy()
        change = float(np.max(abs(arr - prior_predictions.to_numpy())) * 100)
        if change > 0.01:
            raise ValueError(f"Reference {method} repeat differs by {change:.5f} SoH points")
        differences[method] = change
    return differences


def summarize(frame, final_only=False, *, arm_methods=None):
    if final_only:
        frame = frame[frame.is_final]
    group_cols = [*CELL, "shots"]
    cell_detail, by_seed, scores = [], [], []
    if arm_methods is None:
        arm_methods = [("control", CONTROL), *((arm, MODES) for arm in ARMS)]
    for arm, methods in arm_methods:
        for method in methods:
            cols = prediction_columns(arm, method)
            forecasts = frame[cols].to_numpy(dtype=float)
            truth = frame.true_soh.to_numpy(dtype=float)
            if not np.isfinite(forecasts).all():
                raise ValueError(f"Nonfinite {arm}/{method} predictions")
            error = frame[group_cols].copy()
            seed_ids = [0] if arm == "control" else SEEDS
            seed_keys = [f"seed_{s}" for s in seed_ids]
            error[seed_keys] = abs(forecasts - truth[:, None]) * 100
            error["ensemble_mae_pp"] = abs(forecasts.mean(axis=1) - truth) * 100
            metric_keys = [*seed_keys, "ensemble_mae_pp"]
            groups = error.groupby(group_cols, observed=True, sort=True)
            cells = groups[metric_keys].mean().join(groups.size().rename("queries")).reset_index()
            cell_detail.append(cells[[*group_cols, "queries", "ensemble_mae_pp"]].assign(arm=arm,method=method))
            grouped = cells.groupby(["cohort","dataset","shots"], sort=True)
            datasets = grouped[metric_keys].mean().join(grouped.queries.sum()).join(grouped.size().rename("cells")).reset_index()
            grouped = datasets.groupby(["cohort","shots"], sort=True)
            macro = grouped[metric_keys].mean().join(grouped[["cells","queries"]].sum()).reset_index()
            macro["dataset"] = "equal_dataset_mean"
            both = pd.concat([datasets,macro],ignore_index=True).assign(arm=arm,method=method)
            info = ["arm","cohort","dataset","method","shots","cells","queries"]
            long = both.melt(id_vars=info,value_vars=seed_keys,var_name="seed",value_name="mae_pp")
            long["seed"] = long.seed.str.removeprefix("seed_").astype(int)
            by_seed.append(long)
            both["seed_mean_mae_pp"] = both[seed_keys].mean(axis=1)
            both["seed_sd_mae_pp"] = both[seed_keys].std(axis=1,ddof=1)
            scores.append(both[[*info,"ensemble_mae_pp","seed_mean_mae_pp","seed_sd_mae_pp"]])
    return tuple(pd.concat(items,ignore_index=True) for items in (cell_detail,by_seed,scores))


def paired_intervals(cells, locks, *, methods=MODES, current_arm="current", reference_arm="reference"):
    # Cells, not clips, are independent resampling units. One joint draw across K
    # preserves each physical cell's correlated queries and both models' predictions.
    rng = np.random.default_rng(28275)
    out = []
    fixed = [(m,k,k,"fixed_k") for m in methods for k in KS]
    contrasts = [*fixed, ("lora",locks[current_arm]["selected_k"],locks[reference_arm]["selected_k"],"validation_selected")]
    for cohort, cohort_cells in cells[cells.cohort.isin(["external","familiar"])].groupby("cohort"):
        estimates, boot = [], []
        for _, subset in cohort_cells.groupby("dataset"):
            wide = subset.pivot(index="cell",columns=["arm","method","shots"],values="ensemble_mae_pp")
            current = np.column_stack([wide[current_arm,m,k] for m,k,_,_ in contrasts])
            reference = np.column_stack([wide[reference_arm,m,k] for m,_,k,_ in contrasts])
            if not (np.isfinite(current).all() and np.isfinite(reference).all()):
                raise ValueError("Missing a paired cell in the matched interval")
            delta = current-reference
            draws = rng.integers(len(wide),size=(5000,len(wide)))
            boot.append(delta[draws].mean(axis=1))
            estimates.append(np.stack([current.mean(axis=0),reference.mean(axis=0)]))
        current,reference = np.mean(estimates,axis=0)
        lower,upper = np.quantile(np.mean(boot,axis=0),[.025,.975],axis=0)
        for i,(mode,k,rk,contrast) in enumerate(contrasts):
            out.append(dict(cohort=cohort,method=mode,shots=k,reference_shots=rk,
                            current_mae_pp=current[i],reference_mae_pp=reference[i],delta_pp=current[i]-reference[i],
                            lower_95_pp=lower[i],upper_95_pp=upper[i],contrast=contrast))
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-dir",type=Path,default=PROCESSED_DIR/"one_query_all_splits_75pct")
    parser.add_argument("--fit",type=Path,default=RESULTS_DIR/"one_query_all_splits_75pct_100ep")
    parser.add_argument("--reference-fit",type=Path,default=RESULTS_DIR/"one_query_five_seed_50pct_100ep")
    parser.add_argument("--reference-pack",type=Path,default=PROCESSED_DIR/"one_query_five_seed_50pct"/"episodes.npz")
    parser.add_argument("--batch-size",type=int,default=256)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.batch_size < 1:
        raise RuntimeError("Scoring requires CUDA and a positive batch size.")
    torch.set_num_threads(2)
    checkpoint = Path(json.loads((args.fit/"plan.json").read_text())["checkpoint"])
    packs = {"current":args.pack_dir/"episodes.npz","reference":args.reference_pack}
    roles = {arm:roles_from_pack(pack) for arm,pack in packs.items()}
    if not roles["current"].equals(roles["reference"]):
        raise ValueError("The fit arms do not share identical training and validation cells")
    training_hashes = {arm:pack_digest(pack) for arm,pack in packs.items()}
    locks,runs,weights = {},{},{}
    for arm,root in zip(ARMS,(args.fit,args.reference_fit),strict=True):
        runs[arm] = open_selection(root,training_hashes[arm],MODES,SEEDS,checkpoint)
        locks[arm] = lock_lora(root,runs[arm])
        weights[arm] = {f"{m}_{seed}":pack_digest(path) for m,seed,_,path in runs[arm]}
    models = [("control","frozen",0,8,None)]
    models += [(arm,m,s,r,p) for method in MODES for arm in ARMS for m,s,r,p in runs[arm] if m==method]
    hashes = {cohort:pack_digest(args.pack_dir/filename) for cohort,(filename,_) in COHORTS.items()}
    audit = json.loads((args.fit / "label_timing_audit.json").read_text())
    if (any(audit["packs_sha256"][key] != digest for key, digest in hashes.items()) or
            audit["mask_sha256"] != pack_digest(args.fit / "label_timing_flags.npz")):
        raise ValueError("Label-timing flags do not match the current test packs")
    plan = dict(training_packs=training_hashes,test_packs=hashes,weights=weights,validation_lora=locks,
                batch_size=args.batch_size,gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,
                precision="same as native pretrained model; no evaluation autocast",attention="compact native weights",
                seeds=SEEDS,shots=KS)
    plan = json.loads(json.dumps(plan))
    out = args.fit
    planfile = out/"test_plan.json"
    if planfile.is_file() and json.loads(planfile.read_text()) != plan:
        raise ValueError("Test plan differs from the existing prediction output")
    atomic_json(planfile,plan)
    pieces = [[],[],[]]
    finals, timing_clear = [], []
    census = {}
    reference_repeat = {}
    test_cells = set()
    for cohort,(file,_) in COHORTS.items():
        frame = score_cohort(args.pack_dir/file,out,cohort,models,checkpoint,args.batch_size,roles["current"])
        if cohort == "external":
            reference_repeat = verify_reference_finals(frame, args.reference_fit)
        held = set(zip(frame.dataset,frame.cell))
        if test_cells & held:
            raise ValueError("The same physical cell appears in two held-out cohorts")
        test_cells.update(held)
        for parts,data in zip(pieces,summarize(frame),strict=True):
            parts.append(data)
        finals.append(summarize(frame,final_only=True)[2])
        with np.load(args.fit / "label_timing_flags.npz", allow_pickle=False) as flags:
            mask = flags[cohort]
        if mask.shape != (len(frame),) or not np.isin(mask, [0, 1, 2, 3]).all():
            raise ValueError(f"Unexpected label-timing flag shape or codes for {cohort}")
        if (mask == 0).any():
            timing_clear.append(summarize(frame.loc[mask == 0])[2])
        census[cohort] = dict(cells=len(held),queries=len(frame.drop_duplicates(QUERY)),episodes=len(frame))
        del frame
    cells,seeds,scores = (pd.concat(parts,ignore_index=True) for parts in pieces)
    intervals = paired_intervals(cells,locks)
    tables = {"test_cells":cells,"test_by_seed":seeds,"test_scores":scores,"matched_intervals":intervals,
              "final_query_scores":pd.concat(finals,ignore_index=True),
              "timing_clear_scores":pd.concat(timing_clear,ignore_index=True)}
    for name,data in tables.items():
        path = out/f"{name}.csv"
        tmp = path.with_suffix(".tmp")
        data.to_csv(tmp,index=False)
        publish_snapshot(tmp, path)
    atomic_json(out/"test_manifest.json",dict(**plan,cohorts=census,complete=True,primary="all selected eligible queries",
                reference_final_max_abs_repeat_diff_pp=reference_repeat,
                timing_mask_sha256=audit["mask_sha256"],
                weighting="Average seeds before absolute error for ensemble, then queries within cells, cells within datasets, datasets equally.",
                bootstrap="5000 matched draws of cells within dataset, seed 28275"))
    print(scores.query("dataset=='equal_dataset_mean' and cohort=='external' and shots in (10,20)").to_string(index=False),flush=True)


if __name__ == "__main__":
    main()
