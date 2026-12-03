"""Evaluate the A/B/C/D context interventions with ten fixed LoRA fits on matched K=20 queries."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from battery_icl.episode_attention import enable_episode_attention
from battery_icl.one_query_model import native_median, pack_episodes
from battery_icl.paths import PROCESSED_DIR, RESULTS_DIR
from run_one_query_adaptation import Episodes, load_selected, make_components, pack_digest
from run_one_query_stability import atomic_json, publish_snapshot
from score_all_splits_75pct import cohort_frame, roles_from_pack
from score_five_seed_shots import SEEDS, open_selection
from score_lora_ranks import BASE, read_json, save_lock


RANKS = (24, 2)
SHOTS = 20
DRAW_SEEDS = (74021, 91367, 137119)
COHORTS = ("familiar", "external")
META = ["cohort", "dataset", "cell", "query_index", "true_soh", "timing_clear"]


def draw_orders(size, seed, cohort_index):
    """Independent uniform row permutations, with uniform conditional derangements for D."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, cohort_index]))
    original = np.broadcast_to(np.arange(SHOTS - 1), (size, SHOTS - 1))
    paired = rng.permuted(original, axis=1)
    broken = np.empty_like(paired)
    remaining = np.arange(size)
    while len(remaining):
        trial = rng.permuted(original[:len(remaining)], axis=1)
        accepted = np.all(trial != original[0], axis=1)
        good = remaining[accepted]
        broken[good] = np.take_along_axis(paired[good], trial[accepted], axis=1)
        remaining = remaining[~accepted]
    anchor = np.full((size, 1), SHOTS - 1)
    return np.column_stack((paired, anchor)), np.column_stack((broken, anchor))


def univariate(model, health):
    """Each row is one independent health-only series with one unknown future target."""
    out = model(context=health, group_ids=torch.arange(len(health), device=health.device),
                future_covariates=health.new_full((len(health), 1), torch.nan), num_output_patches=1)
    return out.quantile_preds[:, model.chronos_config.quantiles.index(0.5), 0]


def forecast(model, past, health, query, label_order=None, feature_order=None):
    if label_order is not None:
        health = health.gather(1, label_order)
        past = past.gather(1, feature_order[..., None].expand_as(past))
    return native_median(model, pack_episodes(past, health, query, device=health.device))


def predict_condition(model, data, condition, draw, batch_size):
    past, health, query = data["inputs"]
    n = len(health)
    values = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_size):
        ix = slice(start, start + batch_size)
        if condition == "B":
            pred = univariate(model, health[ix])
        else:
            paired, broken = data["orders"][draw]
            feature_order = paired if condition == "C" else broken
            pred = forecast(model, past[ix], health[ix], query[ix], paired[ix], feature_order[ix])
        values[ix] = pred.float().cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError(f"Nonfinite predictions for condition {condition}")
    return values


def prepare_cohort(cohort, pack, archive, flags, roles, out, census):
    data = Episodes(pack)
    full = cohort_frame(pack, cohort, data, roles)
    ix = np.flatnonzero(data.shots == SHOTS)
    frame = full.iloc[ix].reset_index(drop=True)
    if len(ix) != census["queries"] or frame[["dataset", "cell"]].drop_duplicates().shape[0] != census["cells"]:
        raise ValueError(f"Wrong K=20 cohort size for {cohort}")
    if flags.shape != (len(full),):
        raise ValueError("Timing flags do not match the full pack")
    with np.load(pack, allow_pickle=False) as raw:
        indices = raw["support_indices"][ix]
        if not (np.all(np.diff(indices, axis=1) > 0) and np.all(indices[:, -1] < frame.query_index.to_numpy())):
            raise ValueError("The latest support is not a distinct earlier clip")
    source = pd.read_parquet(archive, filters=[("shots", "=", SHOTS)]).reset_index(drop=True)
    if not frame.equals(source[frame.columns]):
        raise ValueError(f"Archived keys, timestamp, target or final-query flag differ on {cohort}")
    past, health, query = data.past[ix], data.health[ix], data.future[ix]
    if not all(torch.isfinite(t).all() for t in (past, health, query)):
        raise ValueError("Missing input in a complete K=20 episode")
    np.testing.assert_array_equal(health[:, -1].cpu().numpy(), source.control__last_label)
    np.testing.assert_allclose(health.mean(1).cpu().numpy(), source.control__support_mean, atol=2e-7, rtol=0)
    frame["timing_clear"] = flags[ix] == 0
    frame = frame[META].copy()
    for rank in RANKS:
        for seed in SEEDS:
            frame[f"r{rank}_A_{seed}_0"] = source[f"{rank}__lora__{seed}"]
    path = out / f"{cohort}.parquet"
    allowed = {f"r{r}_{c}_{s}_{d}" for r in RANKS for s in SEEDS for c in "BCD"
               for d in (range(len(DRAW_SEEDS)) if c in "CD" else (0,))}
    if path.exists():
        cached = pd.read_parquet(path)
        if not cached[frame.columns].equals(frame) or set(cached) - set(frame) - allowed:
            raise ValueError(f"Incompatible cached predictions: {path}")
        frame = cached
    if not np.isfinite(frame.drop(columns=META).to_numpy()).all():
        raise ValueError(f"Invalid archived or cached prediction in {cohort}")
    orders = [tuple(torch.as_tensor(o, device="cuda") for o in draw_orders(len(ix), seed, COHORTS.index(cohort)))
              for seed in DRAW_SEEDS]
    return dict(frame=frame, inputs=(past, health, query), orders=orders, path=path)


def check_predictions(model, solo_model, data, rank, seed):
    past, health, query = data["inputs"]
    indices = np.unique(np.linspace(0, len(health) - 1, 16, dtype=int))
    predictions = forecast(model, past[indices], health[indices], query[indices]).float().cpu().numpy()
    archive = data["frame"][f"r{rank}_A_{seed}_0"].to_numpy()[indices]
    np.testing.assert_allclose(predictions, archive, atol=2e-5, rtol=0)
    sample = health[indices[:4]]
    singles = torch.cat([univariate(solo_model, row[None]) for row in sample])
    torch.testing.assert_close(univariate(solo_model, sample), singles, atol=2e-6, rtol=1e-6)
    return float(np.max(np.abs(predictions - archive)))


@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a CUDA GPU")
    torch.set_num_threads(2)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    fit = args.fit_root / BASE
    archive = args.fit_root / f"{BASE}_rank2_comparison"
    manifest = read_json(archive / "test_manifest.json")
    if not manifest["complete"] or manifest["seeds"] != list(SEEDS) or args.batch_size != manifest["batch_size"]:
        raise ValueError("Expected the completed five-seed comparison at the original batch size")
    train = args.pack_dir / "episodes.npz"
    train_hash = pack_digest(train)
    mask_file = fit / "label_timing_flags.npz"
    if train_hash != manifest["training_pack"] or pack_digest(mask_file) != manifest["timing_mask_sha256"]:
        raise ValueError("The 75% split or timing flags have changed")
    checkpoint = Path(read_json(fit / "plan.json")["checkpoint"])
    weights, weight_hashes = {}, {}
    for rank in RANKS:
        folder = args.fit_root / f"{BASE}_lora_r{rank}"
        for _, seed, actual_rank, weight in open_selection(folder, train_hash, ["lora"], SEEDS, checkpoint,
                                                          expected_modes=("lora",)):
            key = f"r{rank}_seed{seed}"
            digest = pack_digest(weight)
            if actual_rank != rank or digest != manifest["weights"][key]:
                raise ValueError(f"Checkpoint mismatch for {key}")
            weights[rank, seed] = weight
            weight_hashes[key] = digest
    packs = {c: args.pack_dir / f"{c}.npz" for c in COHORTS}
    archives = {c: archive / f"test_predictions_{c}.parquet" for c in COHORTS}
    hashes = {c: pack_digest(p) for c, p in packs.items()}
    if any(hashes[c] != manifest["test_packs"][c] for c in COHORTS):
        raise ValueError("Test episode packs have changed")
    protocol = dict(ranks=list(RANKS), seeds=list(SEEDS), shots=SHOTS, draws=list(DRAW_SEEDS),
                    cohorts={c:manifest["cohorts"][c] for c in COHORTS},
                    definitions={"A":"Original chronological pairs and query features",
                                 "B":"Chronological SoH history alone in native univariate mode",
                                 "C":"Permute 19 older whole pairs independently per query",
                                 "D":"Same label permutation as C, derange older feature vectors relative to C"},
                    latest_pair_fixed=True, query_features_fixed_for=["A","C","D"],
                    shuffle_generator="NumPy PCG64 seeded by [draw seed, cohort index (familiar=0, external=1)] in pack K20 row order",
                    checkpoint=str(checkpoint), base_weights_sha256=pack_digest(checkpoint / "model.safetensors"),
                    model_config_sha256=pack_digest(checkpoint / "config.json"), weights=weight_hashes,
                    archive_manifest_sha256=pack_digest(archive / "test_manifest.json"), training_pack=train_hash,
                    test_packs=hashes, timing_mask_sha256=manifest["timing_mask_sha256"],
                    archived_predictions_sha256={c:pack_digest(p) for c,p in archives.items()},
                    batch_size=args.batch_size, gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                    numpy_version=np.__version__, script_sha256=pack_digest(Path(__file__)))
    save_lock(out / "protocol.json", protocol)
    roles = roles_from_pack(train)
    with np.load(mask_file, allow_pickle=False) as masks:
        data = {c:prepare_cohort(c, packs[c], archives[c], masks[c], roles, out, manifest["cohorts"][c])
                for c in COHORTS}
    smoke = {}
    for rank in RANKS:
        model, _ = make_components(checkpoint, "lora", rank)
        solo, _ = make_components(checkpoint, "lora", rank)
        enable_episode_attention(model)
        model.eval()
        solo.eval()
        for seed in SEEDS:
            load_selected("lora", model, None, weights[rank, seed])
            load_selected("lora", solo, None, weights[rank, seed])
            for cohort in COHORTS:
                values = data[cohort]
                smoke[f"r{rank}_{seed}_{cohort}"] = check_predictions(model, solo, values, rank, seed)
                frame = values["frame"]
                conditions = [("B", 0), *[(c, d) for d in range(len(DRAW_SEEDS)) for c in "CD"]]
                for condition, draw in conditions:
                    name = f"r{rank}_{condition}_{seed}_{draw}"
                    if name in frame:
                        continue
                    frame[name] = predict_condition(solo if condition == "B" else model, values,
                                                    condition, draw, args.batch_size)
                    temp = values["path"].with_suffix(".parquet.tmp")
                    frame.to_parquet(temp, index=False, compression="snappy")
                    publish_snapshot(temp, values["path"])
                    print(f"{cohort}: {name} complete ({len(frame):,} queries)", flush=True)
        del model, solo
        torch.cuda.empty_cache()
    completed = dict(complete=True, protocol_sha256=pack_digest(out / "protocol.json"),
                     predictions_sha256={c:pack_digest(v["path"]) for c,v in data.items()},
                     max_original_discrepancy_by_model_cohort=smoke)
    atomic_json(out / "inference_complete.json", completed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-dir", type=Path, default=PROCESSED_DIR / "one_query_all_splits_75pct")
    parser.add_argument("--fit-root", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "one_query_context_controls_75pct")
    parser.add_argument("--batch-size", type=int, default=256)
    run(parser.parse_args())
