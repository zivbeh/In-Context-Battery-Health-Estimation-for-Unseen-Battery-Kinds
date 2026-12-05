"""Fit matched K=20 same-cell and donor-cell Chronos-2 models, then score locked weights.

Run prepare_cross_cell_one_query.py first. Only development packs are opened before
all ten validation selections have been locked. Predictions are SoH fractions.
"""

import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from battery_icl.episode_attention import enable_episode_attention
from battery_icl.paths import PROCESSED_DIR, RESULTS_DIR
from expand_one_query_archives import digest as sha
from run_one_query_adaptation import Episodes, evaluate, load_selected, make_components
from run_one_query_stability import Candidate, atomic_json, fit, prune_resume, publish_snapshot
from score_lora_ranks import read_json, save_lock


KEYS = ["dataset", "cell", "query_index"]
SEEDS = (282, 283, 284, 285, 286)
ARMS = ("cross", "same")
K = 20
RANK = 24
PROTOCOL = "matched-k20-v1"


class FixedEpisodes(Episodes):
    """Load K20 rows only, optionally aligning a unique target set to another pack."""

    def __init__(self, path, wanted=None, cross=False):
        with np.load(path, allow_pickle=False) as raw:
            rows = np.flatnonzero(raw["shots"] == K)
            columns = [*KEYS, "query_time_s", "split", "target"]
            if cross:
                columns += ["donor_cell", "donor_draw", "target_fold"]
            frame = pd.DataFrame({key: raw[key][rows] for key in columns})
            if wanted is not None:
                index = pd.MultiIndex.from_frame(frame[KEYS])
                take = index.get_indexer(pd.MultiIndex.from_frame(wanted[KEYS]))
                if not index.is_unique or min(take) < 0:
                    raise ValueError(f"Missing or duplicated same-cell K20 target in {path}")
                frame = frame.iloc[take].reset_index(drop=True)
                for column in [*KEYS, "target", "query_time_s", "split"]:
                    if not np.array_equal(wanted[column].to_numpy(), frame[column].to_numpy()):
                        raise ValueError(f"Unmatched {column} in {path}")
                rows = rows[take]
            if cross and (frame.cell == frame.donor_cell).any():
                raise ValueError(f"A target is its own donor in {path}")
            features = torch.as_tensor(raw["features"][rows], dtype=torch.float32, device="cuda")
            self.health = torch.as_tensor(raw["support_health"][rows], dtype=torch.float32, device="cuda")
        self.past = features[:, :K]
        self.future = features[:, K]
        if features.shape[1:] != (K + 1, 12) or self.health.shape != (len(rows), K):
            raise ValueError(f"Invalid K20 input shapes in {path}")
        self.frame = frame
        self.y = torch.as_tensor(frame.target.to_numpy(copy=True), dtype=torch.float32, device="cuda")
        if not all(torch.isfinite(t).all() for t in (self.y, features, self.health)):
            raise ValueError(f"Nonfinite K20 inputs in {path}")
        self.kind = frame.dataset.to_numpy()
        self.cell = frame.cell.to_numpy()
        self.query = frame.query_index.to_numpy()
        self.split = frame.split.to_numpy()
        self.shots = np.full(len(rows), K)


class FixedSchedule:
    """Match the original shuffled cyclic endpoint queue while keeping K fixed."""

    def __init__(self, data, quota):
        self.train = np.flatnonzero(data.split == "train")
        frame = data.frame.iloc[self.train].sort_values(KEYS)
        self.groups = [part.index.to_numpy() for _, part in frame.groupby("dataset", sort=True)]
        self.counts = {k: int(n) for k, n in frame.groupby("dataset").size().items()}
        self.quota = quota
        self.epoch_size = quota * len(self.groups)
        self.orders = {}
        if len(self.groups) != 5 or min(self.counts.values()) < quota:
            raise ValueError("Expected five eligible datasets with enough distinct endpoints")

    def epoch(self, seed, number):
        if seed not in self.orders:
            rng = np.random.default_rng(seed)
            self.orders[seed] = [rng.permutation(rows) for rows in self.groups]
        positions = (number - 1) * self.quota + np.arange(self.quota)
        rows = np.concatenate([order[positions % len(order)] for order in self.orders[seed]])
        return np.random.default_rng([seed, number]).permutation(rows)


def run_fits(args):
    cross_path = args.cross_dir / "episodes.npz"
    source_path = args.same_dir / "episodes.npz"
    prior = read_json(args.prior_plan)
    arms = {"cross": FixedEpisodes(cross_path, cross=True)}
    cross = arms["cross"]
    frame = cross.frame
    if set(frame.split) != {"train", "validation"} or frame.duplicated(KEYS).any():
        raise ValueError("Development requires one paired row per training/validation target")
    train = frame.loc[frame.split == "train"]
    validation = frame.loc[frame.split == "validation"]
    valid_cells = set(zip(validation.dataset, validation.cell))
    training_cells = set(zip(train.dataset, train.cell)) | set(zip(train.dataset, train.donor_cell))
    if valid_cells & training_cells or valid_cells & set(zip(validation.dataset, validation.donor_cell)):
        raise ValueError("A validation cell entered development supports or training targets")
    arms["same"] = FixedEpisodes(source_path, frame)
    if not torch.equal(cross.future, arms["same"].future):
        raise ValueError("The two arms received different query covariates")
    schedule = FixedSchedule(cross, prior["per_kind_per_epoch"])
    if schedule.counts != prior["training_endpoints"]:
        raise ValueError("Development targets differ from the archived 75% experiment")
    val = validation.index.to_numpy()
    args.digest = sha(cross_path)
    train_hash = sha(source_path)
    if train_hash != prior["episode_pack_sha256"]:
        raise ValueError("Archived development pack differs from rank 24 training")
    weights = sorted(args.checkpoint.glob("*.safetensors"))
    if not weights:
        raise ValueError("Pretrained snapshot must contain safetensors weights")
    streams = {}
    for seed in SEEDS:
        digest = hashlib.sha256()
        for epoch in range(1, args.epochs + 1):
            rows = schedule.epoch(seed, epoch)
            if len(np.unique(rows)) != 1200 or not np.all(np.unique(cross.kind[rows], return_counts=True)[1] == 240):
                raise ValueError("Unbalanced epoch or duplicate endpoint")
            digest.update(rows.astype("<i8").tobytes())
        streams[str(seed)] = digest.hexdigest()
    plan = dict(protocol=PROTOCOL, cross_train_pack=args.digest, training_pack=train_hash,
                prior_plan_sha256=sha(args.prior_plan), pretrained_sha256={p.name: sha(p) for p in
                [args.checkpoint / "config.json", *weights]}, checkpoint_revision=args.checkpoint.name,
                shots=K, rank=RANK, alpha=2*RANK, modules=["q", "v"], lr=2e-4, epochs=args.epochs,
                seeds=list(SEEDS), batch_size=args.batch_size, per_kind_per_epoch=schedule.quota,
                training_endpoints=schedule.counts, validation_targets=len(val),
                validation_cells=len(valid_cells), order_sha256=streams, arms=list(ARMS),
                optimizer="fused AdamW; weight decay 0.01; gradient norm 1; constant rate",
                objective="smooth L1 in SoH points, beta=1", selection="earliest minimum validation MAE: queries within cells, cells within datasets, equal datasets",
                torch_version=str(torch.__version__), chronos_version=version("chronos-forecasting"),
                peft_version=version("peft"))
    save_lock(args.output / "fit_plan.json", plan)
    curves, choices = [], []
    for arm, data in arms.items():
        candidate = Candidate(f"{arm}_lora_r24", "lora", 2e-4, RANK)
        for seed in SEEDS:
            # The shared cohort/row-order lock binds both arms. This field names
            # the actual physical input pack for each fit.
            args.digest = plan["cross_train_pack" if arm == "cross" else "training_pack"]
            result = fit(args, data, schedule, val, candidate, seed, args.epochs,
                         compact_attention=True, equal_validation_cell_weight=True)
            directory = args.output / result["dir"]
            curve = pd.read_csv(directory / "curve.csv")
            selected = curve.loc[curve.validation_macro_mae_pp.idxmin()]
            if (list(curve.epoch) != list(range(1, args.epochs + 1)) or result["seed"] != seed
                    or result["episode_pack_sha256"] != args.digest or selected.epoch != result["best_epoch"]
                    or not np.isfinite(curve.to_numpy()).all() or not np.isclose(
                        selected.validation_macro_mae_pp, result["best_validation_mae_pp"])):
                raise ValueError(f"Invalid validation checkpoint or curve in {directory}")
            curves.append(curve.assign(arm=arm, seed=seed))
            choice = dict(arm=arm, seed=seed, best_epoch=result["best_epoch"],
                          best_validation_mae_pp=result["best_validation_mae_pp"], dir=result["dir"],
                          weights_sha256=sha(directory / "best.pt"))
            save_lock(directory / "retained.json", choice)
            choices.append(choice)
            prune_resume(directory)
    pd.concat(curves, ignore_index=True).to_csv(args.output / "training_history.csv", index=False)
    pd.DataFrame(choices).to_csv(args.output / "validation_checkpoints.csv", index=False)
    save_lock(args.output / "selection.json", dict(complete=True, fit_plan_sha256=sha(args.output / "fit_plan.json"),
              runs=choices, seeds=list(SEEDS), training_history_sha256=sha(args.output / "training_history.csv")))
    return plan, choices


def score_cohort(args, cohort, choices):
    cross = FixedEpisodes(args.cross_dir / f"{cohort}.npz", cross=True)
    meta = cross.frame
    keys = [*KEYS, "donor_draw"]
    if meta.duplicated(keys).any() or meta.duplicated([*KEYS, "donor_cell"]).any():
        raise ValueError("Duplicate donor draws or donors for a target")
    unique = meta.drop_duplicates(KEYS)
    unique_ix = pd.MultiIndex.from_frame(unique[KEYS])
    repeat = unique_ix.get_indexer(pd.MultiIndex.from_frame(meta[KEYS]))
    same = FixedEpisodes(args.same_dir / f"{cohort}.npz", unique)
    if not torch.equal(cross.future, same.future[repeat]) or not torch.equal(cross.y, same.y[repeat]):
        raise ValueError(f"Query values differ between arms in {cohort}")
    frame = meta.drop(columns="split").rename(columns={"target": "true_soh"}).copy()
    frame.insert(0, "cohort", cohort)
    frame["donor_mean"] = cross.health.cpu().numpy().mean(axis=1)
    frame["donor_last"] = cross.health[:, -1].cpu().numpy()
    out = args.output / f"{cohort}.parquet"
    receipt = args.output / f"{cohort}_progress.json"
    # A receipt authenticates completed columns. If interrupted between the
    # parquet and receipt writes, re-score the cohort from locked weights.
    if out.exists() and receipt.exists() and sha(out) == read_json(receipt)["sha256"]:
        prior = pd.read_parquet(out)
        pd.testing.assert_frame_equal(prior[frame.columns], frame)
        frame = prior
    model, _ = make_components(args.checkpoint, "lora", RANK)
    enable_episode_attention(model)
    for choice in choices:
        arm = choice["arm"]
        column = f"{arm}_{choice['seed']}"
        weight = args.output / choice["dir"] / "best.pt"
        if sha(weight) != choice["weights_sha256"]:
            raise ValueError(f"Selected weights changed at {weight}")
        if column in frame:
            if not np.isfinite(frame[column]).all():
                raise ValueError(f"Nonfinite prior predictions in {column}")
            continue
        data = cross if arm == "cross" else same
        load_selected("lora", model, None, weight)
        prediction = evaluate("lora", model, None, data, np.arange(len(data.shots)), args.score_batch_size)
        frame[column] = prediction if arm == "cross" else prediction[repeat]
        pending = out.with_suffix(".parquet.tmp")
        frame.to_parquet(pending, index=False)
        publish_snapshot(pending, out)
        atomic_json(receipt, dict(sha256=sha(out), completed=[c for c in frame if c.startswith(("cross_", "same_"))]))
        print(f"SCORED {cohort} {column}: {len(prediction)} CUDA inputs", flush=True)
    return sha(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross-dir", type=Path, default=PROCESSED_DIR / "one_query_cross_cell_75pct")
    parser.add_argument("--same-dir", type=Path, default=PROCESSED_DIR / "one_query_all_splits_75pct")
    parser.add_argument("--prior-plan", type=Path, default=RESULTS_DIR / "one_query_all_splits_75pct_100ep_lora_r24" / "plan.json")
    parser.add_argument("--checkpoint", type=Path, help="Local copy of the original pretrained Chronos-2 revision")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "one_query_cross_cell_75pct")
    parser.add_argument("--score-batch-size", type=int, default=256)
    args = parser.parse_args()
    prior = read_json(args.prior_plan)
    if (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or args.score_batch_size < 1):
        raise RuntimeError("Training requires BF16-capable CUDA and a positive score batch size")
    args.checkpoint = args.checkpoint or Path(prior["checkpoint"])
    args.epochs, args.batch_size, args.screen_epochs = 100, 90, 0
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    plan, choices = run_fits(args)
    torch.cuda.empty_cache()
    cohorts = ("familiar", "external")
    score_plan = dict(training_pack=plan["training_pack"], cross_train_pack=plan["cross_train_pack"],
                      selection_sha256=sha(args.output / "selection.json"), seeds=list(SEEDS),
                      score_batch_size=args.score_batch_size, precision="float32", gpu=torch.cuda.get_device_name(),
                      test_packs={c: sha(args.cross_dir / f"{c}.npz") for c in cohorts},
                      same_test_packs={c: sha(args.same_dir / f"{c}.npz") for c in cohorts})
    save_lock(args.output / "score_plan.json", score_plan)
    predictions = {c: score_cohort(args, c, choices) for c in cohorts}
    save_lock(args.output / "inference_complete.json", dict(complete=True, **score_plan, predictions_sha256=predictions))


if __name__ == "__main__":
    main()
