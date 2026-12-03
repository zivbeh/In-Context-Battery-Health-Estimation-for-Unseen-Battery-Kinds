"""Fit the previously chosen Chronos-2 adaptations on broader data across five seeds."""

import argparse
import gc
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from battery_icl.episode_attention import enable_episode_attention
from battery_icl.paths import PROCESSED_DIR, RESULTS_DIR
from run_one_query_adaptation import Episodes, cache_embeddings, make_components, pack_digest
from run_one_query_stability import Candidate, atomic_json, fit, prune_resume


SHOTS = (1, 2, 5, 10, 20)
SEEDS = (282, 283, 284, 285, 286)


class BalancedFiveShotSchedule:
    """Visit every kind equally while covering each distinct endpoint's five K variants."""

    def __init__(self, data, quota):
        train = np.flatnonzero(data.split == "train")
        frame = pd.DataFrame(dict(dataset=data.kind[train], cell=data.cell[train],
                                  query=data.query[train], shots=data.shots[train], row=train))
        pivot = frame.pivot(index=["dataset", "cell", "query"], columns="shots", values="row").sort_index()
        if tuple(pivot.columns) != SHOTS:
            raise ValueError(f"The five-shot experiment requires columns {SHOTS}")
        incomplete = pivot[pivot.isna().any(axis=1)]
        self.incomplete = {str(k): int(n) for k, n in incomplete.groupby(level="dataset").size().items()}
        complete = pivot.dropna()
        self.counts = {str(k): int(n) for k, n in complete.groupby(level="dataset").size().items()}
        if len(self.counts) != 5 or min(self.counts.values()) <= 0:
            raise ValueError("Expected complete training endpoints from five datasets")
        self.rows = complete.to_numpy(dtype=np.int64)
        self.train = self.rows.ravel()
        self.quota = min(quota, min(self.counts.values()))
        self.epoch_size = self.quota * len(self.counts)
        names = complete.index.get_level_values("dataset").to_numpy()
        self.by_kind = {name: np.flatnonzero(names == name) for name in self.counts}
        self._orders = {}

    def epoch(self, seed, number):
        if seed not in self._orders:
            rng = np.random.default_rng(seed)
            self._orders[seed] = [rng.permutation(ix) for ix in self.by_kind.values()]
        rows = []
        steps = (number - 1) * self.quota + np.arange(self.quota)
        for order in self._orders[seed]:
            visits, position = np.divmod(steps, len(order))
            # A shuffled endpoint order fixes the initial phase. On every return to an
            # endpoint its K advances one position; each complete cycle visits all five.
            shots_column = (position + visits) % len(SHOTS)
            rows.append(self.rows[order[position], shots_column])
        return np.random.default_rng([seed, number]).permutation(np.concatenate(rows))

    def validate(self, data, epochs, min_shot_conditions=len(SHOTS)):
        hits = np.zeros(len(data.shots), dtype=np.int16)
        for epoch in range(1, epochs + 1):
            rows = self.epoch(SEEDS[0], epoch)
            _, counts = np.unique(data.kind[rows], return_counts=True)
            if not np.all(counts == self.quota) or len(np.unique(rows)) != self.epoch_size:
                raise ValueError("Repeated training rows within an epoch or unequal dataset weights")
            hits[rows] += 1
        visits = hits[self.rows]
        distinct = np.count_nonzero(visits, axis=1)
        if distinct.min() < min_shot_conditions or (visits.max(axis=1) - visits.min(axis=1)).max() > 1:
            raise ValueError(f"Each endpoint must see at least {min_shot_conditions} distinct, evenly rotated shot conditions")
        self.targets_by_shot_coverage = {str(k): int(np.count_nonzero(distinct == k)) for k in np.unique(distinct)}
        return {str(k): int(np.count_nonzero(visits == k)) for k in np.unique(visits)}


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(2)
    prior = json.loads(args.prior_selection.read_text())
    modes = ("lora",) if args.lora_plateau or args.lora_rank is not None else ("head", "lora", "full")
    methods = [Candidate(**prior["modes"][m]["config"]) for m in modes]
    if args.lora_rank is not None:
        if args.lora_rank < 1:
            raise ValueError("LoRA rank must be positive")
        base = methods[0]
        rate_tag = base.id.split("_lr")[-1]
        methods = [replace(base, rank=args.lora_rank, id=f"lora_r{args.lora_rank}_lr{rate_tag}")]
    plateau_config = (dict(mode="min", factor=0.5, patience=10, threshold=0.02,
                           threshold_mode="abs", min_lr=2e-5) if args.lora_plateau else None)
    if not prior["complete"]:
        raise ValueError("Prior hyperparameter selection is incomplete")
    data = Episodes(args.episodes)
    schedule = BalancedFiveShotSchedule(data, args.quota)
    coverage = schedule.validate(data, args.epochs, args.min_shot_conditions)
    val = np.flatnonzero(data.split == "validation")
    validation_cells = set(zip(data.kind[val], data.cell[val]))
    training_cells = set(zip(data.kind[schedule.train], data.cell[schedule.train]))
    if not validation_cells or validation_cells & training_cells:
        raise ValueError("Training and validation cells overlap or no validation rows")
    validation_frame = pd.DataFrame(dict(kind=data.kind[val], cell=data.cell[val],
                                         query=data.query[val], k=data.shots[val]))
    sets = validation_frame.groupby(["kind", "cell", "query"]).k.agg(lambda x: tuple(sorted(x)))
    if any(kset != SHOTS for kset in sets):
        raise ValueError("All validation endpoints must share the five support conditions")
    args.digest = pack_digest(args.episodes)
    args.screen_epochs = 0
    args.output.mkdir(parents=True, exist_ok=True)
    plan = dict(episode_pack_sha256=args.digest, checkpoint=str(args.checkpoint.resolve()),
                prior_selection_sha256=pack_digest(args.prior_selection), methods=[m.id for m in methods],
                configs={m.mode: asdict(m) for m in methods},
                shots=SHOTS, seeds=SEEDS, epochs=args.epochs, batch_size=args.batch_size,
                per_kind_per_epoch=schedule.quota, training_endpoints=schedule.counts,
                incomplete_endpoints_excluded=schedule.incomplete, episode_visit_counts=coverage,
                selection="Lowest validation MAE averaged equally across datasets and the five shot counts",
                schedule="Shuffled cyclic queue per kind, rotate K each visit, all complete endpoints see every K",
                attention="Compact independent 13-row battery groups using native layer weights")
    if args.min_shot_conditions != len(SHOTS):
        plan.update(min_shot_conditions=args.min_shot_conditions,
                    targets_by_shot_coverage=schedule.targets_by_shot_coverage,
                    schedule="Shuffled cyclic queue per kind; rotate K each visit within the fixed epoch budget")
    if args.equal_validation_cell_weight:
        plan["selection"] = ("Lowest validation MAE, averaging queries within cell, then cells within dataset, "
                             "then represented datasets and five shot counts equally")
    if plateau_config is not None:
        plan["lr_scheduler"] = {"name": "ReduceLROnPlateau", "metric": "validation_macro_mae_pp",
                                **plateau_config}
    # JSON converts tuples to lists on serialization. Normalize before checking a resumed plan.
    plan = json.loads(json.dumps(plan))
    p = args.output / "plan.json"
    if p.exists() and json.loads(p.read_text()) != plan:
        raise ValueError("Existing output belongs to a different plan")
    atomic_json(p, plan)
    output = args.output / "selection.json"
    selected = json.loads(output.read_text()) if output.exists() else dict(plan, modes={}, complete=False)
    if selected.get("complete"):
        print("All selected fits are already complete", flush=True)
        return
    for method in methods:
        mode = method.mode
        if mode in selected["modes"]:
            continue
        encoder = cache = None
        if mode == "head":
            encoder, _ = make_components(args.checkpoint, "frozen", 8)
            enable_episode_attention(encoder)
            cache = cache_embeddings(encoder, data, np.concatenate([schedule.train, val]), args.batch_size)
        runs = []
        for seed in SEEDS:
            result = fit(args, data, schedule, val, method, seed, args.epochs, encoder, cache,
                         compact_attention=True, equal_validation_cell_weight=args.equal_validation_cell_weight,
                         plateau_config=plateau_config)
            runs.append({key: result[key] for key in ("seed", "dir", "best_epoch", "best_validation_mae_pp",
                                                       "epochs_run")})
            prune_resume(args.output / result["dir"])
        selected["modes"][mode] = dict(config=asdict(method), runs=runs)
        atomic_json(output, selected)
        del encoder, cache
        gc.collect()
        torch.cuda.empty_cache()
    selected["complete"] = True
    atomic_json(output, selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, default=PROCESSED_DIR / "one_query_five_seed" / "episodes.npz")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prior-selection", type=Path, default=RESULTS_DIR / "one_query_stability" / "selection.json")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "one_query_five_seed")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--quota", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=90)
    parser.add_argument("--lora-plateau", action="store_true",
                        help="Fit LoRA alone and halve its learning rate on validation plateaus")
    parser.add_argument("--lora-rank", type=int,
                        help="Fit LoRA alone at the given rank using the selected LoRA learning rate")
    parser.add_argument("--equal-validation-cell-weight", action="store_true",
                        help="Give cells equal weight within each dataset when validating many queries per cell")
    parser.add_argument("--min-shot-conditions", type=int, choices=range(1, len(SHOTS) + 1), default=len(SHOTS),
                        help="Minimum distinct K values each target must see by the end of training")
    run(parser.parse_args())
