"""Search hyperparameters with development validation cells, then repeat selected fits.

Every loaded checkpoint starts from the same pretrained revision. Each physical
training endpoint is presented once per epoch. Its K cycles through the available
shot counts, so each three-epoch block covers the complete expanded episode pack.
"""

import argparse
import gc
import json
import shutil
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from battery_icl.one_query_head import ForecastEmbeddingHead
from run_one_query_adaptation import (
    Episodes, batches, cache_embeddings, checkpoint_state, evaluate, make_components,
    pack_digest, predict,
)


@dataclass(frozen=True)
class Candidate:
    id: str
    mode: str
    lr: float
    rank: int = 8


CANDIDATES = {
    "head": [Candidate("head_lr3e-4", "head", 3e-4), Candidate("head_lr1e-4", "head", 1e-4),
             Candidate("head_lr1e-3", "head", 1e-3)],
    "lora": [Candidate("lora_r8_lr2e-4", "lora", 2e-4), Candidate("lora_r8_lr6e-5", "lora", 6e-5),
             Candidate("lora_r16_lr2e-4", "lora", 2e-4, 16)],
    "full": [Candidate("full_lr1e-5", "full", 1e-5), Candidate("full_lr3e-6", "full", 3e-6)],
}


def publish_snapshot(pending, path):
    """Allow a Windows reader or sync client to release a recently written snapshot."""
    for attempt in range(8):
        try:
            pending.replace(path)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 7:
                raise
            time.sleep(min(0.05 * 2**attempt, 1.0))


def atomic_json(path, value):
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    publish_snapshot(pending, path)


def save_state(path, state):
    pending = path.with_suffix(".pt.tmp")
    torch.save(state, pending)
    publish_snapshot(pending, path)


class EndpointSchedule:
    """Rows for each unique training endpoint, with the same three K columns."""

    def __init__(self, episodes):
        train = np.flatnonzero(episodes.split == "train")
        frame = pd.DataFrame({"dataset": episodes.kind[train], "cell": episodes.cell[train],
                              "query": episodes.query[train], "shots": episodes.shots[train], "row": train})
        pivot = frame.pivot(index=["dataset", "cell", "query"], columns="shots", values="row").sort_index()
        if pivot.isna().any().any() or list(pivot.columns) != [1, 5, 10]:
            raise ValueError("Each training endpoint must have exactly one row at K=1,5,10")
        counts = pivot.groupby(level="dataset").size()
        if counts.nunique() != 1:
            raise ValueError(f"Training endpoints must be balanced across datasets: {counts}")
        self.rows = pivot.to_numpy(dtype=np.int64)
        self.epoch_size = len(self.rows)
        names = pivot.index.get_level_values("dataset").to_numpy()
        self.by_kind = [np.flatnonzero(names == name) for name in counts.index]
        self.counts = {str(k): int(v) for k, v in counts.items()}
        self.train = train

    def epoch(self, seed, number):
        # Randomize phase by endpoint within each dataset. Rotating this fixed phase
        # distributes K evenly and gives every endpoint all K once per three epochs.
        phase_rng = np.random.default_rng(seed)
        phases = np.empty(len(self.rows), dtype=np.int64)
        for indices in self.by_kind:
            phases[phase_rng.permutation(indices)] = np.arange(len(indices)) % 3
        selected = self.rows[np.arange(len(self.rows)), (phases + number - 1) % 3]
        shuffle = np.random.default_rng([seed, number])
        return shuffle.permutation(selected)


def restore_parameters(mode, model, head, state):
    if mode == "lora":
        expected = {n for n, p in model.named_parameters() if p.requires_grad}
        if expected != set(state):
            raise RuntimeError("Resume checkpoint has incompatible LoRA parameters")
        model.load_state_dict(state, strict=False)
    else:
        (head if mode == "head" else model).load_state_dict(state)


def validation_metrics(data, indices, predictions, *, equal_cell_weight=False):
    values = pd.DataFrame({"dataset": data.kind[indices], "shots": data.shots[indices],
                           "mae": np.abs(predictions - data.y[indices].cpu().numpy()) * 100})
    if equal_cell_weight:
        values["cell"] = data.cell[indices]
        values = values.groupby(["dataset", "cell", "shots"], as_index=False).mae.mean()
    by_kind_k = values.groupby(["dataset", "shots"]).mae.mean()
    result = {"validation_macro_mae_pp": float(by_kind_k.mean())}
    for k, value in by_kind_k.groupby(level="shots").mean().items():
        result[f"validation_k{k}_mae_pp"] = float(value)
    return result


def fit(args, data, schedule, val, candidate, seed, stop, head_encoder=None, cache=None,
        compact_attention=False, equal_validation_cell_weight=False, plateau_config=None):
    directory = args.output / "runs" / candidate.id / f"seed_{seed}"
    directory.mkdir(exist_ok=True, parents=True)
    metadata_file = directory / "fit.json"
    if metadata_file.exists():
        saved = json.loads(metadata_file.read_text())
        if saved["epochs_run"] >= stop and (directory / "best.pt").exists():
            return saved
    resume_file = directory / "checkpoints" / "resume.pt"
    resume_file.parent.mkdir(exist_ok=True)
    mode = candidate.mode
    torch.manual_seed(seed)
    if mode == "head":
        model = head_encoder
        head = ForecastEmbeddingHead(model.config.d_model).cuda()
    else:
        model, head = make_components(args.checkpoint, mode, candidate.rank)
        if compact_attention:
            from battery_icl.episode_attention import enable_episode_attention
            enable_episode_attention(model)
    learned = head if mode == "head" else model
    params = [p for p in learned.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=candidate.lr, weight_decay=0.01, fused=True)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **plateau_config)
                 if plateau_config is not None else None)
    history = []
    if resume_file.exists():
        saved = torch.load(resume_file, map_location="cpu", weights_only=True)
        restore_parameters(mode, model, head, saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(saved["scheduler"])
        history = saved["history"]
        del saved
    started = time.monotonic()
    warm_seconds = history[-1]["elapsed_s"] if history else 0
    best = min(history, key=lambda row: row["validation_macro_mae_pp"]) if history else None
    print(f"FIT {candidate.id} seed={seed} epochs={len(history)+1}..{stop}", flush=True)
    for number in range(len(history) + 1, stop + 1):
        torch.manual_seed(seed + 100000 * number)
        learned.train()
        running = torch.zeros((), device="cuda", dtype=torch.float64)
        for ix in batches(schedule.epoch(seed, number), args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode != "head"):
                estimates = predict(mode, model, head, data, ix, cache)
                loss = F.smooth_l1_loss(estimates.float() * 100, data.y[ix] * 100, beta=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            running += loss.detach().double() * len(ix)
        outputs = evaluate(mode, model, head, data, val, args.batch_size, cache)
        row = dict(epoch=number, training_huber_pp=float(running.item() / schedule.epoch_size),
                   **validation_metrics(data, val, outputs, equal_cell_weight=equal_validation_cell_weight),
                   elapsed_s=warm_seconds + time.monotonic() - started)
        if scheduler is not None:
            row["learning_rate"] = optimizer.param_groups[0]["lr"]
            scheduler.step(row["validation_macro_mae_pp"])
            row["next_learning_rate"] = optimizer.param_groups[0]["lr"]
        history.append(row)
        if best is None or row["validation_macro_mae_pp"] < best["validation_macro_mae_pp"]:
            best = row
            save_state(resume_file.parent / f'best_epoch_{number}.pt', checkpoint_state(mode, model, head))
        # An interrupted run replays at most two epochs from its own last snapshot.
        if number % 3 == 0 or number == stop:
            state = {"weights": checkpoint_state(mode, model, head),
                     "optimizer": optimizer.state_dict(), "history": history}
            if scheduler is not None:
                state["scheduler"] = scheduler.state_dict()
            save_state(resume_file, state)
            del state
        pending_csv = directory / "curve.csv.tmp"
        pd.DataFrame(history).to_csv(pending_csv, index=False)
        publish_snapshot(pending_csv, directory / "curve.csv")
        print(f"{candidate.id} seed={seed} epoch={number} loss={row['training_huber_pp']:.3f} "
              f"val={row['validation_macro_mae_pp']:.3f} best={best['epoch']} "
              f"elapsed={row['elapsed_s']:.0f}s", flush=True)
    pending_best = directory / "best.pt.tmp"
    shutil.copyfile(resume_file.parent / f"best_epoch_{best['epoch']}.pt", pending_best)
    publish_snapshot(pending_best, directory / "best.pt")
    summary = dict(config=asdict(candidate), mode=mode, seed=seed, dir=directory.relative_to(args.output).as_posix(),
                   learning_rate=candidate.lr, rank=candidate.rank if mode == "lora" else None,
                   best_epoch=best["epoch"], best_validation_mae_pp=best["validation_macro_mae_pp"],
                   epochs_run=len(history), epochs_budget=args.epochs, screen_epochs=args.screen_epochs,
                   batch_size=args.batch_size, beta_pp=1., trainable=sum(p.numel() for p in params),
                   training_endpoints_per_epoch=schedule.epoch_size, training_pack_episodes=len(schedule.train),
                   training_endpoints_by_kind=schedule.counts, validation_episodes=len(val),
                   validation_cells=len(set(zip(data.kind[val], data.cell[val]))),
                   optimizer="AdamW, weight decay 0.01, max gradient norm 1",
                   checkpoint=str(args.checkpoint.resolve()), episode_pack_sha256=args.digest,
                   gpu=torch.cuda.get_device_name(), elapsed_s=history[-1]["elapsed_s"], torch_version=torch.__version__)
    if scheduler is not None:
        summary["lr_scheduler"] = {"name": "ReduceLROnPlateau", **plateau_config}
    atomic_json(metadata_file, summary)
    return summary


def prune_resume(folder):
    # Only remove this run's scratch checkpoints after its selected best.pt is durable.
    if not (folder / "best.pt").is_file():
        raise RuntimeError(f"Missing completed checkpoint in {folder}")
    for path in (folder / "checkpoints").glob("*.pt"):
        if path.name == "resume.pt" or path.stem.startswith("best_epoch_"):
            path.unlink()


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the stability experiment")
    if len(set(args.seeds)) != len(args.seeds) or args.screen_epochs > args.epochs or min(
            args.screen_epochs, args.epochs, args.batch_size) < 1:
        raise ValueError("Check training budgets, seeds and batch size")
    args.output.mkdir(exist_ok=True, parents=True)
    args.digest = pack_digest(args.episodes)
    plan = dict(checkpoint=str(args.checkpoint.resolve()), episodes=str(args.episodes.resolve()),
                episode_pack_sha256=args.digest, seeds=args.seeds, screen_epochs=args.screen_epochs,
                epochs=args.epochs, batch_size=args.batch_size, candidates={m: [asdict(c) for c in cs]
                for m, cs in CANDIDATES.items()}, schedule="one balanced rotating K per physical endpoint per epoch",
                criterion="smallest validation MAE in the screen; equal dataset and K weights; ties use listed order",
                torch_version=str(torch.__version__), chronos_version=version("chronos-forecasting"))
    plan_file = args.output / "plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
        raise ValueError("A different experiment already owns this output directory")
    atomic_json(plan_file, plan)
    selection_file = args.output / "selection.json"
    if selection_file.exists():
        previous = json.loads(selection_file.read_text())
        if previous.get("complete"):
            print(f"All runs are complete in {args.output}", flush=True)
            return
    data = Episodes(args.episodes)
    schedule = EndpointSchedule(data)
    val = np.flatnonzero(data.split == "validation")
    if not len(val) or set(zip(data.kind[val], data.cell[val])).intersection(
            set(zip(data.kind[schedule.train], data.cell[schedule.train]))):
        raise ValueError("Training and validation must use separate nonempty cell sets")
    selection = dict(plan, complete=False, modes={})
    atomic_json(selection_file, selection)
    for mode, candidates in CANDIDATES.items():
        cache = head_encoder = None
        if mode == "head":
            head_encoder, _ = make_components(args.checkpoint, "frozen", 8)
            cache = cache_embeddings(head_encoder, data, np.concatenate([schedule.train, val]), args.batch_size)
        screening = []
        lock = args.output / f"{mode}_screen.json"
        if lock.exists():
            screening = json.loads(lock.read_text())["screening"]
        else:
            for candidate in candidates:
                result = fit(args, data, schedule, val, candidate, args.seeds[0], args.screen_epochs,
                             head_encoder, cache)
                screening.append({k: result[k] for k in ("config","best_epoch","best_validation_mae_pp","dir")})
            atomic_json(lock, dict(screening=screening))
        winner = min(screening, key=lambda summary: summary["best_validation_mae_pp"])
        candidate = Candidate(**winner["config"])
        for row in screening:
            if row["config"]["id"] != candidate.id:
                prune_resume(args.output / row["dir"])
        runs = []
        for seed in args.seeds:
            result = fit(args, data, schedule, val, candidate, seed, args.epochs, head_encoder, cache)
            runs.append({k: result[k] for k in ("seed", "dir", "best_epoch", "best_validation_mae_pp","epochs_run")})
            prune_resume(args.output / result["dir"])
        selection["modes"][mode] = dict(config=winner["config"], screening=screening, runs=runs)
        atomic_json(selection_file, selection)
        del head_encoder, cache
        gc.collect()
        torch.cuda.empty_cache()
    selection["complete"] = True
    atomic_json(selection_file, selection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/one_query_stability"))
    parser.add_argument("--screen-epochs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=90)
    parser.add_argument("--seeds", type=int, nargs="+", default=[282, 283, 284])
    run(parser.parse_args())


if __name__ == "__main__":
    main()
