"""Fit and score Chronos-2 on a prepared set of balanced same-cell episodes.

Run prepare_one_query.py first. Fit uses training and validation cells only.
Score loads all selected checkpoints before producing the held-out comparisons.
"""

import argparse
import gc
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from battery_icl.one_query_head import ForecastEmbeddingHead
from battery_icl.one_query_model import (
    forecast_embedding, make_native_model, native_median, pack_episodes,
)


MODES = ("head", "lora", "full")
RATES = {"head": 3e-4, "lora": 2e-4, "full": 1e-5}


class Episodes:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.shots = data["shots"].astype(int)
            self.split = data["split"]
            self.kind = data["dataset"]
            self.cell = data["cell"]
            self.query = data["query_index"]
            self.y = torch.as_tensor(data["target"], device="cuda", dtype=torch.float32)
            feats = data["features"]
            labels = data["support_health"]
            count, max_k = labels.shape
            past = np.full((count, max_k, feats.shape[-1]), np.nan, dtype=np.float32)
            health = np.full((count, max_k), np.nan, dtype=np.float32)
            for k in np.unique(self.shots):
                mask = self.shots == k
                past[mask, -k:] = feats[mask, :k]
                health[mask, -k:] = labels[mask, :k]
            self.past = torch.as_tensor(past, device="cuda")
            self.health = torch.as_tensor(health, device="cuda")
            self.future = torch.as_tensor(feats[np.arange(count), self.shots], device="cuda")
        assert torch.isfinite(self.y).all() and torch.isfinite(self.future).all()

    def batch(self, ids):
        return pack_episodes(self.past[ids], self.health[ids], self.future[ids])


def batches(ids, size):
    for start in range(0, len(ids), size):
        yield ids[start:start + size]


def make_components(checkpoint, mode, rank):
    model = make_native_model(str(checkpoint), mode if mode in ("full", "lora") else "frozen",
                              rank=rank)
    head = ForecastEmbeddingHead(model.config.d_model).cuda() if mode == "head" else None
    return model, head


@torch.no_grad()
def cache_embeddings(model, episodes, ids, batch_size):
    # Precompute only on the training/validation subset. State is small enough for GPU RAM.
    model.eval()
    cache = (torch.empty((len(episodes.shots), model.config.d_model), device="cuda"),
             torch.empty_like(episodes.y), torch.empty_like(episodes.y))
    for ix in batches(ids, batch_size):
        values = forecast_embedding(model, episodes.batch(ix))
        for dest, values_i in zip(cache, values, strict=True):
            dest[ix] = values_i
    return cache


def predict(mode, model, head, data, ix, cached=None):
    if mode == "head":
        values = ([a[ix] for a in cached] if cached is not None
                  else forecast_embedding(model, data.batch(ix)))
        return head(*values)
    return native_median(model, data.batch(ix))


@torch.no_grad()
def evaluate(mode, model, head, data, ids, batch_size, cached=None):
    model.eval()
    if head is not None:
        head.eval()
    values = [predict(mode, model, head, data, ix, cached).float().cpu().numpy()
              for ix in batches(ids, batch_size)]
    out = np.concatenate(values)
    if not np.isfinite(out).all():
        raise FloatingPointError(f"Nonfinite {mode} evaluation prediction")
    return out


def checkpoint_state(mode, model, head):
    if mode == "head":
        return head.state_dict()
    if mode == "lora":
        return {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}
    return model.state_dict()


def load_selected(mode, model, head, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if mode == "lora":
        expected = {n for n, p in model.named_parameters() if p.requires_grad}
        if set(state) != expected:
            raise ValueError("Saved LoRA weights do not match model adapters")
        model.load_state_dict(state, strict=False)
    else:
        (head if mode == "head" else model).load_state_dict(state)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def pack_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_one(args, data, mode):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model, head = make_components(args.checkpoint, mode, args.rank)
    learned = head if mode == "head" else model
    params = [p for p in learned.parameters() if p.requires_grad]
    num_params = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(params, lr=RATES[mode], weight_decay=0.01, fused=True)
    train = np.flatnonzero(data.split == "train")
    val = np.flatnonzero(data.split == "validation")
    table = pd.crosstab(data.kind[train], data.shots[train])
    if table.shape[0] != 5 or np.unique(table.values).size != 1 or not len(val):
        raise ValueError(f"Expected equal training counts across all five datasets and K:\n{table}")
    cached = None
    if mode == "head":
        cached = cache_embeddings(model, data, np.concatenate([train, val]), args.batch_size)
    y_val = data.y[val].cpu().numpy()
    history = []
    best, best_epoch = float("inf"), -1
    path = args.output / "checkpoints" / f"{mode}.pt"
    start = time.monotonic()
    print(f"FIT {mode} train={len(train)} val={len(val)} trainable={num_params:,}", flush=True)
    for epoch in range(1, args.epochs + 1):
        learned.train()
        losses = []
        for ix in batches(rng.permutation(train), args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode != "head"):
                pred = predict(mode, model, head, data, ix, cached)
                # Optimize errors in SoH points; linear tails limit the influence of outliers.
                loss = F.smooth_l1_loss(pred.float() * 100, data.y[ix] * 100, beta=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append((loss.item(), len(ix)))
        val_pred = evaluate(mode, model, head, data, val, args.batch_size, cached)
        metrics = pd.DataFrame({"kind": data.kind[val], "k": data.shots[val],
                                "error": abs(val_pred - y_val) * 100})
        val_mae = float(metrics.groupby(["kind", "k"]).error.mean().mean())
        batch_loss, batch_counts = zip(*losses)
        history.append(dict(epoch=epoch, training_huber_pp=np.average(batch_loss, weights=batch_counts),
                            validation_macro_mae_pp=val_mae, elapsed_s=time.monotonic()-start))
        pd.DataFrame(history).to_csv(args.output / f"{mode}_curve.csv", index=False)
        if val_mae < best:
            best, best_epoch = val_mae, epoch
            partial = path.with_suffix(".tmp")
            torch.save(checkpoint_state(mode, model, head), partial)
            partial.replace(path)
        print(f"{mode} epoch={epoch} val_mae={val_mae:.3f} best={best_epoch} "
              f"elapsed={time.monotonic()-start:.0f}s", flush=True)
        if epoch - best_epoch >= args.patience:
            break
    write_json(args.output / f"{mode}_fit.json", dict(mode=mode, trainable=num_params,
               best_epoch=best_epoch, best_validation_mae_pp=best, learning_rate=RATES[mode],
               rank=args.rank if mode == "lora" else None, epochs_run=len(history),
               train_episodes=len(train), validation_episodes=len(val),
               training_episodes_per_dataset_per_k=int(table.iloc[0, 0]), seed=args.seed,
               batch_size=args.batch_size, max_epochs=args.epochs, patience=args.patience,
               validation_datasets=sorted(set(map(str, data.kind[val]))),
               optimizer="AdamW, weight decay 0.01, gradient norm capped at 1",
               loss="Smooth L1 on SoH percentage points, beta=1",
               checkpoint=str(args.checkpoint.resolve()), episode_pack_sha256=pack_digest(args.episodes),
               gpu=torch.cuda.get_device_name(), chronos_version=version("chronos-forecasting"),
               torch_version=torch.__version__, peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30))


def score(args, data, results_dir=None):
    if results_dir is None:
        results_dir = args.output
    digest = pack_digest(args.episodes)
    for mode in MODES:
        manifest = args.output / f"{mode}_fit.json"
        if not manifest.is_file():
            raise ValueError(f"Fit {mode} before unsealing the test split")
        fitted = json.loads(manifest.read_text(encoding="utf-8"))
        if fitted["episode_pack_sha256"] != digest or fitted["checkpoint"] != str(args.checkpoint.resolve()):
            raise ValueError(f"{mode} used a different episode pack or pretrained checkpoint")
        if mode == "lora" and fitted["rank"] != args.rank:
            raise ValueError("LoRA rank differs from the fitted model")
    ids = np.flatnonzero(np.isin(data.split, ["seen_test", "new_kind_test"]))
    out = pd.DataFrame(dict(split=data.split[ids], dataset=data.kind[ids], cell=data.cell[ids],
                            shots=data.shots[ids], query_index=data.query[ids],
                            true_soh=data.y[ids].cpu().numpy(),
                            last_label=data.health[ids, -1].cpu().numpy(),
                            support_mean=data.health[ids].nanmean(dim=1).cpu().numpy()))
    for mode in ("frozen", *MODES):
        model, head = make_components(args.checkpoint, mode, args.rank)
        if mode != "frozen":
            load_selected(mode, model, head, args.output / "checkpoints" / f"{mode}.pt")
        out[mode] = evaluate(mode, model, head, data, ids, args.batch_size)
        del model, head
        gc.collect()
        torch.cuda.empty_cache()
    if out.duplicated(["split", "dataset", "cell", "shots"]).any():
        raise ValueError("Each test cell should contribute one query per K")
    if (out.groupby(["split","dataset","cell"]).query_index.nunique()!=1).any():
        raise ValueError("Test query changed across shot counts")
    out.to_csv(results_dir / "predictions.csv", index=False)
    long = out.melt(id_vars=["split", "dataset", "cell", "shots", "true_soh"],
                    value_vars=["last_label", "support_mean", "frozen", *MODES],
                    var_name="method", value_name="prediction")
    long["mae_pp"] = (long.prediction - long.true_soh).abs() * 100
    detail = long.groupby(["split","dataset","method","shots"], as_index=False).agg(
        mae_pp=("mae_pp","mean"), cells=("cell","nunique"))
    detail.to_csv(results_dir / "per_dataset.csv", index=False)
    summary = detail.groupby(["split","method","shots"], as_index=False).agg(
        mae_pp=("mae_pp","mean"), cells=("cells","sum"), datasets=("dataset","nunique"))
    summary.to_csv(results_dir / "summary.csv", index=False)
    print(summary.pivot(index=["split","method"],columns="shots",values="mae_pp").round(3))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, default=Path("data/processed/one_query_final/episodes.npz"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/one_query_adaptation"))
    parser.add_argument("--stage", choices=["fit","score"], required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=90)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--seed", type=int, default=282)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment")
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "checkpoints").mkdir(exist_ok=True)
    data = Episodes(args.episodes)
    if args.stage == "score":
        score(args, data)
    else:
        for mode in args.modes:
            torch.cuda.reset_peak_memory_stats()
            fit_one(args, data, mode)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
