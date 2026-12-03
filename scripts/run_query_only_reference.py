"""Evaluate a supervised query-only reference on the same cells as the context controls."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from battery_icl.paths import PROCESSED_DIR, RESULTS_DIR
from run_five_seed import BalancedFiveShotSchedule, SEEDS
from run_one_query_adaptation import pack_digest
from run_one_query_stability import atomic_json, publish_snapshot


BASE = RESULTS_DIR / "one_query_all_splits_75pct_100ep"
PACKS = PROCESSED_DIR / "one_query_all_splits_75pct"
OUT = RESULTS_DIR / "one_query_context_controls_75pct" / "query_only"


def macro_weights(frame):
    counts = frame.groupby(["dataset", "cell"]).cell.transform("size")
    n_cells = frame.drop_duplicates(["dataset", "cell"]).groupby("dataset").size()
    weights = 1 / (counts * frame.dataset.map(n_cells) * len(n_cells))
    return torch.tensor(weights.to_numpy(), dtype=torch.float64)


def mlp(width):
    return nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))


def fit_seed(seed, schedule, x, y, validation, weights):
    torch.manual_seed(seed)
    model = mlp(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    loss_fn = nn.SmoothL1Loss(beta=1.0)
    best, best_epoch, state = np.inf, 0, None
    history = []
    for epoch in range(1, 101):
        indices = schedule.epoch(seed, epoch)
        loss_sum = 0.0
        for start in range(0, len(indices), 90):
            rows = indices[start:start + 90]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[rows]).flatten(), y[rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item() * len(rows)
        with torch.inference_mode():
            errors = (model(x[validation]).flatten() - y[validation]).abs().double()
            val = torch.dot(errors, weights).item()
        history.append(dict(seed=seed, epoch=epoch, training_huber_pp=loss_sum / len(indices), validation_mae_pp=val))
        if val < best:
            best, best_epoch, state = val, epoch, deepcopy(model.state_dict())
    return state, best_epoch, best, history


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    pack = PACKS / "episodes.npz"
    baseline = json.loads((BASE / "plan.json").read_text())
    archive = json.loads((BASE / "test_manifest.json").read_text())
    assert pack_digest(pack) == baseline["episode_pack_sha256"]
    with np.load(pack, allow_pickle=False) as a:
        meta = SimpleNamespace(kind=a["dataset"], cell=a["cell"], query=a["query_index"], split=a["split"],
                               shots=a["shots"].astype(int))
        # Position K holds the query electrical measurements at every support count.
        x = torch.tensor(a["features"][np.arange(len(meta.shots)), meta.shots], dtype=torch.float32)
        y = torch.tensor(a["target"] * 100, dtype=torch.float32)
    schedule = BalancedFiveShotSchedule(meta, 240)
    schedule.validate(meta, 100, min_shot_conditions=2)
    train = np.flatnonzero((meta.shots == 20) & (meta.split == "train"))
    validation = np.flatnonzero((meta.shots == 20) & (meta.split == "validation"))
    if set(schedule.rows[:, -1]) != set(train):
        raise ValueError("Query-only training targets differ from the matched LoRA schedule")
    schedule_rows = torch.tensor(schedule.rows.copy(), dtype=torch.long)
    for col in range(schedule_rows.shape[1]):
        if not torch.equal(x[schedule_rows[:, col]], x[schedule_rows[:, -1]]):
            raise ValueError("Query electrical inputs depend on the support count")
    mean, std, center = x[train].mean(0), x[train].std(0, unbiased=False).clamp_min(1e-6), y[train].mean()
    x = (x - mean) / std
    valid_cells = pd.DataFrame({"dataset": meta.kind[validation], "cell": meta.cell[validation]})
    weights = macro_weights(valid_cells)
    states, history, retained = [], [], []
    for seed in SEEDS:
        state, epoch, val_mae, curve = fit_seed(seed, schedule, x, y - center, validation, weights)
        retained.append(dict(seed=seed, epoch=epoch, validation_mae_pp=val_mae))
        history.extend(curve)
        states.append(state)
        print(f"Query-only seed {seed}, retained epoch {epoch}, validation MAE {val_mae:.3f}", flush=True)
    selection = dict(training_pack=baseline["episode_pack_sha256"], seeds=list(SEEDS), epochs=100,
                     batch_size=90, quota_per_dataset=240, optimizer="AdamW", lr=0.001, weight_decay=0.01,
                     grad_norm=1.0, hidden=[64, 64], activation="GELU", huber_beta_pp=1.0,
                     inputs="12 query electrical features; training-only standardization and target centering",
                     selection="Lowest cell- and dataset-balanced validation MAE per seed", retained=retained)
    atomic_json(OUT / "selection.json", selection)
    pd.DataFrame(history).to_csv(OUT / "training_history.csv", index=False)
    torch.save(dict(x_mean=mean, x_std=std, y_center_pp=center, states=states), OUT / "query_only.pt")

    results = []
    mask_path = BASE / "label_timing_flags.npz"
    assert pack_digest(mask_path) == archive["timing_mask_sha256"]
    with np.load(mask_path, allow_pickle=False) as flags:
        for cohort in ("familiar", "external"):
            test = PACKS / f"{cohort}.npz"
            assert pack_digest(test) == archive["test_packs"][cohort]
            with np.load(test, allow_pickle=False) as a:
                keep = a["shots"] == 20
                q = (torch.tensor(a["features"][keep, 20], dtype=torch.float32) - mean) / std
                frame = pd.DataFrame(dict(dataset=a["dataset"][keep], cell=a["cell"][keep],
                                          query_index=a["query_index"][keep], true_soh=a["target"][keep],
                                          last_label=a["support_health"][keep, 19], timing_clear=flags[cohort][keep] == 0))
            assert not frame.duplicated(["dataset", "cell", "query_index"]).any()
            with torch.inference_mode():
                model = mlp(q.shape[1]).eval()
                for seed, state in zip(SEEDS, states, strict=True):
                    model.load_state_dict(state)
                    frame[f"query_only_{seed}"] = ((model(q).flatten() + center) / 100).numpy()
            frame["query_only_mlp"] = frame[[f"query_only_{s}" for s in SEEDS]].mean(axis=1)
            frame.to_parquet(OUT / f"{cohort}.parquet", index=False)
            for scope, view in (("all", frame), ("timing_clear", frame[frame.timing_clear])):
                for method in ("query_only_mlp", "last_label"):
                    errors = (view[method].astype(float) - view.true_soh).abs() * 100
                    cells = errors.groupby([view.dataset, view.cell]).mean()
                    per = cells.groupby(level="dataset").mean()
                    for dataset, value in per.items():
                        results.append(dict(slice=scope, cohort=cohort, dataset=dataset, method=method,
                                            cells=len(cells.loc[dataset]), queries=int(view.dataset.eq(dataset).sum()), mae_pp=value))
                    results.append(dict(slice=scope, cohort=cohort, dataset="equal_dataset_mean", method=method,
                                        cells=len(cells), queries=len(view), mae_pp=per.mean()))
    scores = pd.DataFrame(results)
    if not np.isfinite(scores.mae_pp).all():
        raise ValueError("Nonfinite reference error")
    temp = OUT / "reference_scores.csv.tmp"
    scores.to_csv(temp, index=False)
    publish_snapshot(temp, OUT / "reference_scores.csv")
    print(scores.query("slice == 'all' and dataset == 'equal_dataset_mean'").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
