"""Differentiable Chronos-2 inputs and outputs for same-cell, one-query episodes."""

from collections.abc import Mapping

import torch
from torch import nn

from .model import ChronosHealthPredictor


N_FEATURES = len(ChronosHealthPredictor.FEATURE_NAMES)
ROWS_PER_EPISODE = 1 + N_FEATURES


def make_native_model(checkpoint, mode="frozen", device="cuda", rank=8) -> nn.Module:
    """Load the same pretrained native model for inference or supervised adaptation."""
    from chronos import Chronos2Pipeline

    if mode not in {"frozen", "lora", "full"}:
        raise ValueError(f"Unsupported native model mode: {mode!r}")

    model = Chronos2Pipeline.from_pretrained(checkpoint, device_map=device).model
    model.requires_grad_(mode == "full")
    if mode == "lora":
        from peft import LoraConfig, inject_adapter_in_model

        config = LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=["q", "v"])
        model = inject_adapter_in_model(config, model)
    return model.eval()


def pack_episodes(support_features, support_health, query_features, device="cuda"):
    """Pack [batch, shots, 12] past covariates and [batch, 12] observed query covariates.

    Short support histories can be left-padded with NaNs in both input arrays.
    Each episode has one health row followed by 12 electrical rows. Distinct
    groups keep one battery's rows from receiving information from another.
    The query health value has no input argument and is always hidden.
    """
    past = torch.as_tensor(support_features, dtype=torch.float32, device=device)
    health = torch.as_tensor(support_health, dtype=torch.float32, device=device)
    query = torch.as_tensor(query_features, dtype=torch.float32, device=device)
    if past.ndim != 3 or past.shape[2] != N_FEATURES:
        raise ValueError(f"Expected support_features shaped [batch, shots, {N_FEATURES}].")
    batch_size, shots, _ = past.shape
    if shots == 0 or not batch_size:
        raise ValueError("Each batch needs at least one episode and one support.")
    if health.shape != (batch_size, shots) or query.shape != (batch_size, N_FEATURES):
        raise ValueError("Inconsistent support_health or query_features shape.")

    context = torch.cat((health[:, None, :], past.transpose(1, 2)), dim=1)
    hidden_health = query.new_full((batch_size, 1), torch.nan)
    future = torch.cat((hidden_health, query), dim=1)
    groups = torch.arange(batch_size, device=device).repeat_interleave(ROWS_PER_EPISODE)
    return {
        "context": context.reshape(-1, shots),
        "future_covariates": future.reshape(-1, 1),
        "group_ids": groups,
    }


def native_median(model: nn.Module, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Return one health fraction per episode using Chronos-2's native median."""
    output = model(**batch, num_output_patches=1)
    median_index = model.chronos_config.quantiles.index(0.5)
    return output.quantile_preds[::ROWS_PER_EPISODE, median_index, 0]


def forecast_embedding(model: nn.Module, batch: Mapping[str, torch.Tensor]):
    """Return the health row's forecast token and its support-derived location/scale."""
    encoded, (loc, scale), *_ = model.encode(**batch, num_output_patches=1)
    target_rows = slice(None, None, ROWS_PER_EPISODE)
    return (
        encoded[0][target_rows, -1, :].float(),
        loc[target_rows, 0].float(),
        scale[target_rows, 0].float(),
    )
