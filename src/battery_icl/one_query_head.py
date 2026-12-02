"""Supervised state-of-health readout for the Chronos-2 health forecast token."""

import torch
from torch import nn


class ForecastEmbeddingHead(nn.Module):
    """Predict a correction to the mean of the observed support health labels.

    The query token has already attended to the support histories and the
    query's electrical measurements. The model's normalization removes the
    health series' location and scale from that token, so we also supply both
    scalars to the readout. The correction is in absolute health-fraction
    units, allowing the estimate to change even with a single support label.
    """

    def __init__(self, width: int, hidden: int = 64):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Sequential(
            nn.Linear(width + 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        # Initialize every episode at its observed support mean.
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(
        self, token: torch.Tensor, location: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        """Map B forecast tokens and B pairs of target statistics to B estimates."""
        location = location.float().reshape(-1, 1)
        scale = scale.float().reshape(-1, 1)
        features = torch.cat((self.norm(token.float()), location, scale), dim=-1)
        correction = self.readout(features).float()
        return (location + correction).squeeze(-1)
