"""Verify within-battery group attention preserves native forecasts and gradients."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos2")

from chronos.chronos2.config import Chronos2CoreConfig
from chronos.chronos2.model import Chronos2Model

from battery_icl.episode_attention import enable_episode_attention
from battery_icl.one_query_model import native_median, pack_episodes


def test_compact_groups_match_native_with_cross_patch_padding():
    torch.manual_seed(282)
    config = Chronos2CoreConfig(
        d_model=16, d_kv=8, d_ff=32, num_layers=2, num_heads=2, dropout_rate=0.0,
        chronos_config=dict(context_length=128, output_patch_size=16, input_patch_size=16,
                            input_patch_stride=16, quantiles=[0.5], use_reg_token=True),
    )
    model = Chronos2Model(config).eval()
    x = torch.randn(3, 20, 12)
    health = torch.randn(3, 20)
    for row, k in enumerate((1, 5, 20)):
        x[row, :20-k] = torch.nan
        health[row, :20-k] = torch.nan
    batch = pack_episodes(x, health, torch.randn(3, 12), device="cpu")
    weight = model.encoder.block[0].layer[1].self_attention.q.weight

    def forecast_and_gradient():
        out = native_median(model, batch)
        return out.detach(), torch.autograd.grad(out.sum(), weight)[0]

    original, grad = forecast_and_gradient()
    enable_episode_attention(model)
    compact, compact_grad = forecast_and_gradient()
    torch.testing.assert_close(compact, original, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(compact_grad, grad, atol=1e-7, rtol=1e-4)
