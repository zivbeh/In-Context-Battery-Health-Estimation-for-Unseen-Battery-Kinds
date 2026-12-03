"""Check the exact model inputs used by the paired Chronos context controls."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def test_context_conditions_hold_the_query_and_anchor_fixed(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_context_controls as controls

    original = np.arange(20)
    paired, broken = controls.draw_orders(16, controls.DRAW_SEEDS[0], 0)
    np.testing.assert_array_equal(np.sort(paired), np.broadcast_to(original, paired.shape))
    np.testing.assert_array_equal(np.sort(broken), np.broadcast_to(original, broken.shape))
    assert (paired[:, :-1] != broken[:, :-1]).all()
    assert (paired[:, -1] == 19).all() and (broken[:, -1] == 19).all()
    repeat = controls.draw_orders(16, controls.DRAW_SEEDS[0], 0)
    np.testing.assert_array_equal(paired, repeat[0])
    np.testing.assert_array_equal(broken, repeat[1])

    captured = []
    monkeypatch.setattr(controls, "native_median", lambda model, batch: captured.append(batch))
    label = torch.arange(16 * 20, dtype=torch.float32).reshape(16, 20)
    feature = label[:, :, None] + torch.arange(12, dtype=torch.float32)[None, None, :] / 16
    query = -torch.ones(16, 12)
    for x_order in (paired, broken):
        controls.forecast(None, feature, label, query, torch.as_tensor(paired), torch.as_tensor(x_order))
    cp, dp = [batch["context"].reshape(16, 13, 20) for batch in captured]
    torch.testing.assert_close(cp[:, 0], dp[:, 0])
    torch.testing.assert_close(cp[:, 0], cp[:, 1])
    assert (dp[:, 0, :-1] != dp[:, 1, :-1]).all()
    torch.testing.assert_close(cp[:, :, -1], dp[:, :, -1])
    for batch in captured:
        future = batch["future_covariates"].reshape(16, 13)
        torch.testing.assert_close(future[:, 1:], query)
        assert future[:, 0].isnan().all()
    for batch in (cp, dp):
        torch.testing.assert_close(batch[:, 1:], batch[:, 1:2] + torch.arange(12)[None, :, None] / 16)


def test_health_only_uses_each_episodes_native_median(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_context_controls import univariate

    class Model:
        chronos_config = SimpleNamespace(quantiles=[0.1, 0.5, 0.9])

        def __call__(self, *, context, group_ids, future_covariates, num_output_patches):
            assert context.shape == (4, 20)
            torch.testing.assert_close(group_ids, torch.arange(4))
            assert future_covariates.shape == (4, 1) and future_covariates.isnan().all()
            assert num_output_patches == 1
            return SimpleNamespace(quantile_preds=torch.arange(12).reshape(4, 3, 1))

    torch.testing.assert_close(univariate(Model(), torch.ones(4, 20)), torch.tensor([1, 4, 7, 10]))
