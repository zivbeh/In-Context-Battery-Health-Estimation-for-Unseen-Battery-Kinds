"""Run the Chronos-2 group-attention layer separately within each battery episode."""

from types import MethodType

import torch
from chronos.chronos2.layers import AttentionOutput, GroupSelfAttention

from .one_query_model import ROWS_PER_EPISODE


def _episode_key_mask(group_ids, attention_mask, floating_type):
    """Return the block-diagonal native mask in compact [episode*time,1,1,row] form."""
    n_rows, n_time = attention_mask.shape
    n_episodes = n_rows // ROWS_PER_EPISODE
    expected = torch.arange(n_episodes, device=group_ids.device).repeat_interleave(ROWS_PER_EPISODE)
    if not torch.equal(expected, group_ids):
        raise ValueError("Compact attention requires contiguous, isolated battery episodes")
    keep = attention_mask.reshape(n_episodes, ROWS_PER_EPISODE, n_time).transpose(1, 2)
    return (1.0 - keep.to(floating_type)).reshape(-1, 1, 1, ROWS_PER_EPISODE) * torch.finfo(floating_type).min


def _within_episode(self, hidden_states, attention_mask, output_attentions=False):
    if output_attentions:
        raise ValueError("Use the native implementation to inspect a dense group-attention matrix")
    n_rows, n_time, width = hidden_states.shape
    blocks = hidden_states.reshape(-1, ROWS_PER_EPISODE, n_time, width).transpose(1, 2)
    scaled = self.layer_norm(blocks.reshape(-1, ROWS_PER_EPISODE, width))
    values = self.self_attention(scaled, mask=attention_mask).hidden_states
    hidden = blocks + self.dropout(values).reshape_as(blocks)
    return AttentionOutput(hidden_states=hidden.transpose(1, 2).reshape(n_rows, n_time, width))


def enable_episode_attention(model):
    """Change only the attention execution layout. Checkpoint keys and weights stay compatible."""
    groups = [layer for layer in model.encoder.modules() if isinstance(layer, GroupSelfAttention)]
    if len(groups) != model.config.num_layers:
        raise ValueError("Unexpected number of native Chronos-2 group-attention layers")
    model.encoder._construct_and_invert_group_time_mask = _episode_key_mask
    for layer in groups:
        layer.forward = MethodType(_within_episode, layer)
    return model
