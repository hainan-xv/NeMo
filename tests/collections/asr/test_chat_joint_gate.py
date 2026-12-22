# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Sigmoid-gate attention in RNNTAttJoint: every attention path must agree, softmax mode must be untouched."""

import pytest
import torch

from nemo.collections.asr.modules import RNNTAttJoint


def _joint(gate, d=16, chunk=4, vocab=11, offset=False):
    torch.manual_seed(0)
    j = RNNTAttJoint(
        jointnet={"encoder_hidden": d, "pred_hidden": d, "joint_hidden": d, "activation": "relu", "dropout": 0.0},
        num_classes=vocab,
        chunk_size=chunk,
        attn_gate=gate,
        attn_gate_chunk_offset=offset,
    )
    return j.eval()


@pytest.mark.unit
def test_default_is_softmax_and_has_no_gate_parameter():
    j = _joint(False)
    assert not any('gate_bias' in k for k in j.state_dict())


@pytest.mark.unit
def test_gate_adds_one_bias_per_head_initialised_to_minus_log_chunk():
    j = _joint(True, chunk=14)
    assert j.gate_bias.shape == (4,)
    torch.testing.assert_close(j.gate_bias, torch.full((4,), -torch.tensor(14.0).log()))


@pytest.mark.unit
def test_gate_path_and_band_forms_match_the_full_form():
    B, T, C, U, D = 2, 3, 4, 5, 16
    j = _joint(True, d=D)
    j.gate_bias.data.uniform_(-2, 1)  # off the symmetric init so a head-axis mix-up cannot hide
    torch.manual_seed(1)
    f = torch.randn(B, T, C, D)
    g = torch.randn(B, U, D)
    sizes = torch.tensor([[4, 4, 2], [4, 1, 0]])
    with torch.no_grad():
        full = j.cross_attention(f, g, sizes)
        b = torch.tensor([0, 0, 1, 1, 1])
        t = torch.tensor([0, 2, 0, 1, 2])
        u = torch.tensor([0, 4, 1, 3, 2])
        path = j.cross_attention_on_path(f, g, sizes, b, t, u)
        u_start = torch.zeros(B, T, dtype=torch.long)
        band, u_idx, valid = j.cross_attention_on_chunk_band(f, g, sizes, u_start, U)
    torch.testing.assert_close(path, full[b, t, u], atol=1e-5, rtol=1e-5)
    for bb in range(B):
        for tt in range(T):
            for w in range(U):
                if valid[bb, tt, w]:
                    torch.testing.assert_close(band[bb, tt, w], full[bb, tt, u_idx[bb, tt, w]], atol=1e-5, rtol=1e-5)


@pytest.mark.unit
def test_gate_can_attend_to_nothing_and_ignores_the_zero_slot():
    """A chunk with no valid frames must contribute exactly the residual (attended part is 0)."""
    B, T, C, U, D = 1, 2, 4, 3, 16
    j = _joint(True, d=D)
    torch.manual_seed(2)
    f = torch.randn(B, T, C, D)
    g = torch.randn(B, U, D)
    sizes = torch.tensor([[4, 0]])
    with torch.no_grad():
        out = j.cross_attention(f, g, sizes)
    torch.testing.assert_close(out[0, 1], g[0])  # empty chunk: nothing attended, residual only


@pytest.mark.unit
def test_gate_weights_are_not_normalised_and_one_frame_is_a_real_gate():
    j = _joint(True, d=16, chunk=14)
    scores = torch.zeros(1, 4, 1, 2)  # [N, H, 1, C]: one real frame + the zero slot
    w = j._attn_weights(scores, 4, 1)
    assert w[..., -1].abs().max() == 0  # zero slot masked
    assert 0 < w[..., 0].max() < 0.5  # a gate, not softmax's forced 1.0
    j.gate_bias.data.fill_(10.0)
    assert j._attn_weights(scores, 4, 1)[..., 0].min() > 0.99  # and it can open fully


@pytest.mark.unit
def test_gate_gradients_reach_bias_and_projections():
    B, T, C, U, D = 1, 2, 4, 3, 16
    j = _joint(True, d=D).train()
    f = torch.randn(B, T, C, D)
    g = torch.randn(B, U, D)
    j.cross_attention(f, g, torch.tensor([[4, 2]])).sum().backward()
    assert j.gate_bias.grad is not None and j.gate_bias.grad.abs().sum() > 0
    assert j.Q.weight.grad.abs().sum() > 0


@pytest.mark.unit
def test_chunk_offset_matches_baked_init_at_the_constructed_chunk_and_follows_chunk_size():
    scores = torch.randn(1, 4, 1, 15)
    baked = _joint(True, chunk=14)
    off = _joint(True, chunk=14, offset=True)
    assert off.gate_bias.abs().max() == 0
    torch.testing.assert_close(off._attn_weights(scores, 4, 1), baked._attn_weights(scores, 4, 1))
    off.chunk_size = 1  # multi-chunk training re-points this per batch
    one = off._attn_weights(torch.zeros(1, 4, 1, 2), 4, 1)
    torch.testing.assert_close(one[..., 0], torch.full((1, 4, 1), 0.5))  # open at chunk 1 instead of ~1/15
    assert one[..., -1].abs().max() == 0
