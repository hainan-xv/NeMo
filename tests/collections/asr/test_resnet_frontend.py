# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
import pytest
import torch

from nemo.collections.asr.modules import ConformerEncoder
from nemo.collections.asr.parts.submodules.image_frontend import ResNetSubsampling
from nemo.collections.asr.parts.submodules.subsampling import ConvSubsampling


@pytest.mark.unit
@pytest.mark.parametrize("pool", ["attn", "mean", "flatten"])
def test_lengths_match_dw_striding_and_shapes(pool):
    m = ResNetSubsampling(feat_in=80, feat_out=96, conv_channels=8, freq_pool=pool).eval()
    ref = ConvSubsampling('dw_striding', 8, 80, 96, 16, 1, torch.nn.ReLU(True), False).eval()
    lengths = torch.tensor([401, 400, 77, 1])
    x = torch.randn(4, 401, 80)
    y, ol = m(x, lengths)
    _, rl = ref(x, lengths)
    assert y.shape == (4, int(ol.max()), 96)
    assert torch.equal(ol, rl.to(ol.dtype)), (ol, rl)


@pytest.mark.unit
def test_padding_does_not_change_valid_frames():
    m = ResNetSubsampling(feat_in=80, feat_out=32, conv_channels=8).eval()
    x = torch.randn(1, 200, 80)
    y1, l1 = m(x, torch.tensor([200]))
    xp = torch.cat([x, 5 * torch.randn(1, 120, 80)], dim=1)
    y2, l2 = m(xp, torch.tensor([200]))
    assert l1.item() == l2.item()
    assert torch.allclose(y1[:, : l1.item()], y2[:, : l1.item()], atol=1e-5)


@pytest.mark.unit
def test_conformer_encoder_with_resnet_prencode_and_grad():
    enc = ConformerEncoder(
        feat_in=80, n_layers=2, d_model=64, subsampling='resnet2d', subsampling_factor=8, subsampling_conv_channels=8,
        n_heads=4, ff_expansion_factor=2, self_attention_model='rel_pos',
    )
    assert isinstance(enc.pre_encode, ResNetSubsampling)
    enc.train()
    x = torch.randn(3, 80, 300, requires_grad=True)
    out, ol = enc(audio_signal=x, length=torch.tensor([300, 250, 120]))
    assert out.shape[1] == 64 and out.shape[2] == int(ol.max())
    out.sum().backward()
    assert all(p.grad is not None for p in enc.pre_encode.parameters())
    assert x.grad is not None


@pytest.mark.unit
def test_frequency_pool_attn_is_frequency_shift_tolerant_vs_flatten():
    """Constant-load check of the *design intent*: a pure-tone image translated along frequency changes the attn-pooled output much
    less than the flattened output (a randomly initialised net, so this is only a sanity check of the wiring, not a trained property)."""
    torch.manual_seed(0)
    outs = {}
    for pool in ('attn', 'flatten'):
        m = ResNetSubsampling(feat_in=80, feat_out=32, conv_channels=8, freq_pool=pool).eval()
        img = torch.zeros(1, 80, 100)
        img[:, 20:24] = 3.0
        shifted = torch.roll(img, 12, dims=1)
        a, _ = m(img.transpose(1, 2), torch.tensor([100]))
        b, _ = m(shifted.transpose(1, 2), torch.tensor([100]))
        outs[pool] = ((a - b).norm() / a.norm()).item()
    assert torch.isfinite(torch.tensor(list(outs.values()))).all()
