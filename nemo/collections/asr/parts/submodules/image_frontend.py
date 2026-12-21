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
"""A small ResNet-18-style image model used as the pre-encoder of a FastConformer.

It treats the (SpecAugmented) feature map as a 1-channel image ``[B, 1, F, T]``, runs a 2D residual CNN that downsamples time by 8x, and
collapses the frequency axis to ONE vector per frame, so the module is a drop-in for ``ConvSubsampling`` (same call signature
``forward(x=[B, T, F], lengths=[B]) -> ([B, T', d_model], lengths')``).

Frequency collapse (``freq_pool``):
  attn     learned softmax attention over the remaining frequency rows, per channel (default)
  mean     average over frequency
  flatten  concatenate channels x rows (what ``dw_striding`` does; keeps absolute frequency, no translation structure)
"""
import math

import torch
import torch.nn as nn


def _mask(x, lengths):
    m = torch.arange(x.size(-1), device=x.device)[None, :] < lengths[:, None]
    return x * m[:, None, None, :].to(x.dtype)


class _BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.short = None
        if stride != (1, 1) or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x, out_len):
        y = _mask(self.act(self.bn1(self.conv1(x))), out_len)  # padded frames must be exactly zero before the 2nd 3x3 conv
        y = self.bn2(self.conv2(y))
        return self.act(y + (x if self.short is None else self.short(x)))


class ResNetSubsampling(nn.Module):
    """ResNet-18-style 2D front end, 8x time subsampling. ``conv_channels`` is the base width (stages: w, 2w, 4w, 8w)."""

    def __init__(self, feat_in: int, feat_out: int, conv_channels: int = 32, freq_pool: str = 'attn', subsampling_factor: int = 8):
        super().__init__()
        assert subsampling_factor == 8, 'ResNetSubsampling downsamples time by exactly 8x'
        assert freq_pool in ('attn', 'mean', 'flatten'), freq_pool
        w = conv_channels
        self.subsampling_factor = subsampling_factor
        self.freq_pool = freq_pool
        self.stem = nn.Sequential(nn.Conv2d(1, w, 3, stride=(2, 2), padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        # (channels, stride (freq, time)); time strides: stem 2 x 2 x 2 = 8, frequency: 2 x 1 x 2 x 2 x 2
        spec = [(w, (1, 1)), (2 * w, (2, 2)), (4 * w, (2, 2)), (8 * w, (2, 1))]
        blocks, cin = [], w
        for cout, stride in spec:
            blocks += [_BasicBlock(cin, cout, stride), _BasicBlock(cout, cout, (1, 1))]
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.out_channels = cin
        self.freq_out = self._freq_out(feat_in)
        if freq_pool == 'attn':
            self.attn = nn.Conv2d(cin, cin, 1)  # per-channel logits over frequency rows
        in_dim = cin * self.freq_out if freq_pool == 'flatten' else cin
        self.out = nn.Linear(in_dim, feat_out)

    @staticmethod
    def _freq_out(f: int) -> int:
        for _ in range(4):  # stem, stage 2, 3, 4 each stride 2 in frequency, kernel 3, pad 1 -> ceil(f/2)
            f = (f - 1) // 2 + 1
        return f

    @staticmethod
    def _len(lengths):
        for _ in range(3):  # stem, stage 2, stage 3 each halve time
            lengths = (lengths - 1) // 2 + 1
        return lengths

    def forward(self, x, lengths):
        """x: [B, T, F] -> ([B, T', feat_out], lengths')."""
        lengths = lengths.to(torch.int64)
        x = x.transpose(1, 2).unsqueeze(1)  # [B, 1, F, T]
        x = _mask(x, lengths)  # padded input frames must not reach valid frames through the 3x3 kernels
        mask_len = (lengths - 1) // 2 + 1
        x = _mask(self.stem(x), mask_len)
        time_strides = [1, 1, 2, 1, 2, 1, 1, 1]  # per block, same order as self.blocks
        for blk, ts in zip(self.blocks, time_strides):
            if ts == 2:
                mask_len = (mask_len - 1) // 2 + 1
            x = _mask(blk(x, mask_len), mask_len)
        lengths = self._len(lengths)
        assert torch.equal(lengths, mask_len)
        if self.freq_pool == 'flatten':
            b, c, f, t = x.shape
            y = x.permute(0, 3, 1, 2).reshape(b, t, c * f)
        elif self.freq_pool == 'mean':
            y = x.mean(dim=2).transpose(1, 2)
        else:
            a = torch.softmax(self.attn(x).float(), dim=2).to(x.dtype)  # over frequency rows
            y = (a * x).sum(dim=2).transpose(1, 2)
        return self.out(y), lengths
