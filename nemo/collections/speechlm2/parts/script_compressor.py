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
"""Window compressor for SCRIPT: a whole audio window -> ``n_q`` LLM input slots.

Plain SCRIPT gives every branch one LLM slot per encoder frame in its window
(``<vs> A A A ... <ve> words <eot>``). The compressor replaces that run with
``n_q`` slots (default 1) computed from the window by a learned module, so a
branch is ``<vs> Z <ve> words <eot>`` whatever the window size.

The SAME module runs in training and in the decoder, on the same inputs: a
window's frames (gathered by global index) plus a validity mask. Keeping that
contract narrow is what lets a parity test compare the two.
"""
import math

import torch
import torch.nn as nn
from torch import Tensor


def sinusoidal_age_embedding(age: Tensor, dim: int) -> Tensor:
    """Sinusoidal embedding of integer ``age`` (frames before the window's end).

    Age rather than offset-from-start: a streaming window always ENDS at the
    current chunk boundary, while its start moves (clamped at frame 0 early in an
    utterance), so "how old is this frame" means the same thing in every branch.

    Args:
        age: ``(...,)`` non-negative integers.
    Returns:
        ``(..., dim)`` float embedding.
    """
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=age.device, dtype=torch.float32) / max(half, 1))
    ang = age.to(torch.float32)[..., None] * freqs
    emb = torch.cat([ang.sin(), ang.cos()], dim=-1)
    if emb.shape[-1] < dim:
        emb = torch.nn.functional.pad(emb, (0, dim - emb.shape[-1]))
    return emb


class WindowCompressor(nn.Module):
    """Learned-query cross-attention pooling of a window of frames.

    ``n_q`` learned queries attend over the window's frames (plus an age
    embedding, so word order within the window is recoverable). The result is
    added to a masked mean of the window and passed through a small MLP.

    Initialisation makes the module start as ``masked_mean`` projected through an
    identity-like path: the attention branch's output projection is zero-init, so
    at step 0 every slot is just the window mean. Training then learns what to add.

    Args:
        hidden: LLM embedding width ``H`` (input and output).
        n_q: number of output slots per window.
        dim: internal attention width (``hidden`` projected down to this).
        num_heads: attention heads, must divide ``dim``.
        mlp_ratio: MLP expansion.
    """

    def __init__(self, hidden: int, n_q: int = 1, dim: int = 1024, num_heads: int = 8, mlp_ratio: int = 2) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"compressor dim {dim} must be divisible by num_heads {num_heads}")
        self.hidden, self.n_q, self.dim = int(hidden), int(n_q), int(dim)
        self.norm_in = nn.LayerNorm(hidden)
        self.kv_proj = nn.Linear(hidden, dim)
        self.query = nn.Parameter(torch.randn(self.n_q, dim) * dim**-0.5)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.attn_out = nn.Linear(dim, hidden)
        nn.init.zeros_(self.attn_out.weight)
        nn.init.zeros_(self.attn_out.bias)
        self.norm_mlp = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden * mlp_ratio), nn.GELU(), nn.Linear(hidden * mlp_ratio, hidden)
        )
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, frames: Tensor, valid: Tensor) -> Tensor:
        """Compress windows.

        Args:
            frames: ``(N, W, H)`` window frames, right-padded to the longest window.
            valid: ``(N, W)`` True at real frames. Windows END at their last valid
                frame; frames are ordered oldest -> newest.
        Returns:
            ``(N, n_q, H)``. A window with no valid frame yields zeros-attention
            (just the MLP of a zero mean), never NaN.
        """
        N, W, H = frames.shape
        valid = valid.bool()
        n_valid = valid.sum(dim=1)  # (N,)
        vf = valid.unsqueeze(-1).to(frames.dtype)
        mean = (frames * vf).sum(dim=1) / n_valid.clamp(min=1).unsqueeze(-1).to(frames.dtype)  # (N, H)

        # age of frame j in a window of n valid frames: n - 1 - j (the newest is 0)
        idx = torch.arange(W, device=frames.device).unsqueeze(0)
        age = (n_valid.unsqueeze(1) - 1 - idx).clamp(min=0)
        kv = self.kv_proj(self.norm_in(frames)) + sinusoidal_age_embedding(age, self.dim).to(frames.dtype)

        # A window with zero valid frames would softmax over nothing (NaN). Let it
        # attend to its own (zero) first slot instead; its mean is zero anyway.
        key_pad = ~valid
        empty = n_valid == 0
        if bool(empty.any()):
            key_pad = key_pad.clone()
            key_pad[empty, 0] = False
        q = self.query.unsqueeze(0).expand(N, -1, -1).to(frames.dtype)
        att, _ = self.attn(q, kv, kv, key_padding_mask=key_pad, need_weights=False)  # (N, n_q, dim)
        z = mean.unsqueeze(1) + self.attn_out(att)
        return z + self.mlp(self.norm_mlp(z))
