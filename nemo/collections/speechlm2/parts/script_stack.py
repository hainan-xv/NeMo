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
"""A few extra Conformer layers with a WIDER chunk-limited look-ahead, stacked on a finished encoder.

The shared encoder runs with a small look-ahead (e.g. [70, 1]) so the CTC head stays fast. The SCRIPT
branch wants more future context, so it re-reads the encoder's output through ``n_layers`` more Conformer
blocks attending [left, right] in chunks of ``right + 1`` frames (e.g. [70, 13] = chunks of 14).

The blocks are a trimmed deep copy of the encoder itself, so they inherit its exact layer definition
(rel-pos attention, causal depthwise conv, ...) and its mask construction. Initialisation = the encoder's
LAST ``n_layers`` layers (``init="copy_last"``): pretrained blocks are a better start than random ones,
although they were trained on the residual stream at depth N-n, not on the final output.
"""
import copy

import torch
from torch import nn


class ScriptConformerStack(nn.Module):
    def __init__(self, encoder: nn.Module, n_layers: int = 4, att_context_size=(70, 13)):
        super().__init__()
        left, right = int(att_context_size[0]), int(att_context_size[1])
        if getattr(encoder, "att_context_style", None) != "chunked_limited":
            raise ValueError(
                f"ScriptConformerStack needs a chunked_limited encoder, got {getattr(encoder, 'att_context_style', None)!r}"
            )
        if right < 0 or left < 0 or left % (right + 1) != 0:
            raise ValueError(
                f"att_context_size [{left}, {right}] must satisfy left % (right + 1) == 0 so whole chunks fit "
                f"in the left context (chunk = {right + 1} frames)"
            )
        if not 1 <= n_layers <= len(encoder.layers):
            raise ValueError(f"n_layers must be in [1, {len(encoder.layers)}], got {n_layers}")

        enc = copy.deepcopy(encoder)
        enc.layers = nn.ModuleList(list(enc.layers)[-n_layers:])
        enc.layer_drop_probs = [0.0] * n_layers
        # The input is already an encoded stream: no feature front end, no sqrt(d_model) re-scaling
        # (rel-pos encoding would otherwise multiply the residual stream by 32 before the first block).
        enc.pre_encode = nn.Identity()
        enc.xscale = None
        if getattr(enc, "pos_enc", None) is not None:
            enc.pos_enc.xscale = None
        # One fixed window; nothing may re-randomise or shift it per batch.
        enc.att_context_size = [left, right]
        enc.att_context_size_all = [[left, right]]
        enc.att_context_probs = [1.0]
        enc.att_chunk_offset = 0
        # A collective inside a forward that the SCRIPT paths may call a different number of times per rank
        # would deadlock; the stack sizes its own position table locally instead.
        enc.sync_max_audio_length = False
        enc.requires_grad_(True)
        self.enc = enc
        self.d_model = int(enc.d_model)

    def forward(self, frames: torch.Tensor, lengths: torch.Tensor):
        """``(B, D, T)`` frames + lengths -> ``(B, D, T)`` frames + lengths."""
        out = self.enc(audio_signal=frames.transpose(1, 2), length=lengths, bypass_pre_encode=True)
        return out[0], out[1]
