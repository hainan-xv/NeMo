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
"""Two-stream lower layers for SCRIPT: text and audio meet at layer ``n_local``.

In the first ``n_local`` decoder layers the sequence is split into two INDEPENDENT streams that never read
each other (the attention mask enforces this, see ``build_script_mask(text_only=True)`` and the flex
``text_blind`` predicate):

* the TEXT stream (spine + every branch's ``<vs>``, ``<ve>`` and span tokens) runs through the unchanged,
  frozen LLM, and
* the AUDIO stream (each branch's frame slots) sees only its own branch's audio.

From layer ``n_local`` on the ordinary SCRIPT rule applies and the two streams become one sequence. What
differs between the two arms this module serves is what the AUDIO stream does in the lower layers:

``bypass``
    Audio skips the lower layers entirely: its hidden state is passed through unchanged, so the projected
    encoder output enters the residual stream AT layer ``n_local``. (The layers still compute on audio rows
    and the result is discarded; correctness first, savings later.)
``lora_rank > 0``
    Audio is processed by the frozen LLM plus a LoRA that is applied ONLY at audio positions, so text rows
    are bit-identical to the frozen LLM. In layers ``>= n_local`` the LoRA applies to every position.

Everything is installed as forward hooks on SIBLING modules so that no pretrained key is renamed (the
warm start matches by key, see ``modality_specific_qkv`` for the same reasoning).

The audio mask is read through ``mask_fn`` at call time, never captured: activation checkpointing re-runs a
layer inside ``backward()`` and must see the batch the forward saw.
"""
import math
from contextlib import ExitStack, contextmanager
from typing import Callable, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")
DEFAULT_LORA_TARGETS = ATTN_TARGETS + MLP_TARGETS


class LowRank(nn.Module):
    """``x -> scale * B(A(x))`` with B zero-initialised, so it starts as an exact no-op."""

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float, dtype=None):
        super().__init__()
        self.A = nn.Parameter(torch.empty(rank, in_features, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(out_features, rank, dtype=dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = float(alpha) / float(rank)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale


def local_additive_mask(q_audio: Tensor, k_audio: Tensor, k_valid: Tensor, dtype) -> Tensor:
    """Lower-layer mask for the DECODER: audio reads audio, text reads text, both causal.

    ``q_audio`` is ``(N, Lq)`` and ``k_audio`` / ``k_valid`` are ``(N, Lk)``; the queries are the LAST ``Lq`` of
    the ``Lk`` keys (the whole sequence when ``Lq == Lk``, one new token against a KV cache when ``Lq == 1``).
    This is the decode-side twin of ``build_script_mask(text_only=True)``: the decoder lays a chunk out as
    ``[instruction][history][<vs> audio <ve>][generated]``, which is a single branch under the training rule.
    """
    Lq, Lk = q_audio.shape[1], k_audio.shape[1]
    q_idx = torch.arange(Lk - Lq, Lk, device=q_audio.device)[:, None]
    k_idx = torch.arange(Lk, device=q_audio.device)[None, :]
    causal = (k_idx <= q_idx)[None]  # (1, Lq, Lk)
    same = q_audio[:, :, None] == k_audio[:, None, :]
    allowed = causal & same & k_valid.bool()[:, None, :]
    out = torch.zeros(allowed.shape, dtype=dtype, device=allowed.device)
    return out.masked_fill(~allowed, torch.finfo(dtype).min).unsqueeze(1)


class ModalityLayers:
    """Owns the hooks that make layers ``[0, n_local)`` two-stream. See the module docstring."""

    def __init__(
        self,
        layers: Sequence[nn.Module],
        n_local: int,
        mask_fn: Callable[[], Optional[Tensor]],
        bypass: bool = False,
        lora_rank: int = 0,
        lora_alpha: float = 0.0,
        lora_targets: Optional[Sequence[str]] = None,
    ):
        layers = list(layers)
        if not 0 < n_local <= len(layers):
            raise ValueError(f"n_local={n_local} must be in 1..{len(layers)}")
        if not bypass and lora_rank <= 0:
            raise ValueError("ModalityLayers needs bypass or lora_rank > 0; it would otherwise install nothing")
        self.layers = layers
        self.n_local = n_local
        self.mask_fn = mask_fn
        self.bypass = bypass
        self.lora_rank = int(lora_rank)
        self.handles: List = []
        if bypass:
            for lyr in layers[:n_local]:
                self.handles.append(lyr.register_forward_hook(self._bypass_hook, with_kwargs=True))
        if lora_rank > 0:
            targets = tuple(lora_targets or DEFAULT_LORA_TARGETS)
            unknown = set(targets) - set(DEFAULT_LORA_TARGETS)
            if unknown:
                raise ValueError(f"unknown LoRA targets {sorted(unknown)}; choose from {DEFAULT_LORA_TARGETS}")
            alpha = float(lora_alpha) if lora_alpha else 2.0 * lora_rank
            for i, lyr in enumerate(layers):
                for name in targets:
                    parent = lyr.self_attn if name in ATTN_TARGETS else lyr.mlp
                    base = getattr(parent, name)
                    lora = LowRank(base.in_features, base.out_features, lora_rank, alpha, dtype=base.weight.dtype)
                    lora = lora.to(base.weight.device)
                    parent.add_module(f"lora_{name}", lora)
                    self.handles.append(base.register_forward_hook(self._lora_hook(lora, masked=i < n_local)))

    # -- hooks ----------------------------------------------------------------------------------------------
    def _mask(self, x: Tensor, what: str) -> Tensor:
        m = self.mask_fn()
        if m is None:
            raise ValueError(
                f"{what} ran in a two-stream layer without is_audio published: audio would be treated as text "
                "and the model would silently compute something other than what it was trained as."
            )
        if m.shape[:2] != x.shape[:2]:
            raise ValueError(f"is_audio {tuple(m.shape)} does not match hidden states {tuple(x.shape[:2])}")
        return m

    def _bypass_hook(self, module, args, kwargs, output):
        h_in = args[0] if args else kwargs["hidden_states"]
        out0 = output[0] if isinstance(output, tuple) else output
        new = torch.where(self._mask(h_in, "audio bypass").unsqueeze(-1), h_in.to(out0.dtype), out0)
        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

    def _lora_hook(self, lora: LowRank, masked: bool):
        def hook(module, inputs, output):
            delta = lora(inputs[0])
            if masked:
                delta = delta * self._mask(inputs[0], "audio LoRA").unsqueeze(-1).to(delta.dtype)
            return output + delta.to(output.dtype)

        return hook

    # -- masks ----------------------------------------------------------------------------------------------
    @contextmanager
    def local_mask(self, mask: Tensor):
        """Give layers ``[0, n_local)`` ``mask`` (a 4D additive mask) while the rest keep what they are handed."""
        originals = [lyr.forward for lyr in self.layers[: self.n_local]]

        def wrap(orig):
            def forward(hidden_states, *args, **kwargs):
                if args:
                    args = (mask,) + tuple(args[1:])
                else:
                    kwargs["attention_mask"] = mask
                return orig(hidden_states, *args, **kwargs)

            return forward

        try:
            for lyr, orig in zip(self.layers[: self.n_local], originals):
                lyr.forward = wrap(orig)
            yield
        finally:
            for lyr, orig in zip(self.layers[: self.n_local], originals):
                lyr.forward = orig

    def decode_context(self, publish: Callable, q_audio: Tensor, k_audio: Tensor, k_valid: Tensor, dtype):
        """Everything one decoder LLM call needs: publish ``q_audio`` and swap in the lower-layer mask.

        ``publish`` is the owner's context manager factory for the audio mask (see ``_publish_is_audio``).
        """
        stack = ExitStack()
        stack.enter_context(publish(q_audio))
        stack.enter_context(self.local_mask(local_additive_mask(q_audio, k_audio, k_valid, dtype)))
        return stack

    def parameters(self):
        for lyr in self.layers:
            for parent in (lyr.self_attn, lyr.mlp):
                for name, mod in parent.named_children():
                    if name.startswith("lora_"):
                        yield from mod.parameters()


def freeze_all_but_top_layers(llm_body: nn.Module, layers: Sequence[nn.Module], n_train: int) -> None:
    """Freeze ``llm_body`` then re-enable the last ``n_train`` layers and the final norm."""
    for p in llm_body.parameters():
        p.requires_grad_(False)
    if n_train > 0:
        for lyr in list(layers)[-n_train:]:
            for p in lyr.parameters():
                p.requires_grad_(True)
        norm = getattr(llm_body, "norm", None)
        if norm is not None:
            for p in norm.parameters():
                p.requires_grad_(True)
