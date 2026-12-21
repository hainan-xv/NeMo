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
import copy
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


@contextmanager
def swap_layer_masks(layers: Sequence[nn.Module], mask: Tensor):
    """Make every layer in ``layers`` see ``mask`` as its attention mask, restoring them on exit."""
    layers = list(layers)
    originals = [lyr.forward for lyr in layers]

    def wrap(orig):
        def forward(hidden_states, *args, **kwargs):
            if args:
                args = (mask,) + tuple(args[1:])
            else:
                kwargs["attention_mask"] = mask
            return orig(hidden_states, *args, **kwargs)

        return forward

    try:
        for lyr, orig in zip(layers, originals):
            lyr.forward = wrap(orig)
        yield
    finally:
        for lyr, orig in zip(layers, originals):
            lyr.forward = orig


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
        skip_layers: int = 0,
        lora_top: bool = True,
    ):
        layers = list(layers)
        if not 0 < n_local <= len(layers):
            raise ValueError(f"n_local={n_local} must be in 1..{len(layers)}")
        if not bypass and lora_rank <= 0:
            raise ValueError("ModalityLayers needs bypass or lora_rank > 0; it would otherwise install nothing")
        if skip_layers and (bypass or lora_rank <= 0 or not 0 < skip_layers < n_local):
            raise ValueError(
                "skip_layers needs lora_rank > 0, no full bypass, and 0 < skip_layers < n_local "
                f"(got skip_layers={skip_layers}, n_local={n_local}, bypass={bypass}, lora_rank={lora_rank})"
            )
        # Audio rows skip layers [0, n_skip): all of the lower layers (bypass) or the first ``skip_layers`` of them.
        n_skip = n_local if bypass else int(skip_layers)
        self.n_skip = n_skip
        self.layers = layers
        self.n_local = n_local
        self.mask_fn = mask_fn
        self.bypass = bypass
        self.lora_rank = int(lora_rank)
        self.handles: List = []
        if n_skip:
            for lyr in layers[:n_skip]:
                self.handles.append(lyr.register_forward_hook(self._bypass_hook, with_kwargs=True))
        if lora_rank > 0:
            targets = tuple(lora_targets or DEFAULT_LORA_TARGETS)
            unknown = set(targets) - set(DEFAULT_LORA_TARGETS)
            if unknown:
                raise ValueError(f"unknown LoRA targets {sorted(unknown)}; choose from {DEFAULT_LORA_TARGETS}")
            alpha = float(lora_alpha) if lora_alpha else 2.0 * lora_rank
            for i, lyr in enumerate(layers):
                if i < n_skip:
                    continue  # audio rows skip this layer, so a LoRA here would never be used
                if i >= n_local and not lora_top:
                    continue  # shared top layers are trained directly (or frozen), not adapted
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
    def local_mask(self, mask: Tensor):
        """Give layers ``[0, n_local)`` ``mask`` (a 4D additive mask) while the rest keep what they are handed."""
        return swap_layer_masks(self.layers[: self.n_local], mask)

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


class LoraLinear(nn.Module):
    """``y = base(x) + lora(x)``. ``base`` is SHARED with the original layer (same Parameters)."""

    def __init__(self, base: nn.Module, lora: LowRank):
        super().__init__()
        self.base = base
        self.lora = lora

    def forward(self, x: Tensor) -> Tensor:
        y = self.base(x)
        return y + self.lora(x).to(y.dtype)


def compact_text_indices(is_audio: Tensor, valid: Tensor):
    """Order-preserving indices of the real TEXT tokens of each row, right-padded.

    Returns ``(idx (B, Tt), ok (B, Tt))``: ``idx[b, :n_b]`` are the positions of row ``b``'s non-audio, valid tokens
    in order, and ``ok`` marks the real entries. ``Tt`` is the longest row's text length.
    """
    B, T = is_audio.shape
    keep = (~is_audio) & valid.bool()
    counts = keep.sum(dim=1)
    Tt = max(int(counts.max().item()), 1)
    key = (~keep).long() * T + torch.arange(T, device=is_audio.device)[None]
    idx = torch.argsort(key, dim=1)[:, :Tt]
    ok = torch.arange(Tt, device=is_audio.device)[None] < counts[:, None]
    return idx, ok


class TwoTower:
    """Lower layers as TWO SEPARATE SEQUENCES: a compact text stream and ONE audio stream per utterance.

    Below layer ``n_local``:

    * the TEXT stream is the packed sequence with every audio slot removed, run through the frozen LLM under
      the ordinary SCRIPT mask (there is no audio left in it to be blind to);
    * the AUDIO stream is the utterance's encoder frames as one causal sequence, run through the frozen LLM plus a
      LoRA on every target linear. Frame ``t`` therefore reads ALL earlier frames, not just its own chunk. RoPE
      positions are frame indices.

    At layer ``n_local`` each branch's audio slots gather their frame's audio-stream hidden state, the two streams
    become one packed sequence, and layers ``[n_local, N)`` (frozen + LoRA everywhere) run on it as usual.

    The audio stream's LoRA lives on a TWIN of each lower layer (same frozen weights, linears wrapped in
    :class:`LoraLinear`) instead of a hook that depends on which stream is running. That is what keeps activation
    checkpointing correct: the replay inside ``backward()`` calls the same layer object, so no state has to survive
    from the forward. The twins are not registered on the model (their base weights are the model's own); only
    ``lower_lora`` is, via the owner.
    """

    def __init__(self, causal_lm, layers, n_local, lora_rank, lora_alpha=0.0, lora_targets=None):
        layers = list(layers)
        if not 0 < n_local < len(layers):
            raise ValueError(f"n_local={n_local} must leave at least one shared top layer (1..{len(layers) - 1})")
        if lora_rank <= 0:
            raise ValueError("TwoTower needs lora_rank > 0")
        self.causal_lm = causal_lm
        self.body = causal_lm.model
        self.layers = layers
        self.n_local = n_local
        self.targets = tuple(lora_targets or DEFAULT_LORA_TARGETS)
        unknown = set(self.targets) - set(DEFAULT_LORA_TARGETS)
        if unknown:
            raise ValueError(f"unknown LoRA targets {sorted(unknown)}; choose from {DEFAULT_LORA_TARGETS}")
        alpha = float(lora_alpha) if lora_alpha else 2.0 * lora_rank
        self._twins = None
        self.handles: List = []
        # audio-stream LoRA, lower layers: owned here, registered on the model by the owner
        self.lower_lora = nn.ModuleList()
        for lyr in layers[:n_local]:
            mods = nn.ModuleDict()
            for name in self.targets:
                base = getattr(lyr.self_attn if name in ATTN_TARGETS else lyr.mlp, name)
                mods[name] = LowRank(base.in_features, base.out_features, lora_rank, alpha, base.weight.dtype).to(
                    base.weight.device
                )
            self.lower_lora.append(mods)
        # shared top layers: ordinary LoRA at every position, as hooks (no stream-dependent state)
        for lyr in layers[n_local:]:
            for name in self.targets:
                parent = lyr.self_attn if name in ATTN_TARGETS else lyr.mlp
                base = getattr(parent, name)
                lora = LowRank(base.in_features, base.out_features, lora_rank, alpha, base.weight.dtype)
                lora = lora.to(base.weight.device)
                parent.add_module(f"lora_{name}", lora)
                self.handles.append(base.register_forward_hook(lambda m, i, o, _l=lora: o + _l(i[0]).to(o.dtype)))

    def parameters(self):
        yield from self.lower_lora.parameters()
        for lyr in self.layers[self.n_local :]:
            for parent in (lyr.self_attn, lyr.mlp):
                for name, mod in parent.named_children():
                    if name.startswith("lora_"):
                        yield from mod.parameters()

    # -- twins ----------------------------------------------------------------------------------------------
    def twins(self):
        """Lower-layer views with the audio LoRA wired in. Built on first use so that checkpointing flags set during
        model construction are copied with them."""
        if self._twins is None:
            twins = []
            for lyr, mods in zip(self.layers[: self.n_local], self.lower_lora):
                twin = copy.copy(lyr)
                twin._modules = dict(lyr._modules)
                for parent_name, names in (("self_attn", ATTN_TARGETS), ("mlp", MLP_TARGETS)):
                    parent = copy.copy(getattr(lyr, parent_name))
                    parent._modules = dict(getattr(lyr, parent_name)._modules)
                    for name in self.targets:
                        if name in names:
                            parent._modules[name] = LoraLinear(parent._modules[name], mods[name])
                    twin._modules[parent_name] = parent
                twins.append(twin)
            self._twins = twins
        return self._twins

    # -- running a slice of the stack -----------------------------------------------------------------------
    @contextmanager
    def _stack(self, layers, final_norm: bool):
        prev_layers, prev_norm = self.body.layers, self.body.norm
        self.body.layers = nn.ModuleList(layers)
        if not final_norm:
            self.body.norm = nn.Identity()
        try:
            yield
        finally:
            self.body.layers, self.body.norm = prev_layers, prev_norm

    def _lower(self, layers, embeds, mask, position_ids):
        with self._stack(layers, final_norm=False):
            out = self.body(
                inputs_embeds=embeds,
                attention_mask=mask,
                position_ids=position_ids,
                use_cache=False,
                return_dict=True,
            )
        return out.last_hidden_state

    def audio_stream(self, frames: Tensor, valid: Tensor) -> Tensor:
        """Hidden states after the lower layers for ``frames`` (B, T, H); ``valid`` (B, T) marks real frames."""
        B, T, _ = frames.shape
        causal = torch.ones(T, T, dtype=torch.bool, device=frames.device).tril()[None]
        allowed = causal & valid.bool()[:, None, :]
        mask = torch.zeros(allowed.shape, dtype=frames.dtype, device=frames.device)
        mask = mask.masked_fill(~allowed, torch.finfo(frames.dtype).min).unsqueeze(1)
        pos = torch.arange(T, device=frames.device)[None].expand(B, T)
        return self._lower(self.twins(), frames, mask, pos)

    def text_stream(self, embeds: Tensor, mask: Tensor, position_ids: Tensor) -> Tensor:
        return self._lower(self.layers[: self.n_local], embeds, mask, position_ids)

    # -- training forward -----------------------------------------------------------------------------------
    def forward(
        self,
        embed_tokens,
        llm_forward,
        enc: Tensor,
        enc_lens: Tensor,
        input_tokens: Tensor,
        seg_ids: Tensor,
        order_ids: Tensor,
        prefix_len: Tensor,
        valid: Tensor,
        is_audio: Tensor,
        frame_index: Tensor,
        position_ids: Tensor,
        full_mask: Tensor,
    ):
        """One packed batch through both streams and the shared top. Returns the LM output of the top layers."""
        from nemo.collections.speechlm2.parts.script import build_script_mask

        B, T = input_tokens.shape
        H = enc.shape[-1]
        dtype = enc.dtype
        # audio stream over the utterance's frames
        Te = enc.shape[1]
        frame_ok = torch.arange(Te, device=enc.device)[None] < enc_lens[:, None]
        a_h = self.audio_stream(enc, frame_ok)  # (B, Te, H)
        # text stream over the compact text tokens
        idx, ok = compact_text_indices(is_audio, valid)
        g = lambda t: t.gather(1, idx)  # noqa: E731
        text_embeds = embed_tokens(g(input_tokens).where(ok, torch.zeros_like(idx)))
        mask_t = build_script_mask(g(seg_ids), g(order_ids), g(prefix_len), ok, dtype)
        t_h = self.text_stream(text_embeds, mask_t, g(position_ids))  # (B, Tt, H)
        # merge at layer n_local
        b_idx = torch.arange(B, device=idx.device)[:, None].expand_as(idx)
        full = t_h.new_zeros(B, T, H).index_put((b_idx[ok], idx[ok]), t_h[ok])
        fi = frame_index.clamp(min=0)
        in_range = (frame_index >= 0) & (frame_index < enc_lens[:, None])
        a_pad = a_h
        if int(fi.max().item()) >= Te:
            a_pad = F.pad(a_h, (0, 0, 0, int(fi.max().item()) - Te + 1))
        a_at = torch.gather(a_pad, 1, fi.unsqueeze(-1).expand(B, T, H))
        a_at = a_at * in_range.unsqueeze(-1).to(a_at.dtype)  # frames past the real audio are zero, as in decode
        full = torch.where(is_audio.unsqueeze(-1), a_at, full)
        with self._stack(self.layers[self.n_local :], final_norm=True):
            return llm_forward(
                inputs_embeds=full,
                attention_mask=full_mask,
                position_ids=position_ids,
                use_cache=False,
                return_dict=True,
            )

    # -- decode ---------------------------------------------------------------------------------------------
    @contextmanager
    def _inject(self, q_audio: Tensor, hidden: Tensor):
        def pre(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            new = torch.where(q_audio.unsqueeze(-1), hidden.to(h.dtype), h)
            if args:
                return (new,) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = new
            return args, kwargs

        handle = self.layers[self.n_local].register_forward_pre_hook(pre, with_kwargs=True)
        try:
            yield
        finally:
            handle.remove()

    def decode_context(
        self, q_audio: Tensor, k_audio: Tensor, k_valid: Tensor, dtype, inject: Optional[Tensor] = None
    ):
        """One decoder LLM call: lower layers text-blind and, at prefill, audio rows replaced at layer ``n_local``."""
        stack = ExitStack()
        stack.enter_context(
            swap_layer_masks(self.layers[: self.n_local], local_additive_mask(q_audio, k_audio, k_valid, dtype))
        )
        if inject is not None:
            stack.enter_context(self._inject(q_audio, inject))
        return stack
