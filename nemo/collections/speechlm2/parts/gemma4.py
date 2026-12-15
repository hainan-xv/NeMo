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
"""Gemma 4 (E2B / E4B) as the SCRIPT LLM.

SCRIPT was written against Qwen-style decoders: it feeds ``inputs_embeds`` (text rows mixed with projected audio
frames), builds its own 4D attention mask, and reads logits from the hidden states through ``lm_head``. Gemma 4
differs in four ways that each break that silently, so each is handled here, in one place:

1. **Checkpoint layout.** ``google/gemma-4-*`` is a multimodal checkpoint: the text weights live under
   ``model.language_model.``. ``AutoModelForCausalLM.from_pretrained`` on it builds a text model and finds NONE of
   those keys, i.e. loads a randomly initialised model with no error. :func:`load_gemma4_text` remaps them and
   refuses anything but the expected leftovers.
2. **Per-layer embeddings (PLE).** Every layer receives a token-identity vector from a second, huge table
   (``embed_tokens_per_layer``). With ``inputs_embeds`` and no ``input_ids`` HF tries to recover the ids by exact
   row matching and raises on the first audio frame. :func:`install_ple_lookup` replaces that with a tolerant,
   chunked nearest-row lookup: rows that are not a token embedding (audio) get the pad id, which is what HF's own
   multimodal wrapper does for image/audio positions.
3. **Sliding-window layers.** 28 of 35 layers attend only the last ``sliding_window`` positions. HF builds that mask
   itself, but a 4D mask passed in (SCRIPT's) is used for EVERY layer, silently making them global.
   :func:`per_layer_type_masks` returns the ``{"full_attention", "sliding_attention"}`` dict HF accepts.
4. **Final-logit soft-capping.** ``logits = cap * tanh(logits / cap)`` is applied inside ``Gemma4ForCausalLM.forward``
   and so is MISSING wherever SCRIPT reads hidden states through ``lm_head`` directly. :func:`softcap` is that op.

Needs ``transformers >= 5.5``.
"""
import json
import os
from typing import Dict, Optional

import torch
from torch import Tensor, nn

_TEXT_PREFIXES = ("model.language_model.", "language_model.model.")
# Layers past ``first_kv_shared`` reuse an earlier layer's K/V and so have no k/v projections of their own;
# the checkpoint still carries them.
_SHARED_KV_SUFFIXES = ("self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.k_norm.weight")


def is_gemma4_config(config) -> bool:
    return getattr(config, "model_type", None) in ("gemma4", "gemma4_text")


def is_gemma4(llm: nn.Module) -> bool:
    return is_gemma4_config(getattr(llm, "config", None))


def _checkpoint_tensors(path: str):
    """Yield ``(name, tensor)`` from a single-file or sharded safetensors checkpoint."""
    from safetensors import safe_open

    index = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(index):
        files = sorted(set(json.load(open(index))["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    for fn in files:
        with safe_open(os.path.join(path, fn), "pt") as f:
            for k in f.keys():
                yield k, f.get_tensor(k)


def load_gemma4_text(path: str, dtype=torch.bfloat16, pretrained_weights: bool = True) -> nn.Module:
    """Text-only ``Gemma4ForCausalLM`` from a (multimodal) Gemma 4 checkpoint directory."""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(path)
    text_cfg = getattr(config, "text_config", None) or config
    model = AutoModelForCausalLM.from_config(text_cfg, dtype=dtype)
    if not pretrained_weights:
        return model

    sd, n_seen = {}, 0
    for name, tensor in _checkpoint_tensors(path):
        n_seen += 1
        for pre in _TEXT_PREFIXES:
            if name.startswith(pre):
                sd["model." + name[len(pre) :]] = tensor
                break
        else:
            if name.startswith("model.") and not name.startswith(("model.vision", "model.audio", "model.embed_")):
                sd[name] = tensor  # already a text-only checkpoint
            elif name == "lm_head.weight":
                sd[name] = tensor
    if not sd:
        raise ValueError(f"no text-model weights found in {path} ({n_seen} tensors)")

    result = model.load_state_dict(sd, strict=False)
    model.tie_weights()
    first_shared = text_cfg.num_hidden_layers - int(getattr(text_cfg, "num_kv_shared_layers", 0) or 0)

    def _expected_unexpected(key: str) -> bool:
        parts = key.split(".")
        return (
            len(parts) > 4
            and parts[1] == "layers"
            and parts[2].isdigit()
            and int(parts[2]) >= first_shared
            and ".".join(parts[3:]) in _SHARED_KV_SUFFIXES
        )

    bad_unexpected = [k for k in result.unexpected_keys if not _expected_unexpected(k)]
    tied_ok = bool(getattr(text_cfg, "tie_word_embeddings", False))
    bad_missing = [k for k in result.missing_keys if not (k == "lm_head.weight" and tied_ok)]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"Gemma 4 text weights did not load cleanly from {path}: "
            f"missing={bad_missing[:8]} (+{max(0, len(bad_missing) - 8)}), "
            f"unexpected={bad_unexpected[:8]} (+{max(0, len(bad_unexpected) - 8)}). "
            "Training from this would silently start from random weights."
        )
    return model


@torch.no_grad()
def _ids_from_embeds(embeds: Tensor, embed_tokens: nn.Module, pad_id: int, chunk: int = 2048, rtol: float = 1e-2):
    """Token id of every row of ``embeds`` that IS a (scaled) token embedding; ``pad_id`` for the rest."""
    B, L, H = embeds.shape
    weight = embed_tokens.weight
    scale = embed_tokens.embed_scale.to(weight.dtype) if hasattr(embed_tokens, "embed_scale") else 1.0
    flat = embeds.reshape(-1, H)
    wnorm2 = torch.linalg.vector_norm(weight, dim=1, dtype=torch.float32).square()
    out = torch.full((flat.shape[0],), pad_id, dtype=torch.long, device=embeds.device)
    for i in range(0, flat.shape[0], chunk):
        q = flat[i : i + chunk]
        # nearest row of (weight * scale) in L2: argmax_j  q . w_j * scale - 0.5 * scale^2 |w_j|^2
        s = float(scale)
        score = (q.to(weight.dtype) @ weight.T).float() * s - 0.5 * (s * s) * wnorm2
        idx = score.argmax(dim=-1)
        recon = weight[idx] * scale
        err = (q.float() - recon.float()).norm(dim=-1) / recon.float().norm(dim=-1).clamp_min(1e-6)
        out[i : i + chunk] = torch.where(err < rtol, idx, torch.full_like(idx, pad_id))
    return out.view(B, L)


def install_ple_lookup(llm: nn.Module, embed_tokens: nn.Module, chunk: int = 2048) -> bool:
    """Make ``llm.model.get_per_layer_inputs`` tolerant of ``inputs_embeds`` that are not all token embeddings.

    ``embed_tokens`` is passed in because SCRIPT moves it out of ``llm.model``. Returns False for non-Gemma-4 LLMs.
    """
    core = getattr(llm, "model", None)
    if core is None or not is_gemma4(llm) or not getattr(core, "hidden_size_per_layer_input", 0):
        return False
    n_layers, ple_dim = core.config.num_hidden_layers, core.hidden_size_per_layer_input
    pad_id = int(core.config.pad_token_id or 0)

    def get_per_layer_inputs(input_ids: Optional[Tensor], inputs_embeds: Optional[Tensor]) -> Tensor:
        if input_ids is None:
            input_ids = _ids_from_embeds(inputs_embeds, embed_tokens, pad_id, chunk)
        return core.embed_tokens_per_layer(input_ids).reshape(*input_ids.shape, n_layers, ple_dim)

    core.get_per_layer_inputs = get_per_layer_inputs
    return True


def softcap(logits: Tensor, cap: Optional[float]) -> Tensor:
    """Gemma's final-logit soft-capping; identity when ``cap`` is None."""
    if not cap:
        return logits
    return torch.tanh(logits / cap) * cap


def per_layer_type_masks(mask: Tensor, position_ids: Tensor, sliding_window: int) -> Dict[str, Tensor]:
    """``{"full_attention": mask, "sliding_attention": mask limited to the last ``sliding_window`` positions}``.

    ``mask`` is a 4D ``(B, 1, Lq, Lk)`` additive float mask (0 = attend) or a bool mask (True = attend), as
    ``build_script_mask`` produces. Distance is measured in LOGICAL positions (``position_ids``), not array
    indices: a branch's positions restart after the spine, and that is the distance the model was trained on.
    """
    if mask.dim() != 4:
        raise ValueError(f"expected a 4D mask, got shape {tuple(mask.shape)}")
    far = (position_ids[:, :, None] - position_ids[:, None, :]) >= int(sliding_window)  # (B, Lq, Lk)
    far = far[:, None]
    if mask.dtype == torch.bool:
        sliding = mask & ~far
    else:
        sliding = mask.masked_fill(far, torch.finfo(mask.dtype).min)
    return {"full_attention": mask, "sliding_attention": sliding}
