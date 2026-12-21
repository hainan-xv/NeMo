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
"""The two-stream lower layers, checked against an EXPLICIT computation.

The code under test is the real training path (``ScriptSTTModel._setup_modality_layers`` and
``_training_llm_out``: masks, per-layer mask swap, hooks). The reference never uses any of it. With batch size 1 it
does literally what the design says:

1. run the text tokens alone, as a compact sequence, through the pristine layers ``[0, K)``;
2. run each branch's audio alone, as its own sequence, through the layers the audio stream is allowed to use
   (none for the bypass arm, ``[skip, K)`` with the LoRA MERGED into the weights otherwise);
3. concatenate the two streams back into packed order at layer ``K``;
4. run the shared layers ``[K, N)`` (LoRA merged) on the full sequence, then the final norm and the head.
"""
import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from nemo.collections.speechlm2.models.script_model import ScriptSTTModel
from nemo.collections.speechlm2.parts.script import ChunkSpec, build_packed_chunk_example, build_script_mask

VS, VE, EOT, INSTR = 100, 101, 102, [5, 6, 7]
N_LAYERS, K = 4, 3


def _tiny(seed=0):
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        attn_implementation="eager",
    )
    torch.manual_seed(seed)
    return Qwen3ForCausalLM(cfg).eval().float()


def _cfg(**over):
    base = dict(
        modality_local_layers=K,
        modality_text_blind=True,
        audio_bypass_local=False,
        modality_lora_rank=0,
        modality_lora_alpha=0.0,
        modality_lora_targets=None,
        audio_skip_layers=0,
        train_top_layers=-1,
        audio_whole_sequence=False,
        attn_backend="dense",
        loss_type="forced",
        twod_layout=False,
        bidirectional_audio=False,
        audio_history_chunks=0,
        audio_window_frames=0,
        train_mask_modes=None,
        modality_specific_qkv=False,
    )
    base.update(over)
    return SimpleNamespace(**base)


def _fake_model(llm, cfg):
    """A ScriptSTTModel with only what the training forward touches; every method under test is the real one."""
    m = ScriptSTTModel.__new__(ScriptSTTModel)
    nn.Module.__init__(m)
    m.llm = llm
    m.core_cfg = cfg
    m._cur_is_audio = None
    m._attn_backend = "dense"
    m._bidirectional_audio = False
    m._mask_mode = "normal"
    m._compress_audio = False
    m._gemma4 = False
    m._train_attn_ctx = None
    m._train_is_audio = None
    m._setup_modality_layers(K)
    return m


def _packed():
    chunks = [
        ChunkSpec(audio_len=2, target_ids=[20, 21]),
        ChunkSpec(audio_len=3, target_ids=[30]),
        ChunkSpec(audio_len=2, target_ids=[40, 41]),
    ]
    return build_packed_chunk_example(INSTR, chunks, VS, VE, EOT, supervise_eot=False)


def _embeds(llm, ex, frames):
    ids = ex.input_ids.clone()
    ids[ex.is_audio] = 0
    emb = llm.get_input_embeddings()(ids).clone()
    pos = ex.is_audio.nonzero(as_tuple=True)[0]
    emb[pos] = frames[: pos.numel()]
    return emb


def _batch(ex):
    T = ex.input_ids.numel()
    return SimpleNamespace(
        seg_ids=ex.seg_ids[None],
        order_ids=ex.order_ids[None],
        prefix_len=ex.prefix_len[None],
        valid=torch.ones(1, T, dtype=torch.bool),
        is_audio=ex.is_audio[None],
        position_ids=ex.position_ids[None],
        attn_plan=None,
    )


def _run_layers(model, ids, embeds, mask, pos, head=False):
    """Run ``model.model.layers[i] for i in ids`` on ``embeds`` using HF's own machinery. ``head`` adds norm + lm_head."""
    body = model.model
    prev_layers, prev_norm = body.layers, body.norm
    body.layers = nn.ModuleList([prev_layers[i] for i in ids])
    if not head:
        body.norm = nn.Identity()
    try:
        out = model if head else body
        res = out(inputs_embeds=embeds, attention_mask=mask, position_ids=pos, use_cache=False)
    finally:
        body.layers, body.norm = prev_layers, prev_norm
    return res.logits if head else res.last_hidden_state


def _merge_lora(llm_pristine, llm_with_lora):
    """A copy of the pristine model whose linears already contain ``W + scale * B @ A`` for every installed LoRA."""
    merged = copy.deepcopy(llm_pristine)
    for i, (dst, src) in enumerate(zip(merged.model.layers, llm_with_lora.model.layers)):
        for parent_name in ("self_attn", "mlp"):
            parent_dst, parent_src = getattr(dst, parent_name), getattr(src, parent_name)
            for name, mod in list(parent_src.named_children()):
                if name.startswith("lora_"):
                    lin = getattr(parent_dst, name[len("lora_") :])
                    lin.weight.data += mod.scale * (mod.B.data @ mod.A.data)
    return merged


@torch.no_grad()
def _reference_logits(pristine, merged, ex, emb, bypass, skip):
    T = ex.input_ids.numel()
    valid = torch.ones(1, T, dtype=torch.bool)
    pos = ex.position_ids
    # 1. text alone, compact, pristine layers [0, K)
    txt = (~ex.is_audio).nonzero(as_tuple=True)[0]
    mask_t = build_script_mask(
        ex.seg_ids[txt][None],
        ex.order_ids[txt][None],
        ex.prefix_len[txt][None],
        valid[:, : txt.numel()],
        torch.float32,
    )
    h_text = _run_layers(pristine, range(K), emb[txt][None], mask_t, pos[txt][None])[0]
    # 2. each branch's audio alone
    h = torch.zeros(T, emb.shape[-1])
    h[txt] = h_text
    for branch in ex.seg_ids[ex.is_audio].unique().tolist():
        rows = ((ex.seg_ids == branch) & ex.is_audio).nonzero(as_tuple=True)[0]
        x = emb[rows][None]
        if bypass:
            h[rows] = x[0]
            continue
        n = rows.numel()
        causal = torch.zeros(n, n).masked_fill(
            ~torch.ones(n, n, dtype=torch.bool).tril(), torch.finfo(torch.float32).min
        )
        h[rows] = _run_layers(merged, range(skip, K), x, causal[None, None], pos[rows][None])[0]
    # 3 + 4. concat in packed order, shared layers [K, N) + norm + head
    full = build_script_mask(ex.seg_ids[None], ex.order_ids[None], ex.prefix_len[None], valid, torch.float32)
    return _run_layers(merged, range(K, N_LAYERS), h[None], full, pos[None], head=True)[0]


ARMS = {
    "bypass": dict(audio_bypass_local=True, train_top_layers=1),
    "lora_skip2": dict(modality_lora_rank=4, modality_lora_alpha=8.0, audio_skip_layers=2, train_top_layers=0),
    "lora_skip1": dict(modality_lora_rank=4, modality_lora_alpha=8.0, audio_skip_layers=1, train_top_layers=0),
    "lora_skip0": dict(modality_lora_rank=4, modality_lora_alpha=8.0, train_top_layers=0),
}


def _setup(arm, seed=3):
    pristine = _tiny()
    llm = copy.deepcopy(pristine)
    model = _fake_model(llm, _cfg(**ARMS[arm]))
    torch.manual_seed(seed)
    if model._modality is not None:
        for p in model._modality.parameters():
            nn.init.normal_(p, std=0.3)  # LoRA starts as a no-op; randomise so the comparison has teeth
    ex = _packed()
    frames = torch.randn(int(ex.is_audio.sum()), llm.config.hidden_size, generator=torch.Generator().manual_seed(seed))
    return pristine, llm, model, ex, frames


@torch.no_grad()
@pytest.mark.parametrize("arm", list(ARMS))
def test_training_forward_equals_the_explicit_concat_reference(arm):
    pristine, llm, model, ex, frames = _setup(arm)
    emb = _embeds(llm, ex, frames)
    batch = _batch(ex)
    model._script_input_embeds = lambda b: emb[
        None
    ]  # the embedding build is tested elsewhere; the rest is the real path
    got = model._training_llm_out(batch)["logits"][0]
    merged = _merge_lora(pristine, llm)
    ref = _reference_logits(
        pristine, merged, ex, emb, bypass=arm == "bypass", skip=ARMS[arm].get("audio_skip_layers", 0)
    )
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


@torch.no_grad()
@pytest.mark.parametrize("arm", list(ARMS))
def test_the_comparison_is_sensitive_to_what_it_checks(arm):
    """If these differences were ~0 the equality above would prove nothing."""
    pristine, llm, model, ex, frames = _setup(arm)
    emb = _embeds(llm, ex, frames)
    batch = _batch(ex)
    model._script_input_embeds = lambda b: emb[None]
    got = model._training_llm_out(batch)["logits"][0]
    bypass, skip = arm == "bypass", ARMS[arm].get("audio_skip_layers", 0)
    merged = _merge_lora(pristine, llm)
    # (a) the audio changes the output
    other = _embeds(llm, ex, torch.randn(frames.shape, generator=torch.Generator().manual_seed(99)))
    assert (_reference_logits(pristine, merged, ex, other, bypass, skip) - got).abs().max() > 1e-3
    # (b) a reference that routes audio through the WRONG layers disagrees (skip off by one)
    if not bypass:
        wrong = _reference_logits(pristine, merged, ex, emb, bypass, max(skip - 1, 0) if skip else 1)
        assert (wrong - got).abs().max() > 1e-4
    # (c) text must not see audio below K: a reference with the audio streams swapped between branches disagrees
    swapped = emb.clone()
    a = ex.is_audio.nonzero(as_tuple=True)[0]
    swapped[a] = emb[a].flip(0)
    assert (_reference_logits(pristine, merged, ex, swapped, bypass, skip) - got).abs().max() > 1e-4


@torch.no_grad()
def test_real_path_matches_the_pristine_model_when_nothing_is_adapted():
    """Zero-initialised LoRA, text-only input positions: the text stream is exactly the frozen LLM."""
    pristine = _tiny()
    llm = copy.deepcopy(pristine)
    model = _fake_model(llm, _cfg(**ARMS["lora_skip2"]))  # LoRA B == 0
    ex = _packed()
    emb = _embeds(llm, ex, torch.randn(int(ex.is_audio.sum()), llm.config.hidden_size))
    model._script_input_embeds = lambda b: emb[None]
    got = model._training_llm_out(_batch(ex))["logits"][0]
    ref = _reference_logits(pristine, pristine, ex, emb, bypass=False, skip=2)
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


@torch.no_grad()
def test_lora_top_false_keeps_lora_off_the_shared_layers_and_matches_the_reference():
    """Run B'': audio LoRA only in [skip, K); the top layers are the plain (here: trained-directly) base weights."""
    pristine = _tiny()
    llm = copy.deepcopy(pristine)
    cfg = _cfg(modality_lora_rank=4, modality_lora_alpha=8.0, audio_skip_layers=2, train_top_layers=1)
    cfg.modality_lora_top = False
    model = _fake_model(llm, cfg)
    names = [n for n, _ in model._modality.named_parameters()] if hasattr(model._modality, "named_parameters") else []
    for i, lyr in enumerate(llm.model.layers):
        has = any(
            n.startswith("lora_") for n, _ in list(lyr.self_attn.named_children()) + list(lyr.mlp.named_children())
        )
        assert has == (2 <= i < K), f"layer {i}: LoRA present={has}"
    for p in model._modality.parameters():
        nn.init.normal_(p, std=0.3)
    ex = _packed()
    emb = _embeds(
        llm,
        ex,
        torch.randn(int(ex.is_audio.sum()), llm.config.hidden_size, generator=torch.Generator().manual_seed(5)),
    )
    model._script_input_embeds = lambda b: emb[None]
    got = model._training_llm_out(_batch(ex))["logits"][0]
    ref = _reference_logits(pristine, _merge_lora(pristine, llm), ex, emb, bypass=False, skip=2)
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)
    # the top layer is trainable, the frozen lower layers are not
    assert all(p.requires_grad for p in llm.model.layers[N_LAYERS - 1].parameters())
    assert not any(p.requires_grad for p in llm.model.layers[0].parameters())
