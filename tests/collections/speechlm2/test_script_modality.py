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
"""SCRIPT with two-stream lower layers: text and audio are disjoint below layer K and meet there."""
from contextlib import contextmanager

import pytest
import torch

from nemo.collections.speechlm2.models.script_model import ScriptSTTModel
from nemo.collections.speechlm2.parts.script import (
    IGNORE_INDEX,
    ChunkSpec,
    batched_stream_decode_script,
    build_packed_chunk_example,
    build_script_mask,
    collate_packed_chunk_examples,
)
from nemo.collections.speechlm2.parts.script_modality import (
    ModalityLayers,
    freeze_all_but_top_layers,
    local_additive_mask,
)

from .test_script import EOT, VE, VS, _tiny_qwen3

INSTR = [5, 6, 7]
K = 2  # the tiny model has 3 layers, so layer 2 is the shared "top"


class _Holder:
    value = None


def _install(model, kind, n_local=K, seed=1, skip=0):
    holder = _Holder()
    kw = dict(bypass=True) if kind == "bypass" else dict(lora_rank=4, lora_alpha=8.0, skip_layers=skip)
    ml = ModalityLayers(model.model.layers, n_local, mask_fn=lambda: holder.value, **kw)
    torch.manual_seed(seed)
    for p in ml.parameters():
        torch.nn.init.normal_(p, std=0.3)  # B starts at zero; randomise so tests have teeth

    @contextmanager
    def publish(m):
        prev, holder.value = holder.value, m
        try:
            yield
        finally:
            holder.value = prev

    return ml, publish


def _chunks():
    return [
        ChunkSpec(audio_len=2, target_ids=[20, 21]),
        ChunkSpec(audio_len=3, target_ids=[30]),
        ChunkSpec(audio_len=2, target_ids=[40, 41, 42]),
    ]


def _embeds(model, ex, frames):
    ids = ex.input_ids.clone()
    ids[ex.is_audio] = 0
    emb = model.get_input_embeddings()(ids).clone()
    pos = ex.is_audio.nonzero(as_tuple=True)[0]
    emb[pos] = frames[ex.audio_frame_index[pos]]
    return emb


def _forward(model, ml, publish, ex, emb):
    valid = torch.ones(1, ex.input_ids.numel(), dtype=torch.bool)
    args = (ex.seg_ids[None], ex.order_ids[None], ex.prefix_len[None], valid)
    full = build_script_mask(*args, torch.float32)
    local = build_script_mask(
        *args, torch.float32, is_audio=ex.is_audio[None], text_only=True, bidirectional_audio=False
    )
    with publish(ex.is_audio[None]), ml.local_mask(local):
        return model(inputs_embeds=emb[None], attention_mask=full, position_ids=ex.position_ids[None]).logits[0]


def _packed():
    return build_packed_chunk_example(INSTR, _chunks(), VS, VE, EOT, supervise_eot=False)


@torch.no_grad()
@pytest.mark.parametrize("kind", ["bypass", "lora"])
def test_decode_matches_teacher_forced_two_stream(kind):
    """The decoder's per-call masks and published audio rows reproduce the training forward."""
    model = _tiny_qwen3()
    H = model.config.hidden_size
    ml, publish = _install(model, kind)
    torch.manual_seed(5)
    cs = 2
    frames = torch.randn(6, H)

    emitted, chunk_ids = batched_stream_decode_script(
        llm=model,
        embed_tokens=model.get_input_embeddings(),
        instruction_ids_list=[INSTR],
        frames_list=[frames],
        chunk_size=cs,
        vision_start_id=VS,
        vision_end_id=VE,
        eot_id=EOT,
        pad_id=0,
        max_new_tokens=4,
        return_chunk_ids=True,
        modality_ctx=lambda q, k, v: ml.decode_context(publish, q, k, v, torch.float32),
    )
    per_chunk = [[] for _ in range(3)]
    for tok, k in zip(emitted[0], chunk_ids[0]):
        per_chunk[k].append(tok)
    packed = build_packed_chunk_example(
        INSTR, [ChunkSpec(audio_len=cs, target_ids=t) for t in per_chunk], VS, VE, EOT, supervise_eot=False
    )
    logits = _forward(model, ml, publish, packed, _embeds(model, packed, frames))
    sup = (packed.target_ids != IGNORE_INDEX).nonzero(as_tuple=True)[0]
    assert sup.numel() > 0
    torch.testing.assert_close(logits[sup].argmax(-1), packed.target_ids[sup])


@torch.no_grad()
def test_decode_without_the_context_differs_so_the_parity_test_has_teeth():
    model = _tiny_qwen3()
    H = model.config.hidden_size
    ml, publish = _install(model, "lora")
    packed = _packed()
    frames = torch.randn(int(packed.audio_frame_index.max()) + 1, H, generator=torch.Generator().manual_seed(5))
    emb = _embeds(model, packed, frames)
    with_ctx = _forward(model, ml, publish, packed, emb)
    full = build_script_mask(
        packed.seg_ids[None],
        packed.order_ids[None],
        packed.prefix_len[None],
        torch.ones(1, packed.input_ids.numel(), dtype=torch.bool),
        torch.float32,
    )
    with publish(packed.is_audio[None]):  # same hooks, but the ordinary mask in every layer
        plain = model(inputs_embeds=emb[None], attention_mask=full, position_ids=packed.position_ids[None]).logits[0]
    assert (with_ctx - plain).abs().max() > 1e-3


@torch.no_grad()
def test_lora_is_a_noop_at_init_and_text_rows_never_change_below_k():
    model = _tiny_qwen3()
    H = model.config.hidden_size
    packed = _packed()
    frames = torch.randn(int(packed.audio_frame_index.max()) + 1, H)
    emb = _embeds(model, packed, frames)

    base = _forward_no_hooks(model, packed, emb)  # the frozen LLM, before any hook exists
    holder = _Holder()
    ml = ModalityLayers(model.model.layers, 3, mask_fn=lambda: holder.value, lora_rank=4)  # ALL layers local

    @contextmanager
    def publish(m):
        holder.value = m
        try:
            yield
        finally:
            holder.value = None

    out0 = _forward(model, ml, publish, packed, emb)
    spine = packed.seg_ids == 0
    # zero-initialised B => identical to the frozen model (spine rows see no audio at any layer)
    torch.testing.assert_close(out0[spine], base[spine])
    for p in ml.parameters():
        torch.nn.init.normal_(p, std=0.3)
    out1 = _forward(model, ml, publish, packed, emb)
    # trained LoRA only touches audio rows, and text is blind to them, so every text row is unchanged
    text = ~packed.is_audio
    torch.testing.assert_close(out1[text], base[text])
    assert (out1[packed.is_audio] - base[packed.is_audio]).abs().max() > 1e-3


def _forward_no_hooks(model, ex, emb):
    valid = torch.ones(1, ex.input_ids.numel(), dtype=torch.bool)
    local = build_script_mask(
        ex.seg_ids[None],
        ex.order_ids[None],
        ex.prefix_len[None],
        valid,
        torch.float32,
        is_audio=ex.is_audio[None],
        text_only=True,
        bidirectional_audio=False,
    )
    return model(inputs_embeds=emb[None], attention_mask=local, position_ids=ex.position_ids[None]).logits[0]


@torch.no_grad()
def test_bypass_passes_audio_through_the_lower_layers_and_text_never_sees_audio():
    model = _tiny_qwen3()
    H = model.config.hidden_size
    ml, publish = _install(model, "bypass")
    packed = _packed()
    n_frames = int(packed.audio_frame_index.max()) + 1
    frames_a, frames_b = torch.randn(n_frames, H), torch.randn(n_frames, H)
    layer_out = {}

    def grab(i):
        def hook(mod, args, kwargs, out):
            layer_out[i] = (out[0] if isinstance(out, tuple) else out).detach().clone()

        return hook

    hs = [model.model.layers[i].register_forward_hook(grab(i), with_kwargs=True) for i in range(3)]
    # registered AFTER the bypass hook, so it sees the bypassed output
    emb_a = _embeds(model, packed, frames_a)
    _forward(model, ml, publish, packed, emb_a)
    out_a = dict(layer_out)
    _forward(model, ml, publish, packed, _embeds(model, packed, frames_b))
    out_b = dict(layer_out)
    for h in hs:
        h.remove()
    aud, txt = packed.is_audio, ~packed.is_audio
    for i in range(K):
        torch.testing.assert_close(out_a[i][0][aud], emb_a[aud])  # audio is untouched below K
        torch.testing.assert_close(out_a[i][0][txt], out_b[i][0][txt])  # text is blind to the audio values
    assert (out_a[K][0][txt] - out_b[K][0][txt]).abs().max() > 1e-4  # ...until layer K


def test_flex_predicate_matches_the_dense_text_only_rule():
    ex = _packed()
    batch = collate_packed_chunk_examples([ex], pad_id=0)
    mod = ScriptSTTModel._script_mask_mod_local(batch, False, True)
    T = ex.input_ids.numel()
    q = torch.arange(T)[:, None].expand(T, T)
    kv = torch.arange(T)[None, :].expand(T, T)
    got = mod(torch.zeros(T, T, dtype=torch.long), None, q, kv)
    dense = build_script_mask(
        ex.seg_ids[None],
        ex.order_ids[None],
        ex.prefix_len[None],
        torch.ones(1, T, dtype=torch.bool),
        torch.float32,
        is_audio=ex.is_audio[None],
        text_only=True,
        bidirectional_audio=False,
    )[0, 0]
    assert torch.equal(got, dense == 0)


def test_flex_predicate_without_text_blind_still_lets_text_read_audio():
    ex = _packed()
    batch = collate_packed_chunk_examples([ex], pad_id=0)
    T = ex.input_ids.numel()
    q = torch.arange(T)[:, None].expand(T, T)
    kv = torch.arange(T)[None, :].expand(T, T)
    b0 = torch.zeros(T, T, dtype=torch.long)
    blind = ScriptSTTModel._script_mask_mod_local(batch, False, True)(b0, None, q, kv)
    legacy = ScriptSTTModel._script_mask_mod_local(batch, False, False)(b0, None, q, kv)
    text_q_audio_k = (~ex.is_audio)[:, None] & ex.is_audio[None, :]
    assert legacy[text_q_audio_k].any() and not blind[text_q_audio_k].any()
    assert torch.equal(blind & ~text_q_audio_k, legacy & ~text_q_audio_k)


def test_local_additive_mask_prefill_and_step():
    q_aud = torch.tensor([[False, False, True, True, False]])
    valid = torch.tensor([[True] * 5])
    m = local_additive_mask(q_aud, q_aud, valid, torch.float32)[0, 0] == 0
    expected = torch.tensor(
        [
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [1, 1, 0, 0, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(m, expected)
    # one new text token against the cache == the last row
    step = local_additive_mask(q_aud[:, -1:], q_aud, valid, torch.float32)[0, 0, 0] == 0
    assert torch.equal(step, expected[-1])


def test_left_padding_is_masked():
    q = torch.tensor([[False, False, True]])
    valid = torch.tensor([[False, True, True]])
    m = local_additive_mask(q, q, valid, torch.float32)[0, 0] == 0
    assert not m[:, 0].any()


def test_freeze_all_but_top_layers():
    model = _tiny_qwen3()
    ml, _ = _install(model, "lora")
    freeze_all_but_top_layers(model.model, model.model.layers, 1)
    assert all(not p.requires_grad for p in model.model.layers[0].self_attn.q_proj.parameters())
    assert all(p.requires_grad for p in model.model.layers[2].self_attn.q_proj.parameters())
    assert all(p.requires_grad for p in model.model.norm.parameters())


def test_construction_guards():
    model = _tiny_qwen3()
    with pytest.raises(ValueError, match="installs nothing|bypass or lora_rank"):
        ModalityLayers(model.model.layers, K, mask_fn=lambda: None)
    with pytest.raises(ValueError, match="unknown LoRA targets"):
        ModalityLayers(model.model.layers, K, mask_fn=lambda: None, lora_rank=2, lora_targets=["nope"])
    ml = ModalityLayers(model.model.layers, K, mask_fn=lambda: None, bypass=True)
    with pytest.raises(ValueError, match="without is_audio published"):
        model(inputs_embeds=torch.randn(1, 3, model.config.hidden_size))
    for h in ml.handles:
        h.remove()


def test_per_layer_masks_with_the_top_level_full_mask_matches_manual_substitution():
    """The training call convention: a (local, full) pair, layers wrapped, and ONLY the full mask passed on top."""
    import types

    from nemo.collections.speechlm2.models.script_model import _top_level_mask

    model = _tiny_qwen3()
    ml, publish = _install(model, "bypass")
    packed = _packed()
    emb = _embeds(model, packed, torch.randn(int(packed.audio_frame_index.max()) + 1, model.config.hidden_size))
    valid = torch.ones(1, packed.input_ids.numel(), dtype=torch.bool)
    args = (packed.seg_ids[None], packed.order_ids[None], packed.prefix_len[None], valid)
    full = build_script_mask(*args, torch.float32)
    local = build_script_mask(
        *args, torch.float32, is_audio=packed.is_audio[None], text_only=True, bidirectional_audio=False
    )
    ref = _forward(model, ml, publish, packed, emb)

    fake = types.SimpleNamespace(
        core_cfg=types.SimpleNamespace(modality_local_layers=K), _llm_core_layers=lambda: model.model.layers
    )
    pair = (local, full)
    with publish(packed.is_audio[None]), ScriptSTTModel._per_layer_masks(fake, pair):
        got = model(
            inputs_embeds=emb[None], attention_mask=_top_level_mask(pair), position_ids=packed.position_ids[None]
        ).logits[0]
    torch.testing.assert_close(got, ref)
    assert _top_level_mask(full) is full


def test_every_per_layer_masks_call_site_passes_the_top_level_full_mask():
    import inspect
    import re

    from nemo.collections.speechlm2.models import script_model

    src = inspect.getsource(script_model.ScriptSTTModel)
    blocks = re.findall(r"self\._per_layer_masks\(mask\),.*?return_dict=True,", src, flags=re.S)
    assert len(blocks) == 3
    for b in blocks:
        assert "attention_mask=_top_level_mask(mask)" in b, b


# ---------------------------------------------------------------------------
# Run C: audio as ONE causal stream over the whole utterance, text as a compact stream
# ---------------------------------------------------------------------------


def _tower(model, seed=1):
    from nemo.collections.speechlm2.parts.script_modality import TwoTower

    tt = TwoTower(model, model.model.layers, K, lora_rank=4, lora_alpha=8.0)
    torch.manual_seed(seed)
    for p in tt.parameters():
        torch.nn.init.normal_(p, std=0.3)
    return tt


def _tower_logits(model, tt, ex, enc):
    T = ex.input_ids.numel()
    valid = torch.ones(1, T, dtype=torch.bool)
    full = build_script_mask(ex.seg_ids[None], ex.order_ids[None], ex.prefix_len[None], valid, torch.float32)
    fi = ex.is_audio[None].long().cumsum(dim=1) - 1
    out = tt.forward(
        model.get_input_embeddings(),
        model,
        enc[None],
        torch.tensor([enc.shape[0]]),
        ex.input_ids[None],
        ex.seg_ids[None],
        ex.order_ids[None],
        ex.prefix_len[None],
        valid,
        ex.is_audio[None],
        fi,
        ex.position_ids[None],
        full,
    )
    return out.logits[0]


@torch.no_grad()
@pytest.mark.parametrize("n_frames", [6, 5])  # 5 => the last chunk is partial and padded with zero rows
def test_whole_sequence_decode_matches_the_training_forward(n_frames):
    model = _tiny_qwen3()
    H = model.config.hidden_size
    tt = _tower(model)
    torch.manual_seed(5)
    cs = 2
    frames = torch.randn(n_frames, H)

    def ctx(q, k, v, inject=None):
        return tt.decode_context(q, k, v, torch.float32, inject=inject)

    emitted, chunk_ids = batched_stream_decode_script(
        llm=model,
        embed_tokens=model.get_input_embeddings(),
        instruction_ids_list=[INSTR],
        frames_list=[frames],
        chunk_size=cs,
        vision_start_id=VS,
        vision_end_id=VE,
        eot_id=EOT,
        pad_id=0,
        max_new_tokens=4,
        return_chunk_ids=True,
        modality_ctx=ctx,
        audio_tower=lambda f, lens: tt.audio_stream(f, torch.arange(f.shape[1])[None] < lens[:, None]),
    )
    per_chunk = [[] for _ in range(3)]
    for tok, k in zip(emitted[0], chunk_ids[0]):
        per_chunk[k].append(tok)
    packed = build_packed_chunk_example(
        INSTR, [ChunkSpec(audio_len=cs, target_ids=t) for t in per_chunk], VS, VE, EOT, supervise_eot=False
    )
    logits = _tower_logits(model, tt, packed, frames)
    sup = (packed.target_ids != IGNORE_INDEX).nonzero(as_tuple=True)[0]
    assert sup.numel() > 0
    torch.testing.assert_close(logits[sup].argmax(-1), packed.target_ids[sup])


@torch.no_grad()
def test_audio_stream_is_causal_over_the_whole_utterance():
    model = _tiny_qwen3()
    H = model.config.hidden_size
    tt = _tower(model)
    torch.manual_seed(2)
    a = torch.randn(1, 8, H)
    valid = torch.ones(1, 8, dtype=torch.bool)
    base = tt.audio_stream(a, valid)
    b = a.clone()
    b[:, 5:] = torch.randn(1, 3, H)  # change only LATER frames
    later = tt.audio_stream(b, valid)
    torch.testing.assert_close(later[:, :5], base[:, :5])  # earlier frames cannot see them
    assert (later[:, 5:] - base[:, 5:]).abs().max() > 1e-4
    c = a.clone()
    c[:, 0] = torch.randn(1, H)  # change the FIRST frame: every later frame, in any chunk, must notice
    assert (tt.audio_stream(c, valid)[:, 7] - base[:, 7]).abs().max() > 1e-4


@torch.no_grad()
def test_padded_frames_do_not_leak_into_real_ones():
    model = _tiny_qwen3()
    H = model.config.hidden_size
    tt = _tower(model)
    torch.manual_seed(3)
    a = torch.randn(1, 6, H)
    valid = torch.tensor([[True] * 4 + [False] * 2])
    out1 = tt.audio_stream(a, valid)
    b = a.clone()
    b[:, 4:] = torch.randn(1, 2, H)
    torch.testing.assert_close(tt.audio_stream(b, valid)[:, :4], out1[:, :4])


def test_compact_text_indices_keeps_text_in_order_and_drops_audio_and_padding():
    from nemo.collections.speechlm2.parts.script_modality import compact_text_indices

    is_audio = torch.tensor([[0, 1, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=torch.bool)
    valid = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]], dtype=torch.bool)
    idx, ok = compact_text_indices(is_audio, valid)
    assert idx.shape == (2, 3)
    assert idx[0, :3].tolist() == [0, 3, 4] and ok[0].tolist() == [True, True, True]
    assert idx[1, :3].tolist() == [0, 1, 3] and ok[1].tolist() == [True, True, True]
    valid2 = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 0, 1, 0, 0, 0]], dtype=torch.bool)
    idx, ok = compact_text_indices(is_audio, valid2)
    assert ok.sum(1).tolist() == [2, 1] and idx[0, :2].tolist() == [0, 3] and idx[1, :1].tolist() == [0]


def test_gradients_reach_only_the_lora_and_the_encoder_frames():
    model = _tiny_qwen3()
    H = model.config.hidden_size
    for p in model.parameters():
        p.requires_grad_(False)
    tt = _tower(model)
    packed = _packed()
    enc = torch.randn(int(packed.is_audio.sum()), H, requires_grad=True)
    _tower_logits(model, tt, packed, enc).logsumexp(-1).sum().backward()
    assert enc.grad is not None and enc.grad.abs().sum() > 0
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in tt.lower_lora.parameters())
    assert all(p.grad is None for p in model.model.layers[0].self_attn.q_proj.parameters())


def test_twins_share_the_frozen_weights_and_leave_the_model_unchanged():
    model = _tiny_qwen3()
    before = [k for k, _ in model.named_parameters()]
    tt = _tower(model)
    twins = tt.twins()
    assert twins[0].self_attn.q_proj.base is model.model.layers[0].self_attn.q_proj
    assert [k for k, _ in model.named_parameters() if "lora_" not in k] == before
    assert model.model.layers[0].self_attn.q_proj.__class__.__name__ == "Linear"  # original untouched
    assert len(model.model.layers) == 3 and not isinstance(model.model.norm, torch.nn.Identity)


# ---------------------------------------------------------------------------
# Run B': audio skips the first ``skip`` lower layers and runs only the last (n_local - skip) of them with LoRA
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_skip_layers_decode_matches_teacher_forced():
    model = _tiny_qwen3()
    H = model.config.hidden_size
    ml, publish = _install(model, "lora", n_local=K, skip=1)
    torch.manual_seed(5)
    frames = torch.randn(6, H)
    emitted, chunk_ids = batched_stream_decode_script(
        llm=model,
        embed_tokens=model.get_input_embeddings(),
        instruction_ids_list=[INSTR],
        frames_list=[frames],
        chunk_size=2,
        vision_start_id=VS,
        vision_end_id=VE,
        eot_id=EOT,
        pad_id=0,
        max_new_tokens=4,
        return_chunk_ids=True,
        modality_ctx=lambda q, k, v: ml.decode_context(publish, q, k, v, torch.float32),
    )
    per_chunk = [[] for _ in range(3)]
    for tok, k in zip(emitted[0], chunk_ids[0]):
        per_chunk[k].append(tok)
    packed = build_packed_chunk_example(
        INSTR, [ChunkSpec(audio_len=2, target_ids=t) for t in per_chunk], VS, VE, EOT, supervise_eot=False
    )
    logits = _forward(model, ml, publish, packed, _embeds(model, packed, frames))
    sup = (packed.target_ids != IGNORE_INDEX).nonzero(as_tuple=True)[0]
    assert sup.numel() > 0
    torch.testing.assert_close(logits[sup].argmax(-1), packed.target_ids[sup])


@torch.no_grad()
def test_skip_layers_bypass_then_lora_then_shared():
    model = _tiny_qwen3()
    H = model.config.hidden_size
    ml, publish = _install(model, "lora", n_local=K, skip=1)
    layers = model.model.layers
    # no LoRA exists in the skipped layer; the audio-only layer and the shared top layer both have one
    assert not hasattr(layers[0].self_attn, "lora_q_proj")
    assert hasattr(layers[1].self_attn, "lora_q_proj") and hasattr(layers[2].self_attn, "lora_q_proj")
    packed = _packed()
    emb = _embeds(model, packed, torch.randn(int(packed.audio_frame_index.max()) + 1, H))
    out = {}
    hs = [
        layers[i].register_forward_hook(
            lambda m, a, kw, o, i=i: out.__setitem__(i, (o[0] if isinstance(o, tuple) else o)), with_kwargs=True
        )
        for i in range(3)
    ]
    _forward(model, ml, publish, packed, emb)
    for h in hs:
        h.remove()
    aud = packed.is_audio
    torch.testing.assert_close(out[0][0][aud], emb[aud])  # skipped: audio is exactly the embedding
    assert (out[1][0][aud] - emb[aud]).abs().max() > 1e-4  # the audio-only layer ran


def test_skip_layers_guards():
    model = _tiny_qwen3()
    with pytest.raises(ValueError, match="skip_layers"):
        ModalityLayers(model.model.layers, K, mask_fn=lambda: None, lora_rank=2, skip_layers=K)  # nothing left to run
    with pytest.raises(ValueError, match="skip_layers"):
        ModalityLayers(model.model.layers, K, mask_fn=lambda: None, bypass=True, skip_layers=1)


def test_lora_lr_group_scales_only_lora_parameters():
    import types

    from nemo.collections.speechlm2.parts.optim_setup import _with_lora_lr_group

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)
            self.audio_tower_lora = torch.nn.ModuleList([torch.nn.Linear(4, 2)])

    m = M()
    m.cfg = types.SimpleNamespace(optimizer=types.SimpleNamespace(lr=1e-4))
    groups = _with_lora_lr_group(m, list(m.parameters()), 10.0)
    assert len(groups) == 2 and "lr" not in groups[0] and groups[1]["lr"] == pytest.approx(1e-3)
    assert len(groups[0]["params"]) == 2 and len(groups[1]["params"]) == 2
    opt = torch.optim.AdamW(groups, lr=1e-4)
    assert [g["lr"] for g in opt.param_groups] == [pytest.approx(1e-4), pytest.approx(1e-3)]
    m.proj = None
    m.audio_tower_lora = None
    with pytest.raises(ValueError, match="lora"):
        _with_lora_lr_group(m, [torch.nn.Parameter(torch.zeros(1))], 10.0)
