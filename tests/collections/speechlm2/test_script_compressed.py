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
"""SCRIPT with a window compressor: every branch's audio window becomes ONE LLM slot."""
import types

import pytest
import torch

from nemo.collections.speechlm2.data.streaming_stt_dataset import AUDIO_TOKEN_IDX, IGNORE_INDEX
from nemo.collections.speechlm2.models.script_model import ScriptSTTModel
from nemo.collections.speechlm2.parts.script import (
    ChunkSpec,
    batched_stream_decode_script,
    build_packed_chunk_example,
    build_separate_chunk_examples,
    collate_packed_chunk_examples,
)
from nemo.collections.speechlm2.parts.script_compressor import WindowCompressor

from .test_script import EOT, VE, VS, _mask_of, _tiny_qwen3

INSTR = [5, 6, 7]


def _compressor(H, seed=0):
    torch.manual_seed(seed)
    c = WindowCompressor(hidden=H, n_q=1, dim=16, num_heads=2).eval()
    # Zero-init output projections would make the attention branch invisible; randomise so tests have teeth.
    for p in c.parameters():
        torch.nn.init.normal_(p, std=0.2) if p.dim() > 1 else torch.nn.init.normal_(p, std=0.1)
    return c


def _chunks():
    return [
        ChunkSpec(audio_len=2, target_ids=[20, 21]),
        ChunkSpec(audio_len=3, target_ids=[30]),
        ChunkSpec(audio_len=1, target_ids=[]),
        ChunkSpec(audio_len=2, target_ids=[40, 41, 42]),
    ]


def _fill(model, comp, ex, all_frames):
    """Embed an example, summarising each audio slot's window with ``comp``."""
    ids = ex.input_ids.clone()
    ids[ex.is_audio] = 0
    emb = model.get_input_embeddings()(ids).clone()
    for pos in ex.is_audio.nonzero(as_tuple=True)[0].tolist():
        lo, hi = int(ex.audio_frame_index[pos]), int(ex.audio_window_end[pos])
        w = all_frames[lo:hi][None]
        emb[pos] = comp(w, torch.ones(1, hi - lo, dtype=torch.bool))[0, 0]
    return emb


@pytest.mark.parametrize("hist,win", [(0, 0), (1, 0), (2, 0), (0, 4), (0, 8)])
def test_layout_one_slot_per_branch_with_unchanged_window(hist, win):
    kw = dict(audio_history_chunks=hist, audio_window_frames=win)
    plain = build_packed_chunk_example(INSTR, _chunks(), VS, VE, EOT, **kw)
    comp = build_packed_chunk_example(INSTR, _chunks(), VS, VE, EOT, compress_audio=True, **kw)

    assert int(comp.is_audio.sum()) == len(_chunks())  # one slot per branch
    assert comp.audio_window_end is not None and plain.audio_window_end is None
    slots = comp.is_audio.nonzero(as_tuple=True)[0]
    # The slot's [start, end) must be exactly the frames the plain layout unrolled for that branch.
    for k, pos in enumerate(slots.tolist(), start=1):
        seg = plain.seg_ids == k
        frames = plain.audio_frame_index[seg & plain.is_audio]
        assert int(comp.audio_frame_index[pos]) == int(frames[0])
        assert int(comp.audio_window_end[pos]) == int(frames[-1]) + 1
    # Targets are the same words; only audio slots were removed.
    assert torch.equal(
        comp.target_ids[comp.target_ids != IGNORE_INDEX], plain.target_ids[plain.target_ids != IGNORE_INDEX]
    )
    assert comp.input_ids.numel() == plain.input_ids.numel() - (int(plain.is_audio.sum()) - len(_chunks()))
    assert (comp.audio_window_end[~comp.is_audio] == -1).all()


def test_collate_carries_window_end_only_when_compressing():
    a = build_packed_chunk_example(INSTR, _chunks(), VS, VE, EOT, compress_audio=True)
    b = build_packed_chunk_example(INSTR, _chunks()[:2], VS, VE, EOT, compress_audio=True)
    batch = collate_packed_chunk_examples([a, b], pad_id=0)
    assert batch.audio_window_end.shape == batch.input_ids.shape
    assert (batch.audio_window_end[~batch.is_audio] == -1).all()
    plain = collate_packed_chunk_examples([build_packed_chunk_example(INSTR, _chunks(), VS, VE, EOT)], pad_id=0)
    assert plain.audio_window_end is None


def test_compressor_starts_as_masked_mean_and_ignores_padding():
    H = 12
    torch.manual_seed(1)
    c = WindowCompressor(hidden=H, n_q=1, dim=16, num_heads=2).eval()
    x = torch.randn(3, 5, H)
    valid = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.bool)
    z = c(x, valid)
    assert z.shape == (3, 1, H)
    expect = (x * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
    torch.testing.assert_close(z[:, 0], expect, atol=1e-5, rtol=1e-5)  # zero-init => plain masked mean
    # Padded content must not matter, even after the weights have moved off init.
    c = _compressor(H)
    z0 = c(x, valid)
    x2 = x.clone()
    x2[~valid] = 100.0
    torch.testing.assert_close(c(x2, valid), z0, atol=1e-5, rtol=1e-5)


def test_compressor_empty_window_is_finite_and_gradients_flow():
    H = 12
    c = _compressor(H)
    x = torch.randn(2, 4, H)
    valid = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    z = c(x, valid)
    assert torch.isfinite(z).all()
    z[:1].sum().backward()
    assert c.query.grad is not None and c.query.grad.abs().sum() > 0


def test_compressor_is_order_sensitive():
    H = 12
    c = _compressor(H)
    x = torch.randn(1, 6, H)
    v = torch.ones(1, 6, dtype=torch.bool)
    assert not torch.allclose(c(x, v), c(x.flip(1), v), atol=1e-4)


@torch.no_grad()
@pytest.mark.parametrize("hist,win", [(0, 0), (1, 0), (0, 4)])
def test_parity_packed_vs_separate_with_compression(hist, win):
    """Packed branch logits == standalone-example logits when both use the compressor."""
    model = _tiny_qwen3()
    H = model.config.hidden_size
    comp = _compressor(H)
    chunks = _chunks()
    torch.manual_seed(123)
    frames = torch.randn(sum(c.audio_len for c in chunks), H)
    kw = dict(audio_history_chunks=hist, audio_window_frames=win, compress_audio=True)

    packed = build_packed_chunk_example(INSTR, chunks, VS, VE, EOT, **kw)
    logits = model(
        inputs_embeds=_fill(model, comp, packed, frames)[None],
        attention_mask=_mask_of(packed)[None, None],
        position_ids=packed.position_ids[None],
    ).logits[0]
    for k, sep in enumerate(build_separate_chunk_examples(INSTR, chunks, VS, VE, EOT, **kw), start=1):
        sl = model(inputs_embeds=_fill(model, comp, sep, frames)[None], position_ids=sep.position_ids[None]).logits[0]
        pb = logits[(packed.seg_ids == k).nonzero(as_tuple=True)[0]]
        torch.testing.assert_close(pb, sl[sep.branch_start :], atol=1e-4, rtol=1e-4)


@torch.no_grad()
@pytest.mark.parametrize("hist,win", [(0, 0), (2, 0), (0, 4)])
def test_decode_matches_teacher_forced_packed_layout_with_compression(hist, win):
    """The decoder's compressed windows must equal what training builds."""
    model = _tiny_qwen3()
    H = model.config.hidden_size
    comp = _compressor(H, seed=3)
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
        audio_history_chunks=hist,
        audio_window_frames=win,
        window_compressor=lambda f, v: comp(f, v),
    )
    emitted, chunk_ids = emitted[0], chunk_ids[0]
    per_chunk = [[] for _ in range(3)]
    for tok, k in zip(emitted, chunk_ids):
        per_chunk[k].append(tok)
    chunks = [ChunkSpec(audio_len=cs, target_ids=t) for t in per_chunk]
    packed = build_packed_chunk_example(
        INSTR,
        chunks,
        VS,
        VE,
        EOT,
        supervise_eot=False,
        audio_history_chunks=hist,
        audio_window_frames=win,
        compress_audio=True,
    )
    logits = model(
        inputs_embeds=_fill(model, comp, packed, frames)[None],
        attention_mask=_mask_of(packed)[None, None],
        position_ids=packed.position_ids[None],
    ).logits[0]
    sup = (packed.target_ids != IGNORE_INDEX).nonzero(as_tuple=True)[0]
    assert sup.numel() > 0
    torch.testing.assert_close(logits[sup].argmax(-1), packed.target_ids[sup])


@torch.no_grad()
def test_decode_masks_the_padded_tail_of_the_final_partial_chunk():
    """Past-the-end frames are invalid in decode, as the model's training builder also marks them."""
    model = _tiny_qwen3()
    H = model.config.hidden_size
    seen = []

    def spy(f, v):
        seen.append((f.clone(), v.clone()))
        return torch.zeros(f.shape[0], 1, H)

    frames = torch.randn(5, H)  # chunk_size 2 -> last chunk has 1 real frame + 1 pad
    batched_stream_decode_script(
        llm=model,
        embed_tokens=model.get_input_embeddings(),
        instruction_ids_list=[INSTR],
        frames_list=[frames],
        chunk_size=2,
        vision_start_id=VS,
        vision_end_id=VE,
        eot_id=EOT,
        pad_id=0,
        max_new_tokens=1,
        window_compressor=spy,
    )
    assert len(seen) == 3
    last_f, last_v = seen[-1]
    assert last_v[0].tolist() == [True, False]
    assert last_f[0, 1].abs().sum() == 0


@torch.no_grad()
def test_model_builder_matches_per_slot_compression():
    """ScriptSTTModel's batched gather->compress->scatter equals compressing each slot's window alone."""
    model = _tiny_qwen3()
    H = model.config.hidden_size
    comp = _compressor(H)
    chunks = _chunks()
    torch.manual_seed(9)
    exs, tables = [], []
    for n in (4, 3):
        cs = chunks[:n]
        exs.append(build_packed_chunk_example(INSTR, cs, VS, VE, EOT, audio_history_chunks=1, compress_audio=True))
        tables.append(torch.randn(sum(c.audio_len for c in cs), H))
    batch = collate_packed_chunk_examples(exs, pad_id=0)
    Tmax = max(t.shape[0] for t in tables)
    enc = torch.zeros(2, Tmax, H)
    for i, t in enumerate(tables):
        enc[i, : t.shape[0]] = t
    enc_lens = torch.tensor([t.shape[0] for t in tables])

    fake = types.SimpleNamespace(
        _embed_tokens=model.get_input_embeddings(),
        perception=lambda input_signal, input_signal_length: (enc, enc_lens),
        audio_compressor=comp,
    )
    out = ScriptSTTModel._build_input_embeds_compressed(
        fake, batch.input_ids, torch.zeros(2, 1), enc_lens, batch.audio_frame_index, batch.audio_window_end
    )
    for i, ex in enumerate(exs):
        ref = _fill(model, comp, ex, tables[i])
        torch.testing.assert_close(out[i, : ref.shape[0]], ref, atol=1e-5, rtol=1e-5)
    assert not (batch.input_ids[batch.is_audio] != AUDIO_TOKEN_IDX).any()
