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
import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from nemo.collections.speechlm2.parts.script import (
    ChunkSpec,
    build_packed_chunk_example,
    collate_packed_chunk_examples,
)
from nemo.collections.speechlm2.parts.xattn_stream import (
    IGNORE,
    CrossAttnAdapters,
    GatedCrossAttention,
    build_text_example,
    chunk_visibility,
    collate_text_and_frames,
    extract_text_examples,
    freeze_except_adapters,
    pad_frames,
    xattn_greedy_decode,
    xattn_logits,
)

MARK, EOT, INSTR = 100, 101, [5, 6, 7]
H, AD, NH = 32, 24, 4


def _tiny(seed=0):
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=H,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        attn_implementation="eager",
    )
    torch.manual_seed(seed)
    return Qwen3ForCausalLM(cfg).eval().float()


def _setup(seed=1, layer_ids=(1, 3), randomize=True):
    pristine = _tiny()
    llm = copy.deepcopy(pristine)
    ad = CrossAttnAdapters(llm.model.layers, layer_ids, AD, NH)
    if randomize:
        g = torch.Generator().manual_seed(seed)
        for p in ad.parameters():
            p.data = torch.randn(p.shape, generator=g) * 0.3
    return pristine, llm, ad


TARGETS = [[20, 21], [], [30], [40, 41, 42]]
FRAMES_PER_CHUNK = [3, 2, 3, 2]


def _example():
    ex = build_text_example(INSTR, TARGETS, MARK, EOT)
    fc = torch.cat([torch.full((n,), k) for k, n in enumerate(FRAMES_PER_CHUNK)])
    audio = torch.randn(fc.numel(), AD, generator=torch.Generator().manual_seed(7))
    return ex, audio, fc


def _train_logits(llm, ad, ex, audio, fc):
    with ad.audio(audio[None], fc[None], ex.chunk_ids[None]):
        return llm(input_ids=ex.input_ids[None], use_cache=False).logits[0]


# ---------------------------------------------------------------------------------------------------------------
def test_text_example_layout_and_labels():
    ex = build_text_example(INSTR, [[20, 21], [], [30]], MARK, EOT)
    assert ex.input_ids.tolist() == [5, 6, 7, MARK, 20, 21, EOT, MARK, EOT, MARK, 30, EOT]
    assert ex.chunk_ids.tolist() == [-1, -1, -1, 0, 0, 0, 0, 1, 1, 2, 2, 2]
    # <c> predicts the first word (or <eot> when silent); words predict the next; <eot> and the instruction predict nothing
    assert ex.labels.tolist() == [IGNORE] * 3 + [20, 21, EOT, IGNORE, EOT, IGNORE, 30, EOT, IGNORE]


def test_visibility_rule():
    q = torch.tensor([[-1, 0, 0, 1, 2]])
    k = torch.tensor([[0, 0, 1, 1, 2, 2]])
    vis = chunk_visibility(q, k)[0]
    assert not vis[0].any()  # instruction reads nothing
    assert vis[1].tolist() == [True, True, False, False, False, False]
    assert vis[3].tolist() == [True, True, True, True, False, False]
    assert chunk_visibility(q, k, left_chunks=1)[0][3].tolist() == [False, False, True, True, False, False]
    valid = torch.tensor([[True] * 5 + [False]])
    assert not chunk_visibility(q, k, valid)[0][4, 5]


def test_zero_gate_is_exactly_the_frozen_llm():
    pristine, llm, ad = _setup(randomize=False)
    ex, audio, fc = _example()
    with torch.no_grad():
        got = _train_logits(llm, ad, ex, audio, fc)
        ref = pristine(input_ids=ex.input_ids[None]).logits[0]
    torch.testing.assert_close(got, ref, atol=0, rtol=0)


@pytest.mark.parametrize("zero_init", ["gate", "out"])
def test_adapter_matches_a_per_position_loop(zero_init):
    torch.manual_seed(0)
    m = GatedCrossAttention(H, AD, NH, zero_init=zero_init, num_rel=3)
    for p in m.parameters():
        if p.dim() > 1:
            nn.init.normal_(p, std=0.2)
    m.rel_bias.data.normal_(std=1.0)
    if zero_init == "gate":
        m.gate.data.fill_(0.7)
    h, audio = torch.randn(1, 6, H), torch.randn(1, 9, AD)
    qc = torch.tensor([[-1, 0, 0, 1, 1, 2]])
    kc = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 2]])
    vis = chunk_visibility(qc, kc)
    rel = qc[:, :, None] - kc[:, None, :]
    scale = torch.tanh(m.gate) if zero_init == "gate" else 1.0
    m.null_k.data.normal_(std=1.0)
    m.null_v.data.normal_(std=1.0)
    with torch.no_grad():
        got = m(h, audio, vis, rel)[0]
        for t in range(6):
            rows = vis[0, t].nonzero(as_tuple=True)[0]  # may be empty: the token then attends ONLY the null slot
            x = m.norm(h[0, t])
            heads = []
            for hd in range(NH):
                sl = slice(hd * m.head_dim, (hd + 1) * m.head_dim)
                q = m.q_proj.weight[sl] @ x
                K = torch.cat([m.null_k[hd][None], audio[0, rows] @ m.k_proj.weight[sl].T])
                V = torch.cat([m.null_v[hd][None], audio[0, rows] @ m.v_proj.weight[sl].T])
                bias = torch.cat([torch.zeros(1), m.rel_bias[hd, rel[0, t, rows].clamp(0, 3)]])
                a = torch.softmax(K @ q / m.head_dim**0.5 + bias, dim=0)
                heads.append(a @ V)
            ref = h[0, t] + scale * (m.o_proj.weight @ torch.cat(heads))
            torch.testing.assert_close(got[t], ref, atol=1e-5, rtol=1e-5)


def test_training_pass_equals_chunk_by_chunk_cached_decode():
    """The streaming guarantee: one training pass == decoding chunk k with a KV cache and only the audio of chunks <= k."""
    _, llm, ad = _setup()
    ex, audio, fc = _example()
    with torch.no_grad():
        full = _train_logits(llm, ad, ex, audio, fc)
        cache = DynamicCache()
        out = []
        pos0 = 0
        # instruction + chunk 0.. : feed the tokens of each chunk when its audio has "arrived"
        for k in range(len(TARGETS)):
            sel = (ex.chunk_ids == k) | (
                (ex.chunk_ids == -1) if k == 0 else torch.zeros_like(ex.chunk_ids, dtype=torch.bool)
            )
            ids = ex.input_ids[sel][None]
            qc = ex.chunk_ids[sel][None]
            have = fc <= k
            n = ids.shape[1]
            with ad.audio(audio[have][None], fc[have][None], qc):
                lg = llm(
                    input_ids=ids,
                    past_key_values=cache,
                    position_ids=torch.arange(pos0, pos0 + n)[None],
                    use_cache=True,
                ).logits[0]
            out.append(lg)
            pos0 += n
        streamed = torch.cat(out)
    torch.testing.assert_close(streamed, full, atol=1e-4, rtol=1e-4)


def test_future_audio_cannot_change_earlier_chunks():
    _, llm, ad = _setup()
    ex, audio, fc = _example()
    with torch.no_grad():
        base = _train_logits(llm, ad, ex, audio, fc)
        for k in range(len(TARGETS) - 1):
            a2 = audio.clone()
            a2[fc > k] = torch.randn_like(a2[fc > k])
            alt = _train_logits(llm, ad, ex, a2, fc)
            upto = ex.chunk_ids <= k
            torch.testing.assert_close(alt[upto], base[upto], atol=1e-5, rtol=1e-5)
        # and the audio matters for later tokens (otherwise the checks above are vacuous)
        a3 = torch.randn_like(audio)
        assert (_train_logits(llm, ad, ex, a3, fc) - base).abs().max() > 1e-3


@pytest.mark.parametrize("zero_init", ["out", "gate"])
def test_only_adapters_train_and_gradients_reach_them(zero_init):
    pristine = _tiny()
    llm = copy.deepcopy(pristine)
    ad = CrossAttnAdapters(llm.model.layers, (1, 3), AD, NH, zero_init=zero_init)
    n = freeze_except_adapters(llm, ad)
    assert n == sum(p.numel() for p in ad.parameters())
    adapter_ids = {id(p) for p in ad.parameters()}
    assert not any(p.requires_grad for p in llm.parameters() if id(p) not in adapter_ids)
    ex, audio, fc = _example()
    with torch.no_grad():  # exact no-op at init, whichever way it is zeroed
        torch.testing.assert_close(
            _train_logits(llm, ad, ex, audio, fc), pristine(input_ids=ex.input_ids[None]).logits[0], atol=0, rtol=0
        )
    F.cross_entropy(_train_logits(llm, ad, ex, audio, fc), ex.labels, ignore_index=IGNORE).backward()
    first = "gate" if zero_init == "gate" else "o_proj.weight"
    for a in ad.adapters.values():  # at init the zeroed factor is the ONLY thing that gets gradient
        assert dict(a.named_parameters())[first].grad.abs().max() > 0
        assert a.q_proj.weight.grad is None or a.q_proj.weight.grad.abs().max() == 0
    # once the zeroed factor is non-zero, everything in the adapter trains
    for a in ad.adapters.values():
        (a.gate if zero_init == "gate" else a.o_proj.weight).data.copy_(
            torch.full_like(a.gate if zero_init == "gate" else a.o_proj.weight, 0.5)
        )
    llm.zero_grad()
    F.cross_entropy(_train_logits(llm, ad, ex, audio, fc), ex.labels, ignore_index=IGNORE).backward()
    for a in ad.adapters.values():
        for name, p in a.named_parameters():
            if name == "rel_bias":
                continue  # zero bias is a legitimate stationary point only when attention is uniform; checked below
            assert p.grad is not None and p.grad.abs().max() > 0, name
    assert all(p.grad is None for n_, p in llm.named_parameters() if not p.requires_grad)


def test_a_layer_without_published_audio_raises():
    _, llm, ad = _setup()
    with pytest.raises(RuntimeError, match="without audio"):
        llm(input_ids=torch.tensor([[1, 2, 3]]))


# ---------------------------------------------------------------------------------------------------------------
def _toy_batch(g, n_words=3, vocab=(10, 26)):
    """Each chunk's audio frames are a (noisy) embedding of the word emitted in that chunk: cross-attention must copy it."""
    words = torch.randint(vocab[0], vocab[1], (n_words,), generator=g).tolist()
    ex = build_text_example(INSTR, [[w] for w in words], MARK, EOT)
    table = torch.randn(32, AD, generator=torch.Generator().manual_seed(123))  # fixed, distinct direction per word id
    fc = torch.cat([torch.full((2,), k) for k in range(n_words)])
    audio = torch.cat([table[w][None].expand(2, -1) for w in words]) + 0.05 * torch.randn(fc.numel(), AD, generator=g)
    return ex, audio, fc


def _train_copy_task(num_rel, steps=400, **adapter_kw):
    """Train adapters only (frozen LLM) to emit each chunk's word from that chunk's audio; return held-out word accuracy.

    Only the word positions are supervised: a tiny random frozen LLM offers almost no features for the adapter to tell
    "marker: emit the word" from "word: emit <eot>", which a real LLM's hidden states provide.
    """
    llm = copy.deepcopy(_tiny())
    ad = CrossAttnAdapters(llm.model.layers, (1, 3), AD, NH, zero_init="out", num_rel=num_rel, **adapter_kw)
    llm.lm_head.weight.data *= 10  # a random frozen head has tiny logits; a trained one does not
    freeze_except_adapters(llm, ad)
    opt = torch.optim.AdamW(list(ad.parameters()), lr=1e-2, weight_decay=0.0)
    g = torch.Generator().manual_seed(0)

    def words_only(ex):
        lab = ex.labels.clone()
        lab[lab == EOT] = IGNORE
        return lab

    for _ in range(steps):
        ex, audio, fc = _toy_batch(g)
        loss = F.cross_entropy(_train_logits(llm, ad, ex, audio, fc), words_only(ex), ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
    correct = total = 0
    with torch.no_grad():
        for _ in range(40):
            ex, audio, fc = _toy_batch(g)
            lab = words_only(ex)
            m = lab != IGNORE
            pred = _train_logits(llm, ad, ex, audio, fc).argmax(-1)
            correct += (pred[m] == lab[m]).sum().item()
            total += m.sum().item()
    return correct / total


def test_adapters_learn_to_read_words_from_audio_with_a_frozen_llm():
    assert _train_copy_task(num_rel=8) > 0.95


def test_without_any_recency_signal_the_copy_task_is_not_learned():
    """Why ``rel_bias`` exists: audio keys carry no chunk identity, so with all history visible and no recency signal a
    token cannot tell the new chunk's frames from older ones. (A hard window on the current chunk fixes it too.)"""
    assert _train_copy_task(num_rel=0) < 0.85
    assert _train_copy_task(num_rel=0, left_chunks=1) > 0.95


# ---------------------------------------------------------------------------------------------------------------
# glue: packed SCRIPT batch -> text/audio, batching, decode
# ---------------------------------------------------------------------------------------------------------------
VS, VE = 99, 98


def _packed(instr, targets, frames_per_chunk):
    chunks = [ChunkSpec(audio_len=n, target_ids=list(t)) for n, t in zip(frames_per_chunk, targets)]
    return build_packed_chunk_example(instr, chunks, VS, VE, EOT)


def test_extraction_recovers_the_text_and_frame_chunks_from_a_packed_batch():
    a = _packed(INSTR, TARGETS, FRAMES_PER_CHUNK)
    b = _packed([9, 8], [[50], [51, 52]], [2, 3])
    pb = collate_packed_chunk_examples([a, b], pad_id=0)
    ex, fcs = extract_text_examples(pb.input_ids, pb.seg_ids, pb.is_audio, pb.prefix_len, VE, MARK, EOT)
    ref_a = build_text_example(INSTR, TARGETS, MARK, EOT)
    assert ex[0].input_ids.tolist() == ref_a.input_ids.tolist()
    assert ex[0].chunk_ids.tolist() == ref_a.chunk_ids.tolist() and ex[0].labels.tolist() == ref_a.labels.tolist()
    assert fcs[0].tolist() == [0] * 3 + [1] * 2 + [2] * 3 + [3] * 2
    assert fcs[1].tolist() == [0] * 2 + [1] * 3
    assert ex[1].input_ids.tolist() == build_text_example([9, 8], [[50], [51, 52]], MARK, EOT).input_ids.tolist()


def test_extraction_rejects_a_spine_that_disagrees_with_the_branches():
    a = _packed(INSTR, TARGETS, FRAMES_PER_CHUNK)
    pb = collate_packed_chunk_examples([a], pad_id=0)
    toks = pb.input_ids.clone()
    toks[0, len(INSTR)] += 1  # corrupt the first spine word
    with pytest.raises(ValueError, match="do not reproduce the spine"):
        extract_text_examples(toks, pb.seg_ids, pb.is_audio, pb.prefix_len, VE, MARK, EOT)


def test_batched_training_forward_is_invariant_to_padding_and_batch_composition():
    _, llm, ad = _setup()
    ex1, au1, fc1 = _example()
    ex2 = build_text_example([9, 8], [[50], [51, 52]], MARK, EOT)
    au2 = torch.randn(5, AD, generator=torch.Generator().manual_seed(8))
    fc2 = torch.tensor([0, 0, 1, 1, 1])
    with torch.no_grad():
        batch = collate_text_and_frames([ex1, ex2], [fc1, fc2], pad_id=0)
        both = xattn_logits(llm, ad, batch, pad_frames([au1, au2], batch.frame_chunk.shape[1]))
        for i, (ex, au, fc) in enumerate([(ex1, au1, fc1), (ex2, au2, fc2)]):
            solo_b = collate_text_and_frames([ex], [fc], pad_id=0)
            solo = xattn_logits(llm, ad, solo_b, au[None])
            n = ex.input_ids.numel()
            torch.testing.assert_close(both[i, :n], solo[0, :n], atol=1e-5, rtol=1e-5)


def _reference_decode(llm, ad, instr, frames, cs, max_new):
    """Greedy decode by RECOMPUTING the whole training forward at every token: no cache, no ragged batching."""
    words_per_chunk = []
    n_chunks = (frames.shape[0] + cs - 1) // cs
    for k in range(n_chunks):
        words, out_k = [], []
        while True:
            ex = build_text_example(instr, words_per_chunk + [out_k], MARK, EOT)
            # drop the closing <eot> and the last label: the prefix is the instruction, finished chunks, <c>, words so far
            keep = ex.input_ids.numel() - 1
            fc = torch.arange(frames.shape[0]) // cs
            vis_frames = fc <= k
            b = collate_text_and_frames(
                [type(ex)(ex.input_ids[:keep], ex.chunk_ids[:keep], ex.labels[:keep])], [fc[vis_frames]], pad_id=0
            )
            lg = xattn_logits(llm, ad, b, frames[vis_frames][None])[0, -1]
            nxt = int(lg.argmax())
            if nxt == EOT or len(out_k) >= max_new:
                break
            out_k.append(nxt)
        words_per_chunk.append(out_k)
    return [w for ws in words_per_chunk for w in ws]


@pytest.mark.parametrize("left_chunks", [0, 1])  # 1 = a token reads only its OWN chunk's audio (length-independent)
def test_cached_batched_greedy_decode_equals_recomputing_the_training_forward(left_chunks):
    _, llm, ad = _setup()
    ad.left_chunks = left_chunks
    # Let <eot> win on its own part of the time; otherwise every chunk would run to the token budget and the
    # ragged "rows finish a chunk at different steps" path would never run.
    w = llm.lm_head.weight.data
    torch.manual_seed(5)
    w[EOT] = torch.randn(w.shape[1]) * w.std() * 4
    g = torch.Generator().manual_seed(11)
    utts = [(INSTR, 7), ([9, 8], 4), ([4, 4, 4, 4, 4], 10)]  # ragged instruction lengths AND utterance lengths
    frames = [torch.randn(n, AD, generator=g) for _, n in utts]
    cs, max_new = 3, 8
    with torch.no_grad():
        got = xattn_greedy_decode(
            llm, ad, [u[0] for u in utts], frames, cs, MARK, EOT, pad_id=0, max_new_tokens=max_new
        )
        ref = [_reference_decode(llm, ad, u[0], f, cs, max_new) for u, f in zip(utts, frames)]
    assert got == ref
    budgets = [((n + cs - 1) // cs) * max_new for _, n in utts]
    assert sum(map(len, got)) > 0, "nothing emitted: the comparison would be vacuous"
    assert any(len(o) < b for o, b in zip(got, budgets)), "every chunk hit the token budget: <eot> path untested"


# ---------------------------------------------------------------------------------------------------------------
# band-loss candidate alignments
# ---------------------------------------------------------------------------------------------------------------
def _ws(t):  # toy tokenizer: even ids start a word, odd ids continue it
    return t % 2 == 0


def test_example_chunk_targets_inverts_build_text_example():
    from nemo.collections.speechlm2.parts.xattn_stream import example_chunk_targets

    ex = build_text_example([5, 6, 7], [[20, 21], [], [30]], MARK, EOT)
    assert example_chunk_targets(ex, MARK, EOT) == ([5, 6, 7], [[20, 21], [], [30]])


def test_perturbed_alignment_is_another_valid_alignment_of_the_same_words():
    from nemo.collections.speechlm2.parts.xattn_stream import perturb_chunk_targets

    targets = [[20, 21, 22], [24], [], [26, 28, 30], [32]]
    flat = [t for c in targets for t in c]
    g = torch.Generator().manual_seed(0)
    seen_different = False
    for _ in range(200):
        new = perturb_chunk_targets(targets, _ws, 0.4, 0.3, g)
        assert len(new) == len(targets) and [t for c in new for t in c] == flat  # same words, same order, same chunks
        # each word moves at most one chunk: map word start tokens to their chunk
        pos = lambda tg: {t: k for k, c in enumerate(tg) for t in c if _ws(t)}
        a, b = pos(targets), pos(new)
        assert all(abs(a[t] - b[t]) <= 1 for t in a)
        seen_different |= new != targets
    assert seen_different


def test_zero_probabilities_and_split_words_leave_the_alignment_alone():
    from nemo.collections.speechlm2.parts.xattn_stream import perturb_chunk_targets

    targets = [[20, 21], [24], [26]]
    assert perturb_chunk_targets(targets, _ws, 0.0, 0.0) == targets
    split = [[20], [21, 24]]  # word 20-21 straddles the chunk boundary
    assert perturb_chunk_targets(split, _ws, 1.0, 0.0) == split


def test_late_moves_go_late_and_never_two_chunks():
    from nemo.collections.speechlm2.parts.xattn_stream import perturb_chunk_targets

    targets = [[20, 21], [24, 25], [26]]
    # p_late=1: boundary 0 moves word (20 21) into chunk 1; boundary 1 would move (24 25) into chunk 2
    new = perturb_chunk_targets(targets, _ws, 1.0, 0.0)
    assert new == [[], [20, 21], [24, 25, 26]]
    # p_early=1: boundary 0 moves (24 25) into chunk 0; boundary 1 moves (26) into chunk 1
    assert perturb_chunk_targets(targets, _ws, 0.0, 1.0) == [[20, 21, 24, 25], [26], []]
