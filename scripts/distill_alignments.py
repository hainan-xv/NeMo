#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
"""Distil word->chunk alignments from a full-RNN-T CHAT model's posteriors.

Emits a sidecar JSONL of {key, alignments} rather than rewriting manifests in
place: the pass is then restartable, auditable, and cannot corrupt the shared
manifests that every other arm reads.

WHY THIS MODEL. Only loss_type=rnnt marginalises over EVERY alignment, so its
posteriors owe nothing to the forced aligner. Distilling from a banded or forced
arm would recover the aligner's own output, since those restrict the lattice to
a band around it.

VECTORISED FORWARD-BACKWARD. The probe looped in Python over T*U, which is fine
for 200 utterances and hopeless for thousands of hours. Both recursions here run
one step per ANTI-DIAGONAL (t+u = const) with every cell on that diagonal updated
at once -- the same structure banded_rnnt.py uses for its alpha pass. Cells on a
diagonal depend only on the two previous diagonals, never on each other.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time

import torch

NEG = -1e30


def forward_backward(lp, labels, blank_id):
    """alpha/beta/logZ for one utterance. lp: [T, U+1, V] log-probs.

    Returns per-token emission posteriors [T, U]: the probability that token u
    is emitted at chunk t, marginalised over every path through the lattice.
    """
    T, U1, _ = lp.shape
    U = U1 - 1
    dev = lp.device
    blank = lp[:, :, blank_id]  # [T, U+1]
    lab = torch.full((T, U), NEG, device=dev, dtype=torch.float32)
    if U:
        lab = lp[:, :U, :].gather(2, labels.view(1, U, 1).expand(T, U, 1)).squeeze(2)

    alpha = torch.full((T, U1), NEG, device=dev, dtype=torch.float32)
    alpha[0, 0] = 0.0
    for d in range(1, T + U):  # anti-diagonal
        t0, t1 = max(0, d - U), min(T - 1, d)
        t = torch.arange(t0, t1 + 1, device=dev)
        u = d - t
        ok = (u >= 0) & (u <= U)
        t, u = t[ok], u[ok]
        if t.numel() == 0:
            continue
        from_blank = torch.where(
            t > 0, alpha[(t - 1).clamp(min=0), u] + blank[(t - 1).clamp(min=0), u], torch.full_like(alpha[t, u], NEG)
        )
        from_label = torch.where(
            u > 0,
            alpha[t, (u - 1).clamp(min=0)] + lab[t, (u - 1).clamp(min=0)] if U else torch.full_like(alpha[t, u], NEG),
            torch.full_like(alpha[t, u], NEG),
        )
        alpha[t, u] = torch.logaddexp(from_blank, from_label)

    beta = torch.full((T, U1), NEG, device=dev, dtype=torch.float32)
    beta[T - 1, U] = blank[T - 1, U]
    for d in range(T + U - 2, -1, -1):
        t0, t1 = max(0, d - U), min(T - 1, d)
        t = torch.arange(t0, t1 + 1, device=dev)
        u = d - t
        ok = (u >= 0) & (u <= U)
        t, u = t[ok], u[ok]
        if t.numel() == 0:
            continue
        nxt_b = torch.where(
            t < T - 1, beta[(t + 1).clamp(max=T - 1), u] + blank[t, u], torch.full_like(beta[t, u], NEG)
        )
        nxt_l = torch.where(
            u < U,
            (
                beta[t, (u + 1).clamp(max=U)] + lab[t, u.clamp(max=max(U - 1, 0))]
                if U
                else torch.full_like(beta[t, u], NEG)
            ),
            torch.full_like(beta[t, u], NEG),
        )
        beta[t, u] = torch.logaddexp(nxt_b, nxt_l)

    logZ = beta[0, 0]
    if not torch.isfinite(logZ) or U == 0:
        return None, logZ
    post = (alpha[:, :U] + lab + beta[:, 1:]) - logZ  # [T, U]
    return post.exp(), logZ


def forward_backward_batched(lp, labels, inp_lens, lab_lens, blank_id):
    """Batched RNN-T emission posteriors via NeMo's numba CUDA kernels.

    Same quantity as forward_backward(), but for a whole minibatch and without
    the Python anti-diagonal loop. That loop issued 2*(T+U) iterations of ~8
    tiny kernels PER UTTERANCE, so the pass was bound by launch overhead rather
    than arithmetic; the numba kernels do the whole recursion in two launches
    for the entire batch.

    Args:
        lp:       [B, T, U+1, V] log-probs, already log_softmax'd over V.
        labels:   [B, U] int32 label ids.
        inp_lens: [B] int32, valid T per utterance.
        lab_lens: [B] int32, valid U per utterance.

    Returns:
        post: [B, T, U] float32 emission posteriors, and logZ [B].
    """
    import numba.cuda as _cuda

    from nemo.collections.asr.parts.numba.rnnt_loss.utils.cuda_utils import gpu_rnnt_kernel

    B, T, U1, V = lp.shape
    U = U1 - 1
    dev = lp.device
    acts = lp.contiguous().view(-1)
    # lp is ALREADY normalised, and the kernels evaluate denom[col] + acts[...],
    # so a zero denominator makes them read the log-probs unchanged.
    denom = torch.zeros(B * T * U1, device=dev, dtype=torch.float32)
    alphas = torch.zeros(B * T * U1, device=dev, dtype=torch.float32)
    betas = torch.zeros(B * T * U1, device=dev, dtype=torch.float32)
    llF = torch.zeros(B, device=dev, dtype=torch.float32)
    llB = torch.zeros(B, device=dev, dtype=torch.float32)

    # The kernels index alphas[offset + (T-1)*maxU + U-1] with T=xlen[b] and
    # U=ylen[b]+1 and do NO bounds checking, so a length that exceeds the
    # padded tensor reads out of bounds and faults as an illegal address far
    # from the cause. Validate here, where the message names the culprit.
    if int(inp_lens.max()) > T:
        raise AssertionError(f"inp_lens.max()={int(inp_lens.max())} exceeds padded T={T}")
    if int(lab_lens.max()) > U:
        raise AssertionError(f"lab_lens.max()={int(lab_lens.max())} exceeds padded U={U}")
    if labels.shape[1] < U:
        raise AssertionError(f"labels has {labels.shape[1]} cols, kernel needs >= {U}")
    # One CUDA block per utterance, one thread per label position.
    if U1 > 1024:
        raise AssertionError(f"U+1={U1} exceeds the 1024 threads-per-block limit")

    labels_i = labels.to(device=dev, dtype=torch.int32).contiguous()
    xlen = inp_lens.to(device=dev, dtype=torch.int32).contiguous()
    ylen = lab_lens.to(device=dev, dtype=torch.int32).contiguous()

    if hasattr(_cuda, "external_stream"):
        stream = _cuda.external_stream(torch.cuda.current_stream(dev).cuda_stream)
    else:
        stream = _cuda.default_stream()

    gpu_rnnt_kernel.compute_alphas_kernel[B, U1, stream, 0](
        acts, denom, alphas, llF, xlen, ylen, labels_i, B, T, U1, V, blank_id
    )
    gpu_rnnt_kernel.compute_betas_kernel[B, U1, stream, 0](
        acts, denom, betas, llB, xlen, ylen, labels_i, B, T, U1, V, blank_id
    )
    stream.synchronize()

    alpha = alphas.view(B, T, U1)
    beta = betas.view(B, T, U1)
    logZ = llF  # compute_costs_data negates this to form the loss

    if U == 0:
        return torch.zeros(B, T, 0, device=dev), logZ
    lab_lp = lp[:, :, :U, :].gather(3, labels_i.long().view(B, 1, U, 1).expand(B, T, U, 1)).squeeze(3)
    post = torch.exp(alpha[:, :, :U] + lab_lp + beta[:, :, 1:] - logZ.view(B, 1, 1))
    return post, logZ


def viterbi_batched(lp, labels, inp_lens, lab_lens, blank_id):
    """Best path through the RNN-T lattice: the frame each token is emitted at.

    Returns [B, U] int64 emission frames, monotonically non-decreasing BY
    CONSTRUCTION -- a path visits (t,u) in order, so token u+1 can never be
    emitted before token u.

    This replaces taking argmax of the per-token MARGINAL independently, which
    is what the first implementation did. Marginals are summed over all paths,
    so their independent argmaxes need not correspond to any single path: on AMI
    0.87% of adjacent word pairs came out inverted (word u+1 ending before word
    u). Quantising to 1.12s chunks hid almost all of it (0.041% survived at
    chunk 14) but it grows as chunks shrink -- 0.355% at chunk 2 -- which is
    exactly the regime multi-chunk training needs.

    Transitions, scored from lp[b,t,u,:]:
        blank:  (t,u) -> (t+1,u)
        label:  (t,u) -> (t,u+1)   <- token u is emitted AT FRAME t
    """
    B, T, U1, _ = lp.shape
    U = U1 - 1
    dev = lp.device
    blank = lp[..., blank_id]  # [B,T,U1]
    if U:
        lab = lp[:, :, :U, :].gather(3, labels.long().view(B, 1, U, 1).expand(B, T, U, 1)).squeeze(3)
    else:
        return torch.zeros(B, 0, dtype=torch.long, device=dev)

    delta = torch.full((B, T, U1), NEG, device=dev, dtype=torch.float32)
    delta[:, 0, 0] = 0.0
    # 1 = arrived by emitting a label, 0 = by a blank. Only the label edges
    # carry token timing, so this is all the traceback needs.
    bp = torch.zeros((B, T, U1), device=dev, dtype=torch.uint8)

    for d in range(1, T + U):
        t0, t1 = max(0, d - U), min(T - 1, d)
        t = torch.arange(t0, t1 + 1, device=dev)
        u = d - t
        ok = (u >= 0) & (u <= U)
        t, u = t[ok], u[ok]
        if t.numel() == 0:
            continue
        tm1 = (t - 1).clamp(min=0)
        um1 = (u - 1).clamp(min=0)
        from_blank = torch.where(
            (t > 0).unsqueeze(0), delta[:, tm1, u] + blank[:, tm1, u], torch.full((B, t.numel()), NEG, device=dev)
        )
        from_label = torch.where(
            (u > 0).unsqueeze(0), delta[:, t, um1] + lab[:, t, um1], torch.full((B, t.numel()), NEG, device=dev)
        )
        took = from_label > from_blank
        delta[:, t, u] = torch.where(took, from_label, from_blank)
        bp[:, t, u] = took.to(torch.uint8)

    # Traceback, vectorised across the batch: every utterance steps together,
    # so this costs T+U small ops rather than a Python loop per utterance.
    out = torch.zeros(B, U, dtype=torch.long, device=dev)
    bi = torch.arange(B, device=dev)
    t = (inp_lens.to(dev).long() - 1).clamp(min=0)
    u = lab_lens.to(dev).long().clamp(max=U)
    for _ in range(T + U + 1):
        alive = (t > 0) | (u > 0)
        if not bool(alive.any()):
            break
        took = (bp[bi, t, u] == 1) & alive
        if bool(took.any()):
            out[bi[took], (u[took] - 1).clamp(min=0)] = t[took]
        u = torch.where(took, (u - 1).clamp(min=0), u)
        t = torch.where(alive & ~took, (t - 1).clamp(min=0), t)
    return out


def words_from_tokens(tokenizer, ids):
    """Index of each word's LAST token -- CHAT emits a word at its final chunk."""
    try:
        toks = tokenizer.ids_to_tokens(ids)
    except Exception:
        toks = [tokenizer.tokenizer.id_to_piece(int(j)) for j in ids]
    last = []
    for j, tk in enumerate(toks):
        if tk.startswith("▁") and j > 0:
            last.append(j - 1)
    last.append(len(toks) - 1)
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--input-cfg", required=True)
    ap.add_argument("--out", required=True, help="sidecar JSONL of distilled alignments")
    ap.add_argument("--chunk", type=int, default=14)
    ap.add_argument("--frame", type=float, default=0.08)
    ap.add_argument(
        "--delay", type=int, default=3, help="num_delay_frames the SCRIPT dataset applies; must match its config"
    )
    ap.add_argument("--batch-duration", type=float, default=200.0)
    ap.add_argument("--max-utts", type=int, default=0, help="0 = all; >0 for a smoke run")
    ap.add_argument("--batch-utts", type=int, default=32, help="utterances per model forward")
    ap.add_argument(
        "--no-viterbi",
        dest="viterbi",
        action="store_false",
        help="use argmax of the per-token marginal instead of a Viterbi best path. Kept only for "
        "comparison: marginal argmaxes are not a path and can be non-monotonic.",
    )
    ap.set_defaults(viterbi=True)
    ap.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="re-iterate the stream up to this many times. Lhotse samples with replacement, so one "
        "pass reaches only part of --only-keys; extra passes pick up what it missed and stop early "
        "once the shard's allow-list is fully covered.",
    )
    ap.add_argument(
        "--corpus-index",
        type=int,
        default=-1,
        help="process ONLY this entry of input_cfg. Single source => no weighted multiplexing, "
        "so the stream is a deterministic single pass and coverage is reproducible.",
    )
    ap.add_argument(
        "--only-keys",
        default="",
        help="file of utterance keys (one per line). Process ONLY these, and each at most once. "
        "Used to reproduce a previous run's EXACT coverage so a rerun isolates the code change.",
    )
    ap.add_argument(
        "--batch-samples",
        type=int,
        default=32 * 16000 * 30,
        help="cap on batch_size * max_audio_samples, so one long cut cannot OOM a batch",
    )
    # Utterance-level round-robin sharding. One forward per utterance means a
    # single GPU would need ~14 h for the 2,302-hour subset, past the leg limit;
    # 8 shards on one node brings that under 2 h. Round-robin rather than
    # contiguous so every shard sees the same corpus mix and they finish together.
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    from omegaconf import OmegaConf

    from nemo.collections.asr.models import ASRModel
    from nemo.collections.common.data.lhotse import get_lhotse_dataloader_from_config

    dev = torch.device(a.device)
    m = ASRModel.restore_from(a.nemo, map_location=dev)
    m.eval()
    blank_id = m.joint.num_classes_with_blank - 1
    print(f"==> model ready, blank_id={blank_id}, chunk={a.chunk}", flush=True)

    cfg = OmegaConf.create(
        {
            "input_cfg": _select_corpus(OmegaConf.load(a.input_cfg)[0]["input_cfg"], a.corpus_index),
            "sample_rate": 16000,
            "shuffle": False,
            "num_workers": 4,
            "batch_duration": a.batch_duration,
            "use_bucketing": False,
            "drop_last": False,
            "force_finite": True,
        }
    )
    dl = get_lhotse_dataloader_from_config(cfg, global_rank=0, world_size=1, dataset=_Identity())

    only = None
    if a.only_keys:
        only = set()
        with open(a.only_keys) as fk:
            for line in fk:
                k = line.rstrip("\n")
                if k:
                    only.add(k)
        if a.num_shards > 1:
            only = {k for k in only if _shard_of(k, a.num_shards) == a.shard_index}
        print(f"==> restricting to {len(only)} keys (shard {a.shard_index}/{a.num_shards})", flush=True)
    emitted = set() if only is not None else None

    n = 0
    moved = 0
    words = 0
    t_start = time.time()
    with open(a.out, "w") as fo:
        seen = 0
        pending = []
        done = False

        def _flush(pending):
            nonlocal n, words, moved, done
            for rec in _distil_batch(m, pending, blank_id, a, dev):
                fo.write(json.dumps(rec) + "\n")
                words += len(rec["alignments"])
                moved += rec["_moved"]
                n += 1
                if n % 2000 == 0:
                    print(f"    {n} utts, {words} words, {moved/max(words,1):.1%} moved", flush=True)
                if a.max_utts and n >= a.max_utts:
                    done = True
                    return

        for _epoch in range(max(1, a.epochs)):
            if done or (only is not None and len(emitted) >= len(only)):
                break
            print(
                f"==> pass {_epoch}: {0 if only is None else len(emitted)}/"
                f"{0 if only is None else len(only)} covered",
                flush=True,
            )
            for cuts in dl:
                for cut in cuts:
                    seen += 1
                    k = _key(cut)
                    # Shard by a STABLE HASH OF THE KEY, not by stream position.
                    # Lhotse multiplexes its sources (and a corpus's tar shards)
                    # at random, so a key's position varies between passes: with
                    # positional sharding the same key lands in different shards on
                    # different passes, no shard can tell whether another already
                    # covered it, and coverage is a random subset. Hashing the key
                    # pins each utterance to one shard for all time, which makes
                    # per-shard dedup global and coverage reproducible.
                    if a.num_shards > 1 and _shard_of(k, a.num_shards) != a.shard_index:
                        continue
                    if only is not None:
                        if k not in only or k in emitted:
                            continue
                        emitted.add(k)
                    item = _prepare(m, cut, a)
                    if item is None:
                        continue
                    pending.append(item)
                    # Bound BOTH the count and the padded audio, so one long
                    # utterance cannot blow up a batch of short ones.
                    pad_samples = max(len(x["audio"]) for x in pending) * len(pending)
                    if only is not None and len(emitted) >= len(only):
                        _flush(pending)
                        pending = []
                        done = True
                        break
                    if len(pending) >= a.batch_utts or pad_samples >= a.batch_samples:
                        _flush(pending)
                        pending = []
                        if done:
                            break
                if done:
                    break
        if pending and not done:
            _flush(pending)
        if done:
            el = time.time() - t_start
            why = f"--max-utts {a.max_utts}" if a.max_utts and n >= a.max_utts else "allow-list exhausted"
            print(f"==> stopping: {why}", flush=True)
            print(f"RESULT utts={n} words={words} moved={moved/max(words,1):.4f}")
            print(f"RESULT elapsed_s={el:.1f} utts_per_s={n/max(el,1e-9):.2f} batch_utts={a.batch_utts}")
            return
    el = time.time() - t_start
    print(f"RESULT utts={n} words={words} moved={moved/max(words,1):.4f}")
    print(f"RESULT elapsed_s={el:.1f} utts_per_s={n/max(el,1e-9):.2f} batch_utts={a.batch_utts}")


class _Identity(torch.utils.data.Dataset):
    """Lhotse dataset that hands back the CutSet untouched -- audio is read here."""

    def __getitem__(self, cuts):
        return cuts


def _shard_of(key, num_shards):
    """Stable shard id for an utterance key, independent of stream position."""
    import hashlib

    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) % num_shards


def _select_corpus(ic, idx):
    """Restrict the input_cfg to ONE corpus, so iteration is deterministic.

    With several weighted sources Lhotse MULTIPLEXES them, drawing at random and
    with replacement: a run visits a random ~4x sample rather than each
    utterance once, and two runs do not visit the same set. That makes an exact
    coverage reproduction impossible -- the second run here missed 6,836 of the
    first run's 493,888 keys simply because its stream never offered them.

    With a single source there is nothing to multiplex, so the stream is one
    deterministic pass over every utterance. The weight is dropped because it
    only has meaning relative to other sources.
    """
    if idx is None or idx < 0:
        return ic
    if idx >= len(ic):
        raise SystemExit(f"--corpus-index {idx} out of range (input_cfg has {len(ic)} entries)")
    from omegaconf import OmegaConf

    one = OmegaConf.create(ic[idx])
    if "weight" in one:
        del one["weight"]
    return [one]


def _prepare(m, cut, a):
    """CPU-side prep for one cut. Returns None if the cut is unusable.

    Split out of _distil_one so a whole batch can be prepared, then run through
    the model in ONE forward instead of one forward per utterance.
    """
    import numpy as np

    al = (cut.custom or {}).get("alignments", None)
    text = (cut.custom or {}).get("text", None) or getattr(cut.supervisions[0], "text", None)
    if not al or not text:
        return None
    ids = m.tokenizer.text_to_ids(text)
    if not ids:
        return None
    last = words_from_tokens(m.tokenizer, ids)
    if len(last) != len(al):
        return None  # tokeniser and aligner disagree on words
    audio = np.asarray(cut.load_audio()).reshape(-1)
    return {"cut": cut, "al": al, "ids": ids, "last": last, "audio": audio}


def _assign(item, tmod, T, a):
    """Rewrite one utterance's word timestamps from per-token time indices.

    `tmod[u]` is the chunk token u is emitted at -- from a Viterbi best path by
    default, or from argmax of the per-token marginal under --no-viterbi. The
    two are NOT equivalent: marginals are summed over all paths, so their
    independent argmaxes need not lie on any single path and can come out
    non-monotonic.
    """
    out, moved = [], 0
    for w, u in enumerate(item["last"]):
        t_model = int(tmod[u])
        src = item["al"][w]
        t_align = int((float(src["end_time"]) / a.frame + a.delay) // a.chunk)
        t_align = max(0, min(T - 1, t_align))
        if t_model == t_align:
            end_t = float(src["end_time"])
        else:
            end_t = (t_model * a.chunk + a.chunk * 0.5 - a.delay) * a.frame
            moved += 1
        out.append({"text": src["text"], "start_time": float(src["start_time"]), "end_time": round(end_t, 4)})
    return {"key": _key(item["cut"]), "alignments": out, "_moved": moved}


# One CUDA thread per label position, so the numba kernels cannot take an
# utterance with more than 1023 tokens. Those are rare but they DO occur, and
# the batch-1 Python path handled them, so they must not be dropped.
MAX_NUMBA_U1 = 1024


def _forward_lp(m, items, dev):
    """Model forward for a list of items -> log-probs plus per-utterance lengths."""
    B = len(items)
    lens = [len(it["audio"]) for it in items]
    maxlen = max(lens)
    sig = torch.zeros(B, maxlen, dtype=torch.float32, device=dev)
    for i, it in enumerate(items):
        sig[i, : lens[i]] = torch.from_numpy(it["audio"]).to(dev)
    slen = torch.tensor(lens, dtype=torch.long, device=dev)

    ulens = [len(it["ids"]) for it in items]
    maxU = max(ulens)
    tgt = torch.zeros(B, maxU, dtype=torch.long, device=dev)
    for i, it in enumerate(items):
        tgt[i, : ulens[i]] = torch.tensor(it["ids"], dtype=torch.long, device=dev)
    tlen = torch.tensor(ulens, dtype=torch.long, device=dev)

    with torch.no_grad():
        enc, enc_len = m.forward(input_signal=sig, input_signal_length=slen)
        decd, _, _ = m.decoder(targets=tgt, target_length=tlen)
        jnt = m.joint(encoder_outputs=enc, decoder_outputs=decd, encoder_lengths=enc_len)
        lp = torch.log_softmax(jnt.float(), dim=-1)

    # The joint CHUNKS internally, so the lattice time axis is chunks, NOT
    # encoder frames; enc_len is in frames and would read far out of bounds.
    tlens = m.joint.num_chunks_per_utterance
    if tlens is None:
        tlens = torch.full((B,), lp.shape[1], dtype=torch.long, device=lp.device)
    tlens = tlens.to(lp.device).long().clamp(max=lp.shape[1])
    return lp, tlens, tlen, ulens, tgt


def _distil_long(m, it, blank_id, a, dev):
    """One over-long utterance (U+1 > 1024, beyond the numba kernels' limit)."""
    lp, tlens, tlen, ulens, tgt = _forward_lp(m, [it], dev)
    Ti = int(tlens[0])
    if getattr(a, "viterbi", True):
        # Pure torch, so the threads-per-block limit does not apply here.
        tmod = viterbi_batched(lp, tgt, tlens, tlen, blank_id)[0]
    else:
        post, _ = forward_backward(lp[0, :Ti, : ulens[0] + 1], tgt[0, : ulens[0]], blank_id)
        if post is None:
            return None
        tmod = post.argmax(0)
    return _assign(it, tmod, Ti, a)


def _distil_batch(m, items, blank_id, a, dev):
    """One forward + one batched forward-backward for a whole list of cuts.

    Replaces the per-utterance path. At batch 1 the model forward and the
    anti-diagonal recursion were both launch-overhead bound, which is why a
    forward-only pass over a small RNN-T cost as much wall-clock as training a
    1.7B model.
    """
    if not items:
        return []
    long_items = [it for it in items if len(it["ids"]) + 1 > MAX_NUMBA_U1]
    if long_items:
        items = [it for it in items if len(it["ids"]) + 1 <= MAX_NUMBA_U1]
        recs = [r for r in (_distil_long(m, it, blank_id, a, dev) for it in long_items) if r is not None]
        return recs + _distil_batch(m, items, blank_id, a, dev)
    if not items:
        return []

    lp, tlens, tlen, ulens, tgt = _forward_lp(m, items, dev)
    if getattr(a, "viterbi", True):
        # Best path: monotonic by construction, so word u+1 can never be
        # assigned to an earlier chunk than word u.
        tmod = viterbi_batched(lp, tgt, tlens, tlen, blank_id)
        per = [tmod[i] for i in range(len(items))]
    else:
        post, _ = forward_backward_batched(lp, tgt, tlens, tlen, blank_id)
        per = [post[i, : int(tlens[i]), : ulens[i]].argmax(0) for i in range(len(items))]

    recs = []
    for i, it in enumerate(items):
        Ti = int(tlens[i])
        recs.append(_assign(it, per[i], Ti, a))
    return recs


def _distil_one(m, cut, blank_id, a, dev):
    import numpy as np

    al = (cut.custom or {}).get("alignments", None)
    text = (cut.custom or {}).get("text", None) or getattr(cut.supervisions[0], "text", None)
    if not al or not text:
        return None
    ids = m.tokenizer.text_to_ids(text)
    if not ids:
        return None
    audio = cut.load_audio()
    sig = torch.tensor(np.asarray(audio), dtype=torch.float32, device=dev).reshape(1, -1)
    slen = torch.tensor([sig.shape[1]], dtype=torch.long, device=dev)
    tgt = torch.tensor([ids], dtype=torch.long, device=dev)
    tlen = torch.tensor([len(ids)], dtype=torch.long, device=dev)
    with torch.no_grad():
        enc, enc_len = m.forward(input_signal=sig, input_signal_length=slen)
        decd, _, _ = m.decoder(targets=tgt, target_length=tlen)
        jnt = m.joint(encoder_outputs=enc, decoder_outputs=decd, encoder_lengths=enc_len)
        lp = torch.log_softmax(jnt.float(), dim=-1)[0]
    post, logZ = forward_backward(lp, tgt[0], blank_id)
    if post is None:
        return None
    last = words_from_tokens(m.tokenizer, ids)
    if len(last) != len(al):
        return None  # tokeniser and aligner disagree on words
    T = lp.shape[0]
    out, moved = [], 0
    for w, u in enumerate(last):
        t_model = int(torch.argmax(post[:, u]))
        src = al[w]
        # Which chunk does the ALIGNER's timestamp already imply, under the same
        # convention the SCRIPT dataset applies (end_time + delay, floored)?
        t_align = int((float(src["end_time"]) / a.frame + a.delay) // a.chunk)
        t_align = max(0, min(T - 1, t_align))
        if t_model == t_align:
            # AGREEMENT: keep the aligner's exact timestamp. Snapping it to the
            # chunk centre would quantise every word to chunk resolution, so the
            # distilled and control manifests would differ almost everywhere and
            # a result could be quantisation rather than alignment quality. The
            # two manifests must differ ONLY where the model disagrees.
            end_t = float(src["end_time"])
        else:
            # DISAGREEMENT: re-express as a timestamp the dataset floors back to
            # t_model. Chunk centre, so rounding cannot flip it to a neighbour.
            end_t = (t_model * a.chunk + a.chunk * 0.5 - a.delay) * a.frame
            moved += 1
        out.append({"text": src["text"], "start_time": float(src["start_time"]), "end_time": round(end_t, 4)})
    return {"key": _key(cut), "alignments": out, "_moved": moved}


def _key(cut):
    c = cut.custom or {}
    return f"{c.get('shard_id', '?')}|{c.get('audio_filepath', cut.id)}"


if __name__ == "__main__":
    main()
