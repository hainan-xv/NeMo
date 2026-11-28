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
            "input_cfg": OmegaConf.load(a.input_cfg)[0]["input_cfg"],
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

    n = 0
    moved = 0
    words = 0
    with open(a.out, "w") as fo:
        seen = 0
        for cuts in dl:
            for cut in cuts:
                i = seen
                seen += 1
                if a.num_shards > 1 and (i % a.num_shards) != a.shard_index:
                    continue
                rec = _distil_one(m, cut, blank_id, a, dev)
                if rec is None:
                    continue
                fo.write(json.dumps(rec) + "\n")
                words += len(rec["alignments"])
                moved += rec["_moved"]
                n += 1
                if n % 500 == 0:
                    print(f"    {n} utts, {words} words, {moved/max(words,1):.1%} moved", flush=True)
                if a.max_utts and n >= a.max_utts:
                    print(f"==> stopping at --max-utts {a.max_utts}", flush=True)
                    print(f"RESULT utts={n} words={words} moved={moved/max(words,1):.4f}")
                    return
    print(f"RESULT utts={n} words={words} moved={moved/max(words,1):.4f}")


class _Identity(torch.utils.data.Dataset):
    """Lhotse dataset that hands back the CutSet untouched -- audio is read here."""

    def __getitem__(self, cuts):
        return cuts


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
