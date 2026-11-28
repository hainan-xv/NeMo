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
"""Do a trained RNN-T CHAT model's posteriors disagree with the forced aligner?

THE QUESTION. Every SCRIPT band exists because the external aligner is thought
unreliable: the band widens a window around a timestamp that may be wrong. If a
model that was never TOLD the alignment agrees with the aligner anyway, there is
nothing for alignment distillation to recover and the band is the right fix.
If it disagrees systematically, that disagreement is what the band has been
papering over.

WHY cmp_chat_rnnt1k AND NOT A BETTER ARM. loss_type=rnnt marginalises over EVERY
alignment, so its posteriors are independent of the aligner. The banded and
forced arms restrict their lattice to a band around the aligner's own output --
distilling from those would recover the thing we are trying to replace.

WHAT IS MEASURED. For each target token, the RNN-T emission posterior over
chunks, from a real forward-backward:

    P(token u emitted at chunk t) = exp(alpha[t,u] + label_lp[t,u]
                                        + beta[t,u+1] - logZ)

collapsed to a word by taking its LAST token (CHAT emits a word at the chunk
holding its final frame). Compared against the aligner's own chunk for that word
under CHAT's convention: end_time, plus num_delay_frames, floored to a chunk.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True, help="averaged .nemo for the rnnt CHAT arm")
    ap.add_argument("--manifest", required=True, help="manifest WITH word alignments")
    ap.add_argument("--audio-root", default="")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--chunk", type=int, default=14)
    ap.add_argument("--delay", type=int, default=3)
    ap.add_argument("--frame", type=float, default=0.08)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    import soundfile as sf

    from nemo.collections.asr.models import ASRModel

    dev = torch.device(a.device)
    print(f"==> loading {a.nemo}", flush=True)
    m = ASRModel.restore_from(a.nemo, map_location=dev)
    m.eval()
    blank_id = m.joint.num_classes_with_blank - 1
    print(f"    blank_id={blank_id}  chunk={a.chunk}  delay={a.delay}", flush=True)

    recs = []
    with open(a.manifest) as f:
        for line in f:
            r = json.loads(line)
            if r.get("alignments"):
                recs.append(r)
            if len(recs) >= a.n:
                break
    print(f"==> {len(recs)} utterances with alignments", flush=True)

    agree = 0
    total = 0
    deltas = []
    conf = []
    for i, r in enumerate(recs):
        fp = r["audio_filepath"]
        if not os.path.isabs(fp):
            fp = os.path.join(a.audio_root or os.path.dirname(a.manifest), fp)
        wav, sr = sf.read(fp)
        sig = torch.tensor(wav, dtype=torch.float32, device=dev).unsqueeze(0)
        slen = torch.tensor([sig.shape[1]], dtype=torch.long, device=dev)

        ids = m.tokenizer.text_to_ids(r["text"])
        if not ids:
            continue
        tgt = torch.tensor([ids], dtype=torch.long, device=dev)
        tlen = torch.tensor([len(ids)], dtype=torch.long, device=dev)

        with torch.no_grad():
            enc, enc_len = m.forward(input_signal=sig, input_signal_length=slen)
            decd, _, _ = m.decoder(targets=tgt, target_length=tlen)
            jnt = m.joint(encoder_outputs=enc, decoder_outputs=decd, encoder_lengths=enc_len)
            lp = torch.log_softmax(jnt.float(), dim=-1)[0]  # [T, U+1, V]

        T, U1, _ = lp.shape
        U = U1 - 1
        if T < 1 or U < 1:
            continue
        NEG = -1e30
        blank_lp = lp[:, :, blank_id]
        lab_lp = torch.full((T, U), NEG, device=dev)
        for u in range(U):
            lab_lp[:, u] = lp[:, u, ids[u]]

        alpha = torch.full((T, U + 1), NEG, device=dev)
        alpha[0, 0] = 0.0
        for t in range(T):
            for u in range(U + 1):
                if t == 0 and u == 0:
                    continue
                cands = []
                if t > 0:
                    cands.append(alpha[t - 1, u] + blank_lp[t - 1, u])
                if u > 0:
                    cands.append(alpha[t, u - 1] + lab_lp[t, u - 1])
                if cands:
                    alpha[t, u] = torch.logsumexp(torch.stack(cands), 0)

        beta = torch.full((T, U + 1), NEG, device=dev)
        beta[T - 1, U] = blank_lp[T - 1, U]
        for t in range(T - 1, -1, -1):
            for u in range(U, -1, -1):
                if t == T - 1 and u == U:
                    continue
                cands = []
                if t < T - 1:
                    cands.append(beta[t + 1, u] + blank_lp[t, u])
                if u < U:
                    cands.append(beta[t, u + 1] + lab_lp[t, u])
                if cands:
                    beta[t, u] = torch.logsumexp(torch.stack(cands), 0)
        logZ = beta[0, 0]
        if not torch.isfinite(logZ):
            continue

        # P(token u emitted at chunk t)
        post = torch.full((T, U), NEG, device=dev)
        for u in range(U):
            post[:, u] = alpha[:, u] + lab_lp[:, u] + beta[:, u + 1] - logZ
        post = post.exp()  # [T, U]

        # tokens -> words via the SentencePiece word-start marker
        toks = m.tokenizer.ids_to_tokens(ids) if hasattr(m.tokenizer, "ids_to_tokens") else None
        if toks is None:
            toks = [m.tokenizer.tokenizer.id_to_piece(j) for j in ids]
        word_last = []
        for j, tk in enumerate(toks):
            if tk.startswith("▁") and j > 0:
                word_last.append(j - 1)
        word_last.append(len(toks) - 1)

        al = r["alignments"]
        if len(word_last) != len(al):
            continue  # tokenisation and aligner disagree on word count; skip
        for w, u_last in enumerate(word_last):
            p = post[:, u_last]
            s = float(p.sum())
            if s <= 0:
                continue
            t_model = int(torch.argmax(p))
            t_ext = int((al[w]["end_time"] / a.frame + a.delay) // a.chunk)
            t_ext = max(0, min(T - 1, t_ext))
            deltas.append(t_model - t_ext)
            conf.append(float(p.max()) / s)
            total += 1
            agree += int(t_model == t_ext)
        if (i + 1) % 25 == 0:
            print(f"    {i+1}/{len(recs)} utts, {total} words", flush=True)

    if not total:
        print("RESULT no comparable words")
        return
    import statistics as st

    d = deltas
    within1 = sum(1 for x in d if abs(x) <= 1) / len(d)
    print()
    print(f"RESULT words compared      : {total}")
    print(f"RESULT exact chunk agree   : {agree/total:.3f}")
    print(f"RESULT within +-1 chunk    : {within1:.3f}")
    print(f"RESULT mean delta (chunks) : {st.mean(d):+.3f}")
    print(f"RESULT median delta        : {st.median(d):+.1f}")
    print(f"RESULT stdev delta         : {st.pstdev(d):.3f}")
    print(f"RESULT mean peak posterior : {st.mean(conf):.3f}")
    hist = {}
    for x in d:
        k = max(-4, min(4, x))
        hist[k] = hist.get(k, 0) + 1
    print("RESULT delta histogram (model_chunk - aligner_chunk):")
    for k in sorted(hist):
        lbl = f"{k:+d}" if abs(k) < 4 else (f"<=-4" if k < 0 else ">=+4")
        print(f"RESULT   {lbl:>5s}  {hist[k]:6d}  {hist[k]/len(d):6.1%}")


if __name__ == "__main__":
    main()
