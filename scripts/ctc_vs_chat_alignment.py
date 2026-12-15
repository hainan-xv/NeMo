#!/usr/bin/env python3
"""Agreement between the phase-1 CTC head's word timing and the CHAT / Viterbi / forced-aligner sets.

For N random utterances that already carry CHAT (chunk-level) and RNN-T Viterbi (frame-level) sidecars,
force-align the reference words with the CTC head (Viterbi over the CTC lattice, no external library) and
take each word's END as the frame of its last token. Agreement is reported in CHUNK assignment, the unit
SCRIPT training sees, using the same rule as scripts/alignment_agreement.py:
    chunk = int((end_time / frame + delay) // C)

The encoder is the pretrained nemotron streaming encoder with the phase-1 checkpoint's weights loaded and
the training-time look-ahead (chunked_limited, left 70, right 1).
"""
import argparse
import collections
import io
import json
import os
import random
import sys
import tarfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NEG = -1e30


def ctc_force_align(logp: np.ndarray, tokens, blank: int):
    """Viterbi forced alignment. logp: (T, V) log-probs; tokens: list[int].

    Returns (frame_of_each_token, ok). frame_of_each_token[i] is the LAST frame token i occupies.
    ok is False when the lattice is infeasible (T < L + adjacent repeats).
    """
    T, L = logp.shape[0], len(tokens)
    if L == 0:
        return [], True
    S = 2 * L + 1
    lab = np.full(S, blank, dtype=np.int64)
    lab[1::2] = tokens
    # a skip (s-2 -> s) is allowed onto a non-blank state whose label differs from the one two back
    can_skip = np.zeros(S, dtype=bool)
    for s in range(3, S, 2):
        can_skip[s] = lab[s] != lab[s - 2]
    em = logp[:, lab]  # (T, S)
    dp = np.full((T, S), NEG)
    bp = np.zeros((T, S), dtype=np.int8)  # 0 stay, 1 from s-1, 2 from s-2
    dp[0, 0] = em[0, 0]
    if S > 1:
        dp[0, 1] = em[0, 1]
    for t in range(1, T):
        stay = dp[t - 1]
        prev1 = np.concatenate(([NEG], dp[t - 1, :-1]))
        prev2 = np.concatenate(([NEG, NEG], dp[t - 1, :-2]))
        prev2 = np.where(can_skip, prev2, NEG)
        stack = np.stack([stay, prev1, prev2])
        arg = stack.argmax(0)
        dp[t] = stack[arg, np.arange(S)] + em[t]
        bp[t] = arg
    end = S - 1 if S == 1 or dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if dp[T - 1, end] <= NEG / 2:
        return None, False
    last_frame = [-1] * L
    s = end
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:
            i = s // 2
            if last_frame[i] < 0:
                last_frame[i] = t
        s -= int(bp[t, s])
    return last_frame, True


def word_end_frames(logp, word_ids, blank):
    """word_ids: list[list[int]] -> end frame of each word (last frame of its last token), or None."""
    flat = [t for w in word_ids for t in w]
    frames, ok = ctc_force_align(logp, flat, blank)
    if not ok:
        return None
    out, k = [], 0
    for w in word_ids:
        k += len(w)
        out.append(frames[k - 1])
    return out


def load_jsonl_by_key(path):
    d = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        d[r["key"]] = r["alignments"]
    return d


def load_manifest(path, shard_k):
    d = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        sid = r.get("shard_id")
        if not isinstance(sid, int):
            sid = shard_k
        if r.get("alignments"):
            d[f"{sid}|{r.get('audio_filepath','')}"] = (r["audio_filepath"], r["alignments"])
    return d


def read_tar_members(tar_path, names):
    want, out = set(names), {}
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if m.name in want:
                out[m.name] = tf.extractfile(m).read()
                if len(out) == len(want):
                    break
    return out


def load_model(a, dev):
    import torch
    from nemo.collections.asr.models import ASRModel

    asr = ASRModel.restore_from(a.asr_nemo, map_location="cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    enc_sd = {k[len("perception.encoder.") :]: v for k, v in sd.items() if k.startswith("perception.encoder.")}
    miss, unexp = asr.encoder.load_state_dict(enc_sd, strict=False)
    if not enc_sd or len(miss) > 0:
        raise RuntimeError(f"encoder weights did not load cleanly: {len(enc_sd)} tensors, missing={miss[:5]}")
    head = {k[len("ctc_head.") :]: v for k, v in sd.items() if k.startswith("ctc_head.")}
    if "weight" not in head:
        raise RuntimeError("checkpoint has no ctc_head.* weights")
    lin = torch.nn.Linear(head["weight"].shape[1], head["weight"].shape[0])
    lin.load_state_dict(head)
    left, right = [int(x) for x in a.att_context.split(",")]
    asr.encoder.att_chunk_offset = 0
    asr.encoder.att_context_size = [left, right]
    asr = asr.to(dev).eval()
    return asr, lin.to(dev).float().eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="phase-1 (CTC-only) training checkpoint")
    ap.add_argument("--asr-nemo", required=True)
    ap.add_argument("--tokenizer", required=True, help="CTC sentencepiece model")
    ap.add_argument("--input-cfg", required=True)
    ap.add_argument("--chat-parts", required=True)
    ap.add_argument("--vit-parts", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--units", type=int, default=10, help="tar shards to draw from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--att-context", default="70,1")
    ap.add_argument("--frame", type=float, default=0.08)
    ap.add_argument("--delay", type=int, default=3)
    ap.add_argument("--max-sec", type=float, default=40.0)
    ap.add_argument("--dump", default="", help="write per-word frames as jsonl")
    a = ap.parse_args()

    import sentencepiece as spm
    import soundfile as sf
    import torch
    import yaml

    from distill_all import expand_units

    rng = random.Random(a.seed)
    sp = spm.SentencePieceProcessor(model_file=a.tokenizer)
    blank = sp.get_piece_size()

    ic = yaml.safe_load(open(a.input_cfg))[0]["input_cfg"]
    cands = []
    for ci, k, man, tar in expand_units(ic):
        p1 = os.path.join(a.chat_parts, f"c{ci}_s{k}.jsonl")
        p2 = os.path.join(a.vit_parts, f"c{ci}_s{k}.jsonl")
        if all(os.path.isfile(p) for p in (p1, p2, man, tar)):
            cands.append((ci, k, man, tar, p1, p2))
    rng.shuffle(cands)
    cands = cands[: a.units]
    per_unit = max(1, a.n // max(1, len(cands)))
    print(f"drawing ~{per_unit} utterances from each of {len(cands)} shards", flush=True)

    items = []  # (key, audio_bytes, orig_words, chat_words, vit_words)
    for ci, k, man, tar, p1, p2 in cands:
        orig, chat, vit = load_manifest(man, k), load_jsonl_by_key(p1), load_jsonl_by_key(p2)
        keys = [x for x in orig if x in chat and x in vit and len(orig[x][1]) == len(chat[x]) == len(vit[x])]
        rng.shuffle(keys)
        keys = keys[: per_unit * 2]  # headroom for length/infeasible drops
        mem = read_tar_members(tar, [orig[x][0] for x in keys])
        got = 0
        for x in keys:
            if orig[x][0] in mem and got < per_unit:
                items.append((x, mem[orig[x][0]], orig[x][1], chat[x], vit[x]))
                got += 1
        print(f"  c{ci}_s{k}: {got}/{per_unit}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    asr, head = load_model(a, dev)

    rows, n_inf, n_long, n_tok_mis = [], 0, 0, 0
    for x, raw, ow, cw, vw in items:
        wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(1)
        if sr != 16000 or len(wav) / sr > a.max_sec:
            n_long += 1
            continue
        words = [w["text"] for w in ow]
        ids = [sp.encode(w) for w in words]
        if sp.decode([t for w in ids for t in w]) != " ".join(words):
            n_tok_mis += 1  # per-word tokenisation does not reproduce the sentence; timing would be misassigned
            continue
        sig = torch.from_numpy(wav)[None].to(dev)
        ln = torch.tensor([sig.shape[1]], device=dev)
        with torch.no_grad():
            enc, el = asr.forward(input_signal=sig, input_signal_length=ln)
            lp = torch.log_softmax(head(enc.transpose(1, 2).float()), -1)[0, : int(el[0])].cpu().numpy()
        wf = word_end_frames(lp, ids, blank)
        if wf is None:
            n_inf += 1
            continue
        rows.append((x, [f * a.frame for f in wf], ow, cw, vw))

    print(
        f"\nutterances scored: {len(rows)}  (infeasible={n_inf} too_long_or_sr={n_long} tokenisation_mismatch={n_tok_mis})"
    )
    if a.dump:
        with open(a.dump, "w") as fo:
            for x, ct, ow, cw, vw in rows:
                fo.write(
                    json.dumps(
                        {
                            "key": x,
                            "words": [w["text"] for w in ow],
                            "ctc": ct,
                            "orig": [w["end_time"] for w in ow],
                            "chat": [w["end_time"] for w in cw],
                            "vit": [w["end_time"] for w in vw],
                        }
                    )
                    + "\n"
                )

    def ch(e, C):
        return int((float(e) / a.frame + a.delay) // C)

    n_words = sum(len(r[1]) for r in rows)
    print(f"words: {n_words}\n")
    print(f"{'chunk':<7}{'CTC=CHAT':>10}{'CTC=VIT':>10}{'CTC=orig':>10}{'CHAT=VIT':>10}{'CHAT=orig':>11}")
    for C in (7, 14, 28, 42):
        c = collections.Counter()
        for _x, ct, ow, cw, vw in rows:
            for t, o, h, v in zip(ct, ow, cw, vw):
                k_t, k_o, k_h, k_v = ch(t, C), ch(o["end_time"], C), ch(h["end_time"], C), ch(v["end_time"], C)
                c["n"] += 1
                c["ct_h"] += k_t == k_h
                c["ct_v"] += k_t == k_v
                c["ct_o"] += k_t == k_o
                c["h_v"] += k_h == k_v
                c["h_o"] += k_h == k_o
        n = max(1, c["n"])
        print(
            f"{C:<7}{100*c['ct_h']/n:>9.1f}%{100*c['ct_v']/n:>9.1f}%{100*c['ct_o']/n:>9.1f}%"
            f"{100*c['h_v']/n:>9.1f}%{100*c['h_o']/n:>10.1f}%"
        )

    print("\nsigned gap in frames (CTC - other), 80 ms each; negative = CTC earlier")
    for name, idx in (("CHAT", 3), ("VIT", 4), ("orig", 2)):
        d = []
        for r in rows:
            for t, o in zip(r[1], r[idx]):
                d.append(t / a.frame - o["end_time"] / a.frame)
        d = np.array(d)
        print(
            f"  vs {name:<5} mean {d.mean():+.2f}  median {np.median(d):+.2f}  "
            f"p10 {np.percentile(d,10):+.2f}  p90 {np.percentile(d,90):+.2f}"
        )

    print("\nat chunk 14, where CTC and CHAT disagree: earlier / later (CTC relative to CHAT)")
    e = l = n = 0
    for _x, ct, _ow, cw, _vw in rows:
        for t, h in zip(ct, cw):
            n += 1
            kt, kh = ch(t, 14), ch(h["end_time"], 14)
            e += kt < kh
            l += kt > kh
    print(f"  earlier {100*e/max(1,n):.1f}%   later {100*l/max(1,n):.1f}%")


if __name__ == "__main__":
    main()
