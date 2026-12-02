#!/usr/bin/env python3
"""How late does each teacher place words, relative to the forced aligner?

The two distillation teachers differ in architecture, vocabulary and quality:
  CHAT  = cmp_chat_rnnt1k, chunk-level lattice, 1k vocab, leaderboard 6.38
  VIT   = nemotron-speech-streaming-en-0.6b, frame-level, 1024 vocab, LB 5.67

Both are RNN-T, whose loss never penalises emitting late, so each has its own
emission delay. This measures that delay directly, in frames, against the
aligner's acoustic word-end -- the same quantity for both, on the same words.
"""
import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_side(path):
    d = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "key" in r and "alignments" in r:
            d[r["key"]] = r["alignments"]
    return d


def load_manifest(path, shard_k=0):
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
            d[f"{sid}|{r.get('audio_filepath','')}"] = r["alignments"]
    return d


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(p / 100.0 * (len(xs) - 1)))))]


def describe(name, gaps, frame):
    if not gaps:
        print(f"  {name:<10} no data")
        return
    print(
        f"  {name:<10} n={len(gaps):>9}  mean={statistics.fmean(gaps):+6.2f}f "
        f"({statistics.fmean(gaps)*frame*1000:+6.0f}ms)  median={pct(gaps,50):+5.1f}f  "
        f"p10={pct(gaps,10):+5.1f}f  p90={pct(gaps,90):+5.1f}f  "
        f"late%={100*sum(1 for g in gaps if g>0)/len(gaps):5.1f} "
        f"same%={100*sum(1 for g in gaps if g==0)/len(gaps):5.1f} "
        f"early%={100*sum(1 for g in gaps if g<0)/len(gaps):5.1f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-cfg", required=True)
    ap.add_argument("--chat-parts", required=True)
    ap.add_argument("--vit-parts", required=True)
    ap.add_argument("--max-corpora", type=int, default=12)
    ap.add_argument("--frame", type=float, default=0.08)
    a = ap.parse_args()

    import yaml

    from distill_all import expand_units

    ic = yaml.safe_load(open(a.input_cfg))[0]["input_cfg"]
    units = expand_units(ic)

    seen = {}
    for ci, k, man, _tar in units:
        if ci in seen:
            continue
        p1 = os.path.join(a.chat_parts, f"c{ci}_s{k}.jsonl")
        p2 = os.path.join(a.vit_parts, f"c{ci}_s{k}.jsonl")
        if os.path.isfile(p1) and os.path.isfile(p2) and os.path.isfile(man):
            seen[ci] = (k, man, p1, p2)

    allc, allv = [], []
    for ci in sorted(seen)[: a.max_corpora]:
        k, man, p1, p2 = seen[ci]
        orig, A, B = load_manifest(man, k), load_side(p1), load_side(p2)
        keys = [x for x in (set(A) & set(B) & set(orig)) if len(A[x]) == len(B[x]) == len(orig[x])]
        gc, gv = [], []
        for x in keys:
            for wa, wb, wo in zip(A[x], B[x], orig[x]):
                o = float(wo["end_time"]) / a.frame
                gc.append(float(wa["end_time"]) / a.frame - o)
                gv.append(float(wb["end_time"]) / a.frame - o)
        name = man.split("/")[-4] if len(man.split("/")) > 4 else f"c{ci}"
        print(f"\n### c{ci}_s{k}  {name}  ({len(keys)} utts)", flush=True)
        describe("CHAT", gc, a.frame)
        describe("VIT", gv, a.frame)
        allc += gc
        allv += gv

    print(f"\n{'='*78}\nPOOLED over {min(len(seen), a.max_corpora)} corpora, vs forced aligner\n{'='*78}")
    describe("CHAT", allc, a.frame)
    describe("VIT", allv, a.frame)
    if allc and allv:
        d = statistics.fmean(allv) - statistics.fmean(allc)
        print(f"\n  VIT minus CHAT: {d:+.2f} frames ({d*a.frame*1000:+.0f} ms)")


if __name__ == "__main__":
    main()
