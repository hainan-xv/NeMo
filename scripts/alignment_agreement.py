#!/usr/bin/env python3
"""Agreement between two distilled alignments (and the original aligner).

Agreement is measured in CHUNK assignments, not raw timestamps: training only
sees which chunk a word is emitted from, so two timestamps that differ by 40ms
but land in the same chunk agree as far as the model is concerned. Reported
across chunk sizes because that relationship is the whole question for
multi-chunk training -- finer chunks resolve more disagreement.
"""
import argparse
import collections
import json


def load(path):
    d = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="original forced-aligner manifest")
    ap.add_argument("--a", required=True, help="alignment A jsonl")
    ap.add_argument("--b", required=True, help="alignment B jsonl")
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--frame", type=float, default=0.08)
    ap.add_argument("--delay", type=int, default=3)
    ap.add_argument(
        "--shift-b-frames",
        type=float,
        default=0.0,
        help="add N frames to every B timestamp before binning. B (the frame-level "
        "teacher) sits ~1 frame earlier than A; at chunk 14 that is invisible but "
        "at chunk 1 it is a whole chunk, so this measures whether a constant "
        "offset closes the gap.",
    )
    a = ap.parse_args()

    orig = load_manifest(a.manifest)
    A, B = load(a.a), load(a.b)
    keys = [k for k in (set(A) & set(B) & set(orig)) if len(A[k]) == len(B[k]) == len(orig[k])]
    if a.shift_b_frames:
        print(f"[{a.name_b} shifted by {a.shift_b_frames:+g} frame(s) = {a.shift_b_frames*a.frame*1000:+.0f} ms]")
    print(f"utterances compared: {len(keys)}  " f"({a.name_a}={len(A)} {a.name_b}={len(B)} orig={len(orig)})")

    def ch(e, C, shift=0.0):
        return int((float(e) / a.frame + a.delay + shift) // C)

    def chb(e, C):
        return ch(e, C, a.shift_b_frames)

    print(f"\n{'chunk':<8}{'span':<9}{'A=B':>9}{'A=orig':>9}{'B=orig':>9}{'all three':>11}")
    for C in (2, 7, 14, 28, 42):
        n = ab = ao = bo = all3 = 0
        for k in keys:
            for wa, wb, wo in zip(A[k], B[k], orig[k]):
                ca, cb, co = ch(wa["end_time"], C), chb(wb["end_time"], C), ch(wo["end_time"], C)
                n += 1
                ab += ca == cb
                ao += ca == co
                bo += cb == co
                all3 += ca == cb == co
        print(
            f"{C:<8}{C*a.frame:<9.2f}{100*ab/max(n,1):8.1f}%{100*ao/max(n,1):8.1f}%"
            f"{100*bo/max(n,1):8.1f}%{100*all3/max(n,1):10.1f}%"
        )

    # Where they differ at chunk 14, by how much and in which direction
    d = collections.Counter()
    for k in keys:
        for wa, wb in zip(A[k], B[k]):
            d[max(-3, min(3, chb(wb["end_time"], 14) - ch(wa["end_time"], 14)))] += 1
    tot = sum(d.values())
    print(f"\nchunk-14 disagreement, {a.name_b} minus {a.name_a} (negative = {a.name_b} earlier):")
    for s in sorted(d):
        lab = f"{s:+d}" + (" (clipped)" if abs(s) == 3 else "")
        print(f"    {lab:<14}{d[s]:>9}  {100*d[s]/max(tot,1):6.2f}%")

    # Raw timing gap, in frames, independent of any chunk grid
    gaps = []
    for k in keys:
        for wa, wb in zip(A[k], B[k]):
            gaps.append((float(wb["end_time"]) - float(wa["end_time"])) / a.frame)
    gaps.sort()
    q = lambda p: gaps[min(len(gaps) - 1, int(p * len(gaps)))]  # noqa: E731
    print(
        f"\nraw gap in frames ({a.name_b} - {a.name_a}): "
        f"p10={q(.10):+.1f} median={q(.50):+.1f} p90={q(.90):+.1f} mean={sum(gaps)/len(gaps):+.2f}"
    )


if __name__ == "__main__":
    main()
