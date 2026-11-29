#!/usr/bin/env python3
"""Compare a batched distillation sidecar against the batch-1 reference run.

The batched path changes two things at once: the model now sees PADDED audio in
a minibatch, and the forward-backward runs in numba instead of a Python loop.
The unit tests cover the second. This covers the first, which no synthetic test
can: if padding perturbs the encoder, every timestamp shifts slightly and the
only symptom is a quietly worse training arm.

Joins on utterance key, so it is insensitive to iteration order.
"""
import argparse
import json


def load(path, limit=0):
    out = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        out[r["key"]] = r["alignments"]
        if limit and len(out) >= limit:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-limit", type=int, default=0)
    ap.add_argument("--tol", type=float, default=1e-4, help="allowed end_time drift in seconds")
    ap.add_argument("--chunk", type=int, default=14)
    ap.add_argument("--frame", type=float, default=0.08)
    ap.add_argument(
        "--max-word-frac", type=float, default=0.0, help="if >0, PASS when the differing-word fraction is below this"
    )
    a = ap.parse_args()

    new = load(a.new)
    ref = load(a.ref, a.ref_limit)
    common = set(new) & set(ref)
    print(f"new={len(new)} ref={len(ref)} common={len(common)}")
    if not common:
        print("RESULT FAIL no overlapping keys -- cannot verify")
        raise SystemExit(1)

    n_utt_diff = 0
    n_word = n_word_diff = 0
    worst = 0.0
    drifts = []
    examples = []
    for k in common:
        a_w, b_w = new[k], ref[k]
        if len(a_w) != len(b_w):
            n_utt_diff += 1
            continue
        bad = False
        for x, y in zip(a_w, b_w):
            n_word += 1
            d = abs(float(x["end_time"]) - float(y["end_time"]))
            worst = max(worst, d)
            if d > a.tol:
                n_word_diff += 1
                drifts.append(d)
                if len(examples) < 20:
                    examples.append((k, x.get("text"), d))
                bad = True
        if bad:
            n_utt_diff += 1

    # Characterise the differences rather than just counting them: a drift of
    # exactly one chunk means an argmax flipped between two near-tied chunks
    # (expected from batched matmul reduction order), whereas large or
    # many-chunk drifts would mean the batched path is genuinely wrong.
    if drifts:
        chunk_s = a.chunk * a.frame
        import collections

        hist = collections.Counter(round(d / chunk_s, 1) for d in drifts)
        print("RESULT drift_in_chunks " + " ".join(f"{k}:{v}" for k, v in sorted(hist.items())))
        for k, w, d in examples[:8]:
            print(f"    e.g. {d:.3f}s ({d/chunk_s:.2f} chunks) word={w!r} key={k[:70]}")
    print(f"RESULT utts_compared={len(common)} utts_differing={n_utt_diff}")
    print(f"RESULT words_compared={n_word} words_differing={n_word_diff} worst_drift={worst:.6f}s")
    frac = n_word_diff / max(n_word, 1)
    if n_utt_diff == 0:
        print("RESULT PASS batched output is identical to the batch-1 reference")
    elif a.max_word_frac and frac <= a.max_word_frac:
        print(f"RESULT PASS differing words {frac:.5%} within tolerance {a.max_word_frac:.5%}")
    else:
        print(f"RESULT FAIL {n_utt_diff}/{len(common)} utterances differ ({frac:.5%} of words)")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
