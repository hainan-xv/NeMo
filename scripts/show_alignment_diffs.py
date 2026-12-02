#!/usr/bin/env python3
"""Find the utterances whose alignments changed most, and extract their audio.

Pairs the ORIGINAL forced-aligner manifest with the DISTILLED sidecar, scores
each utterance by how many words crossed a CHUNK boundary (the only change
training sees), writes the top-N audio files out of the tar, and prints a
word-level table so the shift can be checked by ear.
"""
import argparse
import json
import os
import tarfile


def chunk_of(t, frame, delay, chunk):
    return int((float(t) / frame + delay) // chunk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--distilled", required=True)
    ap.add_argument("--tar", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=14)
    ap.add_argument("--frame", type=float, default=0.08)
    ap.add_argument("--delay", type=int, default=3)
    ap.add_argument("--min-words", type=int, default=4)
    ap.add_argument(
        "--rank",
        choices=["isolated", "magnitude", "fraction"],
        default="isolated",
        help="isolated: exactly ONE word moved, sorted by how far -- a controlled example, "
        "since every other word is identically aligned. magnitude: largest single-word shift. "
        "fraction: most words moved (conflates many small jitters with one real relocation).",
    )
    ap.add_argument("--max-moved", type=int, default=1, help="for --rank isolated: how many moved words to allow")
    a = ap.parse_args()

    dist = {}
    with open(a.distilled) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            dist[r["key"]] = r["alignments"]

    scored = []
    with open(a.manifest) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            sid = r.get("shard_id")
            if not isinstance(sid, int):
                sid = 0
            new = dist.get(f"{sid}|{r.get('audio_filepath','')}")
            old = r.get("alignments")
            if not new or not old or len(new) != len(old) or len(old) < a.min_words:
                continue
            rows, moved, max_shift, max_sec = [], 0, 0, 0.0
            for o, d in zip(old, new):
                to = chunk_of(o["end_time"], a.frame, a.delay, a.chunk)
                tn = chunk_of(d["end_time"], a.frame, a.delay, a.chunk)
                if tn != to:
                    moved += 1
                    if abs(tn - to) > abs(max_shift):
                        max_shift = tn - to
                        max_sec = float(d["end_time"]) - float(o["end_time"])
                rows.append(
                    (
                        o.get("text", ""),
                        float(o.get("start_time", 0)),
                        float(o["end_time"]),
                        float(d["end_time"]),
                        to,
                        tn,
                    )
                )
            if moved:
                scored.append((moved / len(rows), moved, len(rows), r, rows, max_shift, max_sec))

    # Ranking choice matters. Counting moved words conflates many small boundary
    # jitters with one word genuinely relocated, and when several words move at
    # once you cannot tell by ear which change is the interesting one. "isolated"
    # keeps only utterances where every other word is identically aligned, so the
    # single shift is a controlled comparison.
    if a.rank == "isolated":
        scored = [x for x in scored if x[1] <= a.max_moved]
        scored.sort(key=lambda x: (-abs(x[5]), -abs(x[6])))
    elif a.rank == "magnitude":
        scored.sort(key=lambda x: (-abs(x[5]), -abs(x[6])))
    else:
        scored.sort(key=lambda x: (-x[0], -x[1]))
    os.makedirs(a.out_dir, exist_ok=True)
    want = {}
    for i, (frac, moved, n, r, rows, msh, msec) in enumerate(scored[: a.top]):
        want[os.path.basename(r["audio_filepath"])] = (i, frac, moved, n, r, rows, msh, msec)

    found = {}
    with tarfile.open(a.tar) as tf:
        for ti in tf:
            if ti.name in want:
                i = want[ti.name][0]
                dest = os.path.join(a.out_dir, f"{i:02d}_{ti.name}")
                with open(dest, "wb") as fo:
                    fo.write(tf.extractfile(ti).read())
                found[ti.name] = dest
            if len(found) == len(want):
                break

    print(f"candidates under --rank {a.rank}: {len(scored)}\n")
    for name, (i, frac, moved, n, r, rows, msh, msec) in sorted(want.items(), key=lambda x: x[1][0]):
        path = found.get(name, "<not in this tar>")
        print("=" * 78)
        print(f"[{i}] {name}")
        print(
            f"    {moved}/{n} words moved   largest shift {msh:+d} chunk(s) = {msec:+.2f}s   dur={r.get('duration')}s"
        )
        print(f"    audio: {path}")
        print(f"    text : {str(r.get('text',''))[:110]}")
        print(f"    {'word':<16}{'start':>7}{'orig_end':>10}{'dist_end':>10}{'Δs':>7}  chunk")
        for w, st, oe, de, to, tn in rows:
            mark = "  <-- moved" if tn != to else ""
            print(f"    {str(w)[:15]:<16}{st:7.2f}{oe:10.2f}{de:10.2f}{de-oe:+7.2f}  {to}->{tn}{mark}")
    print("=" * 78)


if __name__ == "__main__":
    main()
