#!/usr/bin/env python3
"""Why do the distilled alignments beat the forced-aligner ones?

Compares ORIGINAL vs DISTILLED word end_times on the same utterances and
reports, per corpus, how the word->chunk assignment changed. Everything is
expressed in CHUNKS, because that is the only thing training sees: a timestamp
change that does not cross a chunk boundary changes nothing.

Correlates examined, each testing a specific hypothesis about the aligner:
  shift sign     -- does the model think the aligner commits too EARLY or too LATE?
  word position  -- are late-utterance words worse (error accumulation)?
  word length    -- are short function words worse (weak acoustic evidence)?
  word duration  -- are brief words worse?
  gap to next    -- do words followed by silence behave differently?
"""
import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def chunk_of(end_time, frame, delay, chunk):
    return int((float(end_time) / frame + delay) // chunk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-cfg", required=True)
    ap.add_argument("--parts-dir", required=True)
    ap.add_argument("--chunk", type=int, default=14)
    ap.add_argument("--frame", type=float, default=0.08)
    ap.add_argument("--delay", type=int, default=3)
    ap.add_argument("--units-per-corpus", type=int, default=1)
    ap.add_argument("--max-utts-per-unit", type=int, default=4000)
    a = ap.parse_args()

    import yaml

    from distill_all import expand_units

    ic = yaml.safe_load(open(a.input_cfg))[0]["input_cfg"]
    units = expand_units(ic)
    by_corpus = collections.defaultdict(list)
    for u in units:
        by_corpus[u[0]].append(u)

    shift_hist = collections.Counter()
    per_corpus = collections.defaultdict(lambda: {"w": 0, "moved": 0, "late": 0, "early": 0})
    by_pos = collections.defaultdict(lambda: [0, 0])  # decile -> [moved, total]
    by_len = collections.defaultdict(lambda: [0, 0])  # char-length bucket
    by_dur = collections.defaultdict(lambda: [0, 0])  # duration bucket
    by_gap = collections.defaultdict(lambda: [0, 0])  # gap-to-next bucket
    tot_w = tot_moved = 0

    for ci, us in sorted(by_corpus.items()):
        name = ic[ci].get("corpus", f"c{ci}")
        for ci2, k, man, _tar in us[: a.units_per_corpus]:
            part = os.path.join(a.parts_dir, f"c{ci2}_s{k}.jsonl")
            if not os.path.isfile(part) or not os.path.isfile(man):
                continue
            dist = {}
            with open(part) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    dist[r["key"]] = r["alignments"]
            n = 0
            with open(man) as f:
                for line in f:
                    if n >= a.max_utts_per_unit:
                        break
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    sid = r.get("shard_id")
                    if not isinstance(sid, int):
                        sid = int(k)
                    new = dist.get(f"{sid}|{r.get('audio_filepath','')}")
                    old = r.get("alignments")
                    if not new or not old or len(new) != len(old):
                        continue
                    n += 1
                    W = len(old)
                    for i, (o, d) in enumerate(zip(old, new)):
                        to = chunk_of(o["end_time"], a.frame, a.delay, a.chunk)
                        tn = chunk_of(d["end_time"], a.frame, a.delay, a.chunk)
                        s = tn - to
                        moved = 1 if s != 0 else 0
                        shift_hist[max(-4, min(4, s))] += 1
                        pc = per_corpus[name]
                        pc["w"] += 1
                        pc["moved"] += moved
                        pc["late"] += 1 if s > 0 else 0
                        pc["early"] += 1 if s < 0 else 0
                        tot_w += 1
                        tot_moved += moved
                        dec = min(9, int(10 * i / max(W, 1)))
                        by_pos[dec][0] += moved
                        by_pos[dec][1] += 1
                        L = len(str(o.get("text", "")))
                        lb = "1" if L <= 1 else "2-3" if L <= 3 else "4-6" if L <= 6 else "7-9" if L <= 9 else "10+"
                        by_len[lb][0] += moved
                        by_len[lb][1] += 1
                        dur = float(o["end_time"]) - float(o.get("start_time", o["end_time"]))
                        db = (
                            "<0.1"
                            if dur < 0.1
                            else (
                                "0.1-0.2"
                                if dur < 0.2
                                else "0.2-0.4" if dur < 0.4 else "0.4-0.8" if dur < 0.8 else "0.8+"
                            )
                        )
                        by_dur[db][0] += moved
                        by_dur[db][1] += 1
                        if i + 1 < W:
                            gap = float(old[i + 1].get("start_time", 0)) - float(o["end_time"])
                            gb = (
                                "<0"
                                if gap < 0
                                else (
                                    "0-0.05"
                                    if gap < 0.05
                                    else "0.05-0.2" if gap < 0.2 else "0.2-0.5" if gap < 0.5 else "0.5+"
                                )
                            )
                            by_gap[gb][0] += moved
                            by_gap[gb][1] += 1

    def show(title, d, order=None):
        print(f"\n--- {title} ---")
        keys = order if order else sorted(d)
        for kk in keys:
            if kk not in d:
                continue
            m, t = d[kk]
            if t:
                print(f"    {str(kk):<10} {100*m/t:6.2f}% moved   (n={t})")

    print(f"words compared = {tot_w}   moved = {tot_moved} ({100*tot_moved/max(tot_w,1):.2f}%)")
    print("\n--- chunk shift distribution (negative = distilled is EARLIER) ---")
    for s in sorted(shift_hist):
        lab = f"{s:+d}" if abs(s) < 4 else f"{s:+d} (clipped)"
        print(f"    {lab:<14} {shift_hist[s]:>10}  {100*shift_hist[s]/max(tot_w,1):6.2f}%")
    print("\n--- per corpus ---")
    for nm, v in sorted(per_corpus.items(), key=lambda x: -x[1]["moved"] / max(x[1]["w"], 1)):
        if v["w"] < 500:
            continue
        print(
            f"    {nm:<16} {100*v['moved']/v['w']:6.2f}% moved   later={100*v['late']/v['w']:5.2f}%  earlier={100*v['early']/v['w']:5.2f}%  (n={v['w']})"
        )
    show("by word position in utterance (decile)", by_pos)
    show("by word length (chars)", by_len, ["1", "2-3", "4-6", "7-9", "10+"])
    show("by word duration (s)", by_dur, ["<0.1", "0.1-0.2", "0.2-0.4", "0.4-0.8", "0.8+"])
    show("by gap to next word (s)", by_gap, ["<0", "0-0.05", "0.05-0.2", "0.2-0.5", "0.5+"])


if __name__ == "__main__":
    main()
