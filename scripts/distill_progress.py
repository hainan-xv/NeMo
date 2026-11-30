#!/usr/bin/env python3
"""Progress and ETA for the full-corpus distillation, weighted by AUDIO HOURS.

Counting finished UNITS is misleading: a unit is one tar shard, and shards
differ by ~8x in utterance count between corpora (corpus 0 ~969 utts, corpus 1
~8000). Weighting each unit by its corpus's hours/shard gives a progress figure
that means something.
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-cfg", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--elapsed-sec", type=float, default=0, help="wall seconds of work so far")
    ap.add_argument("--nodes", type=int, default=8)
    a = ap.parse_args()

    import yaml

    from distill_all import expand_units

    ic = yaml.safe_load(open(a.input_cfg))[0]["input_cfg"]
    units = expand_units(ic)
    per_corpus = {}
    for ci, _k, _m, _t in units:
        per_corpus[ci] = per_corpus.get(ci, 0) + 1
    hours_per_unit = {ci: float(ic[ci].get("hours", 0)) / n for ci, n in per_corpus.items()}

    marks = os.path.join(a.out_dir, "marks")
    done = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(marks, "*.done"))}

    tot_h = sum(hours_per_unit[ci] for ci, _k, _m, _t in units)
    done_h = 0.0
    done_u = 0
    for ci, k, _m, _t in units:
        if f"c{ci}_s{k}" in done:
            done_h += hours_per_unit[ci]
            done_u += 1

    utt = 0
    for f in glob.glob(os.path.join(marks, "*.done")):
        try:
            utt += int(open(f).read().split()[0])
        except Exception:
            pass

    print(f"units      {done_u:>7}/{len(units)}  ({100*done_u/max(len(units),1):.2f}%)")
    print(f"audio_hrs  {done_h:>7.0f}/{tot_h:.0f}  ({100*done_h/max(tot_h,1):.2f}%)")
    print(f"utterances {utt}")
    if a.elapsed_sec > 0 and done_h > 0:
        rate = done_h / (a.elapsed_sec / 3600.0)  # audio-hours per wall-hour
        rem = (tot_h - done_h) / rate
        print(f"rate       {rate:.0f} audio-h per wall-h on {a.nodes} nodes")
        print(f"           {rate/a.nodes:.0f} audio-h per node-h")
        print(f"ETA        {rem:.1f} wall-hours remaining  ({rem/4:.1f} legs of 4h)")
        print(f"TOTAL      {(tot_h/rate)*a.nodes:.0f} node-hours for the full corpus")


if __name__ == "__main__":
    main()
