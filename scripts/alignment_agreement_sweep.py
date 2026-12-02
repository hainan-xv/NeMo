#!/usr/bin/env python3
"""Compare the CHAT (chunk-level) and RNN-T (frame-level Viterbi) alignments
across corpora, in the unit training actually sees: chunk assignment.

The two chunk-14 arms trained on these two sets differ on the leaderboard, so
the question is whether the sets themselves differ at chunk-14 granularity --
or whether they agree there and the arms differ for another reason.
"""
import argparse
import collections
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def corpus_name(manifest_path):
    """.../<CORPUS>/en/sharded_manifests/manifest_3.jsonl -> CORPUS"""
    parts = manifest_path.split("/")
    for i, p in enumerate(parts):
        if p == "sharded_manifests" and i >= 3:
            return "/".join(parts[i - 3 : i - 1]).strip("/")
    return os.path.basename(os.path.dirname(manifest_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-cfg", required=True)
    ap.add_argument("--chat-parts", required=True)
    ap.add_argument("--vit-parts", required=True)
    ap.add_argument("--max-corpora", type=int, default=12)
    ap.add_argument("--shifts", default="0", help="comma-separated frame offsets added to the VIT side")
    a = ap.parse_args()

    import yaml

    from distill_all import expand_units

    ic = yaml.safe_load(open(a.input_cfg))[0]["input_cfg"]
    units = expand_units(ic)

    # one shard per corpus, the first that has both alignment files
    seen = {}
    for ci, k, man, _tar in units:
        if ci in seen:
            continue
        p1 = os.path.join(a.chat_parts, f"c{ci}_s{k}.jsonl")
        p2 = os.path.join(a.vit_parts, f"c{ci}_s{k}.jsonl")
        if os.path.isfile(p1) and os.path.isfile(p2) and os.path.isfile(man):
            seen[ci] = (k, man, p1, p2)

    here = os.path.dirname(os.path.abspath(__file__))
    for ci in sorted(seen)[: a.max_corpora]:
        k, man, p1, p2 = seen[ci]
        for sh in a.shifts.split(","):
            print(
                f"\n{'='*78}\n### c{ci}_s{k}  {corpus_name(man)}  shift={sh}\n{'='*78}",
                flush=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    os.path.join(here, "alignment_agreement.py"),
                    "--manifest",
                    man,
                    "--a",
                    p1,
                    "--b",
                    p2,
                    "--name-a",
                    "CHAT",
                    "--name-b",
                    "VIT",
                    "--shift-b-frames",
                    sh,
                ],
                check=False,
            )


if __name__ == "__main__":
    main()
