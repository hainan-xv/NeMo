#!/usr/bin/env python3
"""Concatenate per-shard distillation parts into one sidecar JSONL.

The distillation launcher only cat's the parts when every shard exits cleanly.
When the pass is cancelled or times out, the parts are still usable but the
FINAL line of each one may be torn mid-write, so it is validated and dropped if
it does not parse. Streams line by line -- the parts total several GB.
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True, help="glob for the .part* files")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    parts = sorted(glob.glob(a.parts))
    if not parts:
        raise SystemExit(f"no parts matched {a.parts!r}")

    total = 0
    torn = 0
    with open(a.out, "w") as fo:
        for p in parts:
            n = 0
            prev = None
            with open(p) as fi:
                for line in fi:
                    # hold one line back so the last one can be validated
                    if prev is not None:
                        fo.write(prev)
                        n += 1
                    prev = line
            if prev is not None:
                try:
                    json.loads(prev)
                except Exception:
                    torn += 1
                else:
                    fo.write(prev)
                    n += 1
            total += n
            print(f"  {os.path.basename(p)}: {n}", flush=True)

    print(f"RESULT sidecar_records={total} torn_lines_dropped={torn} -> {a.out}")


if __name__ == "__main__":
    main()
