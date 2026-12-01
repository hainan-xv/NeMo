#!/usr/bin/env python3
"""Lay the alignment files out so the dataloader can find them by manifest path.

The distillation writes one file per (corpus, tar-shard) named c<ci>_s<k>.jsonl.
The dataloader, reading manifest M, looks for <root>/<M without leading slash>.
This hard-links the former into the latter layout -- metadata only, so it costs
no space and takes seconds, and the alignment files are not duplicated.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-cfg", required=True)
    ap.add_argument("--parts-dir", required=True)
    ap.add_argument("--out-root", required=True)
    a = ap.parse_args()

    import yaml

    from distill_all import expand_units

    ic = yaml.safe_load(open(a.input_cfg))[0]["input_cfg"]
    units = expand_units(ic)
    made = missing = existed = 0
    for ci, k, man, _tar in units:
        src = os.path.join(a.parts_dir, f"c{ci}_s{k}.jsonl")
        if not os.path.isfile(src):
            missing += 1
            continue
        dst = os.path.join(a.out_root, man.lstrip("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            os.link(src, dst)
            made += 1
        except FileExistsError:
            existed += 1
        except OSError as e:
            print(f"!! {src} -> {dst}: {e}")
            missing += 1
    print(f"RESULT linked={made} already_present={existed} missing_part={missing} of {len(units)} units")
    print(f"RESULT root={a.out_root}")


if __name__ == "__main__":
    main()
