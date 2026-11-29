#!/usr/bin/env python3
"""Carve a reproducible SUBSET input_cfg out of the full Granary config.

The distillation experiment needs TWO arms on the SAME data -- one on the
aligner's timestamps, one on timestamps distilled from the RNN-T posteriors --
so the subset has to be defined once and reused, not re-picked per arm.

Corpora are chosen for domain spread rather than size: read speech, meetings,
telephony and parliamentary, so the result is not an artefact of one acoustic
condition. Weights are RENORMALISED over the subset, otherwise the sampler would
draw from a distribution summing to ~0.01 and the epoch length would be wrong.
"""
import argparse
import json

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--corpora",
        default="davidai:1086,librispeech:492,switchboard:306,voxpopuli:349,ami:69",
        help="corpus:hours pairs identifying which entries to keep",
    )
    ap.add_argument("--manifest-root", default="", help="if set, rewrite manifest paths under this root")
    a = ap.parse_args()

    want = []
    for tok in a.corpora.split(","):
        c, h = tok.rsplit(":", 1)
        want.append((c, float(h)))

    full = yaml.safe_load(open(a.full))
    ic = full[0]["input_cfg"]
    keep = []
    for c, h in want:
        best, bd = None, 1e9
        for e in ic:
            if e.get("corpus") != c:
                continue
            d = abs(float(e.get("hours", 0)) - h)
            if d < bd:
                best, bd = e, d
        if best is None:
            raise SystemExit(f"no entry for corpus {c}")
        if any(k is best for k in keep):
            raise SystemExit(f"corpus {c}:{h} matched an entry already taken; disambiguate by hours")
        keep.append(best)

    tot = sum(float(e.get("hours", 0)) for e in keep)
    wsum = sum(float(e.get("weight", 0)) for e in keep)
    out = []
    for e in keep:
        e = dict(e)
        # Renormalise: the full config's weights sum to 1 across 54 entries, so
        # a raw subset would sum to a fraction and distort epoch length.
        e["weight"] = float(e.get("weight", 0)) / wsum if wsum else 1.0 / len(keep)
        if a.manifest_root:
            mf = e["manifest_filepath"]
            e["manifest_filepath"] = mf.replace(
                "/lustre/fsw/portfolios/nemotron/users/heh/manifests", a.manifest_root.rstrip("/")
            )
        out.append(e)

    # Carry the OUTER group entry's own fields through. The loader treats
    # top-level items as datasets unless type=group, so dropping these makes it
    # read [0] as a dataset and die with "Missing key type" at [0].type.
    grp = {k: v for k, v in full[0].items() if k != "input_cfg"}
    grp.setdefault("type", "group")
    grp.setdefault("weight", 1.0)
    grp["input_cfg"] = out
    yaml.safe_dump([grp], open(a.out, "w"), sort_keys=False)
    print(f"wrote {a.out}")
    print(f"  entries: {len(out)}   hours: {tot:.0f}")
    for e in out:
        print(f"    {e['corpus']:<14} {e.get('hours',0):8.0f}h  w={e['weight']:.4f}")


if __name__ == "__main__":
    main()
