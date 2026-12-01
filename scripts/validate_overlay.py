#!/usr/bin/env python3
"""Prove that swapping timings in at read time == reading the rewritten copy.

For the chunk-level alignments we have BOTH artifacts: the original manifests
plus the sidecar, and the ~1.8TB rewritten tree that was built from them. So we
can read the same shards both ways and demand the resulting cuts be identical.
If they are, the read-time swap is a drop-in replacement for the rewrite, and
the Viterbi run needs no 1.8TB copy.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def cut_key(c):
    return getattr(c, "id", None)


def _align_of(d):
    """Pull out just the word timings, which is what the swap changes."""
    for sup in d.get("supervisions") or []:
        if sup.get("alignment"):
            return sup["alignment"]
    cust = d.get("custom") or {}
    return cust.get("alignments", d.get("alignments", "<none found>"))


PROVENANCE = ("manifest_origin", "tar_origin")


def scrub(o):
    """Drop raw audio so the comparison is about metadata, and printable.

    Both sides read the same tar member, so the bytes are identical by
    construction; carrying them makes the dicts huge and unserialisable.
    """
    if isinstance(o, bytes):
        return f"<{len(o)} bytes>"
    if isinstance(o, dict):
        return {k: scrub(v) for k, v in o.items() if k not in PROVENANCE}
    if isinstance(o, (list, tuple)):
        return [scrub(v) for v in o]
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-cfg", required=True)
    ap.add_argument("--applied-root", required=True, help="the rewritten manifest tree (ground truth)")
    ap.add_argument("--overlay-root", required=True, help="sidecar laid out by manifest path")
    ap.add_argument("--num-units", type=int, default=12)
    ap.add_argument("--max-cuts", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import yaml

    from distill_all import expand_units
    from nemo.collections.common.data.lhotse.nemo_adapters import LazyNeMoTarredIterator

    ic = yaml.safe_load(open(a.input_cfg))[0]["input_cfg"]
    units = expand_units(ic)
    rng = random.Random(a.seed)
    rng.shuffle(units)

    checked_units = checked_cuts = 0
    diff_cuts = 0
    no_applied = no_part = no_tar = unreadable = 0
    examples = []

    for ci, k, man, tar in units:
        if checked_units >= a.num_units:
            break
        applied = os.path.join(a.applied_root, man.lstrip("/"))
        side = os.path.join(a.overlay_root, man.lstrip("/"))
        if not os.path.isfile(applied):
            no_applied += 1
            continue
        if not os.path.isfile(side):
            no_part += 1
            continue
        if not os.path.isfile(tar):
            no_tar += 1
            continue

        kw = dict(tar_paths=tar, shuffle_shards=False, shard_seed=0, skip_missing_manifest_entries=True)
        try:
            it_truth = iter(LazyNeMoTarredIterator(manifest_path=applied, **kw))
            it_swap = iter(LazyNeMoTarredIterator(manifest_path=man, alignment_overlay_root=a.overlay_root, **kw))
        except (TypeError, AssertionError) as e:
            unreadable += 1
            print(f"  skip c{ci}_s{k}: {type(e).__name__} {str(e)[:120]}", flush=True)
            continue

        n = 0
        while n < a.max_cuts:
            ta = next(it_truth, None)
            tb = next(it_swap, None)
            if ta is None and tb is None:
                break
            if ta is None or tb is None:
                diff_cuts += 1
                examples.append(f"length mismatch at cut {n} in {man}")
                break
            da, db = scrub(ta.to_dict()), scrub(tb.to_dict())
            if da != db:
                diff_cuts += 1
                if len(examples) < 5:
                    msg = (
                        f"EXAMPLE {cut_key(ta)} in {man}\n"
                        f"  truth={json.dumps(_align_of(da))[:700]}\n"
                        f"  swap ={json.dumps(_align_of(db))[:700]}"
                    )
                    examples.append(msg)
                    print(msg, flush=True)
            n += 1
        checked_cuts += n
        checked_units += 1
        print(f"  unit c{ci}_s{k}: {n} cuts, running diffs={diff_cuts}", flush=True)

    print(f"RESULT units={checked_units} cuts={checked_cuts} differing_cuts={diff_cuts}")
    print(f"RESULT skipped no_applied={no_applied} no_sidecar={no_part} no_tar={no_tar} unreadable={unreadable}")
    if checked_cuts == 0:
        print("RESULT VERDICT=INCONCLUSIVE (no cuts compared)")
        sys.exit(1)
    print("RESULT VERDICT=" + ("IDENTICAL" if diff_cuts == 0 else "MISMATCH"))
    sys.exit(0 if diff_cuts == 0 else 2)


if __name__ == "__main__":
    main()
