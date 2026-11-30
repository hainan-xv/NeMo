#!/usr/bin/env python3
"""Apply full-corpus distilled alignments into a COPY of the manifest tree.

Per (corpus, tar-shard) unit, exactly like the distillation: each part file
corresponds one-to-one with one manifest shard, so a unit needs only its own
part in memory. Loading the whole sidecar the way the subset script does would
need hundreds of GB at 101.7M utterances / 3.33B words.

Never edits the shipped manifests: output goes to
<out-root>/<original path minus leading slash>.

KEY NORMALISATION. The utterance key is "{shard_id}|{audio_filepath}". Some
shards ship records with shard_id="" and the distillation repaired those to the
shard's own index before producing keys. The ORIGINAL manifest still holds "",
so joining on the raw field would silently miss precisely those records -- they
would keep their original alignments while appearing to have been processed.
The same repair is applied here so both sides agree.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def norm_key(rec, shard_k):
    sid = rec.get("shard_id")
    if not isinstance(sid, int):
        sid = int(shard_k)
    return f"{sid}|{rec.get('audio_filepath', '')}"


def apply_unit(part_path, src_manifest, dst_manifest):
    """Rewrite one manifest shard. Returns (records, rewritten, words, changed)."""
    dist = {}
    if os.path.isfile(part_path):
        with open(part_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                dist[r["key"]] = r["alignments"]

    shard_k = os.path.basename(src_manifest).rsplit("_", 1)[-1].split(".")[0]
    try:
        shard_k = int(shard_k)
    except ValueError:
        shard_k = 0

    n_rec = n_hit = n_word = n_diff = 0
    tmp = dst_manifest + ".tmp"
    os.makedirs(os.path.dirname(dst_manifest), exist_ok=True)
    with open(src_manifest) as fi, open(tmp, "w") as fo:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            n_rec += 1
            new = dist.get(norm_key(r, shard_k))
            old = r.get("alignments")
            # Only replace when the word counts agree: a mismatch means the
            # tokeniser and the aligner disagreed about this utterance, and
            # pairing them positionally would attach the wrong timestamps.
            if new is not None and old and len(old) == len(new):
                n_diff += sum(1 for o, w in zip(old, new) if abs(float(o["end_time"]) - float(w["end_time"])) > 1e-6)
                n_word += len(new)
                r["alignments"] = new
                n_hit += 1
            fo.write(json.dumps(r) + "\n")
    os.replace(tmp, dst_manifest)  # atomic: a partial manifest is never visible
    return n_rec, n_hit, n_word, n_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-cfg", required=True)
    ap.add_argument("--parts-dir", required=True, help="<distill out-dir>/parts")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--marks-dir", required=True, help="where to record applied units")
    ap.add_argument("--num-jobs", type=int, default=1)
    ap.add_argument("--job-index", type=int, default=0)
    ap.add_argument("--deadline-sec", type=float, default=0)
    ap.add_argument("--max-units", type=int, default=0)
    a = ap.parse_args()

    import yaml

    from distill_all import claim, expand_units, partition_units

    ic = yaml.safe_load(open(a.input_cfg))[0]["input_cfg"]
    units = expand_units(ic)

    if a.num_jobs > 1:
        per = {}
        for ci, _k, _m, _t in units:
            per[ci] = per.get(ci, 0) + 1
        hpu = [float(ic[ci].get("hours", 0)) / per[ci] for ci, _k, _m, _t in units]
        slices, load = partition_units(units, hpu, a.num_jobs)
        units = slices[a.job_index]
        print(f"==> slice {a.job_index}/{a.num_jobs}: {len(units)} units, {load[a.job_index]:.0f} audio-h", flush=True)

    os.makedirs(a.marks_dir, exist_ok=True)
    pending = [u for u in units if not os.path.exists(os.path.join(a.marks_dir, f"c{u[0]}_s{u[1]}.done"))]
    print(f"==> units {len(units)} pending {len(pending)}", flush=True)

    t0 = time.time()
    n_units = 0
    rec = hit = word = diff = 0
    missing_parts = 0
    for ci, k, man, _tar in pending:
        if a.deadline_sec and (time.time() - t0) > a.deadline_sec:
            print("==> deadline reached", flush=True)
            break
        if a.max_units and n_units >= a.max_units:
            break
        stem = f"c{ci}_s{k}"
        if not claim(os.path.join(a.marks_dir, stem + ".claim"), 5400):
            continue
        part = os.path.join(a.parts_dir, stem + ".jsonl")
        if not os.path.isfile(part):
            # No distilled output for this shard: copy it through unchanged
            # rather than drop it, and COUNT it so the gap is visible.
            missing_parts += 1
        dst = os.path.join(a.out_root, man.lstrip("/"))
        try:
            r, h, w, d = apply_unit(part, man, dst)
        except Exception as exc:  # noqa: BLE001
            import traceback

            print(f"!! {stem} FAILED: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
            print("".join(traceback.format_exc().splitlines(True)[-8:]), flush=True)
            try:
                os.remove(os.path.join(a.marks_dir, stem + ".claim"))
            except OSError:
                pass
            continue
        with open(os.path.join(a.marks_dir, stem + ".done"), "w") as f:
            f.write(f"{r} {h} {w} {d}\n")
        rec += r
        hit += h
        word += w
        diff += d
        n_units += 1
        if n_units % 100 == 0:
            print(f"    {n_units} units, {rec} records, {hit} rewritten", flush=True)

    el = time.time() - t0
    print(f"RESULT units={n_units} records={rec} rewritten={hit} ({hit/max(rec,1):.1%})")
    print(f"RESULT words_in_rewritten={word} words_changed={diff} ({diff/max(word,1):.1%})")
    print(f"RESULT missing_parts={missing_parts} elapsed_s={el:.1f}")
    left = sum(1 for u in units if not os.path.exists(os.path.join(a.marks_dir, f"c{u[0]}_s{u[1]}.done")))
    print(f"RESULT units_remaining={left} (this slice)")
    print("RESULT ALL_DONE" if left == 0 else "RESULT MORE_WORK_REMAINS")


if __name__ == "__main__":
    main()
