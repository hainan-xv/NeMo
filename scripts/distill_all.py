#!/usr/bin/env python3
"""Resumable, exhaustive distillation over the full corpus.

WHY A UNIT DRIVER. Lhotse multiplexes its sources -- and a corpus's own tar
shards -- at RANDOM WITH REPLACEMENT. One pass therefore reaches only part of
the data, two passes reach different parts, and no amount of re-running
converges on complete coverage. Earlier attempts to reproduce a key set that
way missed 48,909 then 6,836 utterances.

A single tar shard is a SINGLE source, so there is nothing to multiplex and the
stream is one deterministic pass over exactly its contents. This driver treats
(corpus, tar-shard) as the unit of work:

  * exhaustive   -- every unit processed once covers the corpus exactly
  * resumable    -- a unit is done when its .done marker exists, so a 4h leg
                    that ends mid-corpus loses at most one unit
  * parallel     -- units are claimed with O_EXCL, so N workers across any
                    number of jobs never process the same unit twice
  * interruptible-- output is written to .tmp and renamed, so a killed worker
                    leaves no half-written part that a later run would trust

Usage (one worker per GPU; resubmit the same job until it reports ALL_DONE):
  python scripts/distill_all.py --nemo M.nemo --input-cfg full.yaml \\
      --out-dir /path/out --deadline-sec 13500
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


RANGE_RE = re.compile(r"__OP_(\d+)\.\.(\d+)_CL_")


def expand_units(input_cfg):
    """(corpus_index, shard_index, manifest_path, tar_path) for every tar shard.

    The config names a RANGE (``manifest__OP_0..64_CL_.jsonl``); on disk those
    are ``manifest_0.jsonl`` .. ``manifest_64.jsonl`` beside ``audio_K.tar``.
    """
    units = []
    for ci, e in enumerate(input_cfg):
        man = str(e.get("manifest_filepath", ""))
        tar = str(e.get("tarred_audio_filepaths", ""))
        m = RANGE_RE.search(man)
        if not m:
            units.append((ci, 0, man, tar))  # single, unsharded source
            continue
        lo, hi = int(m.group(1)), int(m.group(2))
        for k in range(lo, hi + 1):
            units.append(
                (
                    ci,
                    k,
                    RANGE_RE.sub(f"_{k}", man),
                    RANGE_RE.sub(f"_{k}", tar),
                )
            )
    return units


def partition_units(units, hours_per_unit, num_jobs):
    """Split units into num_jobs slices of roughly EQUAL AUDIO HOURS.

    Not equal unit counts: a unit is one tar shard and shards differ by ~8x in
    size between corpora (corpus 0 ~969 utterances, corpus 1 ~8000), so an
    equal-count split would hand some jobs several times the work of others.

    Longest-processing-time-first bin packing: sort by hours descending and give
    each unit to the lightest slice so far. Deterministic, so a resubmitted job
    with the same --job-index gets the same slice and its .done markers still
    apply.
    """
    order = sorted(range(len(units)), key=lambda i: -hours_per_unit[i])
    slices = [[] for _ in range(num_jobs)]
    load = [0.0] * num_jobs
    for i in order:
        j = min(range(num_jobs), key=lambda x: load[x])
        slices[j].append(units[i])
        load[j] += hours_per_unit[i]
    return slices, load


def sanitize_manifest(src, dst, shard_k):
    """Rewrite a manifest whose shard_id field is not a usable int.

    Some corpora (librilight, and a dozen others) carry records with
    shard_id="" -- an empty STRING. Lhotse's tarred adapter then sees shard ids
    {0, ""}, fails validation, and crashes formatting its own error message on
    sorted({0, ""}), so the shard is unreadable and the real cause is hidden.

    The file IS manifest_<k>.jsonl, so every record in it belongs to shard k by
    construction; an empty value is a data-entry defect, not a different shard.
    Setting it to k is therefore a repair, not a guess. Records that are not
    valid JSON are dropped -- they could not be read either way.

    Returns (total, repaired, dropped).
    """
    total = repaired = dropped = 0
    with open(src) as fi, open(dst, "w") as fo:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                dropped += 1
                continue
            total += 1
            sid = d.get("shard_id")
            if not isinstance(sid, int):
                d["shard_id"] = int(shard_k)
                repaired += 1
            fo.write(json.dumps(d) + "\n")
    return total, repaired, dropped


def run_unit(m, entry_tmpl, man, tar, blank_id, a, dev, tmp, out, marks, stem):
    """Distil one (corpus, tar-shard) unit. Returns (utts, words, moved)."""
    if getattr(a, "teacher", "chunk") == "frame":
        # Frame-level teacher (plain RNNTJoint): the lattice time axis is encoder
        # frames, so the timestamps are chunk-size agnostic.
        from distill_frames import distil_batch_frames as _distil_batch
    else:
        from distill_alignments import _distil_batch

    from distill_alignments import _Identity, _prepare
    from omegaconf import OmegaConf

    from nemo.collections.common.data.lhotse import get_lhotse_dataloader_from_config

    entry = dict(entry_tmpl)
    entry["manifest_filepath"] = man
    entry["tarred_audio_filepaths"] = tar
    entry.pop("weight", None)  # single source: a weight has no meaning
    cfg = OmegaConf.create(
        {
            "input_cfg": [entry],
            "sample_rate": 16000,
            "shuffle": False,
            # ONE worker: a unit is a single tar shard and cannot be split, so N
            # workers each replay the whole shard and distil every utterance N times.
            "num_workers": a.num_workers,
            "batch_duration": a.batch_duration,
            "use_bucketing": False,
            "drop_last": False,
            "force_finite": True,
            # Some shards' tars contain audio with NO record in the matching
            # JSON manifest (davidai D12a/D12b). The sequential reader otherwise
            # raises on the first orphan and the whole shard is lost. An orphan
            # has no manifest entry, hence no alignments to distil, so skipping
            # it costs nothing -- every utterance we care about is manifest-driven.
            "skip_missing_manifest_entries": True,
        }
    )
    u_utt = u_word = u_moved = 0
    u_seen = set()  # a unit must contain each utterance exactly once
    dl = get_lhotse_dataloader_from_config(cfg, global_rank=0, world_size=1, dataset=_Identity())
    with open(tmp, "w") as fo:
        pend = []

        def flush(pend):
            nonlocal u_utt, u_word, u_moved
            for rec in _distil_batch(m, pend, blank_id, a, dev):
                if rec["key"] in u_seen:
                    continue
                u_seen.add(rec["key"])
                fo.write(json.dumps(rec) + "\n")
                u_word += len(rec["alignments"])
                u_moved += rec["_moved"]
                u_utt += 1

        for cuts in dl:
            for cut in cuts:
                item = _prepare(m, cut, a)
                if item is None:
                    continue
                pend.append(item)
                pad = max(len(x["audio"]) for x in pend) * len(pend)
                if len(pend) >= a.batch_utts or pad >= a.batch_samples:
                    flush(pend)
                    pend = []
        if pend:
            flush(pend)
    os.replace(tmp, out)  # atomic: a half-written part is never visible
    with open(os.path.join(marks, stem + ".done"), "w") as f:
        f.write(f"{u_utt} {u_word} {u_moved}\n")
    return u_utt, u_word, u_moved


def claim(path, stale_sec=0):
    """Atomically claim a unit. False if a LIVE worker already holds it.

    A claim whose worker died -- killed by the wall clock, a node failure, a
    cancelled job -- would otherwise block its unit forever: the marker says
    "taken" and no .done ever appears, so every later run skips it. Each leg
    that times out strands up to one unit per GPU this way.

    So a claim older than stale_sec with no .done beside it is treated as
    abandoned and taken over. Re-processing a unit is wasteful but safe: output
    is written to .tmp and renamed, and records are keyed, so the worst case is
    duplicated effort, never a corrupt part.
    """
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        if stale_sec <= 0:
            return False
        done = path[: -len(".claim")] + ".done"
        if os.path.exists(done):
            return False  # finished, not abandoned
        try:
            age = time.time() - os.path.getmtime(path)
        except OSError:
            return False
        if age < stale_sec:
            return False  # someone is probably still working on it
        try:
            os.remove(path)
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except (FileExistsError, OSError):
            return False  # another worker reclaimed it first
    os.write(fd, f"{os.uname().nodename} {os.getpid()} {int(time.time())}\n".encode())
    os.close(fd)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--input-cfg", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chunk", type=int, default=14)
    ap.add_argument("--frame", type=float, default=0.08)
    ap.add_argument("--delay", type=int, default=3)
    ap.add_argument("--batch-utts", type=int, default=32)
    ap.add_argument(
        "--max-joint-cells",
        type=float,
        default=1.5e6,
        help="cap on B*T*U for the frame teacher's joint tensor (see distill_frames.plan_frame_batches)",
    )
    ap.add_argument("--batch-samples", type=int, default=32 * 16000 * 30)
    ap.add_argument("--batch-duration", type=float, default=200.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--deadline-sec",
        type=float,
        default=0,
        help="stop claiming new units once this many seconds have elapsed; 0 = no limit. "
        "Set it BELOW the Slurm wall so the unit in flight can finish and be marked done.",
    )
    ap.add_argument("--max-units", type=int, default=0, help="0 = unlimited; >0 for a smoke run")
    ap.add_argument(
        "--teacher",
        choices=["chunk", "frame"],
        default="chunk",
        help="chunk: CHAT, posterior resolves to a 1.12s chunk. frame: nemotron plain RNNTJoint, "
        "resolves to 80ms encoder frames so the timestamps work at any chunk size.",
    )
    ap.add_argument(
        "--no-viterbi",
        dest="viterbi",
        action="store_false",
        help="use marginal argmax instead of a Viterbi best path (comparison only; not a path)",
    )
    ap.set_defaults(viterbi=True)
    ap.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="dataloader workers PER UNIT. Must stay 1: a unit is one tar shard and cannot be "
        "split, so N workers each replay the whole shard and distil every utterance N times.",
    )
    ap.add_argument("--dry-run", action="store_true", help="list units and exit")
    ap.add_argument(
        "--reclaim-stale-sec",
        type=float,
        default=5400,
        help="take over a claim this old that has no .done beside it. Without this, every unit in "
        "flight when a leg hits the wall is stranded permanently. 0 disables.",
    )
    ap.add_argument("--num-jobs", type=int, default=1, help="total number of single-node jobs")
    ap.add_argument(
        "--job-index",
        type=int,
        default=0,
        help="which slice this job owns. Slices are disjoint and balanced by AUDIO HOURS, so "
        "independent single-node jobs never contend for the same unit and the scheduler can "
        "backfill them freely.",
    )
    a = ap.parse_args()

    import torch

    if getattr(a, "teacher", "chunk") == "frame":
        # Frame-level teacher (plain RNNTJoint): the lattice time axis is encoder
        # frames, so the timestamps are chunk-size agnostic.
        from distill_frames import distil_batch_frames as _distil_batch
    else:
        from distill_alignments import _distil_batch

    from distill_alignments import _prepare
    from omegaconf import OmegaConf

    full = OmegaConf.load(a.input_cfg)
    ic = full[0]["input_cfg"] if isinstance(full, (list, type(full))) and "input_cfg" in full[0] else full
    units = expand_units(ic)

    if a.num_jobs > 1:
        per_corpus = {}
        for ci, _k, _m, _t in units:
            per_corpus[ci] = per_corpus.get(ci, 0) + 1
        hpu = [float(ic[ci].get("hours", 0)) / per_corpus[ci] for ci, _k, _m, _t in units]
        slices, load = partition_units(units, hpu, a.num_jobs)
        if not 0 <= a.job_index < a.num_jobs:
            raise SystemExit(f"--job-index {a.job_index} out of range for --num-jobs {a.num_jobs}")
        units = slices[a.job_index]
        print(
            f"==> slice {a.job_index}/{a.num_jobs}: {len(units)} units, {load[a.job_index]:.0f} audio-h "
            f"(slice spread {min(load):.0f}..{max(load):.0f} h)",
            flush=True,
        )

    parts = os.path.join(a.out_dir, "parts")
    marks = os.path.join(a.out_dir, "marks")
    clean_dir = os.path.join(a.out_dir, "clean_manifests")
    os.makedirs(parts, exist_ok=True)
    os.makedirs(marks, exist_ok=True)

    pending = [u for u in units if not os.path.exists(os.path.join(marks, f"c{u[0]}_s{u[1]}.done"))]
    print(f"==> units total={len(units)} pending={len(pending)}", flush=True)
    if a.dry_run:
        for u in units[:20]:
            print("   ", u[0], u[1], os.path.basename(u[2]), os.path.basename(u[3]))
        return
    if not pending:
        print("RESULT ALL_DONE")
        return

    from distill_alignments import _Identity

    from nemo.collections.asr.models import ASRModel
    from nemo.collections.common.data.lhotse import get_lhotse_dataloader_from_config

    dev = torch.device(a.device)
    m = ASRModel.restore_from(a.nemo, map_location=dev)
    m.eval()  # dropout/batchnorm OFF: the teacher must be deterministic
    if getattr(m.joint, "_fuse_loss_wer", False):
        # nemotron ships with this on; joint() would then demand lengths and
        # return loss+WER instead of the [B,T,U,V] logits the lattice needs.
        m.joint.set_fuse_loss_wer(False)
        print("==> joint.fuse_loss_wer disabled (need raw logits)", flush=True)
    blank_id = m.joint.num_classes_with_blank - 1
    print(f"==> model ready, blank_id={blank_id}, chunk={a.chunk}", flush=True)

    t0 = time.time()
    n_units = n_utt = n_word = 0
    moved = 0
    for ci, k, man, tar in pending:
        if a.deadline_sec and (time.time() - t0) > a.deadline_sec:
            print(f"==> deadline reached, stopping with units done this leg={n_units}", flush=True)
            break
        if a.max_units and n_units >= a.max_units:
            break
        stem = f"c{ci}_s{k}"
        if not claim(os.path.join(marks, stem + ".claim"), a.reclaim_stale_sec):
            continue

        tmp = os.path.join(parts, stem + ".jsonl.tmp")
        out = os.path.join(parts, stem + ".jsonl")
        u_utt = u_word = u_moved = 0
        u_seen = set()  # a unit must contain each utterance exactly once
        res = None
        first_tb = ""
        for attempt in (1, 2):
            # Attempt 1 reads the manifest as shipped. If that fails, attempt 2
            # retries against a sanitized copy: some corpora carry records whose
            # shard_id is an empty STRING, which makes Lhotse's tarred adapter
            # reject the shard and then crash formatting its own error.
            use_man = man
            if attempt == 2:
                os.makedirs(clean_dir, exist_ok=True)
                use_man = os.path.join(clean_dir, stem + ".jsonl")
                try:
                    tot, rep, drp = sanitize_manifest(man, use_man, k)
                    print(f"    repaired {stem}: {rep}/{tot} shard_id fields, {drp} unparseable", flush=True)
                    if rep == 0 and drp == 0:
                        # The manifest was fine, so the failure was something
                        # else. Report it properly instead of abandoning the
                        # unit with a single uninformative line.
                        print(
                            f"!! unit {stem} FAILED: manifest is clean, so sanitizing cannot help; "
                            f"see the attempt-1 traceback above",
                            flush=True,
                        )
                        print("".join(first_tb.splitlines(True)[-12:]), flush=True)
                        break
                except Exception as exc:  # noqa: BLE001
                    print(f"!! unit {stem} sanitize failed: {type(exc).__name__}: {exc}", flush=True)
                    break
            try:
                res = run_unit(m, ic[ci], use_man, tar, blank_id, a, dev, tmp, out, marks, stem)
                break
            except Exception as exc:  # noqa: BLE001 - one bad shard must not kill the leg
                import traceback

                if attempt == 1:
                    first_tb = traceback.format_exc()
                    print(f"!! unit {stem} attempt 1 failed ({type(exc).__name__}); retrying sanitized", flush=True)
                    continue
                print(f"!! unit {stem} FAILED: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                print("".join(traceback.format_exc().splitlines(True)[-12:]), flush=True)
        if res is None:
            for pth in (tmp, os.path.join(marks, stem + ".claim")):
                try:
                    os.remove(pth)
                except OSError:
                    pass
            continue
        u_utt, u_word, u_moved = res

        n_units += 1
        n_utt += u_utt
        n_word += u_word
        moved += u_moved
        el = time.time() - t0
        print(
            f"    unit {stem}: utts={u_utt} moved={u_moved/max(u_word,1):.1%} "
            f"| leg: units={n_units} utts={n_utt} {n_utt/max(el,1e-9):.1f} utt/s",
            flush=True,
        )

    el = time.time() - t0
    print(f"RESULT leg_units={n_units} leg_utts={n_utt} leg_words={n_word} moved={moved/max(n_word,1):.4f}")
    print(f"RESULT elapsed_s={el:.1f} utts_per_s={n_utt/max(el,1e-9):.2f}")
    left = sum(1 for u in units if not os.path.exists(os.path.join(marks, f"c{u[0]}_s{u[1]}.done")))
    print(f"RESULT units_remaining={left} of {len(units)} (this slice)")
    stranded = sum(
        1
        for u in units
        if os.path.exists(os.path.join(marks, f"c{u[0]}_s{u[1]}.claim"))
        and not os.path.exists(os.path.join(marks, f"c{u[0]}_s{u[1]}.done"))
    )
    print(f"RESULT units_claimed_but_not_done={stranded}")
    print("RESULT ALL_DONE" if left == 0 else "RESULT MORE_WORK_REMAINS")


if __name__ == "__main__":
    main()
