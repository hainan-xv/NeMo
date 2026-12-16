# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Probe whether AIStore serves repeat reads of training shards faster than first reads, and how aggregate read
throughput scales with parallel streams. READ-ONLY: no writes, no prefetch, nothing is modified.

Run on a compute node with AIS_ENDPOINT and AIS_AUTHN_TOKEN in the environment (never printed). One JSON line per event.

  1. HEAD a random sample of shards from a training data YAML and record size + ``present`` (cached in the cluster?).
  2. COLD/WARM: for shards reported not present, read the first --cap-mib twice; compare MB/s and re-HEAD afterwards.
     For shards reported present, read twice as well. First vs second read shows whether a first read warms the object.
  3. SCALING: read the first --cap-mib of N distinct shards with 1, 4, 16, 32 threads; report aggregate MB/s.
Reads are capped, so each shard costs at most --cap-mib of traffic.
"""

import argparse
import json
import os
import random
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import yaml


def emit(**kw):
    print(json.dumps(kw, sort_keys=True), flush=True)


def expand(pattern):
    """``s3://B/x/audio__OP_0..64_CL_.tar`` -> list of concrete shard URLs (bounds inclusive, as in NeMo)."""
    m = re.search(r"__OP_(\d+)\.\.(\d+)_CL_", pattern)
    if not m:
        return [pattern]
    lo, hi = int(m.group(1)), int(m.group(2))
    return [pattern.replace(m.group(0), f"_{i}", 1) for i in range(lo, hi + 1)]


def shards_from_yaml(path):
    cfg = yaml.safe_load(open(path))
    out = []

    def walk(node):
        if isinstance(node, dict):
            if "tarred_audio_filepaths" in node and str(node["tarred_audio_filepaths"]).startswith(("s3://", "ais://")):
                out.append((node.get("corpus", "?"), str(node["tarred_audio_filepaths"])))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(cfg)
    return out


def head(client, url):
    obj = client.fetch_object_by_url(url)
    try:
        a = obj.head()
        g = (lambda k: a.get(k)) if hasattr(a, "get") else (lambda k: getattr(a, k, None))
        return {"size": g("ais-size") or g("Content-Length") or getattr(a, "size", None), "present": getattr(a, "present", None), "raw": {str(k): str(v) for k, v in dict(a).items()} if hasattr(a, "keys") else str(a)[:200]}
    except Exception as exc:
        return {"error": str(exc)[:200]}


def read_capped(client, url, cap_bytes):
    """Return (bytes_read, seconds, time_to_first_byte)."""
    obj = client.fetch_object_by_url(url)
    start = time.monotonic()
    stream = obj.get_reader().raw()
    n, ttfb = 0, None
    try:
        while n < cap_bytes:
            chunk = stream.read(min(1 << 20, cap_bytes - n))
            if not chunk:
                break
            if ttfb is None:
                ttfb = time.monotonic() - start
            n += len(chunk)
    finally:
        try:
            stream.close()
        except Exception:
            pass
    return n, time.monotonic() - start, ttfb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_yaml")
    ap.add_argument("--sample", type=int, default=24, help="shards to HEAD")
    ap.add_argument("--cold-warm", type=int, default=6, help="shards for the repeat-read test")
    ap.add_argument("--cap-mib", type=int, default=128)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4, 16, 32])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cap = args.cap_mib * 1024**2

    from aistore.sdk import Client

    client = Client(os.environ["AIS_ENDPOINT"], timeout=(5, 120), max_pool_size=64)
    emit(event="start", host=os.uname().nodename, cap_mib=args.cap_mib, python=sys.version.split()[0])
    rng = random.Random(args.seed)
    corp = shards_from_yaml(args.data_yaml)
    pool = [(c, u) for c, p in corp for u in expand(p)]
    emit(event="pool", corpora=len(corp), shards=len(pool))
    sample = rng.sample(pool, min(args.sample, len(pool)))

    # 1. HEAD
    heads = []
    for c, u in sample:
        h = head(client, u)
        heads.append((c, u, h))
        emit(event="head", corpus=c, url=u, **{k: v for k, v in h.items() if k != "raw"})
    emit(event="head_raw_example", raw=next((h["raw"] for _, _, h in heads if "raw" in h), None))
    present = [t for t in heads if t[2].get("present") is True]
    absent = [t for t in heads if t[2].get("present") is False]
    emit(event="head_summary", n=len(heads), present=len(present), absent=len(absent),
         unknown=len(heads) - len(present) - len(absent))

    # 2. cold vs warm on distinct shards (prefer ones reported absent)
    order = absent + present + [t for t in heads if t not in absent and t not in present]
    for c, u, h in order[: args.cold_warm]:
        res = []
        for attempt in ("first", "second"):
            n, s, t = read_capped(client, u, cap)
            res.append({"attempt": attempt, "mb": round(n / 1e6, 1), "s": round(s, 3), "mbps": round(n / 1e6 / s, 1) if s else None,
                        "ttfb_s": round(t, 3) if t else None})
        after = head(client, u)
        emit(event="cold_warm", corpus=c, url=u, present_before=h.get("present"), present_after=after.get("present"), reads=res)

    # 3. scaling with distinct shards per thread
    shards = [u for _, u in rng.sample(pool, min(max(args.threads), len(pool)))]
    for nt in args.threads:
        use = shards[:nt]
        t0 = time.monotonic()
        with ThreadPoolExecutor(nt) as ex:
            out = list(ex.map(lambda u: read_capped(client, u, cap), use))
        wall = time.monotonic() - t0
        total = sum(o[0] for o in out)
        per = [o[0] / 1e6 / o[1] for o in out if o[1]]
        emit(event="scaling", threads=nt, shards=len(use), total_mb=round(total / 1e6, 1), wall_s=round(wall, 2),
             aggregate_mbps=round(total / 1e6 / wall, 1), per_stream_mbps_median=round(statistics.median(per), 1),
             per_stream_mbps_min=round(min(per), 1))
    emit(event="done")


if __name__ == "__main__":
    main()
