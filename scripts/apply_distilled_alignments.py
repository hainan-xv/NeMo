#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Write distilled alignments into a COPY of the sharded manifests.

Never edits the originals: they are shared by every other arm, and an in-place
change would be both irreversible and invisible. Records with no distilled entry
keep the aligner's alignments untouched, so the copy is a strict superset of the
original and the two differ only where the model disagreed.
"""
import argparse
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecar", required=True, help="distilled alignments JSONL")
    ap.add_argument("--subset-cfg", required=True, help="input_cfg naming the manifests to copy")
    ap.add_argument("--out-root", required=True, help="root for the rewritten manifest tree")
    a = ap.parse_args()

    import yaml

    dist = {}
    with open(a.sidecar) as f:
        for line in f:
            r = json.loads(line)
            dist[r["key"]] = r["alignments"]
    print(f"==> {len(dist)} distilled utterances", flush=True)

    ic = yaml.safe_load(open(a.subset_cfg))[0]["input_cfg"]
    n_rec = n_hit = n_word = n_diff = 0
    for e in ic:
        mf = e["manifest_filepath"]
        src_dir = os.path.dirname(mf)
        rel = src_dir.lstrip("/")
        dst_dir = os.path.join(a.out_root, rel)
        os.makedirs(dst_dir, exist_ok=True)
        for fn in sorted(os.listdir(src_dir)):
            if not fn.endswith(".jsonl"):
                continue
            with open(os.path.join(src_dir, fn)) as fi, open(os.path.join(dst_dir, fn), "w") as fo:
                for line in fi:
                    r = json.loads(line)
                    n_rec += 1
                    key = f"{r.get('shard_id','?')}|{r.get('audio_filepath','')}"
                    new = dist.get(key)
                    if new is not None and r.get("alignments"):
                        old = r["alignments"]
                        if len(old) == len(new):
                            n_diff += sum(
                                1 for o, w in zip(old, new) if abs(float(o["end_time"]) - float(w["end_time"])) > 1e-6
                            )
                            n_word += len(new)
                            r["alignments"] = new
                            n_hit += 1
                    fo.write(json.dumps(r) + "\n")
        print(f"    {e['corpus']:<14} -> {dst_dir}", flush=True)

    print(f"RESULT records={n_rec} rewritten_utts={n_hit} ({n_hit/max(n_rec,1):.1%})")
    print(f"RESULT words_in_rewritten={n_word} words_changed={n_diff} ({n_diff/max(n_word,1):.1%})")


if __name__ == "__main__":
    main()
