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
"""Work-unit expansion and claiming for the resumable full-corpus distillation.

These are the two places a multi-day run can be silently wrong:

  * expansion -- a dropped shard means those utterances are never distilled,
    and nothing downstream notices: the manifests simply keep their original
    alignments for that slice.
  * claiming  -- two workers on the same unit duplicate work and race on the
    same output file, which under a non-atomic write yields an interleaved,
    corrupt part.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts"))

from distill_all import claim, expand_units  # noqa: E402


def _entry(man, tar, **kw):
    d = {"manifest_filepath": man, "tarred_audio_filepaths": tar}
    d.update(kw)
    return d


def test_expands_every_shard_in_the_range_inclusive():
    """__OP_0..64_CL_ is 65 shards -- an off-by-one silently drops a whole tar."""
    units = expand_units([_entry("/m/manifest__OP_0..64_CL_.jsonl", "/t/audio__OP_0..64_CL_.tar")])
    assert len(units) == 65
    assert [u[1] for u in units] == list(range(65))
    assert units[0][2] == "/m/manifest_0.jsonl"
    assert units[0][3] == "/t/audio_0.tar"
    assert units[64][2] == "/m/manifest_64.jsonl"
    assert units[64][3] == "/t/audio_64.tar"


def test_manifest_and_tar_shard_indices_stay_paired():
    """Shard k's manifest must be read with shard k's tar, never another's."""
    units = expand_units([_entry("/m/manifest__OP_0..9_CL_.jsonl", "/t/audio__OP_0..9_CL_.tar")])
    for _, k, man, tar in units:
        assert man.endswith(f"manifest_{k}.jsonl")
        assert tar.endswith(f"audio_{k}.tar")


def test_non_contiguous_start_is_honoured():
    units = expand_units([_entry("/m/manifest__OP_7..9_CL_.jsonl", "/t/audio__OP_7..9_CL_.tar")])
    assert [u[1] for u in units] == [7, 8, 9]


def test_unsharded_source_is_a_single_unit():
    units = expand_units([_entry("/m/manifest.jsonl", "/t/audio.tar")])
    assert units == [(0, 0, "/m/manifest.jsonl", "/t/audio.tar")]


def test_corpus_index_distinguishes_identically_sharded_corpora():
    """Two corpora both with shard 0 must be different units, or one overwrites the other."""
    units = expand_units(
        [
            _entry("/a/manifest__OP_0..1_CL_.jsonl", "/a/audio__OP_0..1_CL_.tar"),
            _entry("/b/manifest__OP_0..1_CL_.jsonl", "/b/audio__OP_0..1_CL_.tar"),
        ]
    )
    stems = [f"c{ci}_s{k}" for ci, k, _, _ in units]
    assert len(set(stems)) == len(stems) == 4
    assert set(stems) == {"c0_s0", "c0_s1", "c1_s0", "c1_s1"}


def test_total_units_sum_over_corpora(tmp_path):
    units = expand_units(
        [
            _entry("/a/m__OP_0..2_CL_.jsonl", "/a/a__OP_0..2_CL_.tar"),
            _entry("/b/m__OP_0..4_CL_.jsonl", "/b/a__OP_0..4_CL_.tar"),
            _entry("/c/m.jsonl", "/c/a.tar"),
        ]
    )
    assert len(units) == 3 + 5 + 1


def test_claim_is_exclusive(tmp_path):
    """Only the first caller may own a unit."""
    p = str(tmp_path / "c0_s0.claim")
    assert claim(p) is True
    assert claim(p) is False


def test_claim_is_atomic_under_concurrency(tmp_path):
    """Exactly one of many racing workers wins -- otherwise two write one part."""
    p = str(tmp_path / "unit.claim")
    with ThreadPoolExecutor(max_workers=16) as ex:
        wins = list(ex.map(lambda _: claim(p), range(64)))
    assert sum(1 for w in wins if w) == 1, f"{sum(wins)} workers claimed the same unit"


def test_claim_records_owner(tmp_path):
    p = str(tmp_path / "x.claim")
    assert claim(p)
    body = open(p).read().split()
    assert len(body) == 3 and body[1].isdigit(), body


def test_partition_is_disjoint_and_complete():
    """Every unit in exactly one slice -- a dropped unit is never distilled."""
    from distill_all import partition_units

    units = [(0, k, f"/m/{k}", f"/t/{k}") for k in range(500)]
    hours = [1.0 + (k % 17) for k in range(500)]
    slices, _ = partition_units(units, hours, 13)
    flat = [u for s in slices for u in s]
    assert len(flat) == len(units)
    assert set(flat) == set(units)


def test_partition_balances_hours_not_unit_counts():
    """Units differ ~8x in size, so equal COUNTS would be badly unbalanced."""
    from distill_all import partition_units

    # half tiny, half huge -- the pathological case for a count-based split
    units = [(0, k, "", "") for k in range(400)]
    hours = [1.0 if k % 2 else 8.0 for k in range(400)]
    slices, load = partition_units(units, hours, 8)
    assert max(load) / min(load) < 1.02, load  # hours balanced to ~2%
    counts = [len(s) for s in slices]
    # counts are allowed to differ; that is the point
    assert sum(counts) == 400


def test_partition_is_deterministic():
    """A resubmitted job must get the SAME slice, or its .done markers mislead."""
    from distill_all import partition_units

    units = [(0, k, "", "") for k in range(300)]
    hours = [(k * 7919) % 23 + 1.0 for k in range(300)]
    a, _ = partition_units(units, hours, 11)
    b, _ = partition_units(units, hours, 11)
    assert a == b


def test_partition_single_job_is_everything():
    from distill_all import partition_units

    units = [(0, k, "", "") for k in range(50)]
    slices, _ = partition_units(units, [1.0] * 50, 1)
    assert len(slices) == 1 and len(slices[0]) == 50


def test_stale_claim_is_reclaimed(tmp_path):
    """A claim left by a killed worker must not strand its unit forever."""
    import os
    import time

    from distill_all import claim

    p = str(tmp_path / "u.claim")
    assert claim(p, stale_sec=0) is True
    assert claim(p, stale_sec=0) is False  # live claim: blocked
    old = time.time() - 10_000
    os.utime(p, (old, old))  # pretend the worker died
    assert claim(p, stale_sec=5400) is True  # abandoned: taken over


def test_finished_unit_is_never_reclaimed(tmp_path):
    """A .done beside the claim means finished, not abandoned -- never redo it."""
    import os
    import time

    from distill_all import claim

    p = str(tmp_path / "u.claim")
    assert claim(p, stale_sec=0) is True
    open(str(tmp_path / "u.done"), "w").write("1 2 3\n")
    old = time.time() - 10_000
    os.utime(p, (old, old))
    assert claim(p, stale_sec=5400) is False


def test_fresh_claim_is_respected_under_reclaim(tmp_path):
    """A worker still running must not have its unit stolen."""
    from distill_all import claim

    p = str(tmp_path / "u.claim")
    assert claim(p, stale_sec=5400) is True
    assert claim(p, stale_sec=5400) is False


def test_reclaim_race_yields_exactly_one_winner(tmp_path):
    """Many workers spotting the same stale claim: only one may take it."""
    import os
    import time
    from concurrent.futures import ThreadPoolExecutor

    from distill_all import claim

    p = str(tmp_path / "u.claim")
    assert claim(p, stale_sec=0) is True
    old = time.time() - 10_000
    os.utime(p, (old, old))
    with ThreadPoolExecutor(max_workers=16) as ex:
        wins = list(ex.map(lambda _: claim(p, stale_sec=5400), range(32)))
    assert sum(1 for w in wins if w) == 1, f"{sum(wins)} workers reclaimed the same unit"


def test_sanitize_repairs_empty_string_shard_ids(tmp_path):
    """shard_id="" makes Lhotse reject the shard AND crash formatting its error.

    The file is manifest_<k>.jsonl, so every record in it belongs to shard k by
    construction; an empty value is a data defect, not a different shard.
    """
    import json

    from distill_all import sanitize_manifest

    src = tmp_path / "manifest_7.jsonl"
    rows = [{"shard_id": 7, "a": 1}, {"shard_id": "", "a": 2}, {"shard_id": 7, "a": 3}]
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    dst = tmp_path / "clean.jsonl"

    total, repaired, dropped = sanitize_manifest(str(src), str(dst), 7)
    assert (total, repaired, dropped) == (3, 1, 0)
    got = [json.loads(l) for l in open(dst)]
    assert [g["shard_id"] for g in got] == [7, 7, 7]
    assert all(isinstance(g["shard_id"], int) for g in got)
    # sorted() over the shard ids must now work -- that is what crashed NeMo
    assert sorted({g["shard_id"] for g in got}) == [7]


def test_sanitize_preserves_every_other_field(tmp_path):
    """Only shard_id may change; alignments and text must survive untouched."""
    import json

    from distill_all import sanitize_manifest

    src = tmp_path / "manifest_3.jsonl"
    row = {
        "shard_id": "",
        "audio_filepath": "a.wav",
        "text": "hello world",
        "alignments": [{"text": "hello", "start_time": 0.0, "end_time": 0.5}],
        "duration": 1.25,
    }
    src.write_text(json.dumps(row) + "\n")
    dst = tmp_path / "c.jsonl"
    sanitize_manifest(str(src), str(dst), 3)
    got = json.loads(open(dst).read())
    assert got["shard_id"] == 3
    for k in ("audio_filepath", "text", "alignments", "duration"):
        assert got[k] == row[k], k


def test_sanitize_drops_unparseable_lines_only(tmp_path):
    import json

    from distill_all import sanitize_manifest

    src = tmp_path / "m_0.jsonl"
    src.write_text(json.dumps({"shard_id": 0}) + "\n" + "{not json\n" + json.dumps({"shard_id": 0}) + "\n")
    dst = tmp_path / "c.jsonl"
    total, repaired, dropped = sanitize_manifest(str(src), str(dst), 0)
    assert (total, repaired, dropped) == (2, 0, 1)
    assert len(open(dst).read().strip().splitlines()) == 2


def test_sanitize_reports_clean_manifest_as_unchanged(tmp_path):
    """A clean manifest must report 0 repairs, so the retry does not loop."""
    import json

    from distill_all import sanitize_manifest

    src = tmp_path / "m_2.jsonl"
    src.write_text("\n".join(json.dumps({"shard_id": 2, "i": i}) for i in range(5)) + "\n")
    dst = tmp_path / "c.jsonl"
    total, repaired, dropped = sanitize_manifest(str(src), str(dst), 2)
    assert (total, repaired, dropped) == (5, 0, 0)
