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
"""Applying distilled alignments into a copy of the manifest tree.

The failure mode that matters is SILENT: a record that fails to join simply
keeps its original alignments, so a broken join produces a complete-looking
manifest tree that is partly untreated, and the only symptom is a training arm
that quietly underperforms.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts"))

from apply_all import apply_unit, norm_key  # noqa: E402


def _al(*ends):
    return [{"text": f"w{i}", "start_time": float(i), "end_time": e} for i, e in enumerate(ends)]


def _write(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_norm_key_repairs_empty_shard_id():
    """The distillation repaired shard_id=""; the join must do the same or miss them."""
    assert norm_key({"shard_id": 7, "audio_filepath": "a.wav"}, 7) == "7|a.wav"
    assert norm_key({"shard_id": "", "audio_filepath": "a.wav"}, 7) == "7|a.wav"
    # both forms must collapse to the SAME key, else repaired records never join
    assert norm_key({"shard_id": ""}, 3) == norm_key({"shard_id": 3}, 3)


def test_repaired_records_do_get_rewritten(tmp_path):
    """A record with shard_id="" must still receive its distilled alignments."""
    src = tmp_path / "manifest_5.jsonl"
    _write(src, [{"shard_id": "", "audio_filepath": "x.wav", "alignments": _al(1.0, 2.0), "text": "a b"}])
    part = tmp_path / "c0_s5.jsonl"
    _write(part, [{"key": "5|x.wav", "alignments": _al(1.5, 2.5)}])
    dst = tmp_path / "out" / "manifest_5.jsonl"

    rec, hit, word, diff = apply_unit(str(part), str(src), str(dst))
    assert (rec, hit, word, diff) == (1, 1, 2, 2)
    got = json.loads(open(dst).read())
    assert [w["end_time"] for w in got["alignments"]] == [1.5, 2.5]
    assert got["shard_id"] == "", "the original field must be preserved verbatim"


def test_unmatched_records_keep_original_alignments(tmp_path):
    src = tmp_path / "manifest_0.jsonl"
    _write(src, [{"shard_id": 0, "audio_filepath": "no.wav", "alignments": _al(1.0), "text": "a"}])
    part = tmp_path / "p.jsonl"
    _write(part, [{"key": "0|other.wav", "alignments": _al(9.0)}])
    dst = tmp_path / "o" / "manifest_0.jsonl"
    rec, hit, _w, _d = apply_unit(str(part), str(src), str(dst))
    assert (rec, hit) == (1, 0)
    assert json.loads(open(dst).read())["alignments"][0]["end_time"] == 1.0


def test_word_count_mismatch_is_refused(tmp_path):
    """Pairing a 2-word original with a 3-word distillation would misalign every word."""
    src = tmp_path / "manifest_0.jsonl"
    _write(src, [{"shard_id": 0, "audio_filepath": "x.wav", "alignments": _al(1.0, 2.0)}])
    part = tmp_path / "p.jsonl"
    _write(part, [{"key": "0|x.wav", "alignments": _al(1.1, 2.1, 3.1)}])
    dst = tmp_path / "o" / "manifest_0.jsonl"
    rec, hit, _w, _d = apply_unit(str(part), str(src), str(dst))
    assert (rec, hit) == (1, 0)
    assert [w["end_time"] for w in json.loads(open(dst).read())["alignments"]] == [1.0, 2.0]


def test_every_other_field_survives(tmp_path):
    src = tmp_path / "manifest_1.jsonl"
    row = {
        "shard_id": 1,
        "audio_filepath": "x.wav",
        "alignments": _al(1.0),
        "text": "hello",
        "duration": 3.25,
        "nested": {"a": [1, 2]},
        "high_quality": True,
    }
    _write(src, [row])
    part = tmp_path / "p.jsonl"
    _write(part, [{"key": "1|x.wav", "alignments": _al(1.9)}])
    dst = tmp_path / "o" / "manifest_1.jsonl"
    apply_unit(str(part), str(src), str(dst))
    got = json.loads(open(dst).read())
    for k in ("text", "duration", "nested", "high_quality", "audio_filepath", "shard_id"):
        assert got[k] == row[k], k
    assert got["alignments"][0]["end_time"] == 1.9


def test_missing_part_copies_manifest_through(tmp_path):
    """No distilled output must mean 'unchanged', never 'dropped'."""
    src = tmp_path / "manifest_2.jsonl"
    rows = [{"shard_id": 2, "audio_filepath": f"{i}.wav", "alignments": _al(1.0)} for i in range(5)]
    _write(src, rows)
    dst = tmp_path / "o" / "manifest_2.jsonl"
    rec, hit, _w, _d = apply_unit(str(tmp_path / "absent.jsonl"), str(src), str(dst))
    assert (rec, hit) == (5, 0)
    assert len(open(dst).read().strip().splitlines()) == 5


def test_output_is_atomic(tmp_path):
    """A .tmp must never be left behind for a later step to mistake for output."""
    src = tmp_path / "manifest_0.jsonl"
    _write(src, [{"shard_id": 0, "audio_filepath": "x.wav", "alignments": _al(1.0)}])
    part = tmp_path / "p.jsonl"
    _write(part, [{"key": "0|x.wav", "alignments": _al(2.0)}])
    dst = tmp_path / "o" / "manifest_0.jsonl"
    apply_unit(str(part), str(src), str(dst))
    assert os.path.isfile(dst)
    assert not os.path.exists(str(dst) + ".tmp")
