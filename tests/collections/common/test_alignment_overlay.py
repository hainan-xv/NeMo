"""End-to-end test for swapping word timings in at read time.

Builds a tiny tarred dataset on disk, then reads it two ways:
  1. from a manifest whose timings were REWRITTEN offline (the 1.8TB approach)
  2. from the ORIGINAL manifest plus a sidecar (the read-time swap)
and demands the cuts come out the same. This is the same claim the cluster-scale
validation makes, small enough to run anywhere.
"""

import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from nemo.collections.common.data.lhotse.nemo_adapters import LazyNeMoTarredIterator

SR = 16000


def _write_shard(root: Path, shard_idx: int, recs):
    """Write audio_<k>.tar + manifest_<k>.jsonl; return (manifest, tar) paths."""
    tar_path = root / f"audio_{shard_idx}.tar"
    man_path = root / f"manifest_{shard_idx}.jsonl"
    with tarfile.open(tar_path, "w") as tar:
        for r in recs:
            wav = root / r["audio_filepath"]
            sf.write(wav, np.zeros(int(SR * r["duration"]), dtype=np.float32), SR)
            tar.add(wav, arcname=r["audio_filepath"])
            wav.unlink()
    with open(man_path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return str(man_path), str(tar_path)


def _rec(name, text, aligns, shard_id=0):
    words = text.split()
    assert len(words) == len(aligns)
    return {
        "audio_filepath": name,
        "duration": 2.0,
        "text": text,
        "lang": "en",
        "shard_id": shard_id,
        "alignments": list(aligns),
    }


def _alignments(cut):
    return (cut.custom or {})["alignments"]


@pytest.fixture
def dataset(tmp_path):
    orig = tmp_path / "orig"
    orig.mkdir()
    recs = [
        _rec("a.wav", "hello there world", [0.4, 0.9, 1.5]),
        _rec("b.wav", "one two", [0.5, 1.2]),
    ]
    man, tar = _write_shard(orig, 0, recs)

    # The new timings, as the distillation emits them: keyed '<shard_id>|<path>'.
    new_timings = {"0|a.wav": [0.6, 1.1, 1.9], "0|b.wav": [0.8, 1.6]}

    # (1) the rewritten manifest -- ground truth.
    rewritten_dir = tmp_path / "rewritten"
    rewritten_dir.mkdir()
    rewritten = rewritten_dir / "manifest_0.jsonl"
    with open(rewritten, "w") as f:
        for r in recs:
            r = dict(r)
            r["alignments"] = new_timings[f"{r['shard_id']}|{r['audio_filepath']}"]
            f.write(json.dumps(r) + "\n")

    # (2) the sidecar, laid out mirroring the manifest path.
    overlay_root = tmp_path / "sidecar"
    side = overlay_root / Path(man).relative_to("/") if Path(man).is_absolute() else overlay_root / man.lstrip("/")
    side.parent.mkdir(parents=True, exist_ok=True)
    with open(side, "w") as f:
        for k, v in new_timings.items():
            f.write(json.dumps({"key": k, "alignments": v}) + "\n")

    return dict(man=man, tar=tar, rewritten=str(rewritten), overlay_root=str(overlay_root), new=new_timings)


def _read(manifest, tar, overlay_root=None, sharded=False):
    return list(
        LazyNeMoTarredIterator(
            # ``sharded`` mirrors production, where manifests are passed as a
            # list and the shard index comes from the FILENAME, not the record.
            manifest_path=[manifest] if sharded else manifest,
            tar_paths=tar,
            shuffle_shards=False,
            shard_seed=0,
            alignment_overlay_root=overlay_root,
        )
    )


def test_swap_matches_rewritten_manifest(dataset):
    truth = _read(dataset["rewritten"], dataset["tar"])
    swapped = _read(dataset["man"], dataset["tar"], dataset["overlay_root"])
    assert len(truth) == len(swapped) == 2
    for a, b in zip(truth, swapped):
        assert a.id == b.id
        assert _alignments(a) == _alignments(b)
        assert a.supervisions[0].text == b.supervisions[0].text


def test_swap_actually_changes_the_timings(dataset):
    """Guards against the swap silently doing nothing and still 'passing'."""
    plain = _read(dataset["man"], dataset["tar"])
    swapped = _read(dataset["man"], dataset["tar"], dataset["overlay_root"])
    assert [_alignments(c) for c in plain] != [_alignments(c) for c in swapped]
    assert [_alignments(c) for c in swapped] == [dataset["new"]["0|a.wav"], dataset["new"]["0|b.wav"]]


def test_no_overlay_root_is_a_no_op(dataset):
    """The running arms pass nothing; they must be bit-identical to before."""
    a = _read(dataset["man"], dataset["tar"])
    b = _read(dataset["man"], dataset["tar"], None)
    assert [_alignments(c) for c in a] == [_alignments(c) for c in b]


def test_word_count_mismatch_is_refused(dataset, tmp_path):
    """A sidecar row with the wrong word count must be ignored, not pasted in."""
    side = Path(dataset["overlay_root"]) / dataset["man"].lstrip("/")
    rows = [json.loads(l) for l in open(side)]
    for r in rows:
        r["alignments"] = r["alignments"][:-1]  # one word short
    with open(side, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    plain = _read(dataset["man"], dataset["tar"])
    swapped = _read(dataset["man"], dataset["tar"], dataset["overlay_root"])
    assert [_alignments(c) for c in plain] == [_alignments(c) for c in swapped]


def test_blank_shard_id_is_repaired(tmp_path):
    """Some manifests carry shard_id="" -- those records must still be swapped.

    Uses a two-shard dataset because that is how production passes manifests:
    the shard index comes from the FILENAME, so a blank shard_id in the record
    is exactly the case _overlay_key has to repair.
    """
    orig = tmp_path / "orig"
    orig.mkdir()
    mans, tars, new_timings = [], [], {}
    for k in (0, 1):
        recs = [_rec(f"s{k}.wav", "alpha beta", [0.3, 0.9], shard_id="")]
        m, t_ = _write_shard(orig, k, recs)
        mans.append(m)
        tars.append(t_)
        new_timings[f"{k}|s{k}.wav"] = [0.7 + k, 1.4 + k]

    overlay_root = tmp_path / "sidecar"
    for k, m in enumerate(mans):
        side = overlay_root / m.lstrip("/")
        side.parent.mkdir(parents=True, exist_ok=True)
        with open(side, "w") as f:
            f.write(json.dumps({"key": f"{k}|s{k}.wav", "alignments": new_timings[f"{k}|s{k}.wav"]}) + "\n")

    cuts = list(
        LazyNeMoTarredIterator(
            manifest_path=mans,
            tar_paths=tars,
            shuffle_shards=False,
            shard_seed=0,
            alignment_overlay_root=str(overlay_root),
        )
    )
    assert len(cuts) == 2
    assert sorted(_alignments(c) for c in cuts) == sorted(new_timings.values())


def test_validator_comparison_ignores_provenance(dataset):
    """The cluster validator must not call the two arms different just because
    they read from different manifest paths -- that alone would report a 100%
    mismatch and hide whether the timings actually agree."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "validate_overlay", Path(__file__).parents[3] / "scripts" / "validate_overlay.py"
    )
    vo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vo)

    truth = _read(dataset["rewritten"], dataset["tar"])
    swapped = _read(dataset["man"], dataset["tar"], dataset["overlay_root"])
    for a, b in zip(truth, swapped):
        da, db = vo.scrub(a.to_dict()), vo.scrub(b.to_dict())
        assert "manifest_origin" not in da.get("custom", {})
        assert da == db, f"{vo._align_of(da)} vs {vo._align_of(db)}"
