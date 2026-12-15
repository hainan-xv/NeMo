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
"""Properties of SCRIPT's banded forward algorithm.

These mirror tests/collections/asr/test_banded_rnnt.py, with one deliberate
difference: CHAT's ``test_band_zero_matches_the_forced_loss_end_to_end`` asserts
only that both losses are finite, so the band-0 equivalence it is named for is
not actually pinned anywhere at the model level. Here it IS asserted, as an exact
equality against the summed cross-entropy of the single path.
"""

import itertools

import pytest
import torch

from nemo.collections.speechlm2.parts.script_banded import NEG_INF, banded_forward, span_scores


@pytest.fixture(autouse=True)
def _cpu_default_device():
    """Pin the default device to CPU for this module.

    Several modules in this suite call ``torch.set_default_device('cuda')`` at
    import time and never restore it (test_salm.py, test_duplex_stt.py and
    others; test_salm_automodel.py is the one that does restore, and says why).
    It is a process-wide mutation, so whether these tests see a CPU default
    depends on collection order -- run alone they pass, run after those modules
    every ``torch.randn(..., generator=<cpu generator>)`` here raises
    "Expected a 'cuda' device type for generator but found 'cpu'".

    This DP is pure tensor arithmetic and is deliberately exercised on CPU in
    float64, where the brute-force comparison is exact.
    """
    prev = torch.tensor([]).device
    torch.set_default_device("cpu")
    yield
    torch.set_default_device(prev)


def _brute_force(span_logprob, cut, cut_valid, n_chunks, n_tokens):
    """Enumerate every in-band partition explicitly and log-sum-exp the paths.

    Deliberately written as the definition rather than as an optimisation: nested
    python loops over all reachable (chunk, cut) sequences. Only usable on toy
    sizes, which is the point -- it shares no code with the DP.
    """
    b, t_max, c, kp1 = span_logprob.shape
    out = []
    for i in range(b):
        n_t, n_u = int(n_chunks[i]), int(n_tokens[i])
        paths = []

        def walk(t, u, acc):
            if t == n_t:
                if u == n_u:
                    paths.append(acc)
                return
            for j in range(c):
                if not bool(cut_valid[i, t, j]):
                    continue
                if int(cut[i, t, j]) != u:
                    continue
                for k in range(kp1):
                    if u + k > n_u:
                        break
                    walk(t + 1, u + k, acc + float(span_logprob[i, t, j, k]))

        walk(0, 0, 0.0)
        if not paths:
            out.append(-NEG_INF)
        else:
            out.append(-float(torch.logsumexp(torch.tensor(paths, dtype=torch.float64), dim=0)))
    return torch.tensor(out, dtype=torch.float64)


def _toy(band, n_t=3, n_u=4, kp1=3, seed=0):
    """A tiny problem whose candidate cuts are the aligner cut +/- ``band``.

    The aligner path is one token per chunk, so chunk ``t`` nominally starts at
    ``u = t``; the band widens that to ``[t - band, t + band]`` clipped to range.

    Scores are drawn ONCE into a table indexed by the ABSOLUTE cut ``u``, then
    gathered into candidate slots. Drawing them per-slot instead would give the
    same path a different score at each band -- the comparison the monotonicity
    test makes would then be meaningless, and it would pass or fail at random.
    """
    g = torch.Generator().manual_seed(seed)
    table = torch.randn(n_t, n_u + 1, kp1, generator=g, dtype=torch.float64).log_softmax(-1)

    cands = []
    for t in range(n_t):
        lo, hi = max(0, t - band), min(n_u, t + band)
        cands.append(list(range(lo, hi + 1)))
    c = max(len(x) for x in cands)

    cut = torch.zeros(1, n_t, c, dtype=torch.long)
    cut_valid = torch.zeros(1, n_t, c, dtype=torch.bool)
    span_logprob = torch.full((1, n_t, c, kp1), NEG_INF, dtype=torch.float64)
    for t, xs in enumerate(cands):
        for j, u in enumerate(xs):
            cut[0, t, j] = u
            cut_valid[0, t, j] = True
            span_logprob[0, t, j] = table[t, u]

    return (
        span_logprob,
        cut,
        cut_valid,
        torch.tensor([n_t]),
        torch.tensor([n_u]),
    )


@pytest.mark.unit
@pytest.mark.parametrize("band", [0, 1, 2])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_dp_equals_explicit_path_enumeration(band, seed):
    """The DP is only worth having if it computes the definition."""
    args = _toy(band, seed=seed)
    got = banded_forward(*args)
    want = _brute_force(*args)
    assert torch.allclose(got.double(), want, atol=1e-9), f"{got.item()} != {want.item()}"


@pytest.mark.unit
def test_band_zero_is_exactly_the_single_path_cross_entropy():
    """band=0 must reproduce the forced loss EXACTLY, not merely be finite.

    With one candidate cut per chunk there is a single surviving partition, so the
    marginal collapses to that path's joint log-probability -- the sum of the
    per-chunk cross-entropies the forced objective already computes.
    """
    span_logprob, cut, cut_valid, n_chunks, n_tokens = _toy(band=0, n_t=3, n_u=3, kp1=2)
    nll = banded_forward(span_logprob, cut, cut_valid, n_chunks, n_tokens)

    # The only path: every chunk starts where the aligner put it and emits one token.
    forced = sum(float(span_logprob[0, t, 0, 1]) for t in range(3))
    assert torch.allclose(nll.double(), torch.tensor([-forced], dtype=torch.float64), atol=1e-9)


@pytest.mark.unit
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_a_wider_band_never_increases_the_loss(seed):
    """Widening the band only ever adds paths to the sum."""
    losses = []
    for band in (0, 1, 2):
        losses.append(float(banded_forward(*_toy(band, seed=seed))))
    assert losses[0] >= losses[1] - 1e-9
    assert losses[1] >= losses[2] - 1e-9


@pytest.mark.unit
def test_span_scores_is_a_running_prefix_sum():
    """One branch forward must score every span length that starts at its cut."""
    tok = torch.tensor([[[[-0.1, -0.2, -0.3]]]])
    stop = torch.tensor([[[[-1.0, -2.0, -3.0, -4.0]]]])
    got = span_scores(tok, stop)[0, 0, 0]
    assert torch.allclose(
        got,
        torch.tensor([-1.0, -0.1 - 2.0, -0.1 - 0.2 - 3.0, -0.1 - 0.2 - 0.3 - 4.0]),
        atol=1e-6,
    )


@pytest.mark.unit
def test_span_scores_rejects_a_mismatched_stop_shape():
    with pytest.raises(ValueError, match="stop_logprob must be"):
        span_scores(torch.zeros(1, 1, 1, 3), torch.zeros(1, 1, 1, 3))


@pytest.mark.unit
def test_gradients_flow_and_stay_finite():
    """The finite sentinel exists so a fully-masked group cannot produce NaN."""
    span_logprob, cut, cut_valid, n_chunks, n_tokens = _toy(band=1, seed=7)
    span_logprob = span_logprob.float().requires_grad_(True)
    banded_forward(span_logprob, cut, cut_valid, n_chunks, n_tokens).sum().backward()
    assert span_logprob.grad is not None
    assert torch.isfinite(span_logprob.grad).all()


@pytest.mark.unit
def test_an_unreachable_target_does_not_produce_nan():
    """No in-band partition can consume the tokens -> a large finite loss, not NaN."""
    span_logprob, cut, cut_valid, n_chunks, _ = _toy(band=0, n_t=2, n_u=2, kp1=2)
    unreachable = torch.tensor([9])  # far more tokens than any path can emit
    nll = banded_forward(span_logprob, cut, cut_valid, n_chunks, unreachable)
    assert torch.isfinite(nll).all()
    assert float(nll) > 1e20


@pytest.mark.unit
def test_shorter_utterances_in_a_batch_are_not_advanced_past_their_end():
    """Padding chunks must carry alpha forward, not keep consuming tokens."""
    a = _toy(band=1, n_t=2, n_u=2, kp1=3, seed=5)
    b = _toy(band=1, n_t=2, n_u=2, kp1=3, seed=5)

    # Pad example `a` with one extra chunk that it does not own.
    span = torch.cat([a[0], torch.zeros_like(a[0][:, :1])], dim=1)
    cut = torch.cat([a[1], torch.zeros_like(a[1][:, :1])], dim=1)
    valid = torch.cat([a[2], torch.ones_like(a[2][:, :1])], dim=1)

    padded = banded_forward(span, cut, valid, torch.tensor([2]), a[4])
    plain = banded_forward(*b)
    assert torch.allclose(padded, plain, atol=1e-9)


@pytest.mark.unit
def test_batching_matches_running_each_example_alone():
    ex = [_toy(band=1, n_t=3, n_u=4, kp1=3, seed=s) for s in (11, 12)]
    alone = torch.cat([banded_forward(*e) for e in ex])
    together = banded_forward(
        torch.cat([e[0] for e in ex]),
        torch.cat([e[1] for e in ex]),
        torch.cat([e[2] for e in ex]),
        torch.cat([e[3] for e in ex]),
        torch.cat([e[4] for e in ex]),
    )
    assert torch.allclose(alone, together, atol=1e-9)


@pytest.mark.unit
def test_every_in_band_partition_is_reachable_and_counted():
    """A sanity check on the toy builder itself, not just the DP.

    If the band never actually admitted more than one path, the monotonicity test
    above would pass vacuously.
    """
    _, cut, cut_valid, n_chunks, n_tokens = _toy(band=1, n_t=3, n_u=4, kp1=3)
    n_t, n_u, kp1 = int(n_chunks[0]), int(n_tokens[0]), 3
    seen = set()
    for combo in itertools.product(range(kp1), repeat=n_t):
        u = 0
        ok = True
        for t, k in enumerate(combo):
            starts = {int(cut[0, t, j]) for j in range(cut.shape[2]) if bool(cut_valid[0, t, j])}
            if u not in starts:
                ok = False
                break
            u += k
        if ok and u == n_u:
            seen.add(combo)
    assert len(seen) > 1


# ---------------------------------------------------------------------------
# The banded 2-D layout builder
# ---------------------------------------------------------------------------

_VS, _VE, _EOT, _PAD = 900, 901, 902, 0


def _chunks():
    """Four chunks over a 6-token transcript, one of them silent."""
    from nemo.collections.speechlm2.parts.script import ChunkSpec

    return [
        ChunkSpec(audio_len=2, target_ids=[10, 11]),
        ChunkSpec(audio_len=2, target_ids=[12]),
        ChunkSpec(audio_len=2, target_ids=[]),
        ChunkSpec(audio_len=2, target_ids=[13, 14, 15]),
    ]


def _build(band, word_starts=(0, 1, 2, 3, 4, 5), instruction=(7, 8)):
    from nemo.collections.speechlm2.parts.script import build_packed_banded_example

    return build_packed_banded_example(
        instruction_ids=list(instruction),
        chunks=_chunks(),
        word_starts=list(word_starts),
        band_words=band,
        vision_start_id=_VS,
        vision_end_id=_VE,
        eot_id=_EOT,
    )


@pytest.mark.unit
def test_band_zero_layout_matches_the_forced_builder():
    """band=0 must lay out exactly what the existing forced builder lays out.

    The spine and the per-segment history prefixes are the contract between the
    two losses; if they drift, a band-0 run is not the control it claims to be.
    """
    from nemo.collections.speechlm2.parts.script import build_packed_chunk_example

    banded = _build(band=0)
    forced = build_packed_chunk_example(
        instruction_ids=[7, 8],
        chunks=_chunks(),
        vision_start_id=_VS,
        vision_end_id=_VE,
        eot_id=_EOT,
    )

    P = banded.spine_len
    assert P == forced.spine_len
    assert torch.equal(banded.input_ids[:P], forced.input_ids[:P])
    assert banded.n_cand == 1
    assert banded.n_chunks == 4 and banded.n_tokens == 6
    # One segment per chunk, each with the aligner's own history prefix.
    for t in range(4):
        seg = (banded.seg_ids == t + 1).nonzero(as_tuple=True)[0]
        f_seg = (forced.seg_ids == t + 1).nonzero(as_tuple=True)[0]
        assert int(banded.prefix_len[seg[0]]) == int(forced.prefix_len[f_seg[0]])


@pytest.mark.unit
def test_band_zero_cuts_are_the_aligner_cuts():
    banded = _build(band=0)
    # chunk targets are 2, 1, 0, 3 tokens long -> cuts at 0, 2, 3, 3
    assert banded.cut.squeeze(-1).tolist() == [0, 2, 3, 3]
    assert banded.cut_valid.all()


@pytest.mark.unit
def test_a_wider_band_only_adds_candidates_and_keeps_the_aligner_cut():
    narrow, wide = _build(band=0), _build(band=1)
    assert wide.n_cand > narrow.n_cand
    for t in range(4):
        wide_cuts = {int(wide.cut[t, j]) for j in range(wide.n_cand) if bool(wide.cut_valid[t, j])}
        assert int(narrow.cut[t, 0]) in wide_cuts


@pytest.mark.unit
def test_the_band_adds_only_word_starts():
    """A cut the BAND introduces may only separate whole words.

    With word starts at 0/2/4 (plus the transcript end at 6), no other position
    may be offered. This is what CHAT's band does not guarantee: its
    ``band_nodes`` sees only per-chunk token counts, so a band-1 lattice there
    admits cuts inside a word and scores the model for emitting half of one.
    """
    aligner = {0, 2, 3, 3}  # this fixture's own chunk boundaries
    b = _build(band=2, word_starts=(0, 2, 4))
    allowed = {0, 2, 4, 6} | aligner
    for t in range(4):
        for j in range(b.n_cand):
            if bool(b.cut_valid[t, j]):
                assert int(b.cut[t, j]) in allowed, f"cut {int(b.cut[t, j])} is neither a word start nor the aligner's"


@pytest.mark.unit
def test_the_aligner_cut_survives_even_when_it_is_not_a_word_start():
    """The forced path must stay inside the band, always.

    Dropping a cut the aligner actually chose would mean band=0 is not the forced
    loss and that widening the band could REMOVE a path -- breaking the
    monotonicity the loss depends on. So the aligner's own cut is force-included
    whatever the word-start table says.
    """
    b = _build(band=2, word_starts=(0, 2, 4))  # 3 is an aligner cut but not a word start
    for t, u in enumerate([0, 2, 3, 3]):
        cuts = {int(b.cut[t, j]) for j in range(b.n_cand) if bool(b.cut_valid[t, j])}
        assert u in cuts


@pytest.mark.unit
def test_prefix_len_tracks_the_candidate_cut():
    """prefix_len is the ONLY thing that distinguishes candidates of a chunk.

    That is exactly why the flat layout needs no mask change: build_script_mask
    already reads each segment's history as ``kp < prefix_len[q]``.
    """
    b = _build(band=1)
    m = 2  # len(instruction)
    for t in range(b.n_chunks):
        for j in range(b.n_cand):
            seg = t * b.n_cand + j + 1
            pos = (b.seg_ids == seg).nonzero(as_tuple=True)[0]
            assert int(b.prefix_len[pos[0]]) == int(b.cut[t, j]) + m


@pytest.mark.unit
def test_every_segment_is_well_formed_including_padding_candidates():
    """Padding candidates still need a valid segment; cut_valid keeps them out."""
    b = _build(band=1)
    n_seg = int(b.seg_ids.max())
    assert n_seg == b.n_chunks * b.n_cand
    for seg in range(1, n_seg + 1):
        pos = (b.seg_ids == seg).nonzero(as_tuple=True)[0]
        assert pos.numel() > 0
        assert int(b.input_ids[pos[0]]) == _VS
        assert _VE in b.input_ids[pos].tolist()


@pytest.mark.unit
def test_branch_ve_abs_points_at_the_vision_end_token():
    """The loss reads K+1 scores from here; a wrong index is silent and fatal."""
    b = _build(band=1)
    for n, a in enumerate(b.branch_ve_abs.tolist()):
        assert int(b.input_ids[a]) == _VE, f"segment {n} ve_abs={a} is not <ve>"


@pytest.mark.unit
def test_span_valid_stops_at_the_end_of_the_transcript():
    b = _build(band=1)
    for t in range(b.n_chunks):
        for j in range(b.n_cand):
            if not bool(b.cut_valid[t, j]):
                continue
            u = int(b.cut[t, j])
            for k in range(b.span_valid.shape[-1]):
                if u + k > b.n_tokens:
                    assert not bool(b.span_valid[t, j, k])


@pytest.mark.unit
def test_branch_targets_are_the_transcript_read_from_the_cut():
    """Each candidate is teacher-forced on the transcript starting at ITS cut."""
    b = _build(band=1)
    from nemo.collections.speechlm2.data.streaming_stt_dataset import IGNORE_INDEX

    transcript = b.input_ids[2 : b.spine_len].tolist()
    for t in range(b.n_chunks):
        for j in range(b.n_cand):
            if not bool(b.cut_valid[t, j]):
                continue
            u = int(b.cut[t, j])
            seg = t * b.n_cand + j + 1
            pos = (b.seg_ids == seg).nonzero(as_tuple=True)[0]
            row = b.target_ids[pos].tolist()
            supervised = [x for x in row if x != IGNORE_INDEX]
            assert supervised == transcript[u : u + len(supervised)]


# ---------------------------------------------------------------------------
# Config defaults and the shipped recipe
# ---------------------------------------------------------------------------

# EVERY shipped banded SCRIPT recipe. The guards below fail on the GRID, after
# an allocation has been granted, so each new banded arm has to be listed here.
_BANDED_YAMLS = [
    "examples/speechlm2/conf/streaming_stt_granary2_lora_script_banded1.yaml",
    "examples/speechlm2/conf/cmp_script_band.yaml",
    "examples/speechlm2/conf/cmp_script_bandchunk.yaml",
    "examples/speechlm2/conf/cmp_script_band1k.yaml",
    "examples/speechlm2/conf/cmp_script_band1k_multi.yaml",
    "examples/speechlm2/conf/cmp_script_distil_band.yaml",
]


@pytest.mark.unit
def test_loss_type_defaults_to_forced_on_both_sides():
    """Default off, so a requeue under an existing EXP_NAME keeps its objective."""
    from nemo.collections.speechlm2.data.script_dataset import ScriptSTTDataConfig

    cfg = ScriptSTTDataConfig(sample_rate=16000, frame_length_in_secs=0.08, chunk_size=14)
    assert cfg.loss_type == "forced"
    assert cfg.target_construction == "legacy"


@pytest.mark.unit
@pytest.mark.parametrize("_BANDED_YAML", _BANDED_YAMLS)
def test_the_shipped_banded_recipe_satisfies_every_guard(_BANDED_YAML):
    """The config the launch script runs must satisfy what the model enforces.

    Each of these makes the (chunk, cut) dynamic program invalid rather than
    merely different, and the model raises on all of them -- but it raises on the
    GRID, after an 8-node allocation has been granted. Checking the shipped YAML
    here turns that into a test failure.
    """
    import os

    from omegaconf import OmegaConf

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    path = os.path.join(root, _BANDED_YAML)
    if not os.path.isfile(path):
        pytest.skip(f"{_BANDED_YAML} not present")
    cfg = OmegaConf.load(path)

    assert cfg.model.loss_type == "banded"
    assert cfg.model.target_construction == "partition"
    # FLAT, not 2-D: the 2-D path measured 5.11 s/step against flat's 0.55 s/step
    # for the identical objective, and the model refuses twod_layout=true.
    assert cfg.model.twod_layout is False
    assert int(cfg.model.band_words) >= 1
    assert not cfg.model.get("gate_in_history", False)
    assert not cfg.model.get("read_write", False)


@pytest.mark.unit
@pytest.mark.parametrize("_BANDED_YAML", _BANDED_YAMLS)
def test_the_shipped_banded_recipe_mirrors_every_paired_key(_BANDED_YAML):
    """script_train.py refuses a model/dataset mismatch; the recipe must interpolate.

    If only one side is banded, the batch and the loss disagree about what a
    branch even is -- the dataset would emit forced rows and the DP would read
    candidate cuts that are not there.
    """
    import os

    from omegaconf import OmegaConf

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    path = os.path.join(root, _BANDED_YAML)
    if not os.path.isfile(path):
        pytest.skip(f"{_BANDED_YAML} not present")
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    ds = raw["data"]["dataset"]

    for key in ("target_construction", "loss_type", "band_words", "twod_layout"):
        assert ds.get(key) == "${model.%s}" % key, f"data.dataset.{key} must interpolate model.{key}"

    resolved = OmegaConf.load(path)
    for key in ("target_construction", "loss_type", "band_words", "twod_layout"):
        assert resolved.data.dataset[key] == resolved.model[key]


@pytest.mark.unit
def test_row_and_column_indexing_equals_the_naive_slice():
    """The memory-lean gather in _branch_span_logprobs must be exact.

    It indexes rows and columns together so the result is (n*k1,). The obvious
    alternative -- select the rows, then gather the column -- builds an
    (n, k1, vocab) intermediate to read one value out of each row. At vocab
    151936 that intermediate is hundreds of megabytes per micro-batch, recomputed
    in the checkpointed backward. This pins the two as numerically identical, so
    the optimisation cannot silently change the loss.
    """
    from nemo.collections.speechlm2.data.streaming_stt_dataset import IGNORE_INDEX

    torch.manual_seed(0)
    n, b_w, v, k1 = 3, 11, 17, 4
    logits = torch.randn(n, b_w, v, dtype=torch.float64)
    ve = torch.tensor([1, 4, 2])
    idx = (ve.unsqueeze(1) + torch.arange(k1).unsqueeze(0)).clamp(max=b_w - 1)
    tgt = torch.randint(0, v, (n, k1))
    tgt[0, 2] = IGNORE_INDEX

    flat = logits.reshape(-1, v)
    row = (torch.arange(n).unsqueeze(1) * b_w + idx).reshape(-1)

    lean = flat[row, tgt.clamp(min=0).reshape(-1)].view(n, k1)
    naive = flat[row].view(n, k1, v).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)

    assert torch.equal(lean, naive)


@pytest.mark.unit
def test_logsumexp_result_upcast_matches_a_fully_upcast_tensor():
    """Upcasting only the (n, b) logsumexp result, not the (n, b, vocab) logits.

    torch.logsumexp accumulates in fp32 for a bf16 input, so the cheap form has to
    agree with the expensive one to bf16's own resolution.
    """
    torch.manual_seed(1)
    logits = torch.randn(2, 5, 512).to(torch.bfloat16)

    cheap = torch.logsumexp(logits, dim=-1).float()
    expensive = torch.logsumexp(logits.float(), dim=-1)

    torch.testing.assert_close(cheap, expensive, atol=5e-2, rtol=5e-2)


# ---------------------------------------------------------------------------
# Cross-family metric comparability
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_script_logs_train_loss_not_bare_loss():
    """The LOGGED key is train_loss, matching the ASR collection.

    CHAT logs 'train_loss'; SCRIPT used to log a bare 'loss', so a wandb panel
    could not carry both families. The key RETURNED from training_step must stay
    'loss' -- Lightning reads it to drive the optimizer -- so this pins the two
    apart, which is exactly the distinction easy to get wrong when renaming.
    """
    import inspect

    from nemo.collections.speechlm2.models import script_model

    src = inspect.getsource(script_model)
    assert '"train_loss": loss' in src, "the logged key should be train_loss"
    assert 'return {"loss": loss}' in src, "the RETURNED key must remain 'loss' for Lightning"
    assert '"loss": loss,\n' not in src, "a bare logged 'loss' key has come back"


@pytest.mark.unit
def test_script_and_chat_agree_on_metric_names():
    """One wandb panel has to carry both families, so the names must match.

    Pins the shared vocabulary rather than each model's full set: CHAT logs extra
    ASR-specific keys and SCRIPT logs extra streaming ones, but these four have to
    mean the same thing on both sides.
    """
    import inspect

    from nemo.collections.asr.models import chat_bpe_models
    from nemo.collections.speechlm2.models import script_model

    chat = inspect.getsource(chat_bpe_models)
    script = inspect.getsource(script_model)

    for name in ("train_loss", "training_batch_wer", "learning_rate"):
        assert name in chat, f"CHAT no longer logs {name}"
        assert name in script, f"SCRIPT no longer logs {name}"


@pytest.mark.unit
def test_both_families_expose_a_comparable_val_wer():
    """val_wer alone is NOT comparable across families, so both extras must exist.

    val_wer is Whisper-normalised on BOTH families now. CHAT's used to be verbatim
    (the ASR convention), which is why the same manifest read ~0.15 there against
    ~0.087 on SCRIPT and got mistaken for a quality difference. The verbatim number
    is still available on both, under val_wer_verbatim.
    """
    import inspect

    from nemo.collections.asr.models import chat_bpe_models
    from nemo.collections.speechlm2.models import script_model

    chat = inspect.getsource(chat_bpe_models)
    script = inspect.getsource(script_model)

    # CHAT must MOVE its verbatim number aside rather than drop it, and the
    # primary val_wer must be the normalised one.
    assert "val_wer_verbatim" in chat, "CHAT lost its verbatim val WER"
    assert "EnglishTextNormalizer" in chat, "CHAT's val_wer is no longer normalised"
    assert "val_wer_verbatim" in script, "SCRIPT lost its verbatim val WER"


@pytest.mark.unit
def test_normalised_wer_uses_the_shared_edit_distance():
    """Both sides must use nemo's word_error_rate, or the numbers diverge anyway.

    Computing the same metric with a different edit-distance implementation would
    reintroduce the incomparability it exists to remove -- a subtle version of the
    original bug rather than a fix for it.
    """
    import inspect

    from nemo.collections.asr.models import chat_bpe_models

    chat = inspect.getsource(chat_bpe_models)
    assert "word_error_rate_detail" in chat
    assert "editdistance" not in chat, "editdistance is not a dependency of this repo"

    from nemo.collections.speechlm2.parts.metrics import wer as speechlm_wer

    assert "word_error_rate" in inspect.getsource(speechlm_wer)


@pytest.mark.unit
def test_training_wer_is_bounded_and_disableable():
    """A metric must not be able to dominate or kill a run."""
    import dataclasses

    from nemo.collections.speechlm2.models.script_model import ScriptSTTModelConfig

    # Read the DECLARED defaults: the config has required fields, so it cannot be
    # instantiated bare.
    defaults = {f.name: f.default for f in dataclasses.fields(ScriptSTTModelConfig)}
    assert defaults["train_wer_every_n_steps"] >= 100, "too frequent: this is a real decode, not a cheap score"
    assert 1 <= defaults["train_wer_max_utts"] <= 16, "unbounded sample would make the cost batch-dependent"

    import inspect

    from nemo.collections.speechlm2.models.script_model import ScriptSTTModel

    src = inspect.getsource(ScriptSTTModel._maybe_log_training_wer)
    assert "except Exception" in src, "a metric failure must never take down training"
    assert "no_grad" in src, "the decode must not build a graph"
    # Exact per-module restore, not a bare self.train(): _training_step_inner puts
    # frozen submodules back into eval, and clobbering that would silently
    # re-enable dropout in a frozen encoder for every subsequent step.
    assert "was_training" in src and "m.train(was_training" in src


@pytest.mark.unit
def test_training_wer_runs_outside_the_training_step():
    """It must run in on_train_batch_end, never inside training_step.

    Extra forward passes and train/eval toggling BETWEEN a checkpointed forward
    and its recomputation corrupt activation checkpointing:

        torch.utils.checkpoint: Recomputed values for the following tensors have
        different metadata than during the forward pass.

    Both DFW SCRIPT arms died exactly that way at step 500 -- the first step where
    train_wer_every_n_steps fired. By on_train_batch_end the backward and optimizer
    step are complete, so the decode cannot perturb them.
    """
    import inspect

    from nemo.collections.speechlm2.models.script_model import ScriptSTTModel

    assert hasattr(ScriptSTTModel, "on_train_batch_end")
    assert "_maybe_log_training_wer" in inspect.getsource(ScriptSTTModel.on_train_batch_end)

    for step_fn in (ScriptSTTModel._training_step_inner, ScriptSTTModel._banded_training_step):
        assert "_maybe_log_training_wer" not in inspect.getsource(
            step_fn
        ), f"{step_fn.__name__} must not decode mid-step; it breaks activation checkpointing"


# ---------------------------------------------------------------------------
# One-sided band
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_band_side_later_only_defers_words():
    """'later' must let a word move to a LATER chunk, never an earlier one.

    The band moves the CUT, and cut index runs opposite to emission time: letting
    chunk t give up its trailing word means chunk t+1 starts SOONER, i.e. a LOWER
    cut index. So 'later' offers cuts below the aligner's, which reads backwards
    and is exactly the kind of thing that gets silently inverted in a refactor.
    """
    from nemo.collections.speechlm2.parts.script import band_candidate_cuts

    starts = [0, 1, 2, 3, 4, 5]
    aligner = [0, 2, 3]

    later = band_candidate_cuts(aligner, starts, 6, 1, "later")
    for u, cands in zip(aligner, later):
        assert max(cands) == u, f"'later' offered a cut ABOVE the aligner's: {cands} vs {u}"
        assert u in cands, "the aligner's own path must stay in the band"

    earlier = band_candidate_cuts(aligner, starts, 6, 1, "earlier")
    for u, cands in zip(aligner, earlier):
        assert min(cands) == u, f"'earlier' offered a cut BELOW the aligner's: {cands} vs {u}"
        assert u in cands


@pytest.mark.unit
def test_one_sided_band_is_cheaper_than_two_sided():
    """The whole point: a third fewer segments, so a third shorter sequence."""
    from nemo.collections.speechlm2.parts.script import band_candidate_cuts

    starts = list(range(8))
    aligner = [1, 3, 5]
    widths = {
        side: max(len(c) for c in band_candidate_cuts(aligner, starts, 8, 1, side))
        for side in ("both", "later", "earlier")
    }
    assert widths["both"] == 3
    assert widths["later"] == widths["earlier"] == 2


@pytest.mark.unit
@pytest.mark.parametrize("side", ["both", "later", "earlier"])
def test_band_zero_ignores_the_side(side):
    """band_words=0 is the forced loss whichever side is configured."""
    from nemo.collections.speechlm2.parts.script import band_candidate_cuts

    cands = band_candidate_cuts([0, 2, 3], list(range(6)), 6, 0, side)
    assert cands == [[0], [2], [3]]


@pytest.mark.unit
def test_band_side_is_validated():
    from nemo.collections.speechlm2.parts.script import band_candidate_cuts

    with pytest.raises(ValueError, match="side must be"):
        band_candidate_cuts([0], [0, 1], 2, 1, "rightwards")


@pytest.mark.unit
@pytest.mark.parametrize("_BANDED_YAML", _BANDED_YAMLS)
def test_shipped_recipe_band_side_is_valid_and_mirrored(_BANDED_YAML):
    import os

    from omegaconf import OmegaConf

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    path = os.path.join(root, _BANDED_YAML)
    if not os.path.isfile(path):
        pytest.skip(f"{_BANDED_YAML} not present")
    cfg = OmegaConf.load(path)
    # "later" is the DEFAULT choice and the one most arms make: a word whose
    # audio ends just after a boundary cannot honestly be emitted before that
    # audio arrives, and one side costs a third less than two (candidates per
    # chunk go as B+1 rather than 2B+1).
    #
    # "both" is legitimate and deliberate where the band is being used to give
    # the ALIGNER slack rather than to model emission latency --
    # cmp_script_band1k_multi asks for N words either side. What must never
    # differ is the two sides of the mirror: the dataset builds the candidate
    # cuts and the model runs the DP over them, so a disagreement is a silently
    # different objective.
    assert cfg.model.band_side in ("later", "both", "earlier")
    assert cfg.data.dataset.band_side == cfg.model.band_side


# ---------------------------------------------------------------------------
# Per-chunk span sizing
# ---------------------------------------------------------------------------


def _uneven_chunks():
    """One word-dense chunk among sparse ones -- the shape that caused the OOMs."""
    from nemo.collections.speechlm2.parts.script import ChunkSpec

    return [
        ChunkSpec(audio_len=2, target_ids=[10]),
        ChunkSpec(audio_len=2, target_ids=list(range(20, 40))),  # the dense one
        ChunkSpec(audio_len=2, target_ids=[50]),
        ChunkSpec(audio_len=2, target_ids=[60]),
    ]


@pytest.mark.unit
def test_one_dense_chunk_does_not_inflate_the_other_segments():
    """THE FIX: segments are sized per chunk, not to the utterance-wide maximum.

    Sizing every segment to max(K_t) meant a single dense chunk widened ALL of
    them, so the packed sequence -- and the (B, L, 151936) logits that dominate
    memory -- scaled with the worst chunk. That is why the banded arm's OOMs were
    a tail event: rank 0 sat at 33 GiB while the rank drawing a dense utterance
    hit 78, and four global bucket_batch_size cuts never touched it.
    """
    from nemo.collections.speechlm2.parts.script import build_packed_banded_example

    ex = build_packed_banded_example(
        instruction_ids=[7, 8],
        chunks=_uneven_chunks(),
        word_starts=list(range(23)),
        band_words=1,
        vision_start_id=_VS,
        vision_end_id=_VE,
        eot_id=_EOT,
    )
    lens = ex.branch_span_len.view(ex.n_chunks, ex.n_cand)[:, 0].tolist()
    assert max(lens) > min(lens), f"all segments still uniform: {lens}"
    # The sparse chunks must stay far narrower than the dense one.
    assert min(lens) * 3 < max(lens), f"sparse chunks not narrow enough: {lens}"


@pytest.mark.unit
def test_per_chunk_sizing_shortens_the_packed_sequence():
    """The saving has to show up where memory is actually spent: sequence length."""
    from nemo.collections.speechlm2.parts.script import build_packed_banded_example

    ex = build_packed_banded_example(
        instruction_ids=[7, 8],
        chunks=_uneven_chunks(),
        word_starts=list(range(23)),
        band_words=1,
        vision_start_id=_VS,
        vision_end_id=_VE,
        eot_id=_EOT,
    )
    n_seg = int(ex.seg_ids.max())
    k_max = int(ex.branch_span_len.max())
    # What a global-K build would have cost: every segment padded to k_max.
    uniform = ex.spine_len + n_seg * (2 + 2 + k_max + 1)  # <vs> + audio(2) + <ve> + span + <eot>
    assert int(ex.input_ids.numel()) < uniform, "per-chunk sizing saved nothing"


@pytest.mark.unit
def test_every_segment_reads_only_its_own_tokens():
    """branch_ve_abs + branch_span_len must stay inside the segment.

    With uneven widths a short segment could read forward into the next one and
    silently score the wrong tokens -- the loss would still look finite.
    """
    from nemo.collections.speechlm2.parts.script import build_packed_banded_example

    ex = build_packed_banded_example(
        instruction_ids=[7, 8],
        chunks=_uneven_chunks(),
        word_starts=list(range(23)),
        band_words=1,
        vision_start_id=_VS,
        vision_end_id=_VE,
        eot_id=_EOT,
    )
    for n, (ve, kt) in enumerate(zip(ex.branch_ve_abs.tolist(), ex.branch_span_len.tolist())):
        seg_id = int(ex.seg_ids[ve])
        assert int(ex.input_ids[ve]) == _VE, f"segment {n}: ve_abs does not point at <ve>"
        # The last position the loss reads must still belong to THIS segment.
        assert int(ex.seg_ids[ve + kt]) == seg_id, f"segment {n} reads into segment {int(ex.seg_ids[ve + kt])}"


@pytest.mark.unit
def test_collated_batch_carries_per_segment_lengths():
    """Exercises the COLLATOR, which no test touched before.

    A missing field here parses and passes every builder test, then fails at
    runtime on the grid -- which is exactly how it nearly shipped.
    """
    from nemo.collections.speechlm2.parts.script import build_packed_banded_example, collate_packed_banded_examples

    exs = [
        build_packed_banded_example(
            instruction_ids=[7, 8],
            chunks=_uneven_chunks(),
            word_starts=list(range(23)),
            band_words=1,
            vision_start_id=_VS,
            vision_end_id=_VE,
            eot_id=_EOT,
        )
        for _ in range(2)
    ]
    batch = collate_packed_banded_examples(exs, pad_id=_PAD)
    assert hasattr(batch, "branch_span_len"), "collator dropped branch_span_len"
    assert batch.branch_span_len.shape == batch.branch_ve_abs.shape
    assert int(batch.branch_span_len.max()) == int(exs[0].branch_span_len.max())


def test_band_token_cuts_superset_of_word_cuts():
    """Token cuts must ADD candidates inside the band, never lose or escape it."""
    from nemo.collections.speechlm2.parts.script import band_candidate_cuts

    # words start at 0,2,5 -> "ab|cde|fgh" style: multi-token words either side.
    starts, aligner, n = [0, 2, 5], [0, 2, 5], 8
    for side in ("both", "later", "earlier"):
        word = band_candidate_cuts(aligner, starts, n, 1, side)
        tokq = band_candidate_cuts(aligner, starts, n, 1, side, token_cuts=True)
        for w, t in zip(word, tokq):
            assert set(w) <= set(t), f"{side}: token cuts dropped a word cut"
            # never reaches past the word-defined window
            assert min(t) == min(w) and max(t) == max(w), f"{side}: band window changed"
            # contiguous token positions inside that window
            assert t == list(range(min(w), max(w) + 1))


def test_band_token_cuts_splits_a_multitoken_word():
    """A cut may land strictly inside a word -- the whole point of the knob."""
    from nemo.collections.speechlm2.parts.script import band_candidate_cuts

    starts, n = [0, 4], 6  # one 4-token word, then a 2-token word
    cands = band_candidate_cuts([4], starts, n, 1, "later", token_cuts=True)[0]
    interior = [c for c in cands if c not in starts and 0 < c < n]
    assert interior, "expected at least one intra-word cut"
    assert not [c for c in band_candidate_cuts([4], starts, n, 1, "later")[0] if c not in starts]


def test_band_token_cuts_degenerate_at_band_zero():
    """band=0 stays exactly the forced loss, token cuts or not."""
    from nemo.collections.speechlm2.parts.script import band_candidate_cuts

    for side in ("both", "later", "earlier"):
        assert band_candidate_cuts([0, 2, 3], list(range(6)), 6, 0, side, token_cuts=True) == [[0], [2], [3]]


def test_band_token_cuts_respects_bounds():
    """Candidates stay within [0, n_tokens] at the utterance edges."""
    from nemo.collections.speechlm2.parts.script import band_candidate_cuts

    for side in ("both", "later", "earlier"):
        for c in band_candidate_cuts([0, 5], [0, 5], 5, 3, side, token_cuts=True):
            assert all(0 <= x <= 5 for x in c)


@pytest.mark.unit
def test_packer_handles_intra_word_cuts_end_to_end():
    """The packer must build a well-formed example when cuts fall inside words.

    word_starts here are SPARSE (0, 3) -- multi-token words -- so token cuts
    genuinely introduce boundaries the word-granular packer never sees.
    """
    from nemo.collections.speechlm2.parts.script import build_packed_banded_example

    def build(token_cuts):
        return build_packed_banded_example(
            instruction_ids=[7, 8],
            chunks=_chunks(),
            word_starts=[0, 3],
            band_words=1,
            vision_start_id=_VS,
            vision_end_id=_VE,
            eot_id=_EOT,
            band_side="both",
            band_token_cuts=token_cuts,
        )

    word, tok = build(False), build(True)
    # Same transcript and spine -- only the candidate set changed.
    assert word.spine_len == tok.spine_len
    assert word.n_tokens == tok.n_tokens
    assert word.n_chunks == tok.n_chunks
    # More candidates, since the words here span several tokens.
    assert tok.n_cand >= word.n_cand
    assert tok.cut_valid.any(), "no valid candidate survived"
    # Every valid cut is a real token position in the transcript.
    valid = tok.cut[tok.cut_valid]
    assert int(valid.min()) >= 0 and int(valid.max()) <= tok.n_tokens


@pytest.mark.unit
def test_band_unit_chunk_matches_the_worked_example():
    """tokens [un][able][one]; 2 chunks; aligner emits 'unable' then 'one'.

    B=1 in CHUNKS means every token may move at most one chunk, so all four
    alignments are legal and chunk 1's cut ranges over every token index.
    """
    from nemo.collections.speechlm2.parts.script import band_candidate_cuts

    got = band_candidate_cuts([0, 2], [0, 2], 3, 1, "both", band_unit="chunk")
    assert got[0] == [0]  # chunk 0 always starts at token 0
    assert got[1] == [0, 1, 2, 3]  # | unable one |, |unable|one|, |un|able one|, ||unable one|


@pytest.mark.unit
def test_band_unit_chunk_spans_neighbouring_aligner_cuts():
    """Chunk t's cut must range over [aligner_{t-B}, aligner_{t+B}]."""
    from nemo.collections.speechlm2.parts.script import band_candidate_cuts

    al = [0, 2, 4, 6]
    got = band_candidate_cuts(al, al, 8, 1, "both", band_unit="chunk")
    assert got[1] == [0, 1, 2, 3, 4]
    assert got[2] == [2, 3, 4, 5, 6]
    assert got[3] == [4, 5, 6, 7, 8]  # last chunk reaches n_tokens


@pytest.mark.unit
def test_band_unit_chunk_degenerates_at_zero():
    from nemo.collections.speechlm2.parts.script import band_candidate_cuts

    assert band_candidate_cuts([0, 2, 4], [0, 2, 4], 6, 0, "both", band_unit="chunk") == [[0], [2], [4]]


@pytest.mark.unit
def test_band_unit_chunk_sides_are_one_directional():
    from nemo.collections.speechlm2.parts.script import band_candidate_cuts

    al = [0, 2, 4]
    later = band_candidate_cuts(al, al, 6, 1, "later", band_unit="chunk")
    earlier = band_candidate_cuts(al, al, 6, 1, "earlier", band_unit="chunk")
    assert max(later[1]) == 2 and min(later[1]) == 0  # may only give tokens back
    assert min(earlier[1]) == 2 and max(earlier[1]) == 4  # may only take tokens forward


@pytest.mark.unit
@pytest.mark.parametrize("side", ["both", "later", "earlier"])
@pytest.mark.parametrize("band", [0, 1, 2])
def test_chunk_band_loss_and_gradient_match_explicit_token_assignments(side, band):
    """Compare the actual packer + DP against the per-token movement rule.

    Enumerate assignments independently of candidate cuts, including silent
    chunks and all-empty transcripts. Compare gradients, not only path counts.
    """
    from nemo.collections.speechlm2.parts.script import ChunkSpec, build_packed_banded_example

    for original in ((1, 1, 3), (0, 2, 2), (3,), ()):
        T, U = 5, len(original)
        chunks = [
            ChunkSpec(audio_len=1, target_ids=[10 + i for i, c in enumerate(original) if c == t]) for t in range(T)
        ]
        ex = build_packed_banded_example(
            instruction_ids=[1],
            chunks=chunks,
            word_starts=[0, U],  # deliberately allow intra-word cuts in chunk mode
            band_words=band,
            band_side=side,
            band_unit="chunk",
            vision_start_id=2,
            vision_end_id=3,
            eot_id=4,
        )
        generator = torch.Generator().manual_seed(43)
        values = torch.randn(ex.span_valid.shape, generator=generator, dtype=torch.float64)
        scores = values.clone().requires_grad_()
        masked = torch.where(ex.span_valid, scores, scores.new_full((), NEG_INF))
        actual = banded_forward(
            masked.unsqueeze(0),
            ex.cut.unsqueeze(0),
            ex.cut_valid.unsqueeze(0),
            torch.tensor([T]),
            torch.tensor([U]),
        )[0]
        paths = []
        for assignment in itertools.combinations_with_replacement(range(T), U):
            moves = [t - c for t, c in zip(assignment, original)]
            if not all(
                abs(d) <= band if side == "both" else 0 <= d <= band if side == "later" else -band <= d <= 0
                for d in moves
            ):
                continue
            u = 0
            score = scores.new_zeros(())
            for t in range(T):
                k = assignment.count(t)
                candidates = ((ex.cut[t] == u) & ex.cut_valid[t]).nonzero(as_tuple=True)[0]
                assert candidates.numel() == 1, (original, assignment, t, u)
                j = int(candidates[0])
                assert ex.span_valid[t, j, k]
                score = score + scores[t, j, k]
                u += k
            paths.append(score)
        expected = -torch.logsumexp(torch.stack(paths), 0)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        got_grad = torch.autograd.grad(actual, scores, retain_graph=True)[0]
        want_grad = torch.autograd.grad(expected, scores)[0]
        torch.testing.assert_close(got_grad, want_grad, rtol=1e-12, atol=1e-12)


@pytest.mark.unit
def test_encoder_chunk_size_decouples_lookahead_from_llm_chunk():
    """encoder_chunk_size pins the encoder look-ahead, LLM chunking unaffected.

    Normally one chunk_size does both jobs (right = chunk_size - 1). Pinning the
    encoder to 2 must give right = 1 whatever the LLM chunk is, while leaving the
    left context alone -- and the Conformer's chunked_limited rule
    (left % (right + 1) == 0) must still hold.
    """
    from types import SimpleNamespace

    from nemo.collections.speechlm2.models.streaming_stt_model import StreamingSTTModel

    class Enc:
        att_context_size = [84, 1]

    def run(enc_chunk, llm_chunk):
        m = SimpleNamespace(
            core_cfg=SimpleNamespace(att_context_size=[84, 1], encoder_chunk_size=enc_chunk),
            perception=SimpleNamespace(encoder=Enc()),
        )
        StreamingSTTModel._set_encoder_att_context(m, llm_chunk)
        return list(m.perception.encoder.att_context_size)

    # coupled (default): look-ahead follows the LLM chunk
    assert run(None, 42) == [84, 41]
    assert run(None, 14) == [84, 13]
    # decoupled: look-ahead pinned at 1 regardless of the LLM chunk
    for llm in (2, 7, 14, 28, 42):
        left, right = run(2, llm)
        assert [left, right] == [84, 1], f"llm chunk {llm} leaked into the encoder"
        assert left % (right + 1) == 0, "violates the Conformer chunked_limited rule"


@pytest.mark.unit
def test_encoder_chunk_size_one_is_strictly_causal():
    """encoder_chunk_size=1 must give attention right context 0 at every LLM chunk.

    Right context 0 is what makes the encoder strictly causal: the pretrained
    model is already causal in its convolution (conv_context_size: causal), so
    attention look-ahead was its only remaining source of future context.
    """
    from types import SimpleNamespace

    from nemo.collections.speechlm2.models.streaming_stt_model import StreamingSTTModel

    class Enc:
        att_context_size = [84, 1]

    for llm_chunk in (2, 7, 14, 28, 42):
        m = SimpleNamespace(
            core_cfg=SimpleNamespace(att_context_size=[84, 1], encoder_chunk_size=1),
            perception=SimpleNamespace(encoder=Enc()),
        )
        StreamingSTTModel._set_encoder_att_context(m, llm_chunk)
        left, right = m.perception.encoder.att_context_size
        assert right == 0, f"llm chunk {llm_chunk} leaked look-ahead: right={right}"
        assert left % (right + 1) == 0, "violates the Conformer chunked_limited rule"


# ---------------------------------------------------------------------------
# Nested checkpointing: the group checkpoint must not wrap HF's layer ones
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_group_forward_disables_the_llm_s_own_layer_checkpointing():
    """``_banded_logprobs_grouped`` wraps each group in ``torch.utils.checkpoint``.

    With ``activation_checkpointing=true`` the LLM also checkpoints every decoder
    layer, and the two do not compose: the inner frames save a different tensor
    sequence on the recompute than on the forward, so the outer frame's metadata
    check kills the step with

        torch.utils.checkpoint: Recomputed values for the following tensors
        have different metadata than during the forward pass

    Job 22363647 died that way at step 0 on all 12 ranks. Ablated on a real model:
    the trigger is activation_checkpointing alone -- FAIL at 1 for both fp32 and
    bf16, PASS at 0 for both -- independent of precision, LoRA and the band.

    The flag has to be cleared INSIDE the checkpointed callable, because
    ``checkpoint`` re-runs that callable during backward(), long after a context
    entered around the calling loop has exited. Restoring it afterwards matters
    just as much: the fused path and the next step still want it on.
    """
    from nemo.collections.speechlm2.models.script_model import ScriptSTTModel

    class _Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gradient_checkpointing = True

    class _Stub:
        _llm_layer_checkpointing_disabled = ScriptSTTModel._llm_layer_checkpointing_disabled

        def __init__(self):
            self.llm = torch.nn.Sequential(_Layer(), _Layer(), _Layer())

    stub = _Stub()
    layers = [m for m in stub.llm.modules() if hasattr(m, "gradient_checkpointing")]
    assert layers and all(m.gradient_checkpointing for m in layers)

    with stub._llm_layer_checkpointing_disabled():
        assert not any(m.gradient_checkpointing for m in layers), "inner checkpointing still on"
    assert all(m.gradient_checkpointing for m in layers), "flag not restored"

    # Restored even when the body raises -- a failing step must not silently turn
    # activation checkpointing off for the rest of the run.
    with pytest.raises(RuntimeError):
        with stub._llm_layer_checkpointing_disabled():
            raise RuntimeError("boom")
    assert all(m.gradient_checkpointing for m in layers), "flag not restored after an exception"


@pytest.mark.unit
@pytest.mark.parametrize("pass_kwarg", [True, False])
def test_oom_skip_still_executes_the_optimizer_closure(pass_kwarg):
    """Skipping the UPDATE must not skip the CLOSURE.

    Lightning's automatic optimization runs training_step and backward inside
    ``optimizer_closure`` and asserts the hook executed it. Returning early
    without calling it raises

        MisconfigurationException: The closure hasn't been executed

    and kills the run -- which is how job 22365485 died at step 45, turning a
    backward OOM that had been caught and dropped correctly on every rank into a
    fatal error. Covers both call styles, since Lightning passes the closure by
    keyword and older paths pass it positionally.
    """
    from nemo.collections.speechlm2.models.script_model import ScriptSTTModel

    calls = {"closure": 0, "zero_grad": 0, "super": 0}

    class _Stub:
        optimizer_step = ScriptSTTModel.optimizer_step

        def zero_grad(self, set_to_none=True):
            calls["zero_grad"] += 1

    # _Stub has no parent hook on purpose: if the skip branch ever delegates to
    # super() instead of returning, this test fails loudly with AttributeError.

    def closure():
        calls["closure"] += 1

    stub = _Stub()
    stub._skip_optimizer_step = True
    if pass_kwarg:
        stub.optimizer_step(0, 7, object(), optimizer_closure=closure)
    else:
        stub.optimizer_step(0, 7, object(), closure)

    assert calls["closure"] == 1, "the closure was not executed -- Lightning will raise"
    assert calls["zero_grad"] == 1, "gradients from the discarded closure were not cleared"
    assert stub._skip_optimizer_step is False, "the skip flag must be consumed exactly once"
