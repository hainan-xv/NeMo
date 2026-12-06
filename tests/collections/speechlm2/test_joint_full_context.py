"""Joint streaming + full-context training: the per-batch mode draw.

``full_context_prob`` makes a BATCH either streaming (chunked text, chunk-limited
encoder) or offline (one text turn, unlimited encoder window). The draw is per
batch because the encoder's attention window is shared across a forward, so the
two modes cannot be mixed within one step.
"""

import numpy as np
import pytest

from nemo.collections.speechlm2.data.script_dataset import ScriptBatch


class _Enc:
    def __init__(self):
        self.att_context_size = [84, 1]
        self.att_chunk_offset = 0
        self.streaming_recomputed = False

    def setup_streaming_params(self):
        self.streaming_recomputed = True


class _Perception:
    def __init__(self):
        self.encoder = _Enc()


class _Cfg:
    att_context_size = [84, 1]
    encoder_chunk_size = None


class _Model:
    """Minimal stand-in exposing only what _set_encoder_att_context touches."""

    def __init__(self):
        self.perception = _Perception()
        self.core_cfg = _Cfg()

    from nemo.collections.speechlm2.models.streaming_stt_model import StreamingSTTModel

    _set_encoder_att_context = StreamingSTTModel._set_encoder_att_context


def test_full_context_batch_opens_the_window():
    m = _Model()
    m._set_encoder_att_context(14, full_context=True)
    assert m.perception.encoder.att_context_size == [-1, -1]
    assert m.perception.encoder.att_chunk_offset == 0


def test_streaming_batch_keeps_chunk_limited_window():
    m = _Model()
    m._set_encoder_att_context(14, full_context=False)
    left, right = m.perception.encoder.att_context_size
    assert right == 13, f"chunk 14 should look ahead 13 frames, got {right}"
    assert left == 84


def test_mode_switches_back_and_forth():
    """The switch must be per-step and stateless: a full-context batch must not
    leave the encoder open for the next streaming batch."""
    m = _Model()
    for _ in range(3):
        m._set_encoder_att_context(14, full_context=True)
        assert m.perception.encoder.att_context_size == [-1, -1]
        m._set_encoder_att_context(7, full_context=False)
        assert m.perception.encoder.att_context_size == [84, 6]


def test_batch_carries_the_mode():
    assert ScriptBatch().full_context is False
    assert ScriptBatch(full_context=True).full_context is True


@pytest.mark.parametrize("prob,expected", [(0.0, False), (1.0, True)])
def test_prob_extremes_are_deterministic(prob, expected):
    """p=0 must reproduce pure streaming exactly; p=1 must be always-offline."""
    rng = np.random.default_rng(0)
    draws = [bool(rng.random() < prob) for _ in range(50)]
    assert all(d is expected for d in draws)


def test_prob_draws_both_modes():
    rng = np.random.default_rng(0)
    draws = [bool(rng.random() < 0.3) for _ in range(400)]
    frac = sum(draws) / len(draws)
    assert 0.2 < frac < 0.4, f"expected ~30% full-context batches, got {frac:.2f}"


# --- full-context decode length cap -------------------------------------
# A full-context model only ever trains on branches up to max_duration
# (20 s = 250 frames). Decoding a 35 s utterance as ONE branch is out of
# distribution and drops the START of the transcript.


def _decode_chunk(frame_counts, cap, full_context=True, cs=14):
    """Mirror of the decode_chunk computation in ScriptSTTModel.generate()."""
    decode_chunk = cs
    if full_context:
        decode_chunk = max(1, max(frame_counts, default=1))
        if cap > 0:
            decode_chunk = min(decode_chunk, cap)
    return decode_chunk


def test_cap_limits_a_long_utterance():
    # 35 s at 80 ms = 437 frames, well past the 250-frame training length
    assert _decode_chunk([437], cap=250) == 250


def test_cap_leaves_short_utterances_alone():
    # 12 s = 150 frames: already inside the trained length, one branch
    assert _decode_chunk([150], cap=250) == 150


def test_cap_zero_preserves_old_behaviour():
    assert _decode_chunk([437], cap=0) == 437


def test_cap_does_not_affect_streaming():
    # without full_context the chunk size is untouched whatever the cap
    assert _decode_chunk([437], cap=250, full_context=False, cs=14) == 14


def test_batch_max_still_drives_the_uncapped_case():
    # decode_chunk is the batch max, so a short clip batched with a long one
    # still gets one branch spanning its own audio
    assert _decode_chunk([50, 180], cap=250) == 180
