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

import pytest
import torch

from nemo.collections.speechlm2.parts.ctc_head import ctc_greedy_decode, ctc_normalize, ctc_token_loss
from nemo.collections.speechlm2.parts.script_prompt import apply_text_style

V = 5  # real pieces 0..4; blank = 5
BLANK = V


def _peaked(path, vocab=V):
    """(1, T, V+1) logits whose argmax is `path`."""
    t = len(path)
    x = torch.full((1, t, vocab + 1), -10.0)
    for i, tok in enumerate(path):
        x[0, i, tok] = 10.0
    return x


def test_normalize_is_the_script_no_case_no_punct_style():
    s = "Hello, World! It's 3.5 o'clock."
    assert ctc_normalize(s) == apply_text_style(s, False, False)
    assert ctc_normalize(s) == ctc_normalize(ctc_normalize(s))  # idempotent
    assert ctc_normalize(s) == ctc_normalize(s).lower()
    assert "," not in ctc_normalize(s) and "!" not in ctc_normalize(s)
    assert "it's" in ctc_normalize(s) and "3.5" in ctc_normalize(s)  # intra-word marks survive


def test_greedy_collapses_repeats_and_drops_blank():
    logits = _peaked([1, 1, BLANK, 1, 2, 2, BLANK, BLANK, 3])
    assert ctc_greedy_decode(logits, torch.tensor([9]), BLANK) == [[1, 1, 2, 3]]


def test_greedy_respects_lengths():
    logits = _peaked([1, 2, 3, 4])
    assert ctc_greedy_decode(logits, torch.tensor([2]), BLANK) == [[1, 2]]


def test_loss_is_near_zero_on_a_perfect_alignment():
    logits = _peaked([1, BLANK, 2, 3])
    loss, bad, tot = ctc_token_loss(logits, torch.tensor([4]), [[1, 2, 3]], BLANK)
    assert loss.item() < 1e-3 and bad == 0 and tot == 1


def test_loss_is_per_token():
    # Two identical utterances scored together give the same per-token loss as one.
    one = torch.randn(1, 12, V + 1)
    both = one.repeat(2, 1, 1)
    tgt = [[1, 2, 3]]
    l1, _, _ = ctc_token_loss(one, torch.tensor([12]), tgt, BLANK)
    l2, _, _ = ctc_token_loss(both, torch.tensor([12, 12]), tgt * 2, BLANK)
    assert torch.allclose(l1, l2, atol=1e-5)


def test_infeasible_utterance_is_dropped_and_counted_not_zeroed():
    # 3 frames cannot emit "1 1" (needs a blank between repeats => 3 frames ok) but can't emit 4 tokens.
    logits = torch.randn(2, 3, V + 1)
    loss, bad, tot = ctc_token_loss(logits, torch.tensor([3, 3]), [[1, 2, 3, 4], [1, 2]], BLANK)
    assert bad == 1 and tot == 2
    assert torch.isfinite(loss)
    only_ok, _, _ = ctc_token_loss(logits[1:], torch.tensor([3]), [[1, 2]], BLANK)
    assert torch.allclose(loss, only_ok, atol=1e-5)


def test_all_infeasible_gives_a_graph_connected_zero():
    logits = torch.randn(1, 2, V + 1, requires_grad=True)
    loss, bad, _ = ctc_token_loss(logits, torch.tensor([2]), [[1, 2, 3]], BLANK)
    assert bad == 1 and loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None and float(logits.grad.abs().sum()) == 0.0


def test_empty_target_is_feasible_and_pushes_blank():
    logits = torch.randn(1, 6, V + 1, requires_grad=True)
    loss, bad, _ = ctc_token_loss(logits, torch.tensor([6]), [[1, 2]], BLANK)
    assert bad == 0 and loss.item() > 0


def test_gradient_flows_and_is_finite():
    logits = torch.randn(2, 10, V + 1, requires_grad=True)
    loss, bad, _ = ctc_token_loss(logits, torch.tensor([10, 7]), [[1, 2, 2], [3]], BLANK)
    loss.backward()
    assert bad == 0 and torch.isfinite(logits.grad).all()
    # frames past the valid length get no gradient
    assert float(logits.grad[1, 7:].abs().sum()) == 0.0


def test_length_longer_than_tensor_is_clamped():
    logits = _peaked([1, 2])
    loss, bad, _ = ctc_token_loss(logits, torch.tensor([99]), [[1, 2]], BLANK)
    assert bad == 0 and loss.item() < 1e-3


def test_batch_mismatch_raises():
    with pytest.raises(ValueError):
        ctc_token_loss(torch.randn(2, 4, V + 1), torch.tensor([4, 4]), [[1]], BLANK)


# ---------------------------------------------------------------------------
# Model wiring (no LLM): the class is built with __new__ so only the CTC pieces exist.
# ---------------------------------------------------------------------------
from types import SimpleNamespace  # noqa: E402

import sentencepiece as spm  # noqa: E402
from torch import nn  # noqa: E402

from nemo.collections.speechlm2.models.joint_ctc_script_model import JointCTCScriptModel  # noqa: E402


@pytest.fixture(scope="module")
def sp(tmp_path_factory):
    d = tmp_path_factory.mktemp("spm")
    corpus = d / "c.txt"
    corpus.write_text("\n".join(["hello world it's three point five", "the quick brown fox jumps over the lazy dog"] * 50))
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(d / "t"), vocab_size=40, model_type="bpe", character_coverage=1.0
    )
    return spm.SentencePieceProcessor(model_file=str(d / "t.model"))


def _model(sp, d=8):
    m = JointCTCScriptModel.__new__(JointCTCScriptModel)
    nn.Module.__init__(m)
    m._ctc_sp = sp
    m.ctc_vocab_size = sp.get_piece_size()
    m.ctc_blank = m.ctc_vocab_size
    m.ctc_loss_weight = 1.0
    m.ctc_head = nn.Linear(d, m.ctc_vocab_size + 1)
    m._cap_enc = m._cap_enc_len = None
    return m


def _cuts(*texts):
    return [SimpleNamespace(supervisions=[SimpleNamespace(text=t)]) for t in texts]


def test_targets_are_normalized_and_in_vocab(sp):
    m = _model(sp)
    tgt = m._ctc_targets(SimpleNamespace(cuts=_cuts("Hello, World!", "The Quick Brown Fox.")))
    assert tgt[0] == sp.encode("hello world")
    assert all(0 <= i < m.ctc_vocab_size for t in tgt for i in t)
    assert sp.unk_id() not in tgt[0]  # normalization produced characters the vocabulary has seen


def test_targets_require_cuts(sp):
    with pytest.raises(ValueError):
        _model(sp)._ctc_targets(SimpleNamespace(cuts=None))


def test_loss_refuses_a_missing_capture(sp):
    with pytest.raises(RuntimeError, match="No frames were captured"):
        _model(sp)._ctc_loss(SimpleNamespace(cuts=_cuts("hello")))


def test_loss_refuses_a_subbatch_capture(sp):
    m = _model(sp)
    m._cap_enc, m._cap_enc_len = torch.randn(1, 8, 20), torch.tensor([20])
    with pytest.raises(RuntimeError, match="sub-batch"):
        m._ctc_loss(SimpleNamespace(cuts=_cuts("hello", "world")))


def test_loss_trains_the_head_and_reports_infeasible(sp):
    m = _model(sp)
    enc = torch.randn(2, 8, 30, requires_grad=True)
    m._cap_enc, m._cap_enc_len = enc, torch.tensor([30, 2])  # second utterance has too few frames
    loss = m._ctc_loss(SimpleNamespace(cuts=_cuts("the quick brown fox", "the lazy dog jumps over")))
    loss.backward()
    assert torch.isfinite(loss) and m._ctc_infeasible_frac == 0.5
    assert m.ctc_head.weight.grad is not None and enc.grad is not None


def test_decode_round_trips_through_the_tokenizer(sp):
    m = _model(sp)
    ids = sp.encode("hello world")
    path = []
    for i in ids:
        path += [i, m.ctc_blank]  # blank between tokens so repeats survive
    t = len(path)
    # Make the head an identity-like map: frames are one-hot over the vocab, head = identity.
    m.ctc_head = nn.Linear(m.ctc_vocab_size + 1, m.ctc_vocab_size + 1, bias=False)
    with torch.no_grad():
        m.ctc_head.weight.copy_(torch.eye(m.ctc_vocab_size + 1) * 10)
    enc = torch.zeros(1, m.ctc_vocab_size + 1, t)
    for j, tok in enumerate(path):
        enc[0, tok, j] = 1.0
    assert m._ctc_decode(enc, torch.tensor([t])) == ["hello world"]


def _ctc_only_model(sp):
    m = _model(sp)
    m.script_loss_weight = 0.0
    m._script_enabled = False
    return m


def test_ctc_only_training_step_skips_script_entirely(sp, monkeypatch):
    """script_loss_weight=0: no SCRIPT forward, encoder still runs, loss is the CTC loss alone."""
    m = _ctc_only_model(sp)
    calls = {"perception": 0, "att": 0}

    class _Frozen(nn.Module):
        pass

    def perception(input_signal, input_signal_length):
        calls["perception"] += 1
        m._cap_enc, m._cap_enc_len = torch.randn(1, 8, 20, requires_grad=True), torch.tensor([20])

    m.perception = SimpleNamespace(preprocessor=_Frozen(), encoder=_Frozen(), __call__=None)
    m.perception = type("P", (), {"preprocessor": _Frozen(), "encoder": _Frozen(), "__call__": staticmethod(perception)})()
    m.llm = _Frozen()
    m._disarm_ddp_reducer = lambda: None
    m._set_encoder_att_context = lambda *a, **k: calls.__setitem__("att", calls["att"] + 1)
    m.core_cfg = SimpleNamespace(train_wer_every_n_steps=0)
    m.log_dict = lambda d, **k: calls.setdefault("logged", d)
    monkeypatch.setattr(
        JointCTCScriptModel.__mro__[1], "_training_step_inner", lambda *a, **k: pytest.fail("SCRIPT forward ran")
    )
    batch = SimpleNamespace(
        cuts=_cuts("hello world"), chunk_size=14, first_chunk_size=None, audios=torch.zeros(1, 10), audio_lens=torch.tensor([10])
    )
    out = m._training_step_inner(batch, 0)
    assert calls["perception"] == 1 and calls["att"] == 1
    assert "train_loss_script" not in calls["logged"] and "train_loss_ctc" in calls["logged"]
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert m.ctc_head.weight.grad is not None

