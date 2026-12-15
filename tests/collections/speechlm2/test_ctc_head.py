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

from nemo.collections.speechlm2.parts.ctc_head import ctc_greedy_decode, ctc_token_loss

V = 5  # real pieces 0..4; blank = 5
BLANK = V


def _peaked(path, vocab=V):
    """(1, T, V+1) logits whose argmax is `path`."""
    t = len(path)
    x = torch.full((1, t, vocab + 1), -10.0)
    for i, tok in enumerate(path):
        x[0, i, tok] = 10.0
    return x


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


def test_mixed_batch_gradient_is_finite_and_zero_on_the_infeasible_row():
    """REGRESSION: one infeasible utterance used to make the whole batch's gradient NaN."""
    torch.manual_seed(0)
    logits = torch.randn(3, 4, V + 1, requires_grad=True)
    # row 0 needs 5 frames (infeasible at 4), row 1 needs 3 for [1,1] (repeat) -> feasible, row 2 fine
    loss, bad, tot = ctc_token_loss(logits, torch.tensor([4, 4, 4]), [[1, 2, 3, 4, 1], [1, 1], [2, 3]], BLANK)
    loss.backward()
    assert bad == 1 and tot == 3
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert float(logits.grad[0].abs().sum()) == 0.0
    assert float(logits.grad[1].abs().sum()) > 0.0


def test_repeated_tokens_need_a_blank_frame():
    # [1, 1] needs 3 frames: at 2 it is infeasible, at 3 it is not.
    _, bad2, _ = ctc_token_loss(torch.randn(1, 2, V + 1), torch.tensor([2]), [[1, 1]], BLANK)
    _, bad3, _ = ctc_token_loss(torch.randn(1, 3, V + 1), torch.tensor([3]), [[1, 1]], BLANK)
    assert bad2 == 1 and bad3 == 0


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
    corpus.write_text(
        "\n".join(["Hello, World! It's three point five.", "The quick brown fox jumps over the lazy dog."] * 50)
    )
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
    m.script_grad_to_encoder = True
    m.script_stack = None
    m.ctc_branch = None
    m._skip_script_stack = False
    m._enc_total_layers, m._ctc_branch_layers, m._script_stack_layers = 0, 0, 0
    return m


def _cuts(*texts):
    return [SimpleNamespace(supervisions=[SimpleNamespace(text=t)]) for t in texts]


def test_targets_are_the_raw_cased_punctuated_transcript(sp):
    m = _model(sp)
    raw = ["Hello, World!", "The quick brown fox."]
    tgt = m._ctc_targets(SimpleNamespace(cuts=_cuts(*raw)))
    assert tgt[0] == sp.encode(raw[0]) and tgt[1] == sp.encode(raw[1])  # no normalization in between
    assert sp.decode(tgt[0]) == raw[0]  # case and punctuation survive
    assert all(0 <= i < m.ctc_vocab_size for t in tgt for i in t)
    assert sp.unk_id() not in tgt[0]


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
    loss = m._ctc_loss(SimpleNamespace(cuts=_cuts("The quick brown fox.", "The lazy dog jumps over.")))
    loss.backward()
    assert torch.isfinite(loss) and m._ctc_infeasible_frac == 0.5
    assert m.ctc_head.weight.grad is not None and enc.grad is not None


def test_decode_round_trips_through_the_tokenizer(sp):
    m = _model(sp)
    ids = sp.encode("Hello, World!")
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
    assert m._ctc_decode(enc, torch.tensor([t])) == ["Hello, World!"]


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
    m.perception = type(
        "P", (), {"preprocessor": _Frozen(), "encoder": _Frozen(), "__call__": staticmethod(perception)}
    )()
    m.llm = _Frozen()
    m._disarm_ddp_reducer = lambda: None
    m._set_encoder_att_context = lambda *a, **k: calls.__setitem__("att", calls["att"] + 1)
    m.core_cfg = SimpleNamespace(train_wer_every_n_steps=0)
    m.log_dict = lambda d, **k: calls.setdefault("logged", d)
    monkeypatch.setattr(
        JointCTCScriptModel.__mro__[1], "_training_step_inner", lambda *a, **k: pytest.fail("SCRIPT forward ran")
    )
    batch = SimpleNamespace(
        cuts=_cuts("hello world"),
        chunk_size=14,
        first_chunk_size=None,
        audios=torch.zeros(1, 10),
        audio_lens=torch.tensor([10]),
    )
    out = m._training_step_inner(batch, 0)
    assert calls["perception"] == 1 and calls["att"] == 1
    assert "train_loss_script" not in calls["logged"] and "train_loss_ctc" in calls["logged"]
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert m.ctc_head.weight.grad is not None


class _Adapter(nn.Module):
    """Identity adapter with the (frames, lengths) signature the hook sees."""

    def forward(self, audio_signal, length):
        return audio_signal, length


def _run_two_heads(sp, script_grad_to_encoder):
    """encoder -> adapter(hooked) -> proj (SCRIPT side), with the CTC head reading the capture."""
    torch.manual_seed(0)
    d = 8
    m = _model(sp, d)
    m.script_grad_to_encoder = script_grad_to_encoder
    enc, adapter, proj = nn.Linear(d, d), _Adapter(), nn.Linear(d, 3)
    adapter.register_forward_hook(m._capture_frames)
    x = torch.randn(2, 12, d)
    frames = enc(x).transpose(1, 2)  # (B, D, T)
    out, _ = adapter(frames, torch.tensor([12, 12]))
    script_loss = proj(out.transpose(1, 2)).pow(2).mean()  # stands in for the SCRIPT loss
    return m, enc, proj, script_loss


def test_script_gradient_reaches_the_encoder_by_default(sp):
    m, enc, proj, script_loss = _run_two_heads(sp, True)
    script_loss.backward()
    assert enc.weight.grad is not None and enc.weight.grad.abs().sum() > 0


def test_detached_script_path_leaves_the_encoder_to_ctc_alone(sp):
    m, enc, proj, script_loss = _run_two_heads(sp, False)
    script_loss.backward()
    assert proj.weight.grad is not None and proj.weight.grad.abs().sum() > 0  # SCRIPT still trains its own side
    assert enc.weight.grad is None  # ...and nothing flows back into the encoder
    # The capture kept its graph, so the CTC loss is what trains the encoder.
    ctc = m._ctc_logits(m._cap_enc).pow(2).mean()
    ctc.backward()
    assert enc.weight.grad is not None and enc.weight.grad.abs().sum() > 0
    assert m.ctc_head.weight.grad is not None


# ---------------------------------------------------------------------------
# SCRIPT-only extra Conformer layers
# ---------------------------------------------------------------------------
from nemo.collections.asr.modules import ConformerEncoder  # noqa: E402
from nemo.collections.speechlm2.parts.script_stack import ScriptConformerStack  # noqa: E402


def _tiny_encoder(n_layers=3, d=32):
    torch.manual_seed(0)
    return ConformerEncoder(
        feat_in=16,
        n_layers=n_layers,
        d_model=d,
        feat_out=-1,
        subsampling="striding",
        subsampling_factor=4,
        self_attention_model="rel_pos",
        n_heads=4,
        att_context_size=[70, 1],
        att_context_style="chunked_limited",
        conv_context_size="causal",
        causal_downsampling=True,
        dropout=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        dropout_att=0.0,
    ).eval()


def test_stack_keeps_only_the_last_layers_and_their_weights():
    enc = _tiny_encoder(3)
    st = ScriptConformerStack(enc, n_layers=2, att_context_size=[70, 13])
    assert len(st.enc.layers) == 2
    for mine, theirs in zip(st.enc.layers, list(enc.layers)[-2:]):
        for (_, a), (_, b) in zip(mine.state_dict().items(), theirs.state_dict().items()):
            assert torch.equal(a, b)
    assert st.enc.layers[0] is not enc.layers[1]  # a copy: training the stack must not move the encoder
    assert all(p.requires_grad for p in st.parameters())


@pytest.mark.parametrize("bad", [[70, 12], [70, -1], [-1, 13]])
def test_stack_rejects_windows_that_do_not_tile_into_chunks(bad):
    with pytest.raises(ValueError):
        ScriptConformerStack(_tiny_encoder(), n_layers=1, att_context_size=bad)


def test_stack_window_is_chunked_by_14_with_70_left():
    enc = _tiny_encoder(3)
    # ONE layer: with n layers the left receptive field compounds to n x 70 frames, as in any stacked encoder
    st = ScriptConformerStack(enc, n_layers=1, att_context_size=[70, 13]).eval()
    T, D = 140, 32
    x = torch.randn(1, D, T)
    ln = torch.tensor([T])
    with torch.no_grad():
        base, _ = st(x, ln)
        # a change in a FUTURE chunk (frames 56..69 = chunk 4) must not move chunks 0..3
        x2 = x.clone()
        x2[:, :, 56:70] += torch.randn(1, D, 14) * 3  # random: a constant shift is erased by LayerNorm
        out2, _ = st(x2, ln)
        assert torch.allclose(base[:, :, :56], out2[:, :, :56], atol=1e-5)
        # ...but frames in the SAME chunk see later frames of that chunk (right context 13)
        x3 = x.clone()
        x3[:, :, 27] += torch.randn(1, D) * 3  # last frame of chunk 1 (14..27)
        out3, _ = st(x3, ln)
        assert not torch.allclose(base[:, :, 14], out3[:, :, 14], atol=1e-5)
        # Attention reaches back 5 chunks (frames 14..97 can see chunk 1); the layer's causal depthwise conv
        # (kernel 31) then carries it up to 30 frames further. Beyond that, nothing: 98+30 = 128.
        assert not torch.allclose(base[:, :, 97], out3[:, :, 97], atol=1e-5)
        assert torch.allclose(base[:, :, 128:], out3[:, :, 128:], atol=1e-5)


def test_stack_does_not_rescale_the_input_stream():
    enc = _tiny_encoder(3)
    st = ScriptConformerStack(enc, n_layers=1, att_context_size=[70, 13])
    assert st.enc.xscale is None and st.enc.pos_enc.xscale is None
    assert enc.xscale is not None  # the original encoder is untouched


def test_stack_trains_on_script_loss_and_leaves_the_encoder_below_to_ctc(sp):
    """Hooked into a model: SCRIPT gradient reaches the stack and proj, never the layers underneath."""
    torch.manual_seed(0)
    d = 32
    m = _model(sp, d)
    enc_below = nn.Linear(d, d)
    m.script_stack = ScriptConformerStack(_tiny_encoder(2, d), n_layers=1, att_context_size=[70, 13])
    m.script_grad_to_encoder = False
    adapter, proj = _Adapter(), nn.Linear(d, 3)
    adapter.register_forward_hook(m._capture_frames)
    x = torch.randn(2, 28, d)
    frames = enc_below(x).transpose(1, 2)
    out, _ = adapter(frames, torch.tensor([28, 28]))
    proj(out.transpose(1, 2)).pow(2).mean().backward()
    assert enc_below.weight.grad is None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.script_stack.parameters())
    assert proj.weight.grad is not None
    # CTC reads the frames BELOW the stack, with their graph intact
    assert torch.equal(m._cap_enc.detach(), frames.detach())
    m._ctc_logits(m._cap_enc).pow(2).mean().backward()
    assert enc_below.weight.grad is not None and enc_below.weight.grad.abs().sum() > 0


def test_skip_flag_returns_the_unstacked_frames(sp):
    d = 32
    m = _model(sp, d)
    m.script_stack = ScriptConformerStack(_tiny_encoder(2, d), n_layers=1, att_context_size=[70, 13])
    m._skip_script_stack = True
    adapter = _Adapter()
    adapter.register_forward_hook(m._capture_frames)
    frames = torch.randn(1, d, 14)
    out, _ = adapter(frames, torch.tensor([14]))
    assert torch.equal(out, frames)


import copy  # noqa: E402


def test_trunk_plus_branch_reproduces_the_original_encoder_exactly():
    """Splitting the encoder at layer N-k and running the tail as a branch must change NOTHING for CTC."""
    enc = _tiny_encoder(4)
    x = torch.randn(2, 16, 80)
    ln = torch.tensor([80, 80])
    with torch.no_grad():
        full, full_len = enc(audio_signal=x, length=ln)
        trunk = copy.deepcopy(enc)
        trunk.layers = nn.ModuleList(list(trunk.layers)[:2])
        trunk.layer_drop_probs = trunk.layer_drop_probs[:2]
        h, h_len = trunk(audio_signal=x, length=ln)
        branch = ScriptConformerStack(enc, n_layers=2, att_context_size=[70, 1]).eval()
        out, out_len = branch(h, h_len)
    assert torch.allclose(full, out, atol=1e-4), (full - out).abs().max()
    assert torch.equal(full_len, out_len)


def test_extra_init_keys_routes_the_old_tail_into_both_branches():
    obj = JointCTCScriptModel.__new__(JointCTCScriptModel)
    obj._enc_total_layers, obj._ctc_branch_layers, obj._script_stack_layers = 6, 2, 3
    src = {f"perception.encoder.layers.{i}.w": torch.tensor(float(i)) for i in range(6)}
    src["perception.encoder.pos_enc.pe"] = torch.zeros(1)
    src["llm.x"] = torch.zeros(1)
    got = obj.extra_init_keys(src)
    assert got["ctc_branch.enc.layers.0.w"] == 4 and got["ctc_branch.enc.layers.1.w"] == 5
    assert [float(got[f"script_stack.enc.layers.{j}.w"]) for j in range(3)] == [3.0, 4.0, 5.0]
    assert len(got) == 5  # nothing for the trunk, pos_enc or the LLM


def test_shared_trunk_gets_both_gradients_when_script_is_not_detached(sp):
    torch.manual_seed(0)
    d = 32
    m = _model(sp, d)
    m.ctc_branch = ScriptConformerStack(_tiny_encoder(2, d), n_layers=1, att_context_size=[70, 1])
    m.script_stack = ScriptConformerStack(_tiny_encoder(2, d), n_layers=1, att_context_size=[70, 13])
    m.script_grad_to_encoder = True
    trunk = nn.Linear(d, d)
    adapter, proj = _Adapter(), nn.Linear(d, 3)
    adapter.register_forward_hook(m._capture_frames)
    frames = trunk(torch.randn(2, 28, d)).transpose(1, 2)
    out, _ = adapter(frames, torch.tensor([28, 28]))

    proj(out.transpose(1, 2)).pow(2).mean().backward(retain_graph=True)
    script_only = trunk.weight.grad.clone()
    assert script_only.abs().sum() > 0  # SCRIPT trains the trunk...
    assert any(p.grad is not None for p in m.script_stack.parameters())
    assert all(p.grad is None for p in m.ctc_branch.parameters())  # ...but never the CTC branch
    trunk.weight.grad = None
    m._ctc_logits(m._cap_enc).pow(2).mean().backward()
    assert trunk.weight.grad is not None and trunk.weight.grad.abs().sum() > 0  # CTC trains the trunk too
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.ctc_branch.parameters())
