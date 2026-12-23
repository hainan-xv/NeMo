# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
"""The real ``XAttnSTTModel._training_step_inner`` / ``generate`` on a tiny LLM, with only the encoder, tokenizer and
trainer stubbed. Everything that turns a packed SCRIPT batch into loss and a transcript is the production code."""
import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from nemo.collections.speechlm2.data.script_dataset import ScriptBatch
from nemo.collections.speechlm2.models.xattn_stt_model import XAttnSTTModel
from nemo.collections.speechlm2.parts.script import (
    ChunkSpec,
    build_packed_chunk_example,
    collate_packed_chunk_examples,
)
from nemo.collections.speechlm2.parts.xattn_stream import (
    CrossAttnAdapters,
    build_text_example,
    collate_text_and_frames,
    extract_text_examples,
    freeze_except_adapters,
    pad_frames,
    xattn_greedy_decode,
    xattn_logits,
)

VS, VE, EOT, PAD = 99, 98, 101, 0
H, NH = 32, 4
FRAME_RATE = 4  # fake "samples per encoder frame"


class _FakePerception(nn.Module):
    """waveform (B, S) -> (B, S // FRAME_RATE, H) through ONE trainable linear, so gradient reaching it is checkable."""

    def __init__(self):
        super().__init__()
        self.preprocessor, self.encoder = nn.Identity(), nn.Identity()
        self.proj = nn.Linear(1, H)

    def forward(self, input_signal, input_signal_length):
        B, S = input_signal.shape
        T = S // FRAME_RATE
        x = input_signal[:, : T * FRAME_RATE].reshape(B, T, FRAME_RATE).mean(-1, keepdim=True)
        return self.proj(x), input_signal_length // FRAME_RATE


class _Tok:
    def __init__(self):
        self.seen = []

    def text_to_ids(self, text):
        self.seen.append(text)
        return [(ord(c) % 20) + 3 for c in text]

    def ids_to_text(self, ids):
        return " ".join(str(i) for i in ids)


class _Model(XAttnSTTModel):
    text_pad_id = PAD  # a property on the real model; fixed here


def _tiny_llm():
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=H,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    return Qwen3ForCausalLM(cfg).eval().float()


def _model(zero_init="out"):
    m = _Model.__new__(_Model)
    nn.Module.__init__(m)
    m.llm = _tiny_llm()
    m.embed_tokens = m.llm.get_input_embeddings()  # the real model moves the table out of self.llm
    m.perception = _FakePerception()
    m.xattn = CrossAttnAdapters(m.llm.model.layers, (1, 3), H, NH, zero_init=zero_init)
    g = torch.Generator().manual_seed(1)
    for p in m.xattn.parameters():
        p.data = torch.randn(p.shape, generator=g) * 0.3
    freeze_except_adapters(m.llm, m.xattn)
    for p in m.embed_tokens.parameters():
        p.requires_grad_(False)
    m.tokenizer = _Tok()
    m._vision_start_id, m._vision_end_id, m._eot_id = VS, VE, EOT
    m._trainer = None
    m._select_vocab_for_chunk = lambda cs: None
    m._set_encoder_att_context = lambda *a, **k: None
    m._last_chunk_size = None
    m.log_dict = lambda *a, **k: None
    m.encode_frames = lambda audios, lens, cs: [
        m.perception(audios[i : i + 1, : int(lens[i])], lens[i : i + 1])[0][0] for i in range(audios.shape[0])
    ]
    m._chunk_size_repr = 3
    m._xattn_replay = None
    m._is_word_start = lambda t: t % 2 == 0  # stand-in for the tokenizer's "starts with a space" test
    m._get_word_start_insert_id = lambda: 77
    m.core_cfg = SimpleNamespace(
        force_word_start=False,
        prompt_control=False,
        val_num_delay_frames=3,
        val_capitalization=True,
        val_punctuation=True,
        prompt_include_chunk_size=False,
    )
    return m


def _batch(utts, chunk=3):
    """utts: list of (instruction, chunk_targets, n_frames). Frames per chunk follow ``chunk``."""
    packed, audios, lens = [], [], []
    for instr, targets, n_frames in utts:
        per = [min(chunk, n_frames - k * chunk) for k in range(len(targets))]
        assert sum(per) == n_frames, "targets must cover every chunk of the utterance"
        packed.append(
            build_packed_chunk_example(
                instr, [ChunkSpec(audio_len=n, target_ids=list(t)) for n, t in zip(per, targets)], VS, VE, EOT
            )
        )
        audios.append(torch.randn(n_frames * FRAME_RATE, generator=torch.Generator().manual_seed(len(audios) + 3)))
        lens.append(n_frames * FRAME_RATE)
    pb = collate_packed_chunk_examples(packed, pad_id=PAD)
    S = max(lens)
    wav = torch.zeros(len(utts), S)
    for i, a in enumerate(audios):
        wav[i, : a.numel()] = a
    return ScriptBatch(
        audios=wav,
        audio_lens=torch.tensor(lens),
        input_tokens=pb.input_ids,
        position_ids=pb.position_ids,
        order_ids=pb.order_ids,
        seg_ids=pb.seg_ids,
        prefix_len=pb.prefix_len,
        target_tokens=pb.target_ids,
        is_audio=pb.is_audio,
        valid=pb.valid,
        chunk_size=chunk,
        first_chunk_size=chunk,
    )


UTTS = [([5, 6, 7], [[20, 21], [], [30]], 8), ([9, 8], [[50], [51, 52]], 5)]


def test_training_step_loss_equals_the_explicit_text_loss_and_trains_only_adapters_and_encoder():
    m = _model()
    b = _batch([([5, 6, 7], [[20, 21], [], [30]], 8), ([9, 8], [[50], [51, 52]], 5)])
    out = m._training_step_inner(b, 0)
    # independent reference: build each text sequence by hand, run the core forward one utterance at a time
    ref_losses, n = [], 0
    with torch.no_grad():
        for i, (instr, targets, n_frames) in enumerate(UTTS):
            ex = build_text_example(instr, targets, VS, EOT)
            fc = torch.arange(n_frames) // 3
            audio, _ = m.perception(b.audios[i : i + 1, : n_frames * FRAME_RATE], b.audio_lens[i : i + 1])
            xb = collate_text_and_frames([ex], [fc], pad_id=PAD)
            lg = xattn_logits(m.llm, m.xattn, xb, audio, embed=m.embed_tokens)[0]
            ref_losses.append(F.cross_entropy(lg, ex.labels, ignore_index=-100, reduction="sum"))
            n += int((ex.labels != -100).sum())
    torch.testing.assert_close(out["loss"].detach(), sum(ref_losses) / n, atol=1e-5, rtol=1e-5)

    out["loss"].backward()
    assert all(p.grad is not None and p.grad.abs().max() > 0 for p in m.perception.proj.parameters())
    assert all(p.grad is not None and p.grad.abs().max() > 0 for p in m.xattn.parameters() if p.dim() > 1)
    assert all(p.grad is None for p in m.llm.parameters() if all(p is not q for q in m.xattn.parameters()))
    assert m.embed_tokens.weight.grad is None


def test_the_real_encoder_output_really_reaches_the_loss():
    m = _model()
    b = _batch(UTTS)
    base = m._training_step_inner(b, 0)["loss"].item()
    b2 = copy.copy(b)
    b2.audios = torch.randn_like(b.audios)
    assert abs(m._training_step_inner(b2, 0)["loss"].item() - base) > 1e-4


def test_generate_matches_the_core_decode_and_detokenises():
    m = _model()
    b = _batch(UTTS)
    with torch.no_grad():
        got = m.generate(b.audios, b.audio_lens, system_prompt="ab", max_new_tokens=4, chunk_size_override=3)
        frames = m.encode_frames(b.audios, b.audio_lens, 3)
        ids = xattn_greedy_decode(
            m.llm, m.xattn, [m.tokenizer.text_to_ids("ab\n")] * 2, frames, 3, VS, EOT, PAD, 4, embed=m.embed_tokens
        )
    assert got == [m.tokenizer.ids_to_text(x) if x else "" for x in ids]
    assert any(got)


def test_generate_refuses_options_it_cannot_honour():
    m = _model()
    b = _batch(UTTS)
    with pytest.raises(ValueError, match="does not support"):
        m.generate(b.audios, b.audio_lens, history_text="hello")
    from transformers import GenerationConfig

    with pytest.raises(ValueError, match="greedily"):
        m.generate(b.audios, b.audio_lens, generation_config=GenerationConfig(do_sample=True))


def _grads(m):
    return {n: p.grad.clone() for n, p in m.xattn.named_parameters() if p.grad is not None}


class _CheckpointedThroughHooks(nn.Module):
    """Recompute the wrapped decoder layer INCLUDING its forward hooks in backward -- how older transformers versions
    checkpoint a layer (``checkpoint(layer.__call__, ...)``). Which behaviour the installed version has varies, so the
    hazard is reproduced explicitly instead of left to whatever version runs the test."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.attention_type = getattr(inner, "attention_type", "full_attention")

    def forward(self, *args, **kwargs):
        from torch.utils.checkpoint import checkpoint

        return checkpoint(self.inner, *args, use_reentrant=False, **kwargs)


def test_activation_checkpointing_replay_needs_and_gets_the_published_audio():
    """With checkpointing the layer forward (and the adapter hooks in it) can run AGAIN inside backward(). The training
    step publishes its audio only around the forward, so backward() must re-publish it -- which is what the real
    ``backward`` override does through ``_xattn_replay_ctx``."""
    b = _batch(UTTS)
    plain = _model()
    plain.train()
    plain._training_step_inner(b, 0)["loss"].backward()
    ref = _grads(plain)

    def wrapped():
        m = _model()
        m.llm.model.layers = nn.ModuleList([_CheckpointedThroughHooks(lyr) for lyr in m.llm.model.layers])
        m.llm.train()
        return m

    m = wrapped()  # the hazard is real: without the replay context the recomputed hook finds no audio
    loss = m._training_step_inner(b, 0)["loss"]
    with pytest.raises(RuntimeError, match="without audio"):
        loss.backward()

    m = wrapped()
    loss = m._training_step_inner(b, 0)["loss"]
    with m._xattn_replay_ctx():
        loss.backward()
    assert m._xattn_replay is None  # cleared: a stale batch must never leak into the next step
    got = _grads(m)
    assert got.keys() == ref.keys()
    for k in ref:
        torch.testing.assert_close(got[k], ref[k], atol=1e-5, rtol=1e-4)


def test_huggingface_gradient_checkpointing_gives_the_same_gradients():
    b = _batch(UTTS)
    plain = _model()
    plain.train()
    plain._training_step_inner(b, 0)["loss"].backward()
    m = _model()
    m.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.llm.train()
    loss = m._training_step_inner(b, 0)["loss"]
    with m._xattn_replay_ctx():
        loss.backward()
    ref, got = _grads(plain), _grads(m)
    assert got.keys() == ref.keys()
    for k in ref:
        torch.testing.assert_close(got[k], ref[k], atol=1e-5, rtol=1e-4)


def test_prompt_control_is_rendered_into_the_decode_instruction_exactly_as_in_training():
    from nemo.collections.speechlm2.parts.script_prompt import ScriptControls, render_control_prompt

    m = _model()
    m.core_cfg.prompt_control = True
    b = _batch(UTTS)
    m.generate(b.audios, b.audio_lens, system_prompt="Transcribe.", max_new_tokens=1, chunk_size_override=3)
    expect = render_control_prompt(
        "Transcribe.", ScriptControls(chunk_size=3, num_delay_frames=3, capitalization=True, punctuation=True), False
    )
    assert m.tokenizer.seen == [expect + "\n"] * 2
    with pytest.raises(ValueError, match="never learned"):
        m2 = _model()
        m2.generate(b.audios, b.audio_lens, num_delay_frames=2)


# ---------------------------------------------------------------------------------------------------------------
# constructor: the parent __init__ (weights, tokenizer, perception) is stubbed; XAttnSTTModel's own logic is real
# ---------------------------------------------------------------------------------------------------------------
def _fake_parent_init(attn_backend="dense", **core):
    def init(self, cfg, **kw):
        nn.Module.__init__(self)
        self.llm = _tiny_llm()
        self.embed_tokens = self.llm.get_input_embeddings()
        self.perception = _FakePerception()
        self.core_cfg = SimpleNamespace(attn_backend=attn_backend)
        self._loss_type = core.get("loss_type", "forced")
        self._audio_history_chunks = core.get("audio_history_chunks", 0)
        self._audio_window_frames = core.get("audio_window_frames", 0)
        self._read_id = self._write_id = None

    return init


def _build(monkeypatch, cfg, **core):
    from nemo.collections.speechlm2.models.script_model import ScriptSTTModel

    monkeypatch.setattr(ScriptSTTModel, "__init__", _fake_parent_init(**core))
    return _Model(cfg)


def test_constructor_installs_adapters_and_freezes_everything_else(monkeypatch):
    m = _build(monkeypatch, {"xattn": {"every": 2, "heads": 4, "num_rel": 5}})
    assert m.xattn.layer_ids == [1, 3]  # after layers 1 and 3 of 4: the last layer is always included
    assert sum(p.numel() for p in m.xattn.parameters()) > 0
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith(("xattn.", "perception.")) for n in trainable), trainable
    assert not m.embed_tokens.weight.requires_grad and not any(p.requires_grad for p in m.llm.parameters())
    assert all(a.rel_bias.shape == (4, 6) for a in m.xattn.adapters.values())
    # and it is a no-op at init: the text stream is the pretrained LLM
    ids = torch.tensor([[5, 6, 7, VS, 20]])
    ref = _tiny_llm()(input_ids=ids).logits  # same seed -> the pristine weights, no adapters
    ex = build_text_example([5, 6, 7], [[20]], VS, EOT)
    xb = collate_text_and_frames([ex], [torch.tensor([0, 0])], pad_id=PAD)
    got = xattn_logits(m.llm, m.xattn, xb, torch.randn(1, 2, H), embed=m.embed_tokens)[:, :5]
    torch.testing.assert_close(got, ref, atol=0, rtol=0)


@pytest.mark.parametrize(
    "cfg,core,msg",
    [
        ({}, {}, "requires a `model.xattn` block"),
        ({"xattn": {}, "twod_layout": True}, {}, "does not support twod_layout"),
        ({"xattn": {}, "dual_vocab": True}, {}, "does not support dual_vocab"),
        ({"xattn": {}, "audio_bypass_local": True}, {}, "does not support audio_bypass_local"),
        ({"xattn": {"layers": [9]}}, {}, "must be within"),
        ({"xattn": {"heads": 5}}, {}, "not divisible"),
        ({"xattn": {}}, {"attn_backend": "flex"}, "attn_backend=dense"),
        ({"xattn": {}}, {"audio_history_chunks": 2}, "audio_history_chunks=0"),
        ({"xattn": {}}, {"loss_type": "banded"}, "loss_type=forced"),
    ],
)
def test_constructor_refuses_configurations_it_cannot_honour(monkeypatch, cfg, core, msg):
    with pytest.raises(ValueError, match=msg):
        _build(monkeypatch, cfg, **core)


def test_xattn_lr_mult_puts_only_the_adapters_in_the_faster_group():
    from omegaconf import OmegaConf

    from nemo.collections.speechlm2.parts.optim_setup import configure_optimizers

    m = _model()
    m.cfg = OmegaConf.create({"optimizer": {"_target_": "torch.optim.AdamW", "lr": 1e-4}, "xattn_lr_mult": 10})
    opt = configure_optimizers(m)["optimizer"]
    lrs = [g["lr"] for g in opt.param_groups]
    assert lrs == [pytest.approx(1e-4), pytest.approx(1e-3)]
    names = {id(p): n for n, p in m.named_parameters()}
    assert all(names[id(p)].startswith("xattn.") for p in opt.param_groups[1]["params"])
    assert not any(names[id(p)].startswith("xattn.") for p in opt.param_groups[0]["params"])
    assert any(names[id(p)].startswith("perception.") for p in opt.param_groups[0]["params"])
    m.cfg.lora_lr_mult = 4  # two LR groups at once would silently drop one of them
    with pytest.raises(ValueError, match="only one"):
        configure_optimizers(m)


class _EmbPerception(nn.Module):
    """The toy 'audio' is a constant waveform value per chunk (the word id); a trainable table maps it to a frame."""

    def __init__(self):
        super().__init__()
        self.preprocessor, self.encoder = nn.Identity(), nn.Identity()
        self.emb = nn.Embedding(40, H)

    def forward(self, input_signal, input_signal_length):
        B, S = input_signal.shape
        T = S // FRAME_RATE
        x = input_signal[:, : T * FRAME_RATE].reshape(B, T, FRAME_RATE).mean(-1).round().long().clamp(0, 39)
        return self.emb(x), input_signal_length // FRAME_RATE


def _word_utt(rng, n_chunks=3):
    words = [rng.randint(10, 25) for _ in range(n_chunks)]
    b = _batch([([5, 6, 7], [[w] for w in words], n_chunks * 3)])
    wav = torch.cat([torch.full((3 * FRAME_RATE,), float(w)) for w in words])[None]
    b.audios, b.audio_lens = wav, torch.tensor([wav.shape[1]])
    return b, words


def test_end_to_end_the_real_training_step_teaches_what_the_real_streaming_decode_reads():
    """Train through ``_training_step_inner`` (chunk-aligned text, adapters, trainable 'encoder'), then transcribe
    held-out utterances with ``generate`` (cached, chunk-synchronous). The two paths share no code beyond the model, so
    this fails if training and streaming decode ever disagree about what a chunk may read."""
    import random

    m = _model()
    m.perception = _EmbPerception()
    m.llm.lm_head.weight.data *= 10  # a random frozen head has tiny logits; a trained one does not
    for a in m.xattn.adapters.values():  # the real init: zero output projection, small random q/k/v
        for n, p in a.named_parameters():
            if n == "o_proj.weight":
                nn.init.zeros_(p)
            elif p.dim() > 1:
                nn.init.normal_(p, std=0.1)
            else:
                nn.init.zeros_(p)
    m.encode_frames = lambda au, le, cs: [
        m.perception(au[i : i + 1, : int(le[i])], le[i : i + 1])[0][0] for i in range(au.shape[0])
    ]
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    rng = random.Random(0)
    losses = []
    for _ in range(600):
        b, _w = _word_utt(rng)
        loss = m._training_step_inner(b, 0)["loss"]
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert sum(losses[-20:]) / 20 < 0.5 * sum(losses[:20]) / 20
    exact = 0
    for _ in range(40):
        b, words = _word_utt(rng)
        hyp = m.generate(b.audios, b.audio_lens, system_prompt="ab", max_new_tokens=3, chunk_size_override=3)[0]
        exact += hyp == " ".join(map(str, words))
    assert exact >= 30, f"only {exact}/40 held-out utterances transcribed exactly"


# ---------------------------------------------------------------------------------------------------------------
# encoder_full_context
# ---------------------------------------------------------------------------------------------------------------
class _Enc(nn.Module):
    def __init__(self):
        super().__init__()
        self.att_context_size = [84, 13]
        self.att_chunk_offset = 0
        self.att_context_style = "chunked_limited"


def _ctx_model(monkeypatch, enc_full):
    m = _build(monkeypatch, {"xattn": {"every": 2, "heads": 4, "encoder_full_context": enc_full}})
    m.perception.encoder = _Enc()
    m.core_cfg.att_context_size = [84, 1]
    m.core_cfg.encoder_chunk_size = None
    m.core_cfg.att_context_exact = False
    return m


def test_full_context_flag_widens_the_encoder_on_every_call_path(monkeypatch):
    m = _ctx_model(monkeypatch, True)
    assert m._enc_full is True
    for call in (
        lambda: m._set_encoder_att_context(14),  # encode_frames / generate / the training-WER restore
        lambda: m._set_encoder_att_context(14, first_chunk_size=14, full_context=False),  # the training step's call
    ):
        m.perception.encoder.att_context_size = [84, 13]
        call()
        assert m.perception.encoder.att_context_size == [-1, -1]


def test_streaming_is_unchanged_when_the_flag_is_off(monkeypatch):
    m = _ctx_model(monkeypatch, False)
    assert m._enc_full is False
    m._set_encoder_att_context(14)
    assert m.perception.encoder.att_context_size == [84, 13]  # left=84, right=chunk-1: the streaming window


def _real_encoder(style="chunked_limited", ctx=(84, 13)):
    from nemo.collections.asr.modules.conformer_encoder import ConformerEncoder

    torch.manual_seed(0)
    return ConformerEncoder(
        feat_in=16,
        n_layers=1,
        d_model=32,
        feat_out=-1,
        subsampling_factor=1,
        subsampling="striding",
        n_heads=4,
        ff_expansion_factor=2,
        conv_kernel_size=5,
        self_attention_model="rel_pos",
        att_context_size=list(ctx),
        att_context_style=style,
        dropout=0.0,
        dropout_pre_encoder=0.0,
        dropout_emb=0.0,
        dropout_att=0.0,
    ).eval()


def _enc_out(enc, x):
    with torch.no_grad():
        return enc(audio_signal=x, length=torch.tensor([x.shape[-1]]))[0]


def test_encoder_window_is_a_bounded_sliding_window_independent_of_utterance_length(monkeypatch):
    m = _build(monkeypatch, {"xattn": {"every": 2, "heads": 4, "encoder_window": [5, 5]}})
    m.perception.encoder = _real_encoder()  # the REAL streaming-style encoder, then switched by the model
    m.core_cfg.att_context_size, m.core_cfg.encoder_chunk_size, m.core_cfg.att_context_exact = [84, 1], None, False
    T = 60
    x = torch.randn(1, 16, T, generator=torch.Generator().manual_seed(2))
    streaming = _enc_out(m.perception.encoder, x)  # chunked_limited [84, 13]
    m._set_encoder_att_context(14)
    enc = m.perception.encoder
    assert enc.att_context_style == "regular" and enc.att_context_size == [5, 5]
    out = _enc_out(enc, x)
    assert (out - streaming).abs().max() > 1e-4  # the switch really changes the computation
    # a perturbation at frame 30 reaches only |t - 30| <= 7 (attention +-5, plus the conv kernel's +-2)
    x2 = x.clone()
    x2[:, :, 30] += 5.0
    moved = ((_enc_out(enc, x2) - out).abs().amax(dim=(0, 1)) > 1e-6).nonzero().flatten().tolist()
    assert moved == list(range(23, 38)), moved
    # length independence: appending audio leaves every frame whose window it does not touch EXACTLY unchanged
    longer = _enc_out(enc, torch.cat([x, torch.randn(1, 16, 40)], -1))
    assert (longer[:, :, :45] - out[:, :, :45]).abs().max() == 0.0


def test_encoder_window_and_full_context_are_mutually_exclusive_and_validated(monkeypatch):
    with pytest.raises(ValueError, match="only one"):
        _build(
            monkeypatch, {"xattn": {"every": 2, "heads": 4, "encoder_window": [5, 5], "encoder_full_context": True}}
        )
    with pytest.raises(ValueError, match="non-negative"):
        _build(monkeypatch, {"xattn": {"every": 2, "heads": 4, "encoder_window": [-1, -1]}})


def _eval_driver_kwargs(**over):
    """What scripts/script_leaderboard_eval.py hands to generate(), built by the driver's own function."""
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[3] / "scripts" / "script_leaderboard_eval.py"
    spec = importlib.util.spec_from_file_location("script_leaderboard_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = SimpleNamespace(
        system_prompt="Transcribe.",
        max_new_tokens=4,
        chunk_size=3,
        force_word_start=True,
        max_history_tokens=0,
        rolling_history_tokens=0,
        emit_chunk_ids=True,
        emission_penalty_lambda=0.0,
        emission_penalty=None,
        state_machine=False,
        streaming_encode=False,
        num_delay_frames=None,
        capitalization=None,
        punctuation=None,
    )
    for k, v in over.items():
        setattr(args, k, v)
    return mod.build_gen_kwargs(args)


def test_generate_accepts_exactly_what_the_leaderboard_driver_passes():
    m = _model()
    b = _batch(UTTS)
    kw = _eval_driver_kwargs()
    assert {"force_word_start", "return_chunk_ids", "generation_config"} <= set(kw)
    with torch.no_grad():
        texts, per_chunk = m.generate(audios=b.audios, audio_lens=b.audio_lens, **kw)
    assert len(texts) == 2 and len(per_chunk) == 2
    for text, groups in zip(texts, per_chunk):
        assert " ".join(t for _, t in groups if t) == text  # chunk texts re-assemble the transcript
        assert [k for k, _ in groups] == sorted({k for k, _ in groups})
    # without --emit_chunk_ids the driver expects a bare list
    plain = m.generate(audios=b.audios, audio_lens=b.audio_lens, **_eval_driver_kwargs(emit_chunk_ids=False))
    assert isinstance(plain, list) and plain == texts


def test_force_word_start_inserts_a_space_token_only_where_a_chunk_starts_mid_word():
    m = _model()
    # make the decode deterministic and chunk-rich: stub the core decode with known tokens/chunks
    import nemo.collections.speechlm2.models.xattn_stt_model as mod

    real = mod.xattn_greedy_decode
    mod.xattn_greedy_decode = lambda *a, **k: ([[2, 4, 5, 6, 3]], [[0, 0, 1, 2, 2]])
    try:
        b = _batch([UTTS[0]])
        base = m.generate(b.audios, b.audio_lens, force_word_start=False, return_chunk_ids=True)
        fixed = m.generate(b.audios, b.audio_lens, force_word_start=True, return_chunk_ids=True)
    finally:
        mod.xattn_greedy_decode = real
    assert base[0] == ["2 4 5 6 3"] and base[1][0] == [[0, "2 4"], [1, "5"], [2, "6 3"]]
    # chunk 1 starts with 5 (odd: not a word start) -> 77 is put in front; chunk 2 starts with 6 (even) -> untouched;
    # the very first token never gets one (there is nothing to merge onto)
    assert fixed[0] == ["2 4 77 5 6 3"] and fixed[1][0] == [[0, "2 4"], [1, "77 5"], [2, "6 3"]]


def test_greedy_decode_chunk_ids_are_consistent_with_the_tokens():
    m = _model()
    b = _batch(UTTS)
    frames = m.encode_frames(b.audios, b.audio_lens, 3)
    with torch.no_grad():
        toks, chunks = xattn_greedy_decode(
            m.llm, m.xattn, [[5, 6]] * 2, frames, 3, VS, EOT, PAD, 4, embed=m.embed_tokens, return_chunk_ids=True
        )
        plain = xattn_greedy_decode(m.llm, m.xattn, [[5, 6]] * 2, frames, 3, VS, EOT, PAD, 4, embed=m.embed_tokens)
    assert toks == plain
    for t, c in zip(toks, chunks):
        assert len(t) == len(c) and c == sorted(c)


def _peft_parent_init(**core):
    """Like ``_fake_parent_init`` but with PEFT LoRA on every linear of every layer, as the real parent installs it."""
    from peft import LoraConfig, get_peft_model

    base = _fake_parent_init(**core)

    def init(self, cfg, **kw):
        base(self, cfg, **kw)
        self.llm = get_peft_model(
            self.llm,
            LoraConfig(
                r=4,
                lora_alpha=8,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
        )

    return init


def test_lora_block_keeps_lora_trainable_on_every_layer_and_is_a_noop_at_init(monkeypatch):
    from nemo.collections.speechlm2.models.script_model import ScriptSTTModel

    monkeypatch.setattr(ScriptSTTModel, "__init__", _peft_parent_init())
    m = _Model({"xattn": {"every": 2, "heads": 4}, "lora": {"r": 4}})
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert all(n.startswith(("xattn.", "perception.")) or "lora_" in n for n in names), names
    for layer in range(4):  # LoRA is trainable in EVERY decoder layer, on all seven linears
        got = {n.split(".")[-4] for n in names if f"layers.{layer}." in n and "lora_" in n}
        assert got == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}, (layer, got)
    base = [n for n, p in m.llm.named_parameters() if not p.requires_grad]
    assert base and not any("lora_" in n for n in base)  # the pretrained weights stay frozen
    # LoRA's B matrix is zero at init and the adapters' o_proj is zero, so the text stream is still the pristine LLM
    ids = torch.tensor([[5, 6, 7, VS, 20]])
    ref = _tiny_llm()(input_ids=ids).logits
    ex = build_text_example([5, 6, 7], [[20]], VS, EOT)
    xb = collate_text_and_frames([ex], [torch.tensor([0, 0])], pad_id=PAD)
    got = xattn_logits(m.llm, m.xattn, xb, torch.randn(1, 2, H), embed=m.embed_tokens)[:, :5]
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=0)
    # and the loss reaches the LoRA weights (through the adapters once they are non-zero)
    for p in m.xattn.parameters():
        p.data.normal_(0, 0.3)
    loss = F.cross_entropy(
        xattn_logits(m.llm, m.xattn, xb, torch.randn(1, 2, H), embed=m.embed_tokens)[0, 3:4], torch.tensor([20])
    )
    loss.backward()
    lora_grads = [p.grad for n, p in m.named_parameters() if "lora_B" in n and p.requires_grad]
    assert lora_grads and all(g is not None for g in lora_grads) and any(g.abs().sum() > 0 for g in lora_grads)


def test_lora_block_without_lora_parameters_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="no LoRA parameters"):
        _build(monkeypatch, {"xattn": {"every": 2, "heads": 4}, "lora": {"r": 4}})


# ---------------------------------------------------------------------------------------------------------------
# K-path band loss
# ---------------------------------------------------------------------------------------------------------------
BAND_UTT = ([5, 6, 7], [[20, 22], [24], [26, 28]], 9)  # even ids = word starts in the fixture's toy tokenizer


def _band_model(k, p_late=0.2, p_early=0.05):
    m = _model()
    m._band_paths, m._band_p_late, m._band_p_early = k, p_late, p_early
    return m


def test_band_with_unmoved_paths_is_exactly_the_forced_loss():
    b = _batch([BAND_UTT, UTTS[0]])
    plain = _band_model(1)._training_step_inner(b, 0)["loss"]
    m = _band_model(3, p_late=0.0, p_early=0.0)  # K paths that are all the forced path
    got = m._training_step_inner(b, 0)["loss"]
    torch.testing.assert_close(got, plain, atol=1e-6, rtol=0)
    assert float(m._band_stats["band_moved_frac"]) == 0.0
    assert abs(float(m._band_stats["band_forced_weight"]) - 1 / 3) < 1e-5


def test_band_sampling_follows_the_path_likelihoods():
    """The picked path is drawn with probability proportional to its sequence likelihood (unbiased band gradient)."""
    m = _band_model(2, p_late=1.0, p_early=0.0)  # path 1 is deterministic: every boundary moves its last word later
    b = _batch([BAND_UTT])
    examples, frame_chunks = extract_text_examples(b.input_tokens, b.seg_ids, b.is_audio, b.prefix_len, VE, VS, EOT)
    audio, _ = m.perception(b.audios, b.audio_lens)
    frames = audio[:, : len(frame_chunks[0])]
    nll = []
    from nemo.collections.speechlm2.parts.xattn_stream import example_chunk_targets, perturb_chunk_targets

    instr, tg = example_chunk_targets(examples[0], VS, EOT)
    alt = build_text_example(instr, perturb_chunk_targets(tg, m._is_word_start, 1.0, 0.0), VS, EOT)
    assert alt.chunk_ids.tolist() != examples[0].chunk_ids.tolist()
    with torch.no_grad():
        for ex in (examples[0], alt):
            xb = collate_text_and_frames([ex], frame_chunks, pad_id=PAD)
            lg = xattn_logits(m.llm, m.xattn, xb, frames[:, : xb.frame_chunk.shape[1]], embed=m.embed_tokens)[0]
            nll.append(F.cross_entropy(lg, ex.labels, ignore_index=-100, reduction="sum"))
    w1 = float(torch.softmax(-torch.stack(nll), 0)[1])
    torch.manual_seed(0)
    n, hits = 600, 0
    with torch.no_grad():
        for _ in range(n):
            picked = m._band_choose(examples, frame_chunks, audio)[0]
            hits += int(picked.chunk_ids.tolist() == alt.chunk_ids.tolist())
    assert abs(hits / n - w1) < 4 * (w1 * (1 - w1) / n) ** 0.5 + 0.01, (hits / n, w1)
    assert 0.02 < w1 < 0.98, "the toy is degenerate: the weights say nothing about the sampling"


def test_band_marginal_never_exceeds_the_forced_nll_and_training_still_updates_only_adapters_and_encoder():
    m = _band_model(3)
    torch.manual_seed(1)
    out = m._training_step_inner(_batch([BAND_UTT, UTTS[0]]), 0)
    s = m._band_stats
    assert float(s["band_marginal_nll"]) <= float(s["band_forced_nll"]) + 1e-6  # the marginal includes the forced path
    out["loss"].backward()
    assert all(p.grad is not None for p in m.xattn.parameters() if p.dim() > 1)
    assert all(p.grad is None for p in m.llm.parameters() if all(p is not q for q in m.xattn.parameters()))


def test_band_config_is_validated(monkeypatch):
    with pytest.raises(ValueError, match="band_paths must be >= 1"):
        _build(monkeypatch, {"xattn": {"band_paths": 0}})
    with pytest.raises(ValueError, match="sum to <= 1"):
        _build(monkeypatch, {"xattn": {"band_paths": 2, "band_p_late": 0.8, "band_p_early": 0.4}})
    assert _build(monkeypatch, {"xattn": {"band_paths": 3}})._band_paths == 3


def test_streaming_encode_swaps_in_the_cache_aware_encoder_and_is_refused_for_windowed_encoders(monkeypatch):
    import nemo.collections.speechlm2.models.xattn_stt_model as mod

    m = _model()
    b = _batch(UTTS)
    calls = []
    real = m.encode_frames

    def fake_streaming(model, audios, audio_lens, cs, flush_frames=0):
        calls.append(cs)
        return real(audios, audio_lens, cs)  # same frames, so the decode must be unchanged

    monkeypatch.setattr(mod, "streaming_encode_frames", fake_streaming)
    monkeypatch.setattr(m, "_offline_frame_counts", lambda a, l: [f.shape[0] for f in real(a, l, 3)], raising=False)
    with torch.no_grad():
        plain = m.generate(b.audios, b.audio_lens)
        streamed = m.generate(b.audios, b.audio_lens, streaming_encode=True)
    assert calls and streamed == plain
    m._enc_window = [70, 70]
    with pytest.raises(ValueError, match="chunk-limited"):
        m.generate(b.audios, b.audio_lens, streaming_encode=True)


def test_streaming_frames_are_matched_to_the_one_shot_encoders_frame_count():
    from nemo.collections.speechlm2.parts.xattn_stream import match_frame_counts

    f = [torch.ones(5, 2), torch.ones(9, 2)]
    out = match_frame_counts(f, [6, 7])
    assert [o.shape[0] for o in out] == [6, 7]
    assert out[0][5].abs().sum() == 0 and out[0][:5].eq(1).all()  # the missing trailing frame is a zero frame
    assert out[1].eq(1).all()  # truncated, not altered
