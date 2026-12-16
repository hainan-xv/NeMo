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
"""StreamingSTTModel validation WER from an autoregressive decode (``val_wer_decode``)."""
from collections import defaultdict
from types import SimpleNamespace

import torch

from nemo.collections.speechlm2.models.streaming_stt_model import StreamingSTTModel


class _Fake:
    """Just enough of the model for the two WER helpers, which are called unbound."""

    def __init__(self, texts, **cfg):
        self.core_cfg = SimpleNamespace(
            val_wer_decode=True,
            val_decode_chunk_size=None,
            val_max_new_tokens_per_chunk=24,
            val_state_machine=False,
            **cfg,
        )
        self.dataset = SimpleNamespace(cfg=SimpleNamespace(system_prompt="PROMPT"))
        self.device = torch.device("cpu")
        self._texts = texts
        self.calls, self.logged = [], {}
        self._partial_wer_refs, self._partial_wer_hyps = defaultdict(list), defaultdict(list)
        self._decode_system_prompt = lambda: StreamingSTTModel._decode_system_prompt(self)
        self._decode_val_batch = lambda b, n: StreamingSTTModel._decode_val_batch(self, b, n)
        self._trainer = SimpleNamespace(global_step=0)
        self.trainer = self._trainer
        self.set_enc = []
        self._set_encoder_att_context = lambda c, **kw: self.set_enc.append(c)

    def eval(self):
        pass

    def named_modules(self):
        return []

    def generate(self, audios, audio_lens, **kw):
        self.calls.append(kw)
        return SimpleNamespace(texts=self._texts)

    def log(self, name, value, **kw):
        self.logged[name] = float(value)


def _batch(texts, chunk=14):
    return SimpleNamespace(
        audios=torch.zeros(len(texts), 16000),
        audio_lens=torch.tensor([16000] * len(texts)),
        text=texts,
        chunk_size=chunk,
    )


def test_decode_uses_the_batch_chunk_prompt_and_greedy_decoding():
    m = _Fake(["hello world"])
    StreamingSTTModel._decode_val_batch(m, _batch(["hello world"], chunk=14), "val")
    kw = m.calls[0]
    assert kw["chunk_size_override"] == 14 and kw["system_prompt"] == "PROMPT"
    assert kw["use_state_machine_inference"] is False and kw["generation_config"].do_sample is False
    assert m._partial_wer_refs["val"] == ["hello world"] and m._partial_wer_hyps["val"] == ["hello world"]


def test_explicit_decode_chunk_overrides_the_batch_chunk():
    m = _Fake(["a"])
    m.core_cfg.val_decode_chunk_size = 28
    StreamingSTTModel._decode_val_batch(m, _batch(["a"], chunk=14), "val")
    assert m.calls[0]["chunk_size_override"] == 28


def test_epoch_end_logs_corpus_wer_and_ignores_whitespace_and_case_in_the_normalised_one():
    m = _Fake([])
    # 6 ref words, 1 substitution -> 1/6; the double space in the reference must not count
    m._partial_wer_refs["val"] = ["At conception,  members deeply researched martial"]
    m._partial_wer_hyps["val"] = ["at conception, members deeply researched marshal"]
    StreamingSTTModel._log_decoded_val_wer(m)
    assert abs(m.logged["val_wer"] - 1 / 6) < 1e-6
    assert "val_wer_verbatim" in m.logged
    assert not m._partial_wer_refs  # cleared for the next epoch


def test_off_by_default_logs_nothing():
    m = _Fake([])
    m.core_cfg.val_wer_decode = False
    m._partial_wer_refs["val"] = ["x"]
    StreamingSTTModel._log_decoded_val_wer(m)
    assert m.logged == {}


def test_eval_step_is_decode_only_when_val_wer_decode_is_on():
    """No teacher-forced forward, no loss, no accuracy: validation is the decode and nothing else."""
    m = _Fake(["hi there"])
    m.forward = lambda *a, **k: (_ for _ in ()).throw(AssertionError("teacher-forced forward must not run"))
    m._build_input_embeds = m.forward
    StreamingSTTModel._eval_step(m, _batch(["hi there"]), "val", 0)
    assert m._partial_wer_hyps["val"] == ["hi there"] and m.logged == {}


def _train_fake(step, every=500, texts=("hello world", "good day")):
    m = _Fake(list(texts), train_wer_every_n_steps=every, train_wer_max_utts=4)
    m._trainer.global_step = step
    m.log = lambda name, value, **kw: m.logged.__setitem__(name, float(value))
    return m


def test_training_batch_wer_logs_on_the_cadence_and_only_there():
    on = _train_fake(500)
    StreamingSTTModel._maybe_log_training_wer(on, _batch(["hello world", "good day"], chunk=28))
    assert on.logged == {"training_batch_wer": 0.0}
    assert on.calls[0]["chunk_size_override"] == 28 and on.set_enc == [28]  # look-ahead restored for the next step
    for step in (0, 499, 501):
        off = _train_fake(step)
        StreamingSTTModel._maybe_log_training_wer(off, _batch(["hello world", "good day"]))
        assert off.logged == {} and off.calls == []
    disabled = _train_fake(500, every=0)
    StreamingSTTModel._maybe_log_training_wer(disabled, _batch(["x"]))
    assert disabled.calls == []


def test_training_batch_wer_failure_never_kills_the_run():
    m = _train_fake(500)
    m.generate = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    StreamingSTTModel._maybe_log_training_wer(m, _batch(["a b"]))  # must not raise
    assert m.logged == {}
