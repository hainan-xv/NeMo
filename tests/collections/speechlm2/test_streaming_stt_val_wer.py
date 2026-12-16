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
