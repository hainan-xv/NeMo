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
"""Gemma 4 under the INTERLEAVED StreamingSTTModel: compact template tokens and the HF cached forward."""
import os

import pytest
import torch

pytest.importorskip("transformers")
try:
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig  # noqa: F401
except ImportError:
    pytest.skip("Gemma 4 needs transformers >= 5.5", allow_module_level=True)

from transformers import AutoModelForCausalLM, AutoTokenizer

from nemo.collections.speechlm2.data.streaming_stt_dataset import (
    AUDIO_TOKEN_IDX,
    _replace_audio_chunks,
    _tokenize_compact_with_assistant_mask,
    apply_chat_template_ids,
    build_compact_turn_markers,
)
from nemo.collections.speechlm2.parts.gemma4 import install_ple_lookup

from .test_gemma4 import PAD, _tiny_text_cfg

GEMMA_TOK = os.environ.get("GEMMA4_TOKENIZER_DIR", "/home/hainanx/Workplace/gemma4_e2b")
AUDIO, EOA, BLANK = "<|audio>", "<|turn>", "<|channel>"


@pytest.fixture(scope="module")
def hf_tok():
    if not os.path.exists(os.path.join(GEMMA_TOK, "tokenizer.json")):
        pytest.skip("Gemma 4 tokenizer not available locally")
    return AutoTokenizer.from_pretrained(GEMMA_TOK)


class _NemoTok:
    def __init__(self, tok):
        self.tokenizer = tok


def test_gemma_special_tokens_are_single_in_vocab_ids(hf_tok):
    vocab = hf_tok.get_vocab()
    for t in (AUDIO, EOA, BLANK):
        assert t in vocab and len(hf_tok.encode(t, add_special_tokens=False)) == 1
        # adjacent copies must not merge: the placeholder match relies on exactly one id per frame
    assert hf_tok.encode(AUDIO * 5, add_special_tokens=False) == [vocab[AUDIO]] * 5
    assert len(hf_tok) == hf_tok.vocab_size or len(vocab) == 262144  # nothing to add => no table resize


def test_system_prefix_without_a_chat_template(hf_tok):
    assert getattr(hf_tok, "chat_template", None) is None
    ids = apply_chat_template_ids(hf_tok, [{"role": "system", "content": "Transcribe."}], enable_thinking=False)
    assert ids[0] == hf_tok.bos_token_id
    text = hf_tok.decode(ids[1:])
    assert text.startswith("<|turn>system\nTranscribe.<turn|>")


def test_compact_markers_and_assistant_mask(hf_tok):
    uh, eoa, footer = build_compact_turn_markers(hf_tok, EOA)
    assert uh == [] and eoa == [hf_tok.convert_tokens_to_ids(EOA)] and footer == [hf_tok.eos_token_id]
    eoa_id, eos_id = eoa[0], footer[0]
    n = 4
    msgs = [
        {"role": "system", "content": "Transcribe."},
        {"role": "user", "content": AUDIO * n},
        {"role": "assistant", "content": " hello world"},
    ]
    ids, mask = _tokenize_compact_with_assistant_mask(msgs, _NemoTok(hf_tok), eoa_id, eos_id)
    chunk = hf_tok.encode(AUDIO * n, add_special_tokens=False)
    ids2, mask2 = _replace_audio_chunks(ids, chunk, n, mask=mask)
    assert ids2.count(AUDIO_TOKEN_IDX) == n
    i = ids2.index(AUDIO_TOKEN_IDX)
    assert ids2[i + n] == eoa_id and mask2[i + n] == 0  # scaffold anchor is fed, not supervised
    assert ids2[-1] == eos_id and mask2[-1] == 1
    assert all(m == 1 for m in mask2[i + n + 1 :])  # text + eos supervised
    assert hf_tok.decode(ids2[i + n + 1 : -1]).strip() == "hello world"


@pytest.mark.parametrize("window", [5, 64])
def test_cached_interleaved_decode_matches_full_forward_with_left_padding(window):
    """The interleaved model runs HF's own cached forward on inputs_embeds with a 2D left-padding mask."""
    torch.manual_seed(1)
    cfg = _tiny_text_cfg()
    cfg.sliding_window = window
    llm = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    embed = llm.model.embed_tokens
    del llm.model.embed_tokens
    install_ple_lookup(llm, embed)
    B, L, pad = 2, 24, 3
    ids = torch.randint(5, 300, (B, L))
    emb = embed(ids).clone()
    audio = torch.zeros(B, L, dtype=torch.bool)
    audio[:, 5:11] = True
    audio[:, 14:19] = True
    emb[audio] = torch.randn(int(audio.sum()), emb.shape[-1]) * emb.std()  # projected frames, not token rows
    mask = torch.ones(B, L, dtype=torch.long)
    mask[1, :pad] = 0  # left padding on row 1
    with torch.no_grad():
        full = llm(inputs_embeds=emb, attention_mask=mask, use_cache=False).logits
        cut = 12
        out = llm(inputs_embeds=emb[:, :cut], attention_mask=mask[:, :cut], use_cache=True)
        cache, got = out.past_key_values, [out.logits]
        for s in range(cut, L, 4):  # chunk-by-chunk, as the streaming decoder feeds turns
            e = min(s + 4, L)
            out = llm(inputs_embeds=emb[:, s:e], attention_mask=mask[:, :e], past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            got.append(out.logits)
    got = torch.cat(got, dim=1)
    valid = mask.bool()
    assert (got - full).abs()[valid].max() < 2e-4
