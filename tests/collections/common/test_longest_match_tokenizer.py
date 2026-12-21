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
import random

import pytest
import sentencepiece as spm

from nemo.collections.common.tokenizers.longest_match_tokenizer import LongestMatchSentencePieceTokenizer
from nemo.collections.common.tokenizers.sentencepiece_tokenizer import SentencePieceTokenizer


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    d = tmp_path_factory.mktemp("lm_tok")
    rng = random.Random(0)
    words = ["".join(rng.choice("abcdefgh'") for _ in range(rng.randint(2, 9))) for _ in range(600)]
    with open(d / "t.txt", "w") as f:
        for _ in range(3000):
            f.write(" ".join(rng.choice(words) for _ in range(rng.randint(3, 10))) + "\n")
    spm.SentencePieceTrainer.train(
        input=str(d / "t.txt"), model_prefix=str(d / "m"), vocab_size=120, model_type="bpe", character_coverage=1.0, hard_vocab_limit=False
    )
    return str(d / "m.model"), words


@pytest.mark.unit
def test_same_vocab_roundtrip_and_longest_match(model_path):
    path, words = model_path
    sp, lm = SentencePieceTokenizer(path), LongestMatchSentencePieceTokenizer(path)
    assert lm.vocab_size == sp.vocab_size
    pieces = set(lm._piece_to_id)
    differs = 0
    for w in words:
        ids = lm.text_to_ids(w)
        assert lm.ids_to_text(ids) == w  # decoding concatenates back to the word
        toks = lm.text_to_tokens(w)
        assert "".join(toks) == "▁" + w and all(t in pieces for t in toks)
        # greedy property: no piece longer than the chosen one would also have matched at that position
        s, i = "▁" + w, 0
        for t in toks:
            assert not any(s[i : i + k] in pieces for k in range(len(t) + 1, len(s) - i + 1))
            i += len(t)
        differs += lm.text_to_tokens(w) != sp.text_to_tokens(w)
    # same vocabulary, but a different segmentation rule: they must not be identical everywhere (else the experiment is a no-op)
    assert differs > 0


@pytest.mark.unit
def test_sentence_level_and_unknown_character(model_path):
    path, words = model_path
    lm = LongestMatchSentencePieceTokenizer(path)
    text = " ".join(words[:5])
    assert lm.ids_to_text(lm.text_to_ids(text)) == text
    assert lm.text_to_ids("  " + text.replace(" ", "   ") + " ") == lm.text_to_ids(text)  # extra spaces ignored, like SentencePiece
    assert lm.text_to_ids("") == []
    ids = lm.text_to_ids("a$b")
    assert lm._unk_id in ids  # '$' is not in the vocabulary
    with pytest.raises(ValueError):
        lm.text_to_ids("ab", sample_alpha=0.1)
