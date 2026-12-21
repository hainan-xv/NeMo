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
"""SentencePiece vocabulary, greedy left-to-right longest-match segmentation.

A drop-in replacement for ``SentencePieceTokenizer`` that keeps the SAME vocabulary (and ids) but replaces SentencePiece's BPE merge-order
segmentation by the classic greedy rule: at every position of a word take the LONGEST vocabulary piece that matches there. Decoding
(``ids_to_text`` / ``tokens_to_text``) is inherited unchanged -- a segmentation only has to concatenate back to the word, which this one does.

Words are segmented independently and every word starts with the word-boundary marker ``▁`` (as in SentencePiece with
``add_dummy_prefix``). A character that no piece covers becomes ``<unk>`` (never happens for LibriSpeech: a-z and ' are all single pieces).

Use from a NeMo ASR config (the BPE mixin already supports ``custom_tokenizer``)::

    model.tokenizer.type=bpe
    ++model.tokenizer.custom_tokenizer._target_=nemo.collections.common.tokenizers.longest_match_tokenizer.LongestMatchSentencePieceTokenizer
"""
from typing import Dict, List

import sentencepiece

from nemo.collections.common.tokenizers.sentencepiece_tokenizer import SentencePieceTokenizer

__all__ = ['LongestMatchSentencePieceTokenizer']


class LongestMatchSentencePieceTokenizer(SentencePieceTokenizer):
    def __init__(self, model_path: str, **kwargs):
        # The base __init__ calls text_to_tokens() while probing the tokenizer, so the lookup tables must exist BEFORE it runs.
        sp = sentencepiece.SentencePieceProcessor()
        sp.Load(model_path)
        self._piece_to_id: Dict[str, int] = {}
        for i in range(sp.get_piece_size()):
            if sp.is_unknown(i) or sp.is_control(i) or sp.is_unused(i):
                continue
            self._piece_to_id[sp.id_to_piece(i)] = i
        self._max_piece_len = max(len(p) for p in self._piece_to_id)
        self._unk_id = sp.unk_id()
        self._unk_piece = sp.id_to_piece(self._unk_id) if self._unk_id >= 0 else '<unk>'
        super().__init__(model_path, **kwargs)

    def segment_word(self, word: str) -> List[str]:
        """Greedy longest match over ``▁ + word`` -> list of pieces (``<unk>`` for uncovered characters)."""
        s = self.spm_separator + word
        out, i, n = [], 0, len(s)
        while i < n:
            for j in range(min(n, i + self._max_piece_len), i, -1):
                if s[i:j] in self._piece_to_id:
                    out.append(s[i:j])
                    i = j
                    break
            else:  # no piece covers s[i]
                out.append(self._unk_piece)
                i += 1
        return out

    def text_to_tokens(self, text):
        toks: List[str] = []
        for w in text.split():  # same as SentencePiece's whitespace normalisation (extra spaces ignored)
            toks.extend(self.segment_word(w))
        return toks

    def text_to_ids(self, text, sample_alpha=None):
        if not isinstance(text, str):
            return super().text_to_ids(text, sample_alpha)
        if sample_alpha is not None:
            raise ValueError("LongestMatchSentencePieceTokenizer is deterministic; subword sampling is not supported")
        unk = self._unk_id
        return [self._piece_to_id.get(t, unk) for t in self.text_to_tokens(text)]
