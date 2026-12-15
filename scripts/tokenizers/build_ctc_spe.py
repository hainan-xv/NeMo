#!/usr/bin/env python3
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

"""Train the small SentencePiece vocabulary for the CTC head.

The corpus is the existing cased + punctuated Granary transcript corpus, passed
through ``ctc_normalize`` -- the SAME function that builds the CTC training targets
-- so the vocabulary has seen exactly the characters the targets contain. Training
the vocabulary on any other normalization would map target characters to <unk>.

    python scripts/tokenizers/build_ctc_spe.py --corpus corpus.txt --out_dir v1024 --vocab_size 1024

Writes ``<out_dir>/tokenizer.model`` and ``<out_dir>/tokenizer.vocab``.
"""

import argparse
import os

import sentencepiece as spm

from nemo.collections.speechlm2.parts.ctc_head import ctc_normalize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--vocab_size", type=int, default=1024)
    ap.add_argument("--model_type", default="bpe", choices=["bpe", "unigram"])
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    norm = os.path.join(args.out_dir, "corpus.normalized.txt")
    n = 0
    with open(args.corpus, encoding="utf-8") as fin, open(norm, "w", encoding="utf-8") as fout:
        for line in fin:
            text = ctc_normalize(line.strip())
            if text:
                fout.write(text + "\n")
                n += 1
    print(f"normalized {n} lines -> {norm}", flush=True)

    spm.SentencePieceTrainer.train(
        input=norm,
        model_prefix=os.path.join(args.out_dir, "tokenizer"),
        vocab_size=args.vocab_size,
        model_type=args.model_type,
        character_coverage=1.0,
        unk_id=0,
        bos_id=-1,
        eos_id=-1,
        pad_id=-1,
        input_sentence_size=3_000_000,
        shuffle_input_sentence=True,
        num_threads=int(os.environ.get("SLURM_CPUS_PER_TASK", "16")),
    )
    sp = spm.SentencePieceProcessor(model_file=os.path.join(args.out_dir, "tokenizer.model"))
    probe = ctc_normalize("Well, we have both headset and lapel transcription, so it's not too bad.")
    ids = sp.encode(probe)
    print(f"vocab={sp.get_piece_size()}  probe -> {len(ids)} pieces, unk={ids.count(sp.unk_id())}, "
          f"roundtrip_ok={sp.decode(ids) == probe}", flush=True)


if __name__ == "__main__":
    main()
