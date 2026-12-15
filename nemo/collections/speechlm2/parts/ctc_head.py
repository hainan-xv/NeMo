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

"""Pure helpers for the CTC head of :class:`JointCTCScriptModel`.

Kept free of model state so each piece can be tested on CPU with synthetic
tensors: the model class only wires them to the encoder frames.

The CTC head predicts the SAME cased, punctuated transcript as the SCRIPT head,
over a small SentencePiece vocabulary (the CHAT 1k, trained on that transcript
corpus). No text normalization sits between the transcript and the CTC targets.
"""

from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F


def ctc_token_loss(
    logits: torch.Tensor,
    enc_len: torch.Tensor,
    targets: Sequence[Sequence[int]],
    blank: int,
) -> Tuple[torch.Tensor, int, int]:
    """CTC loss per supervised token, skipping utterances CTC cannot align.

    Args:
        logits: ``(B, T, V+1)`` head outputs (any float dtype; scored in fp32).
        enc_len: ``(B,)`` valid frame counts.
        targets: per-utterance token ids, blank excluded.
        blank: the blank id (``V``).

    Returns:
        ``(loss, n_infeasible, n_total)``. ``loss`` is the summed CTC negative
        log-likelihood of the FEASIBLE utterances divided by their token count --
        a per-token mean, the same scale as the LLM head's loss, so a loss weight
        of 1 means what it reads as. Infeasible utterances (fewer frames than the
        target needs, counting forced blanks between repeated tokens) are dropped
        from the average and COUNTED, because silently training on only the easy
        utterances would shift the distribution unnoticed. Their gradient is exactly
        zero (see ``zero_infinity`` below), never NaN.

        When nothing is feasible the result is ``logits.sum() * 0``: a graph-
        connected zero, so every rank still produces a gradient for the head and
        the flat all-reduce keeps seeing the same set of tensors.
    """
    b, t, _ = logits.shape
    if len(targets) != b:
        raise ValueError(f"{len(targets)} target sequences for a batch of {b}")
    lens = torch.tensor([len(x) for x in targets], dtype=torch.long, device=logits.device)
    flat = [i for x in targets for i in x]
    flat_t = torch.tensor(flat, dtype=torch.long, device=logits.device)
    in_len = enc_len.to(device=logits.device, dtype=torch.long).clamp(max=t)

    logp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)  # (T, B, V+1)

    # FEASIBILITY IS DECIDED FROM THE LENGTHS, not from the loss value. CTC needs one frame per
    # token plus a blank between every pair of identical neighbours.
    repeats = torch.tensor(
        [sum(1 for i in range(1, len(x)) if x[i] == x[i - 1]) for x in targets], dtype=torch.long, device=logits.device
    )
    ok = in_len >= lens + repeats
    n_bad = int((~ok).sum().item())

    # zero_infinity=True is REQUIRED, not a convenience. With False an infeasible row has an
    # infinite loss, and its BACKWARD computes inf - inf = NaN -- which indexing the row out of the
    # sum afterwards does not prevent (0 * NaN is still NaN), so a single too-short utterance
    # poisons every gradient in the batch. With True those rows get loss 0 and gradient 0, and
    # `ok` removes them from the average and the token count.
    per_seq = F.ctc_loss(logp, flat_t, in_len, lens, blank=blank, reduction="none", zero_infinity=True)
    n_tok = lens[ok].sum()
    if not bool(ok.any()) or int(n_tok.item()) == 0:
        # Nothing to supervise (all infeasible, or every kept target empty): keep the
        # graph, contribute zero.
        return logits.sum() * 0.0, n_bad, b
    return per_seq[ok].sum() / n_tok.clamp(min=1), n_bad, b


def ctc_greedy_decode(logits: torch.Tensor, enc_len: torch.Tensor, blank: int) -> List[List[int]]:
    """Best-path CTC decode: argmax per frame, collapse repeats, drop blanks."""
    ids = logits.argmax(dim=-1).cpu()
    lens = enc_len.cpu().tolist()
    out: List[List[int]] = []
    for row, n in zip(ids, lens):
        seq: List[int] = []
        prev = -1
        for tok in row[: int(n)].tolist():
            if tok != prev and tok != blank:
                seq.append(tok)
            prev = tok
        out.append(seq)
    return out
