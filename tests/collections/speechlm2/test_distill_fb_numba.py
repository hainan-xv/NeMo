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
"""The batched numba forward-backward must equal the naive loops.

The distillation pass ran at batch 1 with a Python anti-diagonal loop, which
made it launch-overhead bound. Replacing it with NeMo's numba RNN-T kernels is
only safe if the posteriors are IDENTICAL: an off-by-one in the beta indexing
produces finite, plausible numbers that point at the wrong chunks, and the only
symptom would be a training arm that quietly underperforms weeks later.

Critically this also checks RAGGED batches -- utterances of different T and U
padded together -- because that is the case batching introduces and batch-1
code could never have been wrong about.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts"))

NEG = -1e30

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="numba RNN-T kernels are CUDA-only")


def _naive(lp, labels, blank_id):
    """Reference: plain nested loops, no vectorisation, no kernels."""
    T, U1, _ = lp.shape
    U = U1 - 1
    blank = lp[:, :, blank_id]
    lab = torch.full((T, U), NEG, dtype=torch.float64)
    for u in range(U):
        lab[:, u] = lp[:, u, labels[u]].double()
    alpha = torch.full((T, U1), NEG, dtype=torch.float64)
    alpha[0, 0] = 0.0
    for t in range(T):
        for u in range(U1):
            if t == 0 and u == 0:
                continue
            cand = []
            if t > 0:
                cand.append(alpha[t - 1, u] + blank[t - 1, u].double())
            if u > 0:
                cand.append(alpha[t, u - 1] + lab[t, u - 1])
            alpha[t, u] = torch.logsumexp(torch.stack(cand), 0) if cand else NEG
    beta = torch.full((T, U1), NEG, dtype=torch.float64)
    beta[T - 1, U] = blank[T - 1, U].double()
    for t in range(T - 1, -1, -1):
        for u in range(U1 - 1, -1, -1):
            if t == T - 1 and u == U:
                continue
            cand = []
            if t < T - 1:
                cand.append(beta[t + 1, u] + blank[t, u].double())
            if u < U:
                cand.append(beta[t, u + 1] + lab[t, u])
            beta[t, u] = torch.logsumexp(torch.stack(cand), 0) if cand else NEG
    logZ = alpha[T - 1, U] + blank[T - 1, U].double()
    post = torch.zeros(T, U, dtype=torch.float64)
    for t in range(T):
        for u in range(U):
            post[t, u] = torch.exp(alpha[t, u] + lab[t, u] + beta[t, u + 1] - logZ)
    return post, logZ


def _lp(T, U, V, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.log_softmax(torch.randn(T, U + 1, V, generator=g), dim=-1)


@cuda_only
@pytest.mark.parametrize("T,U,V", [(5, 3, 7), (9, 6, 11), (12, 9, 6), (3, 1, 5)])
@pytest.mark.parametrize("seed", [0, 1])
def test_batched_numba_matches_naive_single(T, U, V, seed):
    """One utterance per batch: the numba posteriors equal the nested loops."""
    from distill_alignments import forward_backward_batched

    blank = V - 1
    lp = _lp(T, U, V, seed)
    labels = torch.randint(0, V - 1, (U,), generator=torch.Generator().manual_seed(seed + 99))
    ref, _ = _naive(lp, labels, blank)

    got, _ = forward_backward_batched(
        lp.unsqueeze(0).cuda().float(),
        labels.unsqueeze(0).cuda(),
        torch.tensor([T]).cuda(),
        torch.tensor([U]).cuda(),
        blank,
    )
    assert torch.allclose(got[0].double().cpu(), ref, atol=1e-4), (got[0].cpu(), ref)


@cuda_only
def test_batched_numba_handles_ragged_batch():
    """Padding must not leak: each row equals its own single-utterance result.

    This is the failure batching introduces -- a shorter utterance reading the
    padded tail would still produce finite, wrong posteriors.
    """
    from distill_alignments import forward_backward_batched

    V, blank = 9, 8
    specs = [(11, 7, 3), (4, 2, 4), (8, 5, 5), (6, 1, 6)]
    maxT = max(s[0] for s in specs)
    maxU = max(s[1] for s in specs)
    B = len(specs)

    lp_b = torch.full((B, maxT, maxU + 1, V), -1e4)
    lab_b = torch.zeros(B, maxU, dtype=torch.long)
    refs = []
    for i, (T, U, sd) in enumerate(specs):
        lp = _lp(T, U, V, sd)
        labels = torch.randint(0, V - 1, (U,), generator=torch.Generator().manual_seed(sd + 7))
        lp_b[i, :T, : U + 1] = lp
        lab_b[i, :U] = labels
        refs.append(_naive(lp, labels, blank)[0])

    got, _ = forward_backward_batched(
        lp_b.cuda().float(),
        lab_b.cuda(),
        torch.tensor([s[0] for s in specs]).cuda(),
        torch.tensor([s[1] for s in specs]).cuda(),
        blank,
    )
    for i, (T, U, _) in enumerate(specs):
        assert torch.allclose(got[i, :T, :U].double().cpu(), refs[i], atol=1e-4), f"row {i} mismatch"


@cuda_only
def test_batched_numba_posteriors_sum_to_one_per_token():
    """Each token must be emitted exactly once, so its posterior sums to 1 over t."""
    from distill_alignments import forward_backward_batched

    T, U, V, blank = 10, 6, 8, 7
    lp = _lp(T, U, V, 3)
    labels = torch.randint(0, V - 1, (U,), generator=torch.Generator().manual_seed(5))
    got, _ = forward_backward_batched(
        lp.unsqueeze(0).cuda().float(),
        labels.unsqueeze(0).cuda(),
        torch.tensor([T]).cuda(),
        torch.tensor([U]).cuda(),
        blank,
    )
    s = got[0].sum(0).cpu()
    assert torch.allclose(s, torch.ones(U), atol=1e-3), s


@cuda_only
def test_numba_path_refuses_over_long_utterances_loudly():
    """U+1 > 1024 must raise a NAMED error, not fault or silently truncate.

    The kernels launch one thread per label position, so they cannot take more
    than 1024. Real data contains such utterances (U+1=1064 was observed), and
    the batch-1 Python path handled them -- so the batched path must route them
    elsewhere rather than drop them. _distil_batch does that; this pins the
    contract the routing relies on.
    """
    from distill_alignments import MAX_NUMBA_U1, forward_backward_batched

    assert MAX_NUMBA_U1 == 1024
    V, blank, T, U = 6, 5, 4, MAX_NUMBA_U1  # U+1 = 1025, one over
    lp = torch.log_softmax(torch.randn(1, T, U + 1, V), dim=-1).cuda()
    lab = torch.randint(0, V - 1, (1, U)).cuda()
    with pytest.raises(AssertionError, match="threads-per-block"):
        forward_backward_batched(lp, lab, torch.tensor([T]).cuda(), torch.tensor([U]).cuda(), blank)


@cuda_only
def test_numba_path_rejects_lengths_past_the_padded_extent():
    """A length longer than the tensor must raise, not read out of bounds.

    This is the frames-vs-chunks bug: the joint chunks internally, so passing
    encoder FRAME lengths as the lattice time axis indexed ~14x past the end and
    faulted as CUDA_ERROR_ILLEGAL_ADDRESS far from the cause.
    """
    from distill_alignments import forward_backward_batched

    V, blank, T, U = 6, 5, 4, 3
    lp = torch.log_softmax(torch.randn(1, T, U + 1, V), dim=-1).cuda()
    lab = torch.randint(0, V - 1, (1, U)).cuda()
    with pytest.raises(AssertionError, match="exceeds padded T"):
        forward_backward_batched(lp, lab, torch.tensor([T * 14]).cuda(), torch.tensor([U]).cuda(), blank)
