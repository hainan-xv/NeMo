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
"""The diagonal-vectorised RNN-T forward-backward must equal the naive loops.

This is the one piece of the distillation pass that can be silently wrong: an
off-by-one in the diagonal indexing produces finite, plausible-looking
posteriors that point at the wrong chunks, and the only symptom would be a
training arm that quietly underperforms weeks later.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts"))

NEG = -1e30


def _naive(lp, labels, blank_id):
    """Reference: plain nested loops, the formulation the probe used."""
    T, U1, _ = lp.shape
    U = U1 - 1
    blank = lp[:, :, blank_id]
    lab = torch.full((T, U), NEG)
    for u in range(U):
        lab[:, u] = lp[:, u, labels[u]]
    alpha = torch.full((T, U1), NEG)
    alpha[0, 0] = 0.0
    for t in range(T):
        for u in range(U1):
            if t == 0 and u == 0:
                continue
            c = []
            if t > 0:
                c.append(alpha[t - 1, u] + blank[t - 1, u])
            if u > 0:
                c.append(alpha[t, u - 1] + lab[t, u - 1])
            if c:
                alpha[t, u] = torch.logsumexp(torch.stack(c), 0)
    beta = torch.full((T, U1), NEG)
    beta[T - 1, U] = blank[T - 1, U]
    for t in range(T - 1, -1, -1):
        for u in range(U, -1, -1):
            if t == T - 1 and u == U:
                continue
            c = []
            if t < T - 1:
                c.append(beta[t + 1, u] + blank[t, u])
            if u < U:
                c.append(beta[t, u + 1] + lab[t, u])
            if c:
                beta[t, u] = torch.logsumexp(torch.stack(c), 0)
    logZ = beta[0, 0]
    post = (alpha[:, :U] + lab + beta[:, 1:]) - logZ
    return post.exp(), logZ


@pytest.mark.unit
@pytest.mark.parametrize("T,U,V", [(5, 3, 7), (9, 6, 11), (3, 1, 5), (12, 9, 6)])
@pytest.mark.parametrize("seed", [0, 1])
def test_vectorised_forward_backward_equals_the_naive_loops(T, U, V, seed):
    from distill_alignments import forward_backward

    torch.manual_seed(seed)
    lp = torch.log_softmax(torch.randn(T, U + 1, V, dtype=torch.float32), dim=-1)
    labels = torch.randint(0, V - 1, (U,))
    blank_id = V - 1

    got, gz = forward_backward(lp, labels, blank_id)
    want, wz = _naive(lp, labels, blank_id)
    assert torch.allclose(gz, wz, atol=1e-4), f"logZ {gz} != {wz}"
    assert torch.allclose(got, want, atol=1e-4), (got - want).abs().max()


@pytest.mark.unit
def test_emission_posteriors_sum_to_one_per_token():
    """Each token is emitted exactly once, so its distribution over chunks must
    be normalised. A diagonal bug that drops or double-counts paths shows up
    here even when the values look reasonable."""
    from distill_alignments import forward_backward

    torch.manual_seed(3)
    T, U, V = 10, 5, 9
    lp = torch.log_softmax(torch.randn(T, U + 1, V, dtype=torch.float32), dim=-1)
    post, _ = forward_backward(lp, torch.randint(0, V - 1, (U,)), V - 1)
    sums = post.sum(0)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-3), sums
