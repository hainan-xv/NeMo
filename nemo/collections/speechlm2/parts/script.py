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
"""SCRIPT (spine + branches) layout for streaming SpeechLM.

SCRIPT frames streaming ASR as *conditional text completion*: for each audio
chunk the model is asked to extract the words carried by that chunk, given the
transcript so far, i.e. it models

    p(words_k | text_history_<k, audio_k).

Rather than one interleaved ``audio-text-audio-text`` causal stream, each
utterance is packed into a single sequence made of two kinds of tokens:

* A **spine**: ``[instruction] w_1 w_2 ... w_N`` — the pure-text history. It is a
  plain causal text sequence, computed exactly once; every chunk reuses the
  relevant prefix of it (``instruction`` + the words emitted so far). Spine
  tokens NEVER attend to audio, so their representation is pure text and can be
  shared by all chunks.
* One **branch** per chunk ``k``: ``<vision_start> [audio_k frames] <vision_end>
  w_k <eot>``. A branch attends only to (a) its own history prefix of the spine
  ``[instruction] w_1..w_{k-1}``, (b) its own audio frames, and (c) its own
  earlier branch tokens — nothing else. The training loss is taken on the
  branch's target words.

A word must be *predicted from audio* in its branch (so it attends audio) but
must act as *pure text history* in the spine (so it must not), which is why each
word appears in both roles. The growing history is still materialized once, so
training is a single O(L) forward rather than O(N^2).

The invariant that makes this correct — and that
``test_parity_packed_vs_separate_examples`` checks — is that a branch's logits
inside the packed sequence are numerically identical to running the standalone
example ``[instruction] w_1..w_{k-1} <vs> audio_k <ve> w_k`` on its own. That is
what makes overlapping ``position_ids`` across branches safe: the 4D mask keeps
branches isolated, and each branch's positions are exactly those of its
standalone example.

Everything here is pure tensor/list logic (no model, no tokenizer), so it can be
unit-tested in isolation.
"""

import bisect
import math
import random
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Callable, ContextManager, List, Optional, Sequence

import torch
from torch import Tensor

from nemo.collections.speechlm2.data.streaming_stt_dataset import AUDIO_TOKEN_IDX, IGNORE_INDEX

# Segment id 0 is reserved for the spine; branches are 1..N. Right-padding uses -1.
SPINE_SEG_ID = 0
PAD_SEG_ID = -1


def audio_window_start(
    chunk_index: int,
    frame_starts: List[int],
    audio_history_chunks: int,
    win_end: Optional[int] = None,
    audio_window_frames: int = 0,
) -> int:
    """First global encoder-frame index of branch ``chunk_index``'s audio window.

    The window always ends at the chunk's own boundary (``win_end``) and never
    looks ahead. There are two ways to size it:

    * **Chunk-based** (default) — with ``audio_history_chunks == M`` the window
      begins at the start of chunk ``max(0, k - M)``, so the branch sees the audio
      of chunks ``[k-M .. k]``. ``M == 0`` gives each branch only its own chunk.
      The window therefore SCALES with the chunk size.

    * **Frame-based** (``audio_window_frames = F > 0``) — the window is the last
      ``F`` frames ending at the chunk boundary, giving a CONSTANT acoustic
      context regardless of the emission granularity. Takes precedence over
      ``audio_history_chunks``.

    Two properties of the frame-based mode are worth stating explicitly:

    * ``F`` is a **floor, not a cap**. The window never starts after the current
      chunk's own start, so a chunk longer than ``F`` still shows all of its own
      frames. A branch must be able to see the audio of the words it is being
      asked to predict, so clipping into the current chunk would be incoherent.
    * Early chunks are **clamped at frame 0**, not left-padded, so the first few
      branches simply have shorter windows.

    Sizing matters when the emission delay is non-zero: a word held back by the
    delay is emitted from a LATER chunk, and only a window reaching back far
    enough still contains that word's acoustics.

    This helper is shared by the training packer and the inference decoder so the
    two cannot drift apart.
    """
    F = max(int(audio_window_frames), 0)
    cur_chunk_start = frame_starts[chunk_index]
    if F > 0:
        if win_end is None:
            raise ValueError("win_end is required when audio_window_frames > 0")
        return max(0, min(cur_chunk_start, int(win_end) - F))
    return frame_starts[max(0, chunk_index - max(int(audio_history_chunks), 0))]


BRANCH_SCHEME, CONTINUOUS_SCHEME = "branch", "continuous"


def branch_position_start(pref: int, window_len: int, position_scheme: str = BRANCH_SCHEME) -> int:
    """Where a branch's positions begin.

    ``branch`` (default): right after the history, so the branch reads
    ``[history] <vs> audio <ve> words`` as one causal run. The audio therefore
    sits BETWEEN the history and the words it predicts, which means a word is
    adjacent to words emitted in the SAME chunk but ``window_len + 3`` away from
    the word before it if that one was emitted in the PREVIOUS chunk. The same
    transcript thus has different position geometry depending on where the chunk
    boundaries fell -- an inconsistency the model must absorb, and one that a
    prompt-controlled model meets at every latency setting.

    ``continuous``: shift the branch left by ``window_len + 2`` so its predicted
    words land on exactly the positions they occupy in the spine. Text is then a
    single continuous sequence in position space and the chunking is invisible to
    it; the audio window instead overlaps the tail of the history, which is the
    intent -- the audio and the words it realises describe the same moment.
    Positions may go negative here and are shifted back en masse by the caller;
    RoPE is relative, so a uniform shift changes nothing.
    """
    if position_scheme == CONTINUOUS_SCHEME:
        return pref - (window_len + 2)
    return pref


def _branch_positions(pref: int, window_len: int, n_words: int) -> List[int]:
    """RoPE position ids for one branch.

    The branch is laid out as ``<vs> [window_len audio] <ve> [n_words words]
    <eot>`` (``window_len + n_words + 3`` tokens) and takes a contiguous run of
    positions starting right after its history prefix, ``pref, pref+1, ...``.
    The audio therefore consumes ``window_len + 2`` position slots between the
    history (which ends at ``pref - 1``) and the predicted words — exactly the
    positions the equivalent standalone example would use.
    """
    return [pref + off for off in range(window_len + n_words + 3)]


@dataclass
class ChunkSpec:
    """One chunk of an utterance.

    Args:
        audio_len: number of encoder audio frames in this chunk (``C_k``).
        target_ids: token ids of the words revealed by this chunk (``w_k``). May
            be empty for a silent chunk, in which case the branch only predicts
            ``eot_id``.
        gate_id: optional read/write token prepended to the BRANCH only. The
            branch then predicts ``[gate] w_k <eot>`` -- an explicit emit/no-emit
            decision -- while the SPINE still receives ``target_ids`` alone.
            Keeping it out of the spine is deliberate: the spine is the running
            transcript, and the exactness property the parity tests check
            (packed branch logits == standalone per-chunk logits) depends on it
            containing nothing else. A silent chunk carries ``gate_id`` = the
            read token with empty ``target_ids``.
    """

    audio_len: int
    target_ids: List[int] = field(default_factory=list)
    gate_id: Optional[int] = None


def spine_contribution(ch: "ChunkSpec", gate_in_history: bool) -> List[int]:
    """What chunk ``ch`` appends to the running history (spine).

    The single source of truth for every builder. ``build_packed_chunk_example``
    (training), ``build_twod_chunk_example`` and ``build_separate_chunk_examples``
    (the parity reference) MUST agree here: if they diverge, the packed layout
    trains on a different history than the reference formulation defines, and the
    parity test only catches it if it compares prefixes as well as branches.

    With ``gate_in_history`` the read/write token joins the words, so the history
    becomes literally the concatenation of what each branch emitted -- and its
    length grows with the CHUNK count, which is what gives the model any sense of
    elapsed time. Without it the history is words alone and carries no signal for
    how long a silence lasted.
    """
    if gate_in_history and ch.gate_id is not None:
        return [ch.gate_id] + list(ch.target_ids)
    return list(ch.target_ids)


@dataclass
class PackedChunkExample:
    """A single utterance packed as spine + per-chunk branches.

    All tensors are 1-D of length ``T`` (the packed sequence length). Batch them
    with :func:`collate_packed_chunk_examples`.

    Attributes:
        input_ids: (T,) token ids; audio-frame positions hold ``AUDIO_TOKEN_IDX``.
        order_ids: (T,) STRUCTURAL index used only for masking -- spine tokens get
            their spine index, branch tokens their offset within the branch. Kept
            separate from ``position_ids`` so the mask does not depend on RoPE
            geometry: a position scheme may legitimately shift branches or make
            audio collide with history, and none of that should change who may
            attend to whom.
        position_ids: (T,) RoPE position per token (spine = its index; a branch
            token = ``prefix_len_k + local_offset``).
        seg_ids: (T,) ``0`` for spine tokens, ``k >= 1`` for branch-k tokens.
        prefix_len: (T,) for a branch token, the length of its chunk's history
            prefix (``m + sum_{j<k} |w_j|``); ``0`` for spine tokens.
        target_ids: (T,) next-token targets; ``IGNORE_INDEX`` everywhere except
            the branch positions that predict the chunk's words + end-of-turn.
        is_audio: (T,) True at audio-frame positions.
        audio_frame_index: (T,) global encoder-frame index each audio position
            maps to (``-1`` elsewhere). With ``audio_history_chunks > 0`` a frame
            appears in several branches, so the model fills audio slots by an
            explicit gather on this index rather than a positional cumsum. With
            ``audio_history_chunks == 0`` it is exactly ``0, 1, 2, ...``.
        spine_len: number of spine tokens ``P`` (the spine is ``input_ids[:P]``).
        audio_window_end: (T,) only with ``compress_audio``: the EXCLUSIVE end frame
            of the window a compressed audio slot stands for (``-1`` elsewhere). In
            that mode ``audio_frame_index`` at the slot holds the window START, so
            the slot means "the compressor's summary of frames
            ``[audio_frame_index, audio_window_end)``". ``None`` when not compressing.
    """

    input_ids: Tensor
    position_ids: Tensor
    order_ids: Tensor
    seg_ids: Tensor
    prefix_len: Tensor
    target_ids: Tensor
    is_audio: Tensor
    audio_frame_index: Tensor
    spine_len: int
    audio_window_end: Optional[Tensor] = None


def build_packed_chunk_example(
    instruction_ids: List[int],
    chunks: List[ChunkSpec],
    vision_start_id: int,
    vision_end_id: int,
    eot_id: int,
    supervise_eot: bool = True,
    audio_history_chunks: int = 0,
    audio_window_frames: int = 0,
    gate_in_history: bool = False,
    position_scheme: str = BRANCH_SCHEME,
    compress_audio: bool = False,
) -> PackedChunkExample:
    """Build the packed spine+branch layout for one utterance.

    Physical order is the spine first, then the branches in chunk order::

        [instruction w_1 w_2 ... w_N]   (spine)
        [<vs> A_1.. <ve> w_1 <eot>]     (branch 1)
        [<vs> A_2.. <ve> w_2 <eot>]     (branch 2)
        ...

    Args:
        instruction_ids: token ids of the instruction / system prompt prefix.
        chunks: per-chunk specs (audio frame count + revealed word token ids).
        vision_start_id / vision_end_id: delimiter token ids wrapping the audio.
        eot_id: end-of-turn token id closing each branch — what the model emits
            when a chunk has no more words.
        supervise_eot: if True the branch is trained to predict ``eot_id`` after
            its last word (so it learns to stop). The ``eot`` position itself is
            never supervised.
        audio_history_chunks: ``M``, the number of PREVIOUS chunks whose audio is
            also included in each branch's window; branch ``k`` then wraps the
            frames of chunks ``[max(0, k-M) .. k]`` (fewer for early chunks, with
            no padding). ``0`` = each branch sees only its own chunk's audio.
        audio_window_frames: if ``> 0``, size every window by this FIXED number of
            frames ending at the chunk boundary instead of by whole chunks, giving
            a constant acoustic context independent of the chunk size. Acts as a
            floor (a longer chunk keeps all its own frames) and takes precedence
            over ``audio_history_chunks``. See :func:`audio_window_start`.
        compress_audio: collapse each branch's window to ONE audio slot
            (``<vs> Z <ve> words <eot>``). The window is unchanged -- same start,
            same end -- but it is described by ``(audio_frame_index,
            audio_window_end)`` on the slot instead of being unrolled, and a
            :class:`~nemo.collections.speechlm2.parts.script_compressor.WindowCompressor`
            turns it into the slot's embedding.

    Returns:
        PackedChunkExample.
    """
    m = len(instruction_ids)

    # --- spine: instruction followed by every chunk's words, in order ---
    spine_ids: List[int] = list(instruction_ids)
    prefix_lens: List[int] = []  # history-prefix length per chunk
    frame_starts: List[int] = []  # global encoder-frame index where each chunk begins
    running = m
    running_frames = 0
    for ch in chunks:
        prefix_lens.append(running)
        frame_starts.append(running_frames)
        _contrib = spine_contribution(ch, gate_in_history)
        spine_ids.extend(_contrib)
        running += len(_contrib)
        running_frames += ch.audio_len
    P = len(spine_ids)

    input_ids: List[int] = list(spine_ids)
    position_ids: List[int] = list(range(P))
    order_ids: List[int] = list(range(P))  # spine: its index
    seg_ids: List[int] = [SPINE_SEG_ID] * P
    prefix_len: List[int] = [0] * P
    target_ids: List[int] = [IGNORE_INDEX] * P  # the spine is context only — no loss
    is_audio: List[bool] = [False] * P
    audio_frame_index: List[int] = [-1] * P
    audio_window_end: List[int] = [-1] * P

    # --- branches ---
    for kc, ch in enumerate(chunks):  # kc: 0-based chunk index
        k = kc + 1  # 1-based branch / segment id
        pref = prefix_lens[kc]

        win_end = frame_starts[kc] + ch.audio_len
        win_start = audio_window_start(kc, frame_starts, audio_history_chunks, win_end, audio_window_frames)
        window_frames = list(range(win_start, win_end))
        # Compressed: the branch holds ONE audio slot, however wide the window.
        window_len = 1 if compress_audio else len(window_frames)

        branch_words = list(ch.target_ids)
        if ch.gate_id is not None:
            branch_words = [ch.gate_id] + branch_words

        # branch tokens: <vs> [window audio] <ve> [gate] [branch_words] <eot>
        branch_tokens: List[int] = [vision_start_id] + [AUDIO_TOKEN_IDX] * window_len + [vision_end_id]
        branch_is_audio: List[bool] = [False] + [True] * window_len + [False]
        branch_frame_idx: List[int] = [-1] + ([win_start] if compress_audio else window_frames) + [-1]
        branch_win_end: List[int] = [-1] * len(branch_tokens)
        if compress_audio:
            branch_win_end[1] = win_end
        branch_tokens.extend(branch_words)
        branch_is_audio.extend([False] * len(branch_words))
        branch_frame_idx.extend([-1] * len(branch_words))
        branch_win_end.extend([-1] * len(branch_words))
        branch_tokens.append(eot_id)
        branch_is_audio.append(False)
        branch_frame_idx.append(-1)
        branch_win_end.append(-1)

        # Next-token targets: <ve> predicts branch_words[0], word i predicts word
        # i+1, and the last word predicts eot. <vs>/audio/<ve>/eot are not
        # supervised themselves.
        n_bt = len(branch_tokens)
        next_targets: List[int] = [IGNORE_INDEX] * n_bt
        ve_idx = 1 + window_len  # index of <ve> within the branch
        for j, tok in enumerate(branch_words):
            next_targets[ve_idx + j] = tok
        if supervise_eot:
            next_targets[ve_idx + len(branch_words)] = eot_id

        input_ids.extend(branch_tokens)
        position_ids.extend(
            _branch_positions(branch_position_start(pref, window_len, position_scheme), window_len, len(branch_words))
        )
        order_ids.extend(range(n_bt))  # branch: offset within the branch
        seg_ids.extend([k] * n_bt)
        prefix_len.extend([pref] * n_bt)
        target_ids.extend(next_targets)
        is_audio.extend(branch_is_audio)
        audio_frame_index.extend(branch_frame_idx)
        audio_window_end.extend(branch_win_end)

    # The continuous scheme can push early branches below zero. RoPE depends only
    # on differences, so lifting every position by a constant is a no-op for the
    # model while keeping the ids valid indices into the cos/sin cache.
    shift = -min(position_ids) if position_ids and min(position_ids) < 0 else 0
    if shift:
        position_ids = [q + shift for q in position_ids]

    return PackedChunkExample(
        input_ids=torch.tensor(input_ids, dtype=torch.long),
        position_ids=torch.tensor(position_ids, dtype=torch.long),
        order_ids=torch.tensor(order_ids, dtype=torch.long),
        seg_ids=torch.tensor(seg_ids, dtype=torch.long),
        prefix_len=torch.tensor(prefix_len, dtype=torch.long),
        target_ids=torch.tensor(target_ids, dtype=torch.long),
        is_audio=torch.tensor(is_audio, dtype=torch.bool),
        audio_frame_index=torch.tensor(audio_frame_index, dtype=torch.long),
        spine_len=P,
        audio_window_end=torch.tensor(audio_window_end, dtype=torch.long) if compress_audio else None,
    )


@dataclass
class PackedBandedExample:
    """One utterance in the FLAT packed layout, with one segment per candidate cut.

    Identical in kind to :class:`PackedChunkExample` -- same fields, same mask
    rule, same single fused forward -- except a chunk contributes ``C`` branch
    segments instead of one. That works with no mask change at all, because
    ``build_script_mask`` already gives each segment its own history through
    ``kp < prefix_len[q]``, and the candidates of a chunk differ ONLY in
    ``prefix_len``.

    Attributes:
        branch_ve_abs: (T * C,) ABSOLUTE index of each segment's ``<ve>`` in the
            packed sequence. The loss reads ``K + 1`` scores starting there, and
            segments have different widths (the audio window is narrower for early
            chunks under ``audio_window_frames``), so the offset cannot be derived.
        cut / cut_valid / span_valid: the lattice, as in :class:`TwoDBandedExample`.
    """

    input_ids: Tensor
    position_ids: Tensor
    order_ids: Tensor
    seg_ids: Tensor
    prefix_len: Tensor
    target_ids: Tensor
    is_audio: Tensor
    audio_frame_index: Tensor
    spine_len: int
    cut: Tensor
    cut_valid: Tensor
    span_valid: Tensor
    branch_ve_abs: Tensor
    branch_span_len: Tensor
    n_chunks: int
    n_tokens: int
    n_cand: int


def build_packed_banded_example(
    instruction_ids: List[int],
    chunks: List["ChunkSpec"],
    word_starts: List[int],
    band_words: int,
    vision_start_id: int,
    vision_end_id: int,
    eot_id: int,
    band_side: str = "both",
    band_token_cuts: bool = False,
    band_unit: str = "word",
    audio_history_chunks: int = 0,
    audio_window_frames: int = 0,
    position_scheme: str = BRANCH_SCHEME,
) -> PackedBandedExample:
    """Flat packed layout carrying one branch segment per (chunk, candidate cut).

    Preconditions, enforced by the caller: the spine must be the PARTITION
    tokenization (otherwise the spine ids move with the cut and the dynamic
    program is invalid), and ``gate_in_history`` / ``read_write`` must be off
    (the gate's identity flips when the band empties a chunk).

    Why flat rather than the 2-D layout this was first written for: measured on
    one node, the 2-D path costs 5.11 s/step against the flat path's 0.55 s/step
    for the SAME objective (``band_words=0``, which is exactly the forced loss).
    The 2-D layout's premise is that the spine K/V is broadcast and never copied,
    but transformers' ``DynamicLayer.update`` concatenates the stride-0 expansion
    and materialises it per branch, so it pays O(branches x spine) memory traffic.
    The flat layout has no spine cache at all -- one fused forward.
    """
    m = len(instruction_ids)

    spine_ids: List[int] = list(instruction_ids)
    aligner_cuts: List[int] = []
    frame_starts: List[int] = []
    running_frames = 0
    for ch in chunks:
        aligner_cuts.append(len(spine_ids) - m)
        frame_starts.append(running_frames)
        spine_ids.extend(ch.target_ids)
        running_frames += ch.audio_len
    transcript_ids = spine_ids[m:]
    n_tokens = len(transcript_ids)
    P = len(spine_ids)
    T = len(chunks)

    cands = band_candidate_cuts(aligner_cuts, word_starts, n_tokens, band_words, band_side, band_token_cuts, band_unit)
    C = max((len(c) for c in cands), default=1)
    reach = [max(cands[t + 1]) if t + 1 < T else n_tokens for t in range(T)]

    # PER-CHUNK span length, not one global maximum.
    #
    # K_t is how many tokens chunk t's segments are teacher-forced on: the furthest
    # any of its candidates could reach. Sizing every segment to max(K_t) instead
    # meant a single word-dense chunk inflated EVERY segment of the utterance, and
    # the packed sequence -- and with it the (B, L, 151936) logits that dominate
    # memory -- scales directly with that width.
    #
    # That is what made the banded arm's OOMs a TAIL event rather than a steady
    # overflow: the allocator dump showed rank 0 peaking at 33 GiB while the rank
    # that drew a dense utterance hit 78. Cutting bucket_batch_size globally (four
    # times) only shrank the ranks that were never in trouble.
    #
    # The LATTICE stays rectangular at K_max -- it is a few KiB and the DP wants a
    # dense (B, T, C, K+1) tensor -- but span_valid already marks k > K_t invalid,
    # so the extra columns cost nothing and score nothing.
    k_per_chunk = [max(reach[t] - min(cands[t]), 0) for t in range(T)]
    K = max(k_per_chunk, default=0)

    input_ids: List[int] = list(spine_ids)
    position_ids: List[int] = list(range(P))
    order_ids: List[int] = list(range(P))
    seg_ids: List[int] = [SPINE_SEG_ID] * P
    prefix_len: List[int] = [0] * P
    target_ids: List[int] = [IGNORE_INDEX] * P
    is_audio: List[bool] = [False] * P
    audio_frame_index: List[int] = [-1] * P

    cut = torch.zeros((T, C), dtype=torch.long)
    cut_valid = torch.zeros((T, C), dtype=torch.bool)
    span_valid = torch.zeros((T, C, K + 1), dtype=torch.bool)
    ve_abs: List[int] = []
    span_len: List[int] = []

    seg = 0
    for t, ch in enumerate(chunks):
        win_end = frame_starts[t] + ch.audio_len
        win_start = audio_window_start(t, frame_starts, audio_history_chunks, win_end, audio_window_frames)
        window_frames = list(range(win_start, win_end))
        w = len(window_frames)
        for j in range(C):
            if j < len(cands[t]):
                u = cands[t][j]
                cut[t, j] = u
                cut_valid[t, j] = True
                for k in range(K + 1):
                    span_valid[t, j, k] = (u + k) <= reach[t]
            else:
                # Padding candidate: a well-formed segment that cut_valid keeps out
                # of the lattice. It still has to exist, because the segments are
                # one packed axis and C is shared across the batch. `cut` is written
                # too, so it never disagrees with the segment actually emitted --
                # the DP ignores it either way, but a silent disagreement between
                # the two is exactly the kind of thing that survives until it does
                # matter.
                u = cands[t][-1]
                cut[t, j] = u

            seg += 1
            kt = k_per_chunk[t]
            span = list(transcript_ids[u : u + kt])
            span = span + [eot_id] * (kt - len(span))
            pref = m + u

            toks = [vision_start_id] + [AUDIO_TOKEN_IDX] * w + [vision_end_id] + span + [eot_id]
            aud = [False] + [True] * w + [False] * (kt + 2)
            fidx = [-1] + window_frames + [-1] * (kt + 2)

            ve = 1 + w
            tgt = [IGNORE_INDEX] * len(toks)
            for k in range(kt):
                if u + k < n_tokens:
                    tgt[ve + k] = transcript_ids[u + k]

            ve_abs.append(len(input_ids) + ve)
            span_len.append(kt)
            input_ids.extend(toks)
            position_ids.extend(_branch_positions(branch_position_start(pref, w, position_scheme), w, kt))
            order_ids.extend(range(len(toks)))
            seg_ids.extend([seg] * len(toks))
            prefix_len.extend([pref] * len(toks))
            target_ids.extend(tgt)
            is_audio.extend(aud)
            audio_frame_index.extend(fidx)

    shift = -min(position_ids) if position_ids and min(position_ids) < 0 else 0
    if shift:
        position_ids = [q + shift for q in position_ids]

    return PackedBandedExample(
        input_ids=torch.tensor(input_ids, dtype=torch.long),
        position_ids=torch.tensor(position_ids, dtype=torch.long),
        order_ids=torch.tensor(order_ids, dtype=torch.long),
        seg_ids=torch.tensor(seg_ids, dtype=torch.long),
        prefix_len=torch.tensor(prefix_len, dtype=torch.long),
        target_ids=torch.tensor(target_ids, dtype=torch.long),
        is_audio=torch.tensor(is_audio, dtype=torch.bool),
        audio_frame_index=torch.tensor(audio_frame_index, dtype=torch.long),
        spine_len=P,
        cut=cut,
        cut_valid=cut_valid,
        span_valid=span_valid,
        branch_ve_abs=torch.tensor(ve_abs, dtype=torch.long),
        branch_span_len=torch.tensor(span_len, dtype=torch.long),
        n_chunks=T,
        n_tokens=n_tokens,
        n_cand=C,
    )


@dataclass
class BatchedPackedBanded:
    """A batch of :class:`PackedBandedExample`."""

    input_ids: Tensor
    position_ids: Tensor
    order_ids: Tensor
    seg_ids: Tensor
    prefix_len: Tensor
    target_ids: Tensor
    is_audio: Tensor
    audio_frame_index: Tensor
    valid: Tensor
    spine_lens: Tensor
    cut: Tensor  # (B, T, C)
    cut_valid: Tensor  # (B, T, C)
    span_valid: Tensor  # (B, T, C, K + 1)
    branch_ve_abs: Tensor  # (B, T * C)
    branch_span_len: Tensor  # (B, T * C) teacher-forced tokens per segment
    n_chunks: Tensor  # (B,)
    n_tokens: Tensor  # (B,)
    n_cand: int
    span_len: int


def collate_packed_banded_examples(examples: List[PackedBandedExample], pad_id: int) -> BatchedPackedBanded:
    """Right-pad a list of flat banded examples into a batch.

    ``C`` and ``K`` are padded to the batch maximum and marked by ``cut_valid`` /
    ``span_valid``. ``branch_ve_abs`` is re-blocked the same way the lattice is:
    the segments are flattened (chunk, candidate), so widening ``C`` moves every
    chunk's block and a straight copy would point the loss at the wrong tokens.
    """
    B = len(examples)
    L = max(int(e.input_ids.numel()) for e in examples)
    T = max(int(e.cut.shape[0]) for e in examples)
    C = max(int(e.n_cand) for e in examples)
    Kp1 = max(int(e.span_valid.shape[2]) for e in examples)
    N = T * C

    def _pad(attr, fill, dtype):
        out = torch.full((B, L), fill, dtype=dtype)
        for i, e in enumerate(examples):
            v = getattr(e, attr)
            out[i, : v.numel()] = v.to(dtype)
        return out

    valid = torch.zeros((B, L), dtype=torch.bool)
    cut = torch.zeros((B, T, C), dtype=torch.long)
    cut_valid = torch.zeros((B, T, C), dtype=torch.bool)
    span_valid = torch.zeros((B, T, C, Kp1), dtype=torch.bool)
    # 0 is a safe filler: it points at the spine, and span_valid/cut_valid keep
    # every padded entry out of the lattice.
    ve_abs = torch.zeros((B, N), dtype=torch.long)
    span_len = torch.zeros((B, N), dtype=torch.long)

    for i, e in enumerate(examples):
        valid[i, : e.input_ids.numel()] = True
        t_i, c_i = int(e.cut.shape[0]), int(e.n_cand)
        cut[i, :t_i, :c_i] = e.cut
        cut_valid[i, :t_i, :c_i] = e.cut_valid
        span_valid[i, :t_i, :c_i, : e.span_valid.shape[2]] = e.span_valid
        for t in range(t_i):
            ve_abs[i, t * C : t * C + c_i] = e.branch_ve_abs[t * c_i : (t + 1) * c_i]
            span_len[i, t * C : t * C + c_i] = e.branch_span_len[t * c_i : (t + 1) * c_i]

    return BatchedPackedBanded(
        input_ids=_pad("input_ids", pad_id, torch.long),
        position_ids=_pad("position_ids", 0, torch.long),
        order_ids=_pad("order_ids", 0, torch.long),
        seg_ids=_pad("seg_ids", PAD_SEG_ID, torch.long),
        prefix_len=_pad("prefix_len", 0, torch.long),
        target_ids=_pad("target_ids", IGNORE_INDEX, torch.long),
        is_audio=_pad("is_audio", False, torch.bool),
        audio_frame_index=_pad("audio_frame_index", -1, torch.long),
        valid=valid,
        spine_lens=torch.tensor([e.spine_len for e in examples], dtype=torch.long),
        cut=cut,
        cut_valid=cut_valid,
        span_valid=span_valid,
        branch_ve_abs=ve_abs,
        branch_span_len=span_len,
        n_chunks=torch.tensor([e.n_chunks for e in examples], dtype=torch.long),
        n_tokens=torch.tensor([e.n_tokens for e in examples], dtype=torch.long),
        n_cand=C,
        span_len=Kp1 - 1,
    )


def build_script_mask(
    seg_ids: Tensor,
    order_ids: Tensor,
    prefix_len: Tensor,
    valid: Tensor,
    dtype: torch.dtype,
    is_audio: Optional[Tensor] = None,
    text_only: bool = False,
    bidirectional_audio: Optional[bool] = None,
) -> Tensor:
    """Build the 4D additive attention mask for a packed SCRIPT batch.

    A query ``q`` may attend key ``j`` iff the key is valid and one of the
    following holds, all expressed in STRUCTURAL indices (``order_ids``):

    * **spine query, spine key** — causal within the spine (``pos[j] <= pos[q]``),
      so spine tokens see only other spine tokens and stay pure text.
    * **branch query, spine key** — ``j`` lies in the branch's history prefix
      (``pos[j] < prefix_len[q]``). Spine positions equal their index, so this is
      exactly ``instruction + w_1..w_{k-1}``. This already covers the branch's
      AUDIO tokens, so every frame sees the full text history regardless of
      ``is_audio``.
    * **branch query, same-branch key** — causal within the branch
      (``pos[j] <= pos[q]``), covering its own audio and its earlier words.
    * **branch audio, same-branch audio** — only when ``is_audio`` is given: the
      branch's audio block attends ITSELF BOTH WAYS, so an early frame sees a
      later one. See below.

    Everything else is blocked: a branch never sees another branch, another
    chunk's audio, or spine words at or after its own; the spine never sees any
    branch or any audio.

    BIDIRECTIONAL AUDIO (``is_audio`` given). The branch's audio occupies one
    contiguous run, and every frame of it has already arrived when the branch
    starts -- the model waits for the chunk boundary either way -- so letting the
    block attend itself both ways leaks nothing about the future and costs no
    extra FLOPs (the block is materialised and then masked regardless). It makes
    the LLM-side rule agree with the ENCODER, which is already bidirectional
    within a chunk under ``chunked_limited``. Text after the audio stays causal,
    which makes each branch an ordinary prefix-LM block.

    Note this changes only the audio positions' own hidden states: the word
    tokens sit after the audio and already attend all of it under the causal
    rule. What they gain is more deeply contextualised keys/values to read.

    Args:
        seg_ids: (B, T) ``0`` = spine, ``>= 1`` = branch id, ``-1`` = padding.
        order_ids: (B, T) STRUCTURAL indices (spine index / branch offset). NOT the
            RoPE positions -- masking must not depend on position geometry.
        prefix_len: (B, T) per-branch-token history-prefix length (0 for spine).
        valid: (B, T) bool, False at padding.
        dtype: floating dtype for the additive mask.
        is_audio: (B, T) True at audio-frame slots. Pass it to make the audio
            bidirectional within its branch; pass ``None`` (the default) for the
            strictly causal rule.
        text_only: block every AUDIO key for every text query, so the LLM trains on the
            transcript alone (a plain text LM over spine + words). Audio queries still read
            their own branch's audio, which keeps every row non-empty -- a fully masked row
            would softmax over nothing and poison the batch with NaN. Needs ``is_audio``.
        bidirectional_audio: whether the audio block attends itself both ways. ``None``
            (default) keeps the historical coupling: bidirectional exactly when
            ``is_audio`` is given. ``text_only`` needs ``is_audio`` without implying
            bidirectional audio, hence the explicit switch.

    Returns:
        (B, 1, T, T) additive mask: ``0`` where allowed, ``finfo(dtype).min``
        where blocked.
    """
    bidirectional = (is_audio is not None) if bidirectional_audio is None else bool(bidirectional_audio)
    if (bidirectional or text_only) and is_audio is None:
        raise ValueError("bidirectional_audio / text_only need is_audio, and it is None")
    q_seg = seg_ids[:, :, None]  # (B, T, 1)
    k_seg = seg_ids[:, None, :]  # (B, 1, T)
    q_pos = order_ids[:, :, None]
    k_pos = order_ids[:, None, :]
    q_prefix = prefix_len[:, :, None]
    k_valid = valid[:, None, :]

    q_is_spine = q_seg == SPINE_SEG_ID
    k_is_spine = k_seg == SPINE_SEG_ID
    causal = k_pos <= q_pos
    same_branch = (q_seg == k_seg) & (~q_is_spine)

    spine_to_spine = q_is_spine & k_is_spine & causal
    branch_to_prefix = (~q_is_spine) & k_is_spine & (k_pos < q_prefix)
    branch_to_own = same_branch & causal
    if bidirectional:
        # Same branch, both ends audio -> allowed in either direction.
        branch_to_own = branch_to_own | (same_branch & is_audio[:, :, None] & is_audio[:, None, :])

    allowed = (spine_to_spine | branch_to_prefix | branch_to_own) & k_valid  # (B, T, T)
    if text_only:
        q_aud, k_aud = is_audio[:, :, None], is_audio[:, None, :]
        allowed = allowed & ~(k_aud & ~q_aud)  # text never reads audio
        allowed = allowed & (~q_aud | (k_aud & same_branch))  # audio reads only its own branch's audio

    additive = torch.zeros_like(allowed, dtype=dtype)
    additive = additive.masked_fill(~allowed, torch.finfo(dtype).min)
    return additive.unsqueeze(1)  # (B, 1, T, T)


# Training-time attention scenarios, one per BATCH. ``normal`` is the ordinary SCRIPT rule.
# ``no_history`` hides the emitted-text history from every branch (it keeps the instruction, so
# prompt controls still reach the model): each chunk's words are predicted from its audio alone.
# ``no_audio`` hides all audio: a text-only LM over the same transcripts.
MASK_MODES = ("normal", "no_history", "no_audio")


def history_free_prefix_len(prefix_len: Tensor, seg_ids: Tensor, valid: Tensor) -> Tensor:
    """Clamp every branch's history prefix to the INSTRUCTION, per row.

    The first chunk of an utterance has no emitted words yet, so its ``prefix_len`` is exactly
    the instruction length, and that is the minimum over the row's branch tokens. Spine tokens
    carry ``prefix_len == 0`` and are untouched by the clamp.
    """
    branch = (seg_ids > SPINE_SEG_ID) & valid
    if not bool(branch.any(dim=1).all()):
        raise ValueError("a row has no valid branch token; cannot locate its instruction length")
    big = torch.iinfo(prefix_len.dtype).max
    instr = prefix_len.masked_fill(~branch, big).min(dim=1, keepdim=True).values
    return torch.minimum(prefix_len, instr)


def validate_mask_modes(modes: Sequence[str], probs: Sequence[float], attn_backend: str, twod_layout: bool) -> None:
    """Fail at construction, not mid-run, if the scenario config cannot be honoured.

    Only the dense, flat/banded training path implements ``no_history`` / ``no_audio``. Any other
    path would build the ordinary mask and train "normal" while the config says otherwise.
    """
    sample_mask_mode(modes, probs, 0)  # names, lengths, weights
    if set(modes) != {"normal"} and (str(attn_backend or "dense").lower() != "dense" or twod_layout):
        raise ValueError(
            "train_mask_modes other than 'normal' need attn_backend='dense' and twod_layout=false: "
            "the other mask builders do not implement these scenarios and would silently train 'normal'"
        )


def sample_mask_mode(modes: Sequence[str], probs: Sequence[float], step: int, seed: int = 0) -> str:
    """Draw this step's scenario. Seeded by ``step`` so every rank agrees and a resume replays it."""
    if len(modes) != len(probs) or not modes:
        raise ValueError(f"modes and probs must be the same non-zero length, got {len(modes)} and {len(probs)}")
    bad = [m for m in modes if m not in MASK_MODES]
    if bad:
        raise ValueError(f"unknown mask mode(s) {bad}; valid: {MASK_MODES}")
    total = float(sum(probs))
    if total <= 0 or any(p < 0 for p in probs):
        raise ValueError(f"probs must be non-negative with a positive sum, got {list(probs)}")
    u = random.Random(seed * 1000003 + int(step)).random() * total
    acc = 0.0
    for m, p in zip(modes, probs):
        acc += p
        if u < acc:
            return m
    return modes[-1]


@dataclass
class BatchedPackedChunk:
    """A right-padded batch of :class:`PackedChunkExample`."""

    input_ids: Tensor  # (B, T)
    position_ids: Tensor  # (B, T)
    order_ids: Tensor  # (B, T)
    seg_ids: Tensor  # (B, T)
    prefix_len: Tensor  # (B, T)
    target_ids: Tensor  # (B, T)
    is_audio: Tensor  # (B, T)
    audio_frame_index: Tensor  # (B, T) global encoder-frame index at audio slots, -1 elsewhere
    valid: Tensor  # (B, T) bool, False at right-padding
    spine_lens: Tensor  # (B,)
    audio_window_end: Optional[Tensor] = None  # (B, T) exclusive window end at compressed audio slots


def collate_packed_chunk_examples(examples: List[PackedChunkExample], pad_id: int) -> BatchedPackedChunk:
    """Right-pad a list of packed examples into a batch.

    Padding slots hold the text ``pad_id`` with ``seg_ids = PAD_SEG_ID`` (which
    never matches a real segment) and ``valid = False``, so they are masked out
    as attention keys.
    """
    B = len(examples)
    T = max(int(ex.input_ids.numel()) for ex in examples)

    def _pad(vals: List[Tensor], pad_value, dtype) -> Tensor:
        out = torch.full((B, T), pad_value, dtype=dtype)
        for i, v in enumerate(vals):
            out[i, : v.numel()] = v.to(dtype)
        return out

    valid = torch.zeros((B, T), dtype=torch.bool)
    for i, e in enumerate(examples):
        valid[i, : e.input_ids.numel()] = True

    return BatchedPackedChunk(
        input_ids=_pad([e.input_ids for e in examples], pad_id, torch.long),
        position_ids=_pad([e.position_ids for e in examples], 0, torch.long),
        order_ids=_pad([e.order_ids for e in examples], 0, torch.long),
        seg_ids=_pad([e.seg_ids for e in examples], PAD_SEG_ID, torch.long),
        prefix_len=_pad([e.prefix_len for e in examples], 0, torch.long),
        target_ids=_pad([e.target_ids for e in examples], IGNORE_INDEX, torch.long),
        is_audio=_pad([e.is_audio for e in examples], False, torch.bool),
        audio_frame_index=_pad([e.audio_frame_index for e in examples], -1, torch.long),
        valid=valid,
        spine_lens=torch.tensor([e.spine_len for e in examples], dtype=torch.long),
        audio_window_end=(
            _pad([e.audio_window_end for e in examples], -1, torch.long)
            if all(e.audio_window_end is not None for e in examples)
            else None
        ),
    )


# ---------------------------------------------------------------------------
# 2-D layout: spine once, branches on a batch axis
#
# The flat layout concatenates the spine and every branch into one sequence and
# relies on :func:`build_script_mask` to forbid the cross-branch pairs. That is
# correct but wasteful: for N branches of length b the sequence is P + N*b long,
# so attention computes O((N*b)^2) pairs of which only O(N*b^2) are ever allowed
# -- at a realistic shape, 124M of 132M pairs exist purely to be masked out.
#
# The 2-D layout never creates them. The spine is forwarded ONCE (its tokens
# attend only each other, exactly as in the flat layout) and its per-layer K/V
# are reused by every branch; the branches then run as a BATCH of N short
# sequences, each attending its own slice of the spine plus itself.
#
# This is a pure restructuring: same attention support, same position ids, so
# the branch logits are identical to the flat path. ``test_parity_twod_vs_flat``
# is the gate on that claim.
#
# The spine K/V must be BROADCAST to the branch axis (a stride-0 view), never
# copied -- materialising it per branch costs more than the layout saves.
# ---------------------------------------------------------------------------


@dataclass
class TwoDChunkExample:
    """One utterance as a spine plus a batch of branches.

    Attributes:
        spine_ids: (P,) instruction followed by every chunk's words.
        spine_positions: (P,) ``0..P-1``.
        branch_ids: (N, b) per-branch tokens, right-padded across ragged lengths.
        branch_positions: (N, b) RoPE positions; branch ``k`` starts at ``prefix_k``.
        branch_frame_index: (N, b) global encoder-frame index at audio slots, ``-1``
            elsewhere.
        branch_targets: (N, b) next-token targets, ``IGNORE_INDEX`` elsewhere.
        branch_valid: (N, b) False at right-padding.
        branch_prefix: (N,) how many spine tokens each branch may attend.
        spine_len: ``P``.
    """

    spine_ids: Tensor
    spine_positions: Tensor
    branch_ids: Tensor
    branch_positions: Tensor
    branch_frame_index: Tensor
    branch_targets: Tensor
    branch_valid: Tensor
    branch_prefix: Tensor
    spine_len: int


def build_twod_chunk_example(
    instruction_ids: List[int],
    chunks: List[ChunkSpec],
    vision_start_id: int,
    vision_end_id: int,
    eot_id: int,
    supervise_eot: bool = True,
    audio_history_chunks: int = 0,
    audio_window_frames: int = 0,
    gate_in_history: bool = False,
    position_scheme: str = BRANCH_SCHEME,
    pad_id: int = 0,
) -> TwoDChunkExample:
    """Build the 2-D counterpart of :func:`build_packed_chunk_example`.

    Same spine, same branch contents, same positions -- only the arrangement
    differs. Arguments mirror the flat builder so the two cannot drift.
    """
    m = len(instruction_ids)

    spine_ids: List[int] = list(instruction_ids)
    prefix_lens: List[int] = []
    frame_starts: List[int] = []
    running, running_frames = m, 0
    for ch in chunks:
        prefix_lens.append(running)
        frame_starts.append(running_frames)
        _contrib = spine_contribution(ch, gate_in_history)
        spine_ids.extend(_contrib)
        running += len(_contrib)
        running_frames += ch.audio_len
    P = len(spine_ids)

    rows_ids, rows_pos, rows_fidx, rows_tgt = [], [], [], []
    for kc, ch in enumerate(chunks):
        pref = prefix_lens[kc]
        win_end = frame_starts[kc] + ch.audio_len
        win_start = audio_window_start(kc, frame_starts, audio_history_chunks, win_end, audio_window_frames)
        window = list(range(win_start, win_end))
        w = len(window)
        words = list(ch.target_ids)
        if ch.gate_id is not None:
            words = [ch.gate_id] + words

        ids = [vision_start_id] + [AUDIO_TOKEN_IDX] * w + [vision_end_id] + words + [eot_id]
        fidx = [-1] + window + [-1] + [-1] * len(words) + [-1]
        tgt = [IGNORE_INDEX] * len(ids)
        ve = 1 + w  # <ve> predicts the first word
        for j, tok in enumerate(words):
            tgt[ve + j] = tok
        if supervise_eot:
            tgt[ve + len(words)] = eot_id

        rows_ids.append(ids)
        rows_pos.append(_branch_positions(branch_position_start(pref, w, position_scheme), w, len(words)))
        rows_fidx.append(fidx)
        rows_tgt.append(tgt)

    N = len(chunks)
    b = max((len(r) for r in rows_ids), default=0)

    def _pad(rows, fill, dtype):
        out = torch.full((N, b), fill, dtype=dtype)
        for i, r in enumerate(rows):
            out[i, : len(r)] = torch.tensor(r, dtype=dtype)
        return out

    valid = torch.zeros((N, b), dtype=torch.bool)
    for i, r in enumerate(rows_ids):
        valid[i, : len(r)] = True

    return TwoDChunkExample(
        spine_ids=torch.tensor(spine_ids, dtype=torch.long),
        spine_positions=torch.arange(P, dtype=torch.long),
        branch_ids=_pad(rows_ids, pad_id, torch.long),
        branch_positions=_pad(rows_pos, 0, torch.long),
        branch_frame_index=_pad(rows_fidx, -1, torch.long),
        branch_targets=_pad(rows_tgt, IGNORE_INDEX, torch.long),
        branch_valid=valid,
        branch_prefix=torch.tensor(prefix_lens, dtype=torch.long),
        spine_len=P,
    )


def band_candidate_cuts(
    aligner_cuts: List[int],
    word_starts: List[int],
    n_tokens: int,
    band: int,
    side: str = "both",
    token_cuts: bool = False,
    band_unit: str = "word",
) -> List[List[int]]:
    """Candidate cuts for each chunk, within ``band`` WORDS of the aligner's.

    ``band=0`` returns the aligner's own cut alone, which makes the banded loss
    degenerate to the forced one exactly.

    ``band`` is always counted in WORDS -- it is the window the aligner's error
    could plausibly span. What differs is where inside that window a cut may land:

    * ``token_cuts=False`` (default): candidates are WORD STARTS only, so a cut
      always separates whole words and a word is emitted entirely by one chunk.
    * ``token_cuts=True``: EVERY token position inside the same word-defined
      window is a candidate, so a long word may be split across adjacent chunks.
      At small chunk sizes the word-atomic rule forces a whole multi-token word
      out of one very short chunk; letting the cut fall mid-word lets the model
      spread those tokens over the chunks the audio actually covers.

    Splitting is only sound because the banded loss requires
    ``target_construction='partition'`` (enforced in the dataset), which tokenises
    the transcript ONCE and slices the id sequence. The spine prefix is therefore
    the same no matter where the cut falls, so two paths reaching the same
    ``(chunk, cut)`` state really do share a prefix and the dynamic program stays
    valid -- which would NOT hold under ``legacy``, where moving a boundary
    re-tokenises both neighbours.

    Note ``token_cuts=True`` needs ``force_word_start=False`` at inference, or
    decoding re-imposes the very constraint training just relaxed.
    """
    starts = sorted(set(word_starts) | {0, n_tokens})
    if side not in ("both", "later", "earlier"):
        raise ValueError(f"side must be 'both', 'later' or 'earlier', got {side!r}")

    if band_unit == "chunk":
        # Band counted in CHUNKS, per token: a token may be emitted at most ``band``
        # chunks away from where the aligner put it. Chunk t may therefore take
        # everything the previous B chunks held, or give everything to the next B --
        # so the cut ranges between the aligner's cuts B chunks either side, and EVERY
        # token index in between is legal. The number of tokens that move is NOT
        # bounded; only how far each one moves. This is a strictly different
        # parametrisation from the word band, not a rescaling of it.
        T = len(aligner_cuts)
        out = []
        for t in range(T):
            u = aligner_cuts[t]
            if band <= 0 or t == 0:
                # Chunk 0 always starts at token 0. The DP would mask any other cut
                # (alpha[0, u != 0] = -inf), but an unpruned candidate still costs a
                # real branch segment and its forward, so drop it here.
                out.append([u])
                continue
            lo = aligner_cuts[max(0, t - band)] if side in ("both", "later") else u
            if side in ("both", "earlier"):
                hi = aligner_cuts[t + band] if t + band < T else n_tokens
            else:
                hi = u
            lo, hi = max(0, min(lo, hi)), min(n_tokens, max(lo, hi))
            out.append(list(range(lo, hi + 1)))
        return out

    out: List[List[int]] = []
    for u in aligner_cuts:
        if band <= 0:
            out.append([u])
            continue
        i = bisect.bisect_left(starts, u)
        if side == "both":
            lo, hi = max(0, i - band), min(len(starts), i + band + 1)
        elif side == "later":
            # A word may be emitted LATER than the aligner placed it, never
            # earlier. The cut INDEX therefore moves DOWN: pulling cut[t] back
            # makes chunk t start sooner, which is the same thing as the previous
            # chunk giving up its trailing word.
            lo, hi = max(0, i - band), min(len(starts), i + 1)
        else:  # "earlier"
            lo, hi = i, min(len(starts), i + band + 1)
        window = sorted(set(starts[lo:hi]) | {u})
        if token_cuts and window:
            # The WORD window sets the reach; inside it every token boundary is a
            # legal cut. ``u`` is already in `window`, so the span never shrinks
            # below the word-granular candidate set.
            cands = list(range(min(window), max(window) + 1))
        else:
            cands = window
        out.append([c for c in cands if 0 <= c <= n_tokens])
    return out


def build_twod_branch_mask(
    branch_prefix: Tensor,
    branch_valid: Tensor,
    spine_len: int,
    dtype: torch.dtype,
    branch_is_audio: Optional[Tensor] = None,
) -> Tensor:
    """4D additive mask for the branch pass, over ``[spine cache | own tokens]``.

    Branch ``k``'s query at offset ``j`` may attend:

    * spine key ``i`` iff ``i < branch_prefix[k]`` -- spine positions equal their
      index, so this selects exactly ``instruction + w_1..w_{k-1}``;
    * own key ``jj`` iff ``jj <= j`` and ``jj`` is not padding;
    * own key ``jj`` iff both ``j`` and ``jj`` are audio, when ``branch_is_audio``
      is given -- the 2-D counterpart of the bidirectional-audio rule in
      :func:`build_script_mask`, and it must be passed here whenever it is passed
      there or the two layouts stop being equivalent.

    Args:
        branch_prefix: (N,) history-prefix length per branch.
        branch_valid: (N, b) False at right-padding.
        spine_len: width of the spine cache the branches attend. In a batch this
            is the PADDED spine length, not any one utterance's own length;
            padded columns are excluded regardless, because
            ``branch_prefix`` never exceeds the real spine length.
        dtype: floating dtype for the additive mask.
        branch_is_audio: (N, b) True at audio slots, or ``None`` for causal-only.

    Returns:
        (N, 1, b, P + b), ``0`` where allowed and ``finfo(dtype).min`` where not.
    """
    N, b = branch_valid.shape
    device = branch_valid.device
    neg = torch.finfo(dtype).min

    spine_idx = torch.arange(spine_len, device=device)[None, :]  # (1, P)
    to_spine = spine_idx < branch_prefix[:, None]  # (N, P)
    to_spine = to_spine[:, None, :].expand(N, b, spine_len)

    q = torch.arange(b, device=device)[:, None]
    kv = torch.arange(b, device=device)[None, :]
    causal = (kv <= q)[None, :, :].expand(N, b, b)  # (N, b, b)
    if branch_is_audio is not None:
        causal = causal | (branch_is_audio[:, :, None] & branch_is_audio[:, None, :])
    to_own = causal & branch_valid[:, None, :]

    allowed = torch.cat([to_spine, to_own], dim=-1)  # (N, b, P + b)
    additive = torch.zeros_like(allowed, dtype=dtype).masked_fill(~allowed, neg)
    return additive.unsqueeze(1)  # (N, 1, b, P + b)


@dataclass
class BatchedTwoDChunk:
    """A batch of :class:`TwoDChunkExample`, padded on every ragged axis.

    Spines are padded to ``P``; branches to ``N`` per utterance and ``b`` per
    branch. The spine pass runs for the whole batch at once, but the branch pass
    must run PER UTTERANCE, because branch ``k`` of utterance ``i`` may only see
    utterance ``i``'s spine cache -- and the broadcast that makes cache sharing
    free is a stride-0 view that cannot be reshaped across utterances without
    materialising it.
    """

    spine_ids: Tensor  # (B, P)
    spine_positions: Tensor  # (B, P)
    spine_valid: Tensor  # (B, P)
    branch_ids: Tensor  # (B, N, b)
    branch_positions: Tensor  # (B, N, b)
    branch_frame_index: Tensor  # (B, N, b)
    branch_targets: Tensor  # (B, N, b)
    branch_valid: Tensor  # (B, N, b)
    branch_prefix: Tensor  # (B, N)
    branch_counts: Tensor  # (B,) real branches per utterance
    spine_lens: Tensor  # (B,)


def collate_twod_chunk_examples(examples: List[TwoDChunkExample], pad_id: int) -> BatchedTwoDChunk:
    """Pad a list of :class:`TwoDChunkExample` into a batch."""
    B = len(examples)
    P = max(int(e.spine_ids.numel()) for e in examples)
    N = max(int(e.branch_ids.shape[0]) for e in examples)
    b = max(int(e.branch_ids.shape[1]) for e in examples)

    def _spine(attr, fill, dtype):
        out = torch.full((B, P), fill, dtype=dtype)
        for i, e in enumerate(examples):
            v = getattr(e, attr)
            out[i, : v.numel()] = v.to(dtype)
        return out

    def _branch(attr, fill, dtype):
        out = torch.full((B, N, b), fill, dtype=dtype)
        for i, e in enumerate(examples):
            v = getattr(e, attr)
            out[i, : v.shape[0], : v.shape[1]] = v.to(dtype)
        return out

    spine_valid = torch.zeros((B, P), dtype=torch.bool)
    branch_valid = torch.zeros((B, N, b), dtype=torch.bool)
    prefix = torch.zeros((B, N), dtype=torch.long)
    for i, e in enumerate(examples):
        spine_valid[i, : e.spine_ids.numel()] = True
        branch_valid[i, : e.branch_valid.shape[0], : e.branch_valid.shape[1]] = e.branch_valid
        prefix[i, : e.branch_prefix.numel()] = e.branch_prefix

    return BatchedTwoDChunk(
        spine_ids=_spine("spine_ids", pad_id, torch.long),
        spine_positions=_spine("spine_positions", 0, torch.long),
        spine_valid=spine_valid,
        branch_ids=_branch("branch_ids", pad_id, torch.long),
        branch_positions=_branch("branch_positions", 0, torch.long),
        branch_frame_index=_branch("branch_frame_index", -1, torch.long),
        branch_targets=_branch("branch_targets", IGNORE_INDEX, torch.long),
        branch_valid=branch_valid,
        branch_prefix=prefix,
        branch_counts=torch.tensor([e.branch_ids.shape[0] for e in examples], dtype=torch.long),
        spine_lens=torch.tensor([e.spine_len for e in examples], dtype=torch.long),
    )


def build_spine_mask(spine_positions: Tensor, spine_valid: Tensor, dtype: torch.dtype) -> Tensor:
    """(B, 1, P, P) causal mask for the spine pass, with padding blocked.

    The spine is a plain causal text stream -- exactly its role in the flat
    layout, where it attends only itself.
    """
    q = spine_positions[:, :, None]
    k = spine_positions[:, None, :]
    allowed = (k <= q) & spine_valid[:, None, :]
    return torch.zeros_like(allowed, dtype=dtype).masked_fill(~allowed, torch.finfo(dtype).min).unsqueeze(1)


def broadcast_spine_cache(cache, utterance: int, n_branches: int, spine_len: Optional[int] = None):
    """View utterance ``i``'s spine K/V as a batch of ``n_branches`` copies.

    Returns a shallow copy holding stride-0 expansions, so the K/V are SHARED by
    every branch rather than duplicated. Materialising them instead would cost
    more than the whole 2-D layout saves, so the stride is asserted.

    ``spine_len`` trims the cache to this utterance's REAL spine length. The
    batched spine forward pads every utterance to the batch maximum, and those
    padded columns must not reach the branches: they carry no information (the
    branch mask forbids them anyway) but their presence makes the cache width
    disagree with what the attention implementation derives, and the width has to
    match exactly.
    """
    import copy as _copy

    out = _copy.copy(cache)
    out.layers = [_copy.copy(layer) for layer in cache.layers]
    for layer in out.layers:
        k, v = layer.keys, layer.values
        if spine_len is not None:
            k, v = k[:, :, :spine_len], v[:, :, :spine_len]
        layer.keys = k[utterance : utterance + 1].expand(n_branches, -1, -1, -1)
        layer.values = v[utterance : utterance + 1].expand(n_branches, -1, -1, -1)
        # Expanding to a single row is a no-op, so stride-0 is only meaningful
        # (and only required) when there is more than one branch to share with.
        if n_branches > 1 and layer.keys.stride()[0] != 0:  # pragma: no cover
            raise RuntimeError("spine cache was copied instead of broadcast across branches")
    return out


@dataclass
class SeparateChunkExample:
    """One standalone per-chunk example — the reference formulation.

    ``[instruction w_1..w_{k-1}] <vs> audio_window <ve> w_k <eot>`` under plain
    causal attention, with ``position_ids = 0..L-1``. Used only by the parity
    test: the packed branch's logits must match this example's.

    Attributes:
        input_ids: (L,) token ids; audio slots hold ``AUDIO_TOKEN_IDX``.
        target_ids: (L,) next-token targets (``IGNORE_INDEX`` outside the words).
        is_audio: (L,) True at audio-frame positions.
        audio_frame_index: (L,) global encoder-frame index at audio slots, -1 elsewhere.
        branch_start: index where this example's branch begins (audio + words + eot).
        position_ids: (L,) RoPE positions. Under ``branch`` these are 0..L-1; under
            ``continuous`` the branch is shifted so its words land on their
            transcript positions, so they must be passed explicitly -- comparing a
            packed branch against a standalone forward that defaulted to 0..L-1
            would silently compare two different position geometries.
    """

    input_ids: Tensor
    target_ids: Tensor
    is_audio: Tensor
    audio_frame_index: Tensor
    branch_start: int
    position_ids: Tensor
    audio_window_end: Optional[Tensor] = None


def build_separate_chunk_examples(
    instruction_ids: List[int],
    chunks: List[ChunkSpec],
    vision_start_id: int,
    vision_end_id: int,
    eot_id: int,
    supervise_eot: bool = True,
    audio_history_chunks: int = 0,
    audio_window_frames: int = 0,
    gate_in_history: bool = False,
    position_scheme: str = BRANCH_SCHEME,
    compress_audio: bool = False,
) -> List[SeparateChunkExample]:
    """Build the standalone per-chunk examples the packed layout must reproduce.

    This is the naive O(N^2) formulation — one independent sequence per chunk,
    each re-materializing the whole history. It exists as the ground truth for
    :func:`build_packed_chunk_example`; the parity test forwards both and
    asserts the branch logits agree.
    """
    m = len(instruction_ids)
    prefix_lens: List[int] = []
    frame_starts: List[int] = []
    running = m
    running_frames = 0
    for ch in chunks:
        prefix_lens.append(running)
        frame_starts.append(running_frames)
        running += len(spine_contribution(ch, gate_in_history))
        running_frames += ch.audio_len

    history: List[int] = list(instruction_ids)
    out: List[SeparateChunkExample] = []
    for kc, ch in enumerate(chunks):
        win_end = frame_starts[kc] + ch.audio_len
        win_start = audio_window_start(kc, frame_starts, audio_history_chunks, win_end, audio_window_frames)
        window_frames = list(range(win_start, win_end))
        window_len = 1 if compress_audio else len(window_frames)

        branch_words = list(ch.target_ids)
        if ch.gate_id is not None:
            branch_words = [ch.gate_id] + branch_words
        prefix = list(history)
        branch_start = len(prefix)

        ids = prefix + [vision_start_id] + [AUDIO_TOKEN_IDX] * window_len + [vision_end_id]
        aud = [False] * len(prefix) + [False] + [True] * window_len + [False]
        fidx = [-1] * len(prefix) + [-1] + ([win_start] if compress_audio else window_frames) + [-1]
        wend = [-1] * len(ids)
        if compress_audio:
            wend[len(prefix) + 1] = win_end
        ids.extend(branch_words)
        aud.extend([False] * len(branch_words))
        fidx.extend([-1] * len(branch_words))
        wend.extend([-1] * len(branch_words))
        ids.append(eot_id)
        aud.append(False)
        fidx.append(-1)
        wend.append(-1)

        # Positions: history keeps 0..pref-1; the branch starts per the scheme.
        b0 = branch_position_start(len(prefix), window_len, position_scheme)
        _sep_positions = list(range(len(prefix))) + [b0 + o for o in range(len(ids) - len(prefix))]
        _shift = -min(_sep_positions) if min(_sep_positions) < 0 else 0
        if _shift:
            _sep_positions = [q + _shift for q in _sep_positions]
        tgt = [IGNORE_INDEX] * len(ids)
        ve_idx = branch_start + 1 + window_len
        for j, tok in enumerate(branch_words):
            tgt[ve_idx + j] = tok
        if supervise_eot:
            tgt[ve_idx + len(branch_words)] = eot_id

        out.append(
            SeparateChunkExample(
                input_ids=torch.tensor(ids, dtype=torch.long),
                target_ids=torch.tensor(tgt, dtype=torch.long),
                is_audio=torch.tensor(aud, dtype=torch.bool),
                audio_frame_index=torch.tensor(fidx, dtype=torch.long),
                branch_start=branch_start,
                position_ids=torch.tensor(_sep_positions, dtype=torch.long),
                audio_window_end=torch.tensor(wend, dtype=torch.long) if compress_audio else None,
            )
        )
        history.extend(spine_contribution(ch, gate_in_history))

    return out


@torch.no_grad()
def emission_penalty_at(k: int, lam: float = 0.0, schedule: Optional[Sequence[float]] = None) -> float:
    """Penalty for emitting the ``k``-th word (0-based) of a chunk.

    Default form is a LINEAR ramp with a single knob: ``k * lam``. The first word
    of a chunk is always free and each additional one costs ``lam`` more, which
    is the shape the measurement suggests -- on AMI the chance that an emitted
    word is an insertion climbs steadily with its position in the chunk (1.94% at
    the first word to 2.54% at the last; 1.31x, z=4.1).

    ``schedule`` overrides ``lam`` with explicit per-position values (last entry
    repeating). Kept for ablations -- notably the inverse ramp that showed
    position carries no usable signal -- but ``lam`` is the interface to use.
    """
    if schedule:
        return float(schedule[k]) if k < len(schedule) else float(schedule[-1])
    return k * float(lam)


def batched_stream_decode_script(
    llm,
    embed_tokens: Callable[[Tensor], Tensor],
    instruction_ids_list: List[List[int]],
    frames_list: List[Tensor],
    chunk_size: int,
    vision_start_id: int,
    vision_end_id: int,
    eot_id: int,
    pad_id: int,
    max_new_tokens: int = 64,
    device: Optional[torch.device] = None,
    audio_history_chunks: int = 0,
    audio_window_frames: int = 0,
    max_history_tokens: int = 0,
    return_chunk_ids: bool = False,
    is_word_start: Optional[Callable[[int], bool]] = None,
    insert_word_start_id: Optional[int] = None,
    read_id: Optional[int] = None,
    write_id: Optional[int] = None,
    gate_in_history: bool = False,
    bidirectional_audio: bool = False,
    emission_penalty_lambda: float = 0.0,
    emission_penalty: Optional[Sequence[float]] = None,
    position_scheme: str = BRANCH_SCHEME,
    window_compressor: Optional[Callable[[Tensor, Tensor], Tensor]] = None,
    chat_fusion=None,
    fusion_lam: float = 0.5,
    fusion_margin_threshold: float = float("inf"),
    fusion_stats=None,
    fusion_skip_threshold: float = float("inf"),
    fusion_skipped=None,
    rolling_history_tokens: int = 0,
    modality_ctx: Optional[Callable[..., ContextManager]] = None,
    audio_tower: Optional[Callable[[Tensor, Tensor], Tensor]] = None,
):
    """Batched greedy SCRIPT decode for ``B`` utterances at once.

    Chunk-synchronous: for chunk index ``k`` every still-active stream is decoded
    together. Per chunk each stream is shown its *plain-text history* plus that
    chunk's audio window — exactly the training conditioning
    ``p(words_k | text_history_<k, audio_k)`` — built as::

        [instruction] [emitted words so far] <vs> [audio window] <ve> -> words

    Because the history is compact text rather than audio, re-prefilling it each
    chunk is cheap. That avoids the fragile variable-length KV surgery a
    persistent per-stream spine cache would need across a batch, while keeping
    ``position_ids`` contiguous per stream exactly as in training.

    SCRIPT emits whole words per chunk and the history already holds the previous
    chunk's finished words, so a chunk's FIRST decoded token should begin a new
    word; otherwise it merges onto the previous one ("border ruffian" ->
    "bordereruffian"). This is not enforced by restricting what the model may
    emit (which can starve a chunk into emitting nothing). Instead the model
    decodes freely and, when a chunk's first token is not a word start,
    ``insert_word_start_id`` (a leading-space token) is inserted in front of it.
    Both arguments are no-ops unless ``is_word_start`` is given.

    Args:
        llm: causal LM accepting ``inputs_embeds`` / ``attention_mask`` /
            ``position_ids`` and returning ``logits`` with a KV cache.
        embed_tokens: token-id -> embedding lookup.
        instruction_ids_list: per-utterance instruction token ids.
        frames_list: per-utterance ``(T_enc_b, H)`` encoder frame embeddings.
        chunk_size: encoder frames per chunk.
        vision_start_id / vision_end_id / eot_id / pad_id: delimiter / end / pad ids.
        max_new_tokens: max tokens decoded per chunk per stream.
        audio_history_chunks: ``M`` — must match the training setting.
        audio_window_frames: ``F`` — fixed-frame window; must match training.
        window_compressor: if given, each branch's window is collapsed to ONE audio
            slot by ``window_compressor(frames (N, W, H), valid (N, W)) -> (N, 1, H)``
            instead of being unrolled. Must be the module training used. Frames past
            the end of the real audio (the final partial chunk) are marked invalid,
            matching the model's training-side mask.
        modality_ctx: if given, every LLM call runs inside ``modality_ctx(q_is_audio, k_is_audio, k_valid)`` -- the
            context that makes the lower layers two-stream (text-blind) exactly as in training. ``q_is_audio`` is
            ``(na, Lq)`` for the rows being fed and ``k_is_audio`` / ``k_valid`` are ``(na, Lk)`` over the whole cache.
        audio_tower: if given (needs ``modality_ctx``), the AUDIO stream of the lower layers is run on the utterance's
            frames so far each chunk, ``audio_tower(frames (na, Lp, H), lens (na,)) -> (na, Lp, H)``, and the rows of
            the current chunk are injected at the layer where the streams meet (``modality_ctx(..., inject=...)``).
            Frames past the real audio are zero rows, as in training. Needs ``audio_history_chunks == 0``.
        max_history_tokens: if ``> 0``, cap the CONDITIONING history to the most
            recent N emitted tokens (the instruction is always kept). Bounds the
            per-chunk prefill so cost is linear rather than quadratic in
            duration; all emitted tokens are still returned.
        rolling_history_tokens: if ``> 0``, keep only the most recent N transcript
            tokens at every prediction, including tokens from the current chunk.
            Instruction and audio stay visible. Rebuild the cache when the window
            moves so retained states cannot carry discarded text forward.
        return_chunk_ids: also return, per emitted token, the chunk index during
            which it was decoded (used for word-level emission-latency metrics).

    Returns:
        ``B`` lists of emitted token ids (flattened across chunks, ``eot``
        excluded), or ``(emitted, chunk_ids)`` when ``return_chunk_ids``.
    """
    if rolling_history_tokens < 0:
        raise ValueError("rolling_history_tokens must be nonnegative")
    if rolling_history_tokens and (
        max_history_tokens or chat_fusion is not None or read_id is not None or write_id is not None
    ):
        raise ValueError(
            "rolling_history_tokens cannot be combined with max_history_tokens, CHAT fusion, or read/write gates"
        )

    B = len(frames_list)
    if B == 0:
        return ([], []) if return_chunk_ids else []
    if device is None:
        device = frames_list[0].device
    H = frames_list[0].shape[-1]
    dtype = embed_tokens(torch.zeros(1, 1, dtype=torch.long, device=device)).dtype

    n_frames = [int(f.shape[0]) for f in frames_list]
    num_chunks = [math.ceil(n / chunk_size) if n > 0 else 0 for n in n_frames]
    max_chunks = max(num_chunks) if B else 0
    M = max(int(audio_history_chunks), 0)
    F = max(int(audio_window_frames), 0)
    # At inference every chunk is exactly ``chunk_size`` frames (the final one is
    # zero-padded up to it below), so chunk starts are a simple arithmetic run.
    _chunk_starts = [k * chunk_size for k in range(max_chunks)]

    emitted: List[List[int]] = [[] for _ in range(B)]
    chunk_ids: List[List[int]] = [[] for _ in range(B)]

    key_audio_box = [None]  # audio mask over the CURRENT cache's keys; the step loop extends it with text
    tower_rows_box = [None]  # per active stream: audio-stream hidden rows of the current chunk (audio_tower mode)
    if audio_tower is not None and (modality_ctx is None or M != 0 or F != 0):
        raise ValueError("audio_tower needs modality_ctx and audio_history_chunks == 0 with no fixed window")

    def prefill(seqs, chunk_frames, generated_lengths):
        """Build a fresh cache for instruction, text history, audio, and any current text."""
        na = len(seqs)
        L = max(len(s) for s in seqs)
        max_c = max(int(fr.shape[0]) for fr in chunk_frames)

        # Left-pad so the final column predicts the next token for every row.
        # It holds <ve> at chunk start and the last generated token on rebuilds.
        input_tokens = torch.full((na, L), pad_id, dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            input_tokens[i, L - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)

        audio_embs = torch.zeros(na, max_c, H, dtype=dtype, device=device)
        for i, fr in enumerate(chunk_frames):
            audio_embs[i, : fr.shape[0]] = fr

        # Fill the AUDIO_TOKEN_IDX slots (per-row cumsum gather — within one chunk
        # the window frames are contiguous, so a cumsum is exact).
        audio_mask = input_tokens == AUDIO_TOKEN_IDX
        text_tokens = input_tokens.where(~audio_mask, torch.zeros_like(input_tokens))
        text_embeds = embed_tokens(text_tokens)
        frame_idx = audio_mask.long().cumsum(dim=1) - 1
        gather_idx = frame_idx.clamp(min=0).unsqueeze(-1).expand(na, L, H)
        audio_at = torch.gather(audio_embs, dim=1, index=gather_idx)
        embeds = torch.where(audio_mask.unsqueeze(-1), audio_at, text_embeds)

        valid = input_tokens != pad_id  # (na, L)

        # Prefill mask. Normally a 2-D validity mask is enough and HF derives the
        # causal rule itself; with bidirectional audio we must hand it an explicit
        # 4-D mask, because the rule is no longer causal. Every frame of this
        # chunk is already in this one prefill call, so the block can attend
        # itself both ways in a single pass -- the KV entries are then frozen and
        # the generated words read them causally, exactly as before.
        if bidirectional_audio:
            neg = torch.finfo(dtype).min
            tri = torch.ones(L, L, dtype=torch.bool, device=device).tril()[None]  # (1, L, L)
            allow = (tri | (audio_mask[:, :, None] & audio_mask[:, None, :])) & valid[:, None, :]
            prefill_mask = torch.zeros(na, 1, L, L, dtype=dtype, device=device).masked_fill(~allow[:, None], neg)
        else:
            prefill_mask = valid.long()

        position_ids = (valid.long().cumsum(dim=1) - 1).clamp(min=0)
        if position_scheme == CONTINUOUS_SCHEME:
            # Text stays one continuous run: the words this chunk emits carry on
            # from the history, and <vs>/audio/<ve> are placed BEFORE them, so the
            # audio overlaps the history tail instead of displacing the text.
            hist_len = valid.long().sum(dim=1) - (
                1 + torch.tensor([int(fr.shape[0]) for fr in chunk_frames], device=device) + 1
            )
            for i, num_generated in enumerate(generated_lengths):
                h = int(hist_len[i]) - num_generated
                c = int(chunk_frames[i].shape[0])
                tail = torch.arange(-(c + 2), 0, device=device) + h
                audio_end = L - num_generated
                position_ids[i, audio_end - (c + 2) : audio_end] = tail
                if num_generated:
                    position_ids[i, audio_end:] = torch.arange(num_generated, device=device) + h
            position_ids = position_ids - position_ids.min(dim=1, keepdim=True).values
        cur_pos = position_ids[:, -1] + 1  # (na,)

        ctx_kwargs = {}
        if tower_rows_box[0] is not None:
            rows = torch.zeros(na, max_c, H, dtype=dtype, device=device)
            for i, r in enumerate(tower_rows_box[0]):
                rows[i, : r.shape[0]] = r
            ctx_kwargs["inject"] = torch.gather(rows, dim=1, index=gather_idx)
        with modality_ctx(audio_mask, audio_mask, valid, **ctx_kwargs) if modality_ctx is not None else nullcontext():
            out = llm(
                inputs_embeds=embeds,
                attention_mask=prefill_mask,
                position_ids=position_ids,
                use_cache=True,
                return_dict=True,
            )
        key_audio_box[0] = audio_mask
        return out.past_key_values, out.logits[:, -1], valid.long(), cur_pos

    for k in range(max_chunks):
        active = [b for b in range(B) if k < num_chunks[b]]

        # ---- ON-DEMAND FUSION -------------------------------------------
        # Decode the chunk with CHAT alone first. Streams whose weakest step
        # cleared the threshold keep those tokens and never build a SCRIPT
        # prompt at all; only the unsure ones fall through to the fused path
        # below. Safe per chunk because SCRIPT holds no state across chunk
        # boundaries -- its prompt is rebuilt from text history each time.
        if chat_fusion is not None and fusion_skip_threshold != float("inf") and active:
            from nemo.collections.speechlm2.parts.chat_fusion import chat_only_chunk

            pre_toks, pre_worst = chat_only_chunk(
                chat_fusion,
                active,
                k,
                [list(emitted[b]) for b in active],
                max_new_tokens=max_new_tokens,
                margin_threshold=fusion_skip_threshold,
            )
            kept, unsure = [], []
            for i, b in enumerate(active):
                if pre_worst[i] >= fusion_skip_threshold:
                    emitted[b].extend(pre_toks[i])
                    kept.append(b)
                else:
                    unsure.append(b)
            if fusion_skipped is not None:
                fusion_skipped["skipped"] = fusion_skipped.get("skipped", 0) + len(kept)
                fusion_skipped["total"] = fusion_skipped.get("total", 0) + len(active)
            active = unsure
            if not active:
                continue
        # -----------------------------------------------------------------
        if not active:
            break
        na = len(active)

        # --- per-stream prefill: instruction + history + <vs> audio_k <ve> ---
        seqs: List[List[int]] = []
        chunk_frames: List[Tensor] = []
        histories: List[List[int]] = []
        history_limit = rolling_history_tokens or max_history_tokens
        win_frames: List[Tensor] = []  # compress mode: raw windows, compressed in one batch below
        win_valid: List[int] = []
        for b in active:
            win_end = (k + 1) * chunk_size
            # Same rule as the training packer, via the shared helper, so the
            # window cannot drift between training and inference.
            win_start = audio_window_start(k, _chunk_starts, M, win_end, F)
            fr = frames_list[b][win_start:win_end].to(device=device, dtype=dtype)
            # Match TRAINING exactly on the FINAL (partial) chunk. In training every
            # chunk's audio turn is a full ``chunk_size`` frames and the slots past the
            # real audio are ZERO-filled by the gather in the model's indexed embed
            # builder, so a branch always has a full-length window ending in trailing
            # silence. A raw slice here would truncate that tail, changing both the
            # audio-token count and the end-of-audio cue relative to training.
            want = win_end - win_start
            n_real = int(fr.shape[0])
            if fr.shape[0] < want:
                fr = torch.cat([fr, fr.new_zeros(want - fr.shape[0], fr.shape[1])], dim=0)
            if window_compressor is not None:
                win_frames.append(fr)
                win_valid.append(n_real)
                fr = fr[:1]  # placeholder, replaced by the compressed slot below
            c = int(fr.shape[0])

            hist = emitted[b]
            if history_limit and len(hist) > history_limit:
                hist = hist[-history_limit:]
            histories.append(hist)
            seqs.append(
                list(instruction_ids_list[b])
                + list(hist)
                + [vision_start_id]
                + [AUDIO_TOKEN_IDX] * c
                + [vision_end_id]
            )
            chunk_frames.append(fr)

        if window_compressor is not None:
            wmax = max(int(w.shape[0]) for w in win_frames)
            wf = torch.zeros(na, wmax, H, dtype=dtype, device=device)
            wv = torch.zeros(na, wmax, dtype=torch.bool, device=device)
            for i, (w, nv) in enumerate(zip(win_frames, win_valid)):
                wf[i, : w.shape[0]] = w
                wv[i, :nv] = True
            z = window_compressor(wf, wv)  # (na, 1, H)
            chunk_frames = [z[i] for i in range(na)]

        if audio_tower is not None:
            ends = [min((k + 1) * chunk_size, n_frames[b]) for b in active]
            Lp = max(ends)
            prefix = torch.zeros(na, Lp, H, dtype=dtype, device=device)
            for i, b in enumerate(active):
                prefix[i, : ends[i]] = frames_list[b][: ends[i]].to(device=device, dtype=dtype)
            hid = audio_tower(prefix, torch.tensor(ends, device=device))  # (na, Lp, H)
            tower_rows_box[0] = []
            for i, b in enumerate(active):
                lo = k * chunk_size
                row = hid.new_zeros(chunk_size, H)  # frames past the real audio stay zero, as in training
                row[: ends[i] - lo] = hid[i, lo : ends[i]]
                tower_rows_box[0].append(row)
        cache, logits, attn_running, cur_pos = prefill(seqs, chunk_frames, [0] * na)

        finished = [False] * na
        words: List[List[int]] = [[] for _ in range(na)]
        # Words already emitted by THIS chunk, per stream -- the index the
        # position-dependent penalty is keyed on.
        n_emitted = [0] * na
        for token_index in range(max_new_tokens):
            if chat_fusion is not None:
                # CHUNK-SYNCHRONOUS JOINT DECODING. Both models are standing on
                # the same (chunk, history) here -- chunk k, and each stream's
                # own emitted prefix -- which is the whole reason their
                # log-probs can be added: they are predicting the next piece of
                # the same tokenization of the same words.
                #
                # Placed BEFORE the emission penalty so the penalty biases the
                # COMBINED distribution. After it, fusion would overwrite the
                # eot column the penalty had just adjusted.
                from nemo.collections.speechlm2.parts.chat_fusion import fuse_into_script_logits

                prefixes = [list(emitted[b]) + list(words[i]) for i, b in enumerate(active)]
                chat_lp = chat_fusion.logprobs(active, k, prefixes)
                logits = fuse_into_script_logits(
                    logits,
                    chat_lp,
                    fusion_lam,
                    eot_id,
                    veto_ids=(vision_start_id, vision_end_id),
                    margin_threshold=fusion_margin_threshold,
                    stats=fusion_stats,
                )
            if emission_penalty or emission_penalty_lambda:
                # Bias <eot> rather than suppressing every word token: the choice
                # at each step is "another word or stop", so a bonus on stop is
                # exactly a per-emission insertion penalty, and it leaves the
                # relative ordering of the word tokens untouched.
                bonus = torch.tensor(
                    [emission_penalty_at(n_emitted[i], emission_penalty_lambda, emission_penalty) for i in range(na)],
                    device=logits.device,
                    dtype=logits.dtype,
                )
                logits = logits.clone()
                logits[:, eot_id] = logits[:, eot_id] + bonus
            nxt = logits.argmax(dim=-1)  # (na,)
            for i in range(na):
                if finished[i]:
                    continue
                tid = int(nxt[i].item())
                if tid == eot_id:
                    finished[i] = True
                else:
                    words[i].append(tid)
                    # Count WORDS, not tokens: the penalty schedule is indexed by
                    # word position, matching how the insertion study measured it.
                    if is_word_start is None or is_word_start(tid):
                        n_emitted[i] += 1
            if all(finished):
                break
            if rolling_history_tokens and token_index + 1 == max_new_tokens:
                break
            if rolling_history_tokens and any(
                not finished[i] and len(histories[i]) + len(words[i]) > rolling_history_tokens for i in range(na)
            ):
                # Keep the same layout as initial prefill. Earlier-chunk text
                # stays before the audio; text generated here stays after it.
                rolling_seqs = []
                generated_lengths = []
                for i, b in enumerate(active):
                    new = words[i][-rolling_history_tokens:]
                    previous_count = rolling_history_tokens - len(new)
                    previous = histories[i][-previous_count:] if previous_count else []
                    audio_width = int(chunk_frames[i].shape[0]) + 2
                    rolling_seqs.append(list(instruction_ids_list[b]) + previous + seqs[i][-audio_width:] + new)
                    generated_lengths.append(len(new))
                cache, logits, attn_running, cur_pos = prefill(rolling_seqs, chunk_frames, generated_lengths)
                continue
            feed = nxt.clone()
            for i in range(na):
                if finished[i]:
                    feed[i] = eot_id  # harmless filler; the row is ignored downstream
            temb = embed_tokens(feed.unsqueeze(1))  # (na, 1, H)
            attn_running = torch.cat([attn_running, torch.ones(na, 1, dtype=attn_running.dtype, device=device)], dim=1)
            no_audio = torch.zeros(na, 1, dtype=torch.bool, device=device)
            key_audio_box[0] = torch.cat([key_audio_box[0], no_audio], dim=1)
            with modality_ctx(no_audio, key_audio_box[0], attn_running) if modality_ctx is not None else nullcontext():
                out = llm(
                    inputs_embeds=temb,
                    attention_mask=attn_running,
                    position_ids=cur_pos.unsqueeze(1),
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
            cache = out.past_key_values
            cur_pos = cur_pos + 1
            logits = out.logits[:, -1]

        for i, b in enumerate(active):
            toks = words[i]
            # Read/write gate: the branch predicts [gate] w_k <eot>. Split it off
            # the words. A read decision discards anything that followed it -- a
            # chunk that declared silence must not also contribute words.
            gate = None
            if read_id is not None and toks and toks[0] == read_id:
                gate, toks = read_id, []
            elif write_id is not None and toks and toks[0] == write_id:
                gate, toks = write_id, toks[1:]

            # Chunk-start fix-up: guarantee a word boundary without having
            # restricted what the model was allowed to emit. Applied to the first
            # WORD -- the gate is a special token and is never a word start, so
            # testing it here would insert a space in front of the gate instead.
            if (
                insert_word_start_id is not None
                and is_word_start is not None
                and toks
                and emitted[b]
                and not is_word_start(toks[0])
            ):
                toks = [insert_word_start_id] + toks

            # ``emitted`` is the conditioning history, and must match what the
            # training spine held. With gate_in_history the gate goes back in
            # front; the caller strips gate ids when detokenizing, so the OUTPUT
            # text is unaffected either way.
            if gate_in_history and gate is not None:
                toks = [gate] + toks
            emitted[b].extend(toks)
            chunk_ids[b].extend([k] * len(toks))

    return (emitted, chunk_ids) if return_chunk_ids else emitted
