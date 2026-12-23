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
"""Two-stream streaming ASR by gated cross-attention (prototype).

* TEXT stream: a frozen decoder-only LLM that only ever sees text tokens, so its text ability is untouched.
* AUDIO stream: a separate (trainable, chunk-streaming) encoder. The LLM never runs on audio.
* COUPLING: a gated cross-attention adapter after selected LLM layers. Text hidden states are the queries, encoder
  frames are the keys/values. Each adapter's output is scaled by ``tanh(gate)`` with ``gate = 0`` at init, so the
  model is EXACTLY the frozen LLM at step 0. Two additions were NECESSARY, each shown by a toy that failed without it:
  * a learned per-head bias on the chunk distance ``chunk(q) - chunk(k)`` -- audio keys carry no chunk identity, so
    without it a token cannot tell the new chunk's frames from older ones (copy task: 0.63 vs 1.00 word accuracy);
  * a learned null key/value every token can attend -- otherwise the output is the same mixture of audio values at
    every position of a chunk and the audio can never be "switched off" (end to end: 0/40 vs 34/40 exact transcripts).

Streaming rule. The text sequence is one causal sequence per utterance::

    instruction ... | <c> w w <eot> | <c> <eot> | <c> w <eot> | ...
                        chunk 0        chunk 1       chunk 2

Every token carries the index of the chunk it belongs to (the instruction carries -1). A token may cross-attend
exactly the audio frames of chunks ``<= its own chunk``. ``<c>`` is INJECTED (never predicted) and is the first token of
its chunk, so the state that predicts a chunk's first word already sees that chunk's audio. Because a token's chunk is
fixed by its own position, its cached state never depends on audio that arrives later: training in one pass and
decoding chunk by chunk with a KV cache compute the same thing (tested in ``test_xattn_stream.py``).
"""
import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

IGNORE = -100


# ----------------------------------------------------------------------------------------------------------------
# Text sequence
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class TextExample:
    input_ids: Tensor  # (T,)
    chunk_ids: Tensor  # (T,) chunk of each token; -1 for the instruction
    labels: Tensor  # (T,) next-token target aligned to the INPUT position (IGNORE where nothing is predicted)


def build_text_example(
    instruction_ids: Sequence[int], chunk_targets: Sequence[Sequence[int]], marker_id: int, eot_id: int
) -> TextExample:
    """``instruction | <c> w.. <eot> | <c> w.. <eot> | ...``. Silent chunks have empty target lists."""
    ids: List[int] = list(instruction_ids)
    chunks: List[int] = [-1] * len(ids)
    labels: List[int] = [IGNORE] * len(ids)
    for k, words in enumerate(chunk_targets):
        body = list(words) + [eot_id]
        seq = [marker_id] + body
        ids += seq
        chunks += [k] * len(seq)
        # position of <c> predicts body[0]; position of body[i] predicts body[i+1]; <eot> predicts nothing
        labels += body[:] + [IGNORE]
        # the line above gave labels for marker + body (len(body)+1 entries): body then IGNORE for the eot input
    return TextExample(torch.tensor(ids), torch.tensor(chunks), torch.tensor(labels))


def example_chunk_targets(ex: TextExample, marker_id: int, eot_id: int) -> Tuple[List[int], List[List[int]]]:
    """Inverse of :func:`build_text_example`: ``(instruction_ids, per-chunk word tokens)`` (silent chunks are ``[]``)."""
    ids, ch = ex.input_ids.tolist(), ex.chunk_ids.tolist()
    instruction = [t for t, c in zip(ids, ch) if c < 0]
    n_chunks = (max(ch) + 1) if ch else 0
    targets: List[List[int]] = [[] for _ in range(n_chunks)]
    for t, c in zip(ids, ch):
        if c >= 0:
            targets[c].append(t)
    for k, seq in enumerate(targets):  # drop the injected <c> in front and the closing <eot>
        if not seq or seq[0] != marker_id or seq[-1] != eot_id:
            raise ValueError(f"chunk {k} is not `<c> ... <eot>`: {seq}")
        targets[k] = seq[1:-1]
    return instruction, targets


def perturb_chunk_targets(
    chunk_targets: Sequence[Sequence[int]],
    is_word_start: Callable[[int], bool],
    p_late: float,
    p_early: float,
    generator: Optional[torch.Generator] = None,
) -> List[List[int]]:
    """A nearby alignment: at each chunk boundary, with prob ``p_late`` the last word of the chunk moves into the next
    chunk, else with prob ``p_early`` the first word of the next chunk moves into this one.

    Whole words only (tokens are grouped at ``is_word_start``) and each word moves at most one chunk, so the word order
    and the number of chunks never change and the result is another valid alignment. ``p_late > p_early`` follows the
    aligner's measured tendency to commit a word a chunk too early. An utterance whose original partition already splits
    a word across chunks is returned unchanged.
    """
    n = len(chunk_targets)
    orig = [list(c) for c in chunk_targets]
    words: List[List] = []  # [tokens, original chunk]
    for c, toks in enumerate(orig):
        for t in toks:
            if is_word_start(t) or not words:
                words.append([[t], c])
            elif words[-1][1] != c:
                return orig  # a word split across chunks: leave the path alone
            else:
                words[-1][0].append(t)
    by_chunk: List[List[int]] = [[] for _ in range(n)]
    for wi, (_, c) in enumerate(words):
        by_chunk[c].append(wi)
    new = [c for _, c in words]
    moved = set()
    draws = torch.rand(max(n - 1, 0), generator=generator).tolist()
    for j, r in enumerate(draws):
        if r < p_late:
            cand, target = (by_chunk[j][-1] if by_chunk[j] else None), j + 1
        elif r < p_late + p_early:
            cand, target = (by_chunk[j + 1][0] if by_chunk[j + 1] else None), j
        else:
            continue
        if cand is None or cand in moved:
            continue
        new[cand] = target
        moved.add(cand)
    if any(a > b for a, b in zip(new, new[1:])):
        return orig  # cannot happen with the rules above; refuse to emit a non-monotone alignment
    out: List[List[int]] = [[] for _ in range(n)]
    for (toks, _), c in zip(words, new):
        out[c] += toks
    return out


# ----------------------------------------------------------------------------------------------------------------
# Visibility mask
# ----------------------------------------------------------------------------------------------------------------
def chunk_visibility(
    q_chunk: Tensor, k_chunk: Tensor, k_valid: Optional[Tensor] = None, left_chunks: int = 0
) -> Tensor:
    """(B, Tq, Tk) bool: token ``q`` may read frame ``k`` iff ``chunk(k) <= chunk(q)`` (and, with ``left_chunks > 0``,
    ``chunk(k) > chunk(q) - left_chunks``). The instruction (chunk -1) reads no audio."""
    qc, kc = q_chunk[:, :, None], k_chunk[:, None, :]
    vis = (kc <= qc) & (qc >= 0)
    if left_chunks > 0:
        vis &= kc > qc - left_chunks
    if k_valid is not None:
        vis &= k_valid[:, None, :]
    return vis


# ----------------------------------------------------------------------------------------------------------------
# Adapter
# ----------------------------------------------------------------------------------------------------------------
class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class GatedCrossAttention(nn.Module):
    """``h + tanh(gate) * W_o attn(norm(h), audio)``. ``gate`` starts at 0 so the adapter is a no-op at init."""

    def __init__(
        self,
        hidden: int,
        audio_dim: int,
        num_heads: int,
        head_dim: Optional[int] = None,
        zero_init: str = "out",
        num_rel: int = 8,
    ):
        super().__init__()
        if zero_init not in ("out", "gate"):
            raise ValueError(f"zero_init must be 'out' or 'gate', got {zero_init!r}")
        head_dim = head_dim or hidden // num_heads
        self.num_heads, self.head_dim = num_heads, head_dim
        self.norm = _RMSNorm(hidden)
        self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(audio_dim, num_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(audio_dim, num_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=False)
        # Audio keys carry no chunk identity, so without this a token cannot tell the NEW chunk's frames from older ones.
        # A learned per-head bias on the chunk distance ``chunk(q) - chunk(k)`` (clamped to ``num_rel``) lets it learn
        # recency; zero-initialised, so it changes nothing at init.
        self.num_rel = num_rel
        self.rel_bias = nn.Parameter(torch.zeros(num_heads, num_rel + 1)) if num_rel > 0 else None
        # A learned NULL key/value every token can always attend. Cross-attention output is otherwise a mixture of the
        # same audio values at every position of a chunk, so a token could never "switch the audio off" (for instance
        # after the chunk's word is out, to let <eot> win), and a token with no visible frame would have nothing to
        # attend at all. The null value is a constant the token can select instead. Zero-init: a no-op at init.
        self.null_k = nn.Parameter(torch.zeros(num_heads, head_dim))
        self.null_v = nn.Parameter(torch.zeros(num_heads, head_dim))
        # Both make the adapter an exact no-op at init. 'gate' (Flamingo): tanh(gate), gate=0 -- at init ONLY the gate
        # gets gradient. 'out' (LoRA-like): o_proj=0, no gate -- o_proj gets gradient at once, then q/k/v follow.
        if zero_init == "gate":
            self.gate = nn.Parameter(torch.zeros(1))
        else:
            self.gate = None
            nn.init.zeros_(self.o_proj.weight)

    def forward(self, h: Tensor, audio: Tensor, vis: Tensor, rel: Optional[Tensor] = None) -> Tensor:
        B, Tq, _ = h.shape
        Tk = audio.shape[1]
        q = self.q_proj(self.norm(h)).view(B, Tq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(audio).view(B, Tk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(audio).view(B, Tk, self.num_heads, self.head_dim).transpose(1, 2)
        k = torch.cat([self.null_k.to(k.dtype)[None, :, None, :].expand(B, -1, 1, -1), k], dim=2)
        v = torch.cat([self.null_v.to(v.dtype)[None, :, None, :].expand(B, -1, 1, -1), v], dim=2)
        vis = F.pad(vis, (1, 0), value=True)  # (B, Tq, 1 + Tk): the null slot is always readable
        mask = vis[:, None]
        if self.rel_bias is not None:
            if rel is None:
                raise ValueError("this adapter has a relative-chunk bias but no chunk distances were given")
            bias = self.rel_bias[:, rel.clamp(0, self.num_rel)].permute(1, 0, 2, 3).to(q.dtype)  # (B, nh, Tq, Tk)
            bias = F.pad(bias, (1, 0), value=0.0)
            mask = torch.zeros_like(bias).masked_fill(~mask, float("-inf")) + bias
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        o = o.transpose(1, 2).reshape(B, Tq, -1)
        out = self.o_proj(o)
        if self.gate is not None:
            out = torch.tanh(self.gate).to(h.dtype) * out
        return h + out


class CrossAttnAdapters(nn.Module):
    """Installs a :class:`GatedCrossAttention` after each chosen decoder layer of a (frozen) HF causal LM.

    The audio, the query chunk ids and the frame chunk ids are published with :meth:`audio` around a forward; a layer
    hook that fires without them raises, so a text-only computation can never pass for the real model.
    """

    def __init__(
        self,
        layers: nn.ModuleList,
        layer_ids: Sequence[int],
        audio_dim: int,
        num_heads: int,
        left_chunks: int = 0,
        zero_init: str = "out",
        num_rel: int = 8,
    ):
        super().__init__()
        hidden = layers[0].self_attn.q_proj.in_features
        ref = layers[0].self_attn.q_proj.weight
        self.layer_ids = list(layer_ids)
        self.left_chunks = left_chunks
        self.adapters = nn.ModuleDict(
            {
                str(i): GatedCrossAttention(hidden, audio_dim, num_heads, zero_init=zero_init, num_rel=num_rel).to(
                    device=ref.device, dtype=ref.dtype
                )
                for i in layer_ids
            }
        )
        self._ctx: Optional[Dict[str, Tensor]] = None
        self._handles = [layers[i].register_forward_hook(self._hook(str(i))) for i in layer_ids]

    def _hook(self, key: str):
        def hook(module, args, output):
            if self._ctx is None:
                raise RuntimeError("a cross-attention layer ran without audio published via CrossAttnAdapters.audio()")
            h = output[0] if isinstance(output, tuple) else output
            new = self.adapters[key](h, self._ctx["audio"].to(h.dtype), self._ctx["vis"], self._ctx["rel"])
            return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

        return hook

    @contextmanager
    def audio(
        self, audio: Tensor, frame_chunk: Tensor, q_chunk: Tensor, frame_valid: Optional[Tensor] = None
    ) -> Iterator[None]:
        """``audio`` (B, Tk, D) encoder frames, ``frame_chunk`` (B, Tk), ``q_chunk`` (B, Tq) for the tokens being run."""
        vis = chunk_visibility(q_chunk, frame_chunk, frame_valid, self.left_chunks)
        rel = q_chunk[:, :, None] - frame_chunk[:, None, :]
        self._ctx = {"audio": audio, "vis": vis, "rel": rel}
        try:
            yield
        finally:
            self._ctx = None

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


def freeze_except_adapters(llm: nn.Module, adapters: CrossAttnAdapters) -> int:
    """Freeze the whole LLM; only the adapters train. Returns the trainable parameter count."""
    for p in llm.parameters():
        p.requires_grad_(False)
    for p in adapters.parameters():
        p.requires_grad_(True)
    return sum(p.numel() for p in adapters.parameters())


# ----------------------------------------------------------------------------------------------------------------
# Batching + training forward
# ----------------------------------------------------------------------------------------------------------------
NEVER = 1 << 30  # chunk id of padded audio frames: larger than any real chunk, so never visible


@dataclass
class XAttnBatch:
    input_ids: Tensor  # (B, T) text tokens, right-padded
    chunk_ids: Tensor  # (B, T) -1 for instruction and padding
    labels: Tensor  # (B, T) IGNORE where nothing is predicted
    frame_chunk: Tensor  # (B, Tk) chunk of each encoder frame; NEVER for padding
    frame_valid: Tensor  # (B, Tk)


def collate_text_and_frames(
    examples: Sequence[TextExample], frame_chunks: Sequence[Tensor], pad_id: int, device=None
) -> XAttnBatch:
    B = len(examples)
    T = max(e.input_ids.numel() for e in examples)
    Tk = max(max((int(f.numel()) for f in frame_chunks), default=0), 1)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    chunks = torch.full((B, T), -1, dtype=torch.long)
    labels = torch.full((B, T), IGNORE, dtype=torch.long)
    fc = torch.full((B, Tk), NEVER, dtype=torch.long)
    fv = torch.zeros((B, Tk), dtype=torch.bool)
    for b, (e, f) in enumerate(zip(examples, frame_chunks)):
        n = e.input_ids.numel()
        ids[b, :n], chunks[b, :n], labels[b, :n] = e.input_ids, e.chunk_ids, e.labels
        fc[b, : f.numel()] = f
        fv[b, : f.numel()] = True
    out = XAttnBatch(ids, chunks, labels, fc, fv)
    if device is not None:
        out = XAttnBatch(
            *(t.to(device) for t in (out.input_ids, out.chunk_ids, out.labels, out.frame_chunk, out.frame_valid))
        )
    return out


def pad_frames(frames: Sequence[Tensor], Tk: int) -> Tensor:
    """(B, Tk, H) zero-padded encoder frames."""
    H = frames[0].shape[-1]
    out = frames[0].new_zeros(len(frames), Tk, H)
    for b, f in enumerate(frames):
        out[b, : f.shape[0]] = f[:Tk]
    return out


def xattn_logits(llm, adapters: CrossAttnAdapters, batch: XAttnBatch, audio: Tensor, embed=None) -> Tensor:
    """The TRAINING forward: one causal text pass; adapters read the chunk-visible audio. ``audio`` is (B, Tk, H)."""
    embed = embed or llm.get_input_embeddings()
    with adapters.audio(audio, batch.frame_chunk, batch.chunk_ids, batch.frame_valid):
        return llm(inputs_embeds=embed(batch.input_ids), use_cache=False).logits


def extract_text_examples(
    input_tokens: Tensor,
    seg_ids: Tensor,
    is_audio: Tensor,
    prefix_len: Tensor,
    vision_end_id: int,
    marker_id: int,
    eot_id: int,
) -> Tuple[List[TextExample], List[Tensor]]:
    """Recover, from a packed SCRIPT batch, each utterance's text sequence and its per-frame chunk ids.

    The packed layout is ``[instruction words] [<vs> A.. <ve> w.. <eot>]*``. Each branch IS one chunk: its audio slots
    are that chunk's frames (consecutive global frames) and the tokens between ``<ve>`` and the closing ``<eot>`` are
    the words it reveals. The spine is cross-checked against the branches, so a layout change fails loudly.
    """
    ex: List[TextExample] = []
    fcs: List[Tensor] = []
    for b in range(input_tokens.shape[0]):
        seg, toks, aud = seg_ids[b], input_tokens[b], is_audio[b]
        branches = sorted({int(x) for x in seg.unique().tolist() if x >= 1})
        spine = toks[seg == 0].tolist()
        if not branches:
            raise ValueError(f"example {b} has no branches")
        m = int(prefix_len[b][seg == branches[0]][0])
        chunk_words: List[List[int]] = []
        frame_chunk: List[int] = []
        for k, bid in enumerate(branches):
            sel = seg == bid
            t, a = toks[sel].tolist(), aud[sel]
            if t[-1] != eot_id:
                raise ValueError(f"branch {bid} of example {b} does not end in <eot>")
            ve = t.index(vision_end_id)
            chunk_words.append(t[ve + 1 : -1])
            frame_chunk += [k] * int(a.sum())
        flat = [w for ws in chunk_words for w in ws]
        if flat != spine[m:]:
            raise ValueError(
                f"example {b}: branch words do not reproduce the spine "
                "(gate tokens or a history window? xattn needs the plain flat layout)"
            )
        ex.append(build_text_example(spine[:m], chunk_words, marker_id, eot_id))
        fcs.append(torch.tensor(frame_chunk, dtype=torch.long))
    return ex, fcs


# ----------------------------------------------------------------------------------------------------------------
# Streaming decode
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def xattn_greedy_decode(
    llm,
    adapters: CrossAttnAdapters,
    instruction_ids: Sequence[Sequence[int]],
    frames: Sequence[Tensor],
    chunk_size: int,
    marker_id: int,
    eot_id: int,
    pad_id: int,
    max_new_tokens: int,
    embed=None,
    return_chunk_ids: bool = False,
):
    """Chunk-synchronous greedy decode of ``B`` utterances with one batched KV cache.

    Chunk ``k`` runs when its audio has arrived: feed ``<c>``, then greedily emit words until ``<eot>``, with the
    adapters reading only the frames of chunks ``<= k``. Rows have ragged lengths, so the cache holds masked pad
    slots and every row keeps its own RoPE position -- exactly the positions the training forward used.
    """
    from transformers import DynamicCache

    embed = embed or llm.get_input_embeddings()
    B = len(frames)
    dev = frames[0].device
    n_chunks = [(int(f.shape[0]) + chunk_size - 1) // chunk_size for f in frames]
    Tk = max(int(f.shape[0]) for f in frames)
    audio = pad_frames(list(frames), max(Tk, 1))
    fchunk = torch.full((B, audio.shape[1]), NEVER, dtype=torch.long, device=dev)
    fvalid = torch.zeros((B, audio.shape[1]), dtype=torch.bool, device=dev)
    for b, f in enumerate(frames):
        n = int(f.shape[0])
        fchunk[b, :n] = torch.arange(n, device=dev) // chunk_size
        fvalid[b, :n] = True

    cache = DynamicCache()
    # Prefill the instructions, left-padded so every row's last real token sits in the last column.
    L = max(len(x) for x in instruction_ids)
    ids = torch.full((B, L), pad_id, dtype=torch.long, device=dev)
    keep = torch.zeros((B, L), dtype=torch.bool, device=dev)
    for b, x in enumerate(instruction_ids):
        ids[b, L - len(x) :] = torch.tensor(list(x), dtype=torch.long, device=dev)
        keep[b, L - len(x) :] = True
    pos = (keep.long().cumsum(-1) - 1).clamp(min=0)
    n_real = keep.long().sum(-1)  # next RoPE position per row
    attn = keep
    dummy_audio = audio.new_zeros(B, 1, audio.shape[-1])
    with adapters.audio(
        dummy_audio,
        torch.full((B, 1), NEVER, dtype=torch.long, device=dev),
        torch.full((B, L), -1, dtype=torch.long, device=dev),
        torch.zeros((B, 1), dtype=torch.bool, device=dev),
    ):
        llm(inputs_embeds=embed(ids), attention_mask=attn, position_ids=pos, past_key_values=cache, use_cache=True)

    out: List[List[int]] = [[] for _ in range(B)]
    chunk_of: List[List[int]] = [[] for _ in range(B)]  # chunk that emitted each token, for the latency metric
    for k in range(max(n_chunks)):
        cnt = int(((fchunk <= k) & fvalid).sum(-1).max())
        a_k, c_k, v_k = audio[:, :cnt], fchunk[:, :cnt], fvalid[:, :cnt]
        running = torch.tensor([k < n for n in n_chunks], device=dev)
        tok = torch.full((B,), marker_id, dtype=torch.long, device=dev)
        n_emitted = [0] * B
        for _ in range(max_new_tokens + 2):
            feed = running
            attn = torch.cat([attn, feed[:, None]], dim=1)
            with adapters.audio(a_k, c_k, torch.full((B, 1), k, dtype=torch.long, device=dev), v_k):
                lg = llm(
                    inputs_embeds=embed(tok[:, None]),
                    attention_mask=attn,
                    position_ids=n_real[:, None],
                    past_key_values=cache,
                    use_cache=True,
                ).logits[:, -1]
            n_real = n_real + feed.long()
            running = running & ~(feed & (tok == eot_id))  # <eot> is now in the cache; that row's chunk is over
            if not bool(running.any()):
                break
            nxt = lg.argmax(-1)
            for b in running.nonzero(as_tuple=True)[0].tolist():
                if int(nxt[b]) != eot_id:
                    if n_emitted[b] >= max_new_tokens:
                        nxt[b] = eot_id  # budget spent: close the chunk
                    else:
                        out[b].append(int(nxt[b]))
                        chunk_of[b].append(k)
                        n_emitted[b] += 1
            tok = torch.where(running, nxt, torch.full_like(nxt, pad_id))
    return (out, chunk_of) if return_chunk_ids else out


def match_frame_counts(frames: Sequence[Tensor], counts: Sequence[int]) -> List[Tensor]:
    """Zero-pad / truncate each ``(T_b, H)`` frame tensor to ``counts[b]`` frames.

    The decode runs ``ceil(T_b / chunk)`` chunks, and with an emission delay the last words of an utterance are emitted
    in the chunk AFTER the audio ends. The one-shot encoder the model trained with returns one frame more than the
    cache-aware streaming one, which on some lengths is exactly the chunk that flushes them: without matching the counts
    the streaming decode silently drops the end of the transcript."""
    out = []
    for f, n in zip(frames, counts):
        n = int(n)
        if f.shape[0] < n:
            f = torch.cat([f, f.new_zeros(n - f.shape[0], *f.shape[1:])], dim=0)
        out.append(f[:n])
    return out
