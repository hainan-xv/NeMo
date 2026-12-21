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
"""SCRIPT streaming SpeechLM — packed spine + per-chunk branches."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributed.tensor.parallel import loss_parallel
from transformers import GenerationConfig

from nemo.collections.speechlm2.data.script_dataset import ScriptBatch, ScriptSTTDataset
from nemo.collections.speechlm2.data.streaming_stt_dataset import AUDIO_TOKEN_IDX, IGNORE_INDEX
from nemo.collections.speechlm2.models.streaming_stt_model import StreamingSTTModel, StreamingSTTModelConfig
from nemo.collections.speechlm2.parts.gemma4 import is_gemma4, per_layer_type_masks, softcap
from nemo.collections.speechlm2.parts.metrics.wer import WER
from nemo.collections.speechlm2.parts.optim_setup import is_frozen
from nemo.collections.speechlm2.parts.script import (
    MASK_MODES,
    batched_stream_decode_script,
    broadcast_spine_cache,
    build_script_mask,
    build_spine_mask,
    build_twod_branch_mask,
    history_free_prefix_len,
    sample_mask_mode,
    validate_mask_modes,
)
from nemo.collections.speechlm2.parts.script_attention import script_attention_plan
from nemo.collections.speechlm2.parts.script_banded import NEG_INF, banded_forward, span_scores
from nemo.collections.speechlm2.parts.script_compressor import WindowCompressor
from nemo.collections.speechlm2.parts.script_fsm import fsm_stream_decode_script, streaming_encode_frames
from nemo.collections.speechlm2.parts.script_prompt import (
    ScriptControls,
    apply_text_style,
    render_control_prompt,
)
from nemo.collections.speechlm2.parts.utils import to_dataclass
from nemo.utils import logging


def _maybe_plan(plan):
    """No-op context when the structured backend is not in use."""
    return script_attention_plan(plan)


@dataclass
class ScriptSTTModelConfig(StreamingSTTModelConfig):
    """:class:`StreamingSTTModelConfig` plus SCRIPT's own knobs.

    Attributes:
        audio_history_chunks: ``M`` — how many PREVIOUS chunks' audio each branch
            also sees. MUST equal ``data.dataset.audio_history_chunks``, since
            training and inference build the window from this same number.
        audio_window_frames: ``F`` — if ``> 0``, every branch gets a FIXED window
            of ``F`` frames ending at its chunk boundary, so the acoustic context
            is constant regardless of chunk size. Takes precedence over
            ``audio_history_chunks``. MUST equal ``data.dataset.audio_window_frames``.
        compress_audio: collapse every branch's audio window (chunk + history, or
            ``audio_window_frames``) into ONE LLM slot with a trainable
            :class:`~nemo.collections.speechlm2.parts.script_compressor.WindowCompressor`
            sitting between the (projected) encoder output and the LLM. Branch
            length no longer depends on the window, so the window can be made much
            larger for free. MUST equal ``data.dataset.compress_audio``. Flat
            layout and forced loss only. ``compressor_dim`` / ``compressor_heads``
            size its attention.
        twod_layout: train with the 2-D layout (spine forwarded once, branches on
            a batch axis) instead of one flat packed sequence. Provably identical
            -- see ``test_parity_twod_vs_flat`` and its gradient counterpart --
            but it never creates the cross-branch attention pairs the flat mask
            only exists to forbid. Must match ``data.dataset.twod_layout``.
        twod_branch_micro_batch: with ``twod_layout``, process at most this many
            branches at a time, recomputing each group's activations in backward
            (``torch.utils.checkpoint``). Because branches are a BATCH axis rather
            than one long sequence, this makes activation memory a function of the
            micro-batch instead of the utterance length -- the flat layout cannot
            do this, since its branches are a single inseparable sequence. ``0``
            (default) processes every branch at once. The loss is unchanged:
            each group contributes a SUM and the batch-wide target count is the
            single denominator.
        bidirectional_audio: let each branch's audio block attend ITSELF both ways,
            so an early frame in a chunk sees a later one. Streaming-legal: the
            whole block has already arrived when the branch starts, and the model
            waits for the chunk boundary either way. It costs no extra FLOPs (the
            block is computed and then masked regardless) and makes the LLM-side
            rule agree with the encoder, which is already bidirectional within a
            chunk under `chunked_limited`. Text after the audio stays causal.
            NOTE: the LLM was pretrained strictly causally and has never seen a
            negative relative RoPE offset, so warm-starting into this rule is a
            genuine distribution shift the fine-tune has to absorb.
        attn_backend: how the SCRIPT mask is applied during TRAINING.
            ``"dense"`` builds the full ``(B, 1, T, T)`` additive mask -- correct
            but it materialises a score tensor that is ~98% masked out, and at
            long T the run is bandwidth-bound on it.
            ``"flex"`` expresses the same rule as a FlexAttention predicate, so
            fully-masked 128x128 blocks are skipped and no mask is materialised.
            Measured at T=11001: 7.78s -> 1.12s per step and 37.3 -> 26.4 GiB.
            ``"script"`` uses the structured decomposition
            (:mod:`...parts.script_attention`) -- also exact, slightly slower than
            flex, but needs no ``torch.compile``.
            All three compute the SAME function; decoding always uses SDPA.
        activation_checkpointing: recompute LLM layer activations in backward.
            Roughly halves activation memory for ~30% more compute, and is what
            makes the long-sequence configurations fit at all.
        val_chunk_size: chunk size used for the decode-only validation pass when
            training with multiple chunk sizes. Defaults to 14 when available,
            else the largest candidate.
        val_max_new_tokens_per_chunk: cap on tokens decoded per chunk during
            validation. Defaults to the validation chunk size.
        val_system_prompt: instruction used at validation. Defaults to the
            dataset's ``system_prompt``; set explicitly to pin a fixed operating
            point that matches training.
        val_prompt_field: per-cut field that may override ``val_system_prompt``.
        max_history_tokens: if ``> 0``, cap the conditioning history at inference
            to the most recent N emitted tokens (the instruction is always kept),
            making per-chunk cost linear rather than quadratic in duration.
        encode_batch_size: sub-batch size for the offline encode. A single
            full-batch encode of long, length-sorted clips can overflow 32-bit
            CUDA indexing in the subsampling convolution.
        force_word_start: insert a leading-space token when a chunk's first
            decoded token is not a word start, so the chunk cannot merge onto the
            previous chunk's last word. Overridable per ``generate`` call.
        log_detailed_train_metrics: also log sequence length / target counts.
        read_write: the branches carry an EXPLICIT emit/no-emit gate -- a silent
            chunk predicts ``<read> <eot>``, an emitting chunk ``<write> w_k <eot>``.
            The gate is stripped at decode so it never enters the history, which
            stays the running transcript. MUST match ``data.dataset.read_write``.
        gate_in_history: keep the gate in the conditioning history, so the spine
            is the concatenation of what each branch emitted. This is what gives
            the model elapsed-time information -- otherwise the history grows only
            with words and a branch cannot tell how long a silence lasted. The
            gate is still stripped from the returned TEXT. Requires ``read_write``
            and MUST match ``data.dataset.gate_in_history``.
        full_context: OFFLINE upper bound -- the LLM sees every encoder frame at
            once and emits the whole transcript in one turn. The ENCODER is
            unchanged (``att_context_size`` still follows the chunk size), so this
            ablates the chunked TEXT structure alone. MUST match
            ``data.dataset.full_context``. Note a full transcript needs a much
            larger ``max_new_tokens`` than a chunk does.
        position_scheme: ``branch`` | ``continuous`` | ``sampled``. MUST match
            ``data.dataset.position_scheme``.
        val_position_scheme: which concrete layout to DECODE with when the model
            was trained with ``sampled``. Decoding has no notion of sampling.
        read_token / write_token: the gate tokens. Defaults are unused in-vocab
            Qwen specials, so no embedding resize is needed. MUST match the
            dataset's.
        prompt_control: the model was trained PROMPT-CONTROLLED — its instruction
            states the chunk size, emission delay, capitalization and punctuation.
            When on, :meth:`generate` renders those settings into the prompt
            through the same function the dataset uses, so decoding cannot drift
            out of distribution by wording the instruction differently. MUST match
            ``data.dataset.prompt_control``.
        prompt_include_chunk_size: whether that instruction states the chunk
            size. False makes the instruction chunk-size independent, so fronts
            at different chunk sizes share one ``[instruction][history]``
            prefill; the chunk size stays learnable from the audio window's
            width. Must match ``data.dataset.prompt_include_chunk_size``.
        val_num_delay_frames / val_capitalization / val_punctuation: the operating
            point validation decodes at, used only when ``prompt_control`` is on.
            References are restyled to match, or the WER would penalise the model
            for honouring the style it was asked for.
    """

    # Branch-group processing for the banded loss (exact; see _banded_training_step).
    # 0 disables it and keeps the single fused forward. >0 is the number of branch
    # SEGMENTS per group, the direct analogue of RNN-T's fused_batch_size.
    branch_group_size: int = 0
    # ADAPTIVE grouping: the largest group whose packed POSITIONS fit this budget.
    # Preferred over branch_group_size, which counts segments and therefore cannot
    # know how wide they are -- K_t varies per chunk, so a fixed segment count is
    # simultaneously too large for a dense utterance and too small for a sparse one,
    # and has to be re-tuned for every (band, chunk_size) pair. A position budget is
    # tuned once against the GPU and adapts itself.
    #
    # 0 disables it and falls back to branch_group_size.
    branch_group_tokens: int = 0
    # Rows of the vocab projection to materialise at once when reading out the
    # scored positions. 0 = all at once (previous behaviour).
    logit_chunk: int = 0
    audio_history_chunks: int = 0
    audio_window_frames: int = 0
    compress_audio: bool = False
    compressor_dim: int = 1024
    compressor_heads: int = 8
    twod_layout: bool = False
    twod_branch_micro_batch: int = 0
    attn_backend: str = "dense"
    # Gemma 4 only: train the per-layer embedding table (2.35B parameters for E2B). Off by default -- its gradient is dense
    # and would dwarf everything else in the optimizer.
    train_per_layer_embeddings: bool = False
    # Audio span delimiters; must equal data.dataset's. Empty = ScriptSTTDataset's default (Qwen's vision tokens).
    audio_open_token: str = ""
    audio_close_token: str = ""
    activation_checkpointing: bool = False
    bidirectional_audio: bool = False
    # TRAINING SCENARIOS. Each optimizer step draws ONE scenario for the whole batch from
    # ``train_mask_modes`` with weights ``train_mask_probs``: "normal" (the ordinary SCRIPT rule),
    # "no_history" (branches cannot see the emitted-text history, only the instruction, so each
    # chunk is predicted from its audio alone), "no_audio" (no text query can see audio: a
    # text-only LM over the same transcripts). ``None`` keeps every step "normal". Training only;
    # decoding is unchanged. Dense attention backend, flat/banded layouts only.
    train_mask_modes: Optional[List[str]] = None
    train_mask_probs: Optional[List[float]] = None
    train_mask_seed: int = 0
    # MODALITY-LOCAL EARLY LAYERS. For the first ``modality_local_layers`` LLM layers,
    # audio attends ONLY to audio in its own branch -- not to the emitted-text prefix,
    # and not to the [vs]/[ve]/span tokens beside it. Later layers use the ordinary
    # SCRIPT rule, so cross-modal mixing still happens, just later.
    #
    # Text is already modality-local at EVERY layer and that does not change: a spine
    # query can only match the spine->spine term, which is the invariant that keeps the
    # text KV cache reusable across chunks.
    #
    # Motivation: in an encoder-free model the lower LLM layers ARE the encoder.
    # Mel-LLM (arXiv 2606.10231, Table V) found layers 0-23 matter most for turning raw
    # spectral patterns into linguistic representations while 24+ handle semantics, so
    # letting the early layers do acoustic work undisturbed is the natural reading.
    #
    # 0 disables it and reproduces today's model EXACTLY, which is what makes the sweep
    # over n a clean ablation rather than a different model.
    modality_local_layers: int = 0
    # MODALITY-SPECIFIC Q/K/V, scoped to exactly the layers that are modality-local.
    # In layers [0, modality_local_layers) an audio position is projected by its OWN
    # q/k/v; from that depth on, where attention is cross-modal again, the projections
    # are shared. Private connectivity and private parameters start and stop together,
    # which is one hypothesis rather than two knobs.
    #
    # The audio projections are initialised as COPIES of the pretrained text ones, so
    # at step 0 the model is bit-identical to modality_specific_qkv=False and any later
    # difference is attributable to training, not to initialisation.
    #
    # Implemented as SIBLING modules (audio_q_proj, ...) plus forward hooks rather than
    # by wrapping q_proj: wrapping would rename q_proj.weight to q_proj.text.weight and
    # silently break the 317-tensor warm start, since init_from_ckpt matches by key.
    modality_specific_qkv: bool = False
    # TEXT-BLIND LOWER LAYERS. With modality_local_layers=K, ALSO stop text queries (the spine and each branch's
    # <vs>/<ve>/span tokens) from reading audio keys in layers [0, K). Together with the audio rule above the two
    # modalities are then fully disjoint streams below layer K and meet only from layer K on. Flex and dense backends.
    modality_text_blind: bool = False
    # Run A: audio SKIPS layers [0, K) (hidden state passed through unchanged), so the projected encoder output enters
    # the residual stream at layer K. Needs modality_local_layers > 0 and modality_text_blind.
    audio_bypass_local: bool = False
    # Run B': with modality_lora_rank > 0, audio SKIPS the first ``audio_skip_layers`` layers and only runs layers
    # [audio_skip_layers, modality_local_layers) with the audio-only LoRA (0 = audio runs all of them, run B).
    audio_skip_layers: int = 0
    # Run B'': False = the LoRA lives ONLY on the audio stream's layers [audio_skip_layers, K); the shared top layers
    # get no LoRA (pair with train_top_layers=N-K to train them directly, as run A does).
    modality_lora_top: bool = True
    # Multiplier on the base LR for LoRA parameters (names containing 'lora'); 1 keeps a single LR.
    lora_lr_mult: float = 1.0
    # Run B: LoRA of this rank on every target linear. In layers [0, K) it is applied at AUDIO positions only (text rows
    # stay bit-identical to the frozen LLM); in layers [K, N) it applies everywhere. 0 disables.
    modality_lora_rank: int = 0
    modality_lora_alpha: float = 0.0
    modality_lora_targets: Optional[List[str]] = None
    # Run C: in layers [0, K) the audio is ONE causal stream over the WHOLE utterance (not one window per branch), with
    # its own LoRA, and the text is a separate compact stream; they meet at layer K. Needs modality_lora_rank > 0,
    # modality_text_blind, the dense backend, forced loss, flat layout and audio_history_chunks == 0. See TwoTower.
    audio_whole_sequence: bool = False
    # If >= 0: freeze the whole LLM body, then re-enable ONLY the last N decoder layers and the final norm. (LoRA
    # parameters are created afterwards and stay trainable.) -1 leaves the freeze flags alone.
    train_top_layers: int = -1
    prompt_control: bool = False
    # Whether the instruction NAMES the chunk size. Must match the training
    # dataset's data.dataset.prompt_include_chunk_size -- a mismatch decodes
    # out of distribution without erroring. See render_control_prompt.
    prompt_include_chunk_size: bool = True
    read_write: bool = False
    read_token: str = "<|box_start|>"
    write_token: str = "<|box_end|>"
    gate_in_history: bool = False
    position_scheme: str = "branch"
    full_context: bool = False
    # Provenance only -- the target construction is a pure DATASET concern, but
    # save_hyperparameters() stamps cfg.model into every checkpoint and nothing
    # in cfg.data.dataset is recorded there. Without this, a .nemo cannot be told
    # apart from one trained on the old targets. script_train.py's paired assert
    # keeps the two sides from drifting.
    respell_targets: bool = False
    target_construction: str = "legacy"
    # BANDED LOSS. "forced" (default) trains cross-entropy over the single
    # word-to-chunk assignment the aligner chose. "banded" marginalises over every
    # assignment whose chunk boundaries sit within band_words words of it, the way
    # CHAT's banded RNN-T does -- so a word the aligner placed a chunk early is no
    # longer scored as an error the model must reproduce.
    loss_type: str = "forced"
    band_words: int = 1
    # ONE-SIDED by default. "later" lets a word the aligner placed in chunk t be
    # emitted in t+1 instead, never earlier -- which is the direction aligner error
    # actually needs, since a word whose audio finishes just after a boundary
    # cannot legitimately be emitted before that audio arrives. It also costs a
    # THIRD less than a two-sided band: candidates per chunk drop 3 -> 2, and the
    # packed sequence scales with that count.
    band_side: str = "later"
    # Allow a candidate cut to fall INSIDE a word, anywhere within the same
    # word-defined band. Off, a cut sits on word starts and a word is always
    # emitted whole by a single chunk. On, a long word can be split across
    # adjacent chunks -- the point being small chunk sizes, where the word-atomic
    # rule forces every token of a multi-token word out of one very short chunk.
    # Costs ~1.2-1.35x candidates per chunk (avg 1.18 subwords/word), so the
    # packed sequence grows by about that factor.
    # MUST be paired with force_word_start=False at inference.
    # Interpolated by data.dataset.band_token_cuts; must match it.
    band_token_cuts: bool = False
    # 'word' or 'chunk' -- see ScriptSTTDataConfig.band_unit. Interpolated by
    # data.dataset.band_unit; must match it.
    band_unit: str = "word"
    # Consecutive OOM batches tolerated before training_step re-raises. A few
    # skips are a rare bad draw (chunk_size is sampled per batch while
    # bucket_batch_size is keyed on duration only); a streak means the batch
    # simply does not fit, and limping on would train on a quietly easier
    # distribution -- the batches that OOM are the long-audio, small-chunk ones.
    oom_skip_limit: int = 25
    # DUAL VOCABULARY. When true, the model carries TWO text vocabularies on one
    # LLM body: the ASR encoder's 1024-piece SentencePiece model for the chunk
    # sizes in small_vocab_chunks, and the LLM's own for the rest. Selected per
    # BATCH -- the chunk size is drawn per batch, so a batch is never mixed.
    # Mutually exclusive with text_vocab_from_asr, which replaces the only table.
    dual_vocab: bool = False
    # Which chunk sizes use the SMALL vocabulary. Must be a non-empty proper
    # subset of chunk_size: if it covered every chunk the large table would
    # never receive a gradient.
    small_vocab_chunks: Optional[List[int]] = None
    val_position_scheme: str = "continuous"
    val_chunk_size: Optional[int] = None
    # SECOND validation operating point, decoded in the same pass and logged as
    # val_wer_offline. val_chunk_size is a single int, so a model trained on several
    # chunk sizes (e.g. chunk_size: [14, 1024]) can otherwise only ever SEE one of
    # them during training -- the offline end of a unified model was invisible in
    # wandb and needed a separate 25-minute leaderboard job to measure at all.
    #
    # None disables it, so every existing arm is unaffected.
    #
    # val_offline_max_new_tokens is NOT optional when this is set: the budget is PER
    # CHUNK, so a value sized for chunk 14 (24 tokens) truncates a whole-utterance
    # decode and reports a number that measures truncation rather than the model.
    val_offline_chunk_size: Optional[int] = None
    val_offline_max_new_tokens: Optional[int] = None
    val_max_new_tokens_per_chunk: Optional[int] = None
    val_system_prompt: Optional[str] = None
    val_prompt_field: str = "system_prompt"
    val_num_delay_frames: int = 3
    val_capitalization: bool = True
    val_punctuation: bool = True
    max_history_tokens: int = 0
    encode_batch_size: int = 8
    force_word_start: bool = True
    log_detailed_train_metrics: bool = False
    # TRAINING WER, under the ASR collection's name so one wandb panel carries both
    # families. It is a REAL autoregressive decode, matching what CHAT's
    # training_batch_wer measures -- a teacher-forced argmax would be cheaper but
    # would not be the same statistic, and logging it under the same name is the
    # kind of false comparability this exists to remove.
    #
    # Decoding is expensive for an LLM, so it is bounded on both axes: every
    # train_wer_every_n_steps steps, over at most train_wer_max_utts utterances.
    # At the defaults that is ~4 short decodes per 500 steps, well under 1% of
    # step time. 0 disables.
    train_wer_every_n_steps: int = 500
    train_wer_max_utts: int = 4


def _top_level_mask(masks):
    """The mask to hand the LLM itself when ``_per_layer_masks`` is active.

    ``_training_attention`` returns a ``(local, full)`` pair when layers are modality-local. Every decoder layer is then
    wrapped to substitute its own mask, so the top-level argument only has to be a valid mask for HF's preprocessing:
    the FULL one. Passing the pair itself is refused by ``_llm_forward``.
    """
    return masks[1] if isinstance(masks, tuple) else masks


def _mask_substituting_forward(orig_forward, mask):
    """Wrap a decoder layer so it always sees ``mask`` as its attention mask.

    The mask arrives positionally in some HF versions and by keyword in others, so this
    overrides the keyword and strips a positional second argument when one is present.
    """

    def forward(hidden_states, *args, **kwargs):
        if args:
            args = (mask,) + tuple(args[1:])
        else:
            kwargs["attention_mask"] = mask
        return orig_forward(hidden_states, *args, **kwargs)

    return forward


def _install_modality_qkv(layers, n_local):
    """Give audio its own q/k/v in the first ``n_local`` layers.

    For each of those layers the attention module gains ``audio_q_proj`` /
    ``audio_k_proj`` / ``audio_v_proj``, deep copies of the pretrained text ones, and a
    forward hook on each original projection that substitutes the audio rows::

        out = where(is_audio, audio_proj(x), text_proj(x))

    Why hooks on siblings rather than replacing q_proj with a two-branch module: the
    replacement would nest the pretrained weight at ``q_proj.text.weight``, and
    init_from_ckpt matches purely by key, so every warm start would silently lose the
    q/k/v of exactly the layers this feature touches.

    The mask is read through ``mask_fn`` at call time, not captured, because activation
    checkpointing re-runs this forward during backward and the batch must still be the
    one the forward saw. ``mask_fn()`` returning None disables the substitution, which
    is what makes a decode path that never sets it behave like the shared model.
    """
    import copy as _copy

    installed = []
    for lyr in list(layers)[:n_local]:
        attn = lyr.self_attn
        for name in ("q_proj", "k_proj", "v_proj"):
            base = getattr(attn, name)
            audio_name = f"audio_{name}"
            if not hasattr(attn, audio_name):
                setattr(attn, audio_name, _copy.deepcopy(base))
            audio = getattr(attn, audio_name)

            def _hook(module, inputs, output, _audio=audio, _attn=attn):
                mask_fn = getattr(_attn, "_script_is_audio_fn", None)
                m = None if mask_fn is None else mask_fn()
                if m is None:
                    return output
                x = inputs[0]
                if m.shape[:2] != x.shape[:2]:
                    raise ValueError(
                        f"is_audio {tuple(m.shape)} does not match hidden states "
                        f"{tuple(x.shape[:2])} -- the modality mask belongs to a different batch."
                    )
                return torch.where(m.unsqueeze(-1), _audio(x), output)

            installed.append(base.register_forward_hook(_hook))
    return installed


class ScriptSTTModel(StreamingSTTModel):
    """Streaming ASR as conditional text completion.

    Each utterance is packed as a pure-text **spine** (the instruction plus every
    word, in order) followed by one **branch** per audio chunk
    (``<vs> audio_k <ve> w_k <eot>``). A 4D mask
    (:func:`~nemo.collections.speechlm2.parts.script.build_script_mask`) keeps
    each branch attending only its own history prefix of the spine, its own
    audio, and its own earlier tokens — so the whole utterance trains in a single
    O(L) forward while every chunk still sees exactly the conditioning it would
    see standing alone: ``p(words_k | text_history_<k, audio_k)``.

    Inference mirrors that conditioning chunk by chunk, re-prefilling the compact
    text history and attaching only the current chunk's audio window.

    **On "offline" encoding.** Validation and inference encode the whole
    utterance in one ``perception`` call and then slice frames per chunk. That is
    a choice about *how* the representation is computed, not a relaxation of the
    streaming constraint: :meth:`encode_frames` pins the encoder's right context
    to ``chunk_size - 1`` for chunk-limited encoders, so a frame's receptive
    field never crosses its own chunk boundary. The dependency structure is
    identical to true frame-by-frame streaming; only the batching differs.
    ``test_offline_encode_dependency_is_chunk_limited`` pins this down by
    perturbing future audio and asserting earlier frames do not move.
    """

    def __init__(
        self,
        cfg: dict,
        forced_aligner=None,
        data_cfg=None,
        val_data_cfg=None,
        dataset_cls=ScriptSTTDataset,
    ) -> None:
        super().__init__(
            cfg,
            forced_aligner=forced_aligner,
            data_cfg=data_cfg,
            val_data_cfg=val_data_cfg,
            dataset_cls=dataset_cls,
        )
        # The base __init__ coerces cfg through StreamingSTTModelConfig, which
        # silently drops SCRIPT's extra keys. Re-coerce through the extended
        # dataclass so they survive (and stay typed).
        self.core_cfg: ScriptSTTModelConfig = to_dataclass(ScriptSTTModelConfig, cfg)

        self._audio_history_chunks = max(int(self.core_cfg.audio_history_chunks), 0)
        self._audio_window_frames = max(int(self.core_cfg.audio_window_frames), 0)
        self._twod_layout = bool(self.core_cfg.twod_layout)
        self._compress_audio = bool(self.core_cfg.compress_audio)
        self.audio_compressor = None
        if self._compress_audio:
            if self._twod_layout:
                raise ValueError("compress_audio requires twod_layout=false (flat layout only for now)")
            if str(self.core_cfg.loss_type or "forced").lower() != "forced":
                raise ValueError("compress_audio supports loss_type='forced' only for now")
            if bool(self.core_cfg.bidirectional_audio):
                raise ValueError("compress_audio makes the audio a single slot; bidirectional_audio is meaningless")
            self.audio_compressor = WindowCompressor(
                hidden=int(self.llm.config.hidden_size),
                n_q=1,
                dim=int(self.core_cfg.compressor_dim),
                num_heads=int(self.core_cfg.compressor_heads),
            )
        self._loss_type = str(self.core_cfg.loss_type or "forced").lower()
        if self._loss_type not in ("forced", "banded"):
            raise ValueError(f"loss_type must be 'forced' or 'banded', got {self.core_cfg.loss_type!r}")
        self._band_words = max(int(self.core_cfg.band_words), 0)
        if self._loss_type == "banded":
            # Each of these makes the (chunk, cut) dynamic program invalid rather
            # than merely different, so they are refused instead of worked around.
            if self._twod_layout:
                raise ValueError(
                    "loss_type='banded' requires twod_layout=false. The band emits one branch "
                    "SEGMENT per candidate cut in the flat packed layout, which needs no mask "
                    "change because build_script_mask already gives each segment its own history "
                    "via prefix_len. Measured on one node, the 2-D path costs 5.11 s/step against "
                    "flat's 0.55 s/step for the same objective, because transformers' "
                    "DynamicLayer.update materialises the broadcast spine cache per branch."
                )
            if str(self.core_cfg.target_construction or "legacy").lower() != "partition":
                raise ValueError(
                    "loss_type='banded' requires target_construction='partition'. Under the legacy "
                    "per-chunk tokenization the spine ids change with where the cut falls, so two "
                    "paths reaching the same (chunk, cut) do not share a history prefix and the "
                    "dynamic program is not valid."
                )
            if bool(self.core_cfg.gate_in_history):
                raise ValueError(
                    "loss_type='banded' is incompatible with gate_in_history=true: the gate written "
                    "into the spine is 'write if the chunk emitted anything else read', so it flips "
                    "exactly when the band empties a chunk -- which would make it part of the DP state."
                )
            if bool(self.core_cfg.read_write):
                raise ValueError(
                    "loss_type='banded' is incompatible with read_write=true: the branch gate's "
                    "identity depends on whether the chunk is empty, which varies across the span "
                    "lengths a single branch scores."
                )

        self._bidirectional_audio = bool(self.core_cfg.bidirectional_audio)
        # Modality mask for the current batch, published for the q/k/v hooks. Read
        # through a callable so the activation-checkpoint recompute in backward() sees
        # the same batch the forward did.
        self._cur_is_audio = None
        n_local = int(getattr(self.core_cfg, "modality_local_layers", 0) or 0)
        if bool(getattr(self.core_cfg, "modality_specific_qkv", False)):
            if n_local <= 0:
                raise ValueError(
                    "modality_specific_qkv=True with modality_local_layers=0 selects zero "
                    "layers, so it would be a silent no-op. Private projections are scoped "
                    "to the modality-local layers by design; set modality_local_layers > 0."
                )
            layers = self._llm_core_layers()
            if n_local > len(layers):
                raise ValueError(f"modality_local_layers={n_local} exceeds the LLM's {len(layers)} layers")
            _install_modality_qkv(layers, n_local)
            for lyr in list(layers)[:n_local]:
                lyr.self_attn._script_is_audio_fn = lambda: self._cur_is_audio
            logging.info(
                "modality_specific_qkv: audio q/k/v installed on layers 0..%d (+%.1fM params)",
                n_local - 1,
                sum(
                    p_.numel()
                    for lyr in list(layers)[:n_local]
                    for n_, p_ in lyr.self_attn.named_parameters()
                    if n_.startswith("audio_")
                )
                / 1e6,
            )

        self._setup_modality_layers(n_local)
        # (attn_implementation, plan) the last training forward ran under, so the
        # activation-checkpoint recompute in backward() can re-enter the same one.
        self._train_attn_ctx = None
        self._train_is_audio = None
        self._mask_mode = "normal"
        modes = list(self.core_cfg.train_mask_modes) if self.core_cfg.train_mask_modes else None
        if modes is not None:
            probs = list(self.core_cfg.train_mask_probs) if self.core_cfg.train_mask_probs else [1.0] * len(modes)
            validate_mask_modes(modes, probs, self.core_cfg.attn_backend, self.core_cfg.twod_layout)
            self._mask_modes, self._mask_probs = modes, probs
        else:
            self._mask_modes = self._mask_probs = None
        self._attn_backend = str(self.core_cfg.attn_backend or "dense").lower()
        if self._attn_backend not in ("dense", "flex", "script"):
            raise ValueError(f"attn_backend must be dense|flex|script, got {self._attn_backend!r}")
        self._gemma4 = is_gemma4(self.llm)
        if self._gemma4:
            if self._attn_backend != "dense":
                raise ValueError(
                    f"attn_backend={self._attn_backend!r} is not supported with Gemma 4: its sliding-window layers need "
                    "a per-layer-type mask, which only the dense backend builds. Use attn_backend=dense."
                )
            if self.core_cfg.twod_layout:
                raise ValueError(
                    "twod_layout is not supported with Gemma 4 (shared spine KV cache vs KV-shared layers)"
                )
        if self._attn_backend == "script":
            from nemo.collections.speechlm2.parts.script_attention import register_script_attention

            register_script_attention()
        if self.core_cfg.activation_checkpointing:
            base = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            logging.info("ScriptSTTModel: activation checkpointing enabled on the LLM")

        # Audio-span delimiters and end-of-turn token, resolved once. These must
        # match ScriptSTTDataset, which builds the training layout with them.
        hf_tok = self.tokenizer.tokenizer
        self._vision_start_id = hf_tok.convert_tokens_to_ids(
            self.core_cfg.audio_open_token or ScriptSTTDataset.audio_open_token
        )
        self._vision_end_id = hf_tok.convert_tokens_to_ids(
            self.core_cfg.audio_close_token or ScriptSTTDataset.audio_close_token
        )
        self._eot_id = hf_tok.eos_token_id
        if self._eot_id is None:
            raise ValueError("Tokenizer has no eos_token_id; it is required as the branch end-of-turn token.")

        # --- DUAL VOCABULARY -------------------------------------------------
        # Built AFTER the single-vocab ids above, so the large bundle can simply
        # adopt what was already resolved and the two code paths cannot drift.
        self._dual_vocab = bool(getattr(self.core_cfg, "dual_vocab", False))
        self._vocab_bundles = {}
        self._small_vocab_chunks = set()
        if self._dual_vocab:
            if bool(getattr(self.core_cfg, "text_vocab_from_asr", False)):
                raise ValueError(
                    "dual_vocab and text_vocab_from_asr are mutually exclusive: the latter REPLACES the "
                    "only embedding table, leaving nothing for the large half of the split."
                )
            self._init_dual_vocab()
        # --------------------------------------------------------------------

        # Read/write gate. Resolved here so decode strips exactly the ids the
        # dataset supervised; a mismatch would leave gate tokens in the output.
        # Decoding needs a CONCRETE layout: "sampled" is a training-time
        # augmentation and has no meaning for a single forward pass. Resolve it
        # here so the choice is explicit and logged, rather than defaulting
        # silently to whichever branch of an if-statement runs first.
        if self.core_cfg.position_scheme not in ("branch", "continuous", "sampled"):
            raise ValueError(f"model.position_scheme={self.core_cfg.position_scheme!r} is not valid")
        self._decode_position_scheme = self.core_cfg.position_scheme
        if self._decode_position_scheme == "sampled":
            self._decode_position_scheme = self.core_cfg.val_position_scheme
            if self._decode_position_scheme not in ("branch", "continuous"):
                raise ValueError(
                    f"val_position_scheme must be 'branch' or 'continuous' when position_scheme="
                    f"'sampled', got {self.core_cfg.val_position_scheme!r}"
                )
            logging.info(
                "ScriptSTTModel: trained with SAMPLED positions; decoding with %r",
                self._decode_position_scheme,
            )

        self._read_write = bool(self.core_cfg.read_write)
        self._gate_in_history = bool(self.core_cfg.gate_in_history)
        if self._gate_in_history and not self._read_write:
            raise ValueError("model.gate_in_history=True requires model.read_write=True")
        self._read_id = self._write_id = None
        if self._read_write:
            self._read_id = hf_tok.convert_tokens_to_ids(self.core_cfg.read_token)
            self._write_id = hf_tok.convert_tokens_to_ids(self.core_cfg.write_token)
            unk = getattr(hf_tok, "unk_token_id", None)
            for name, tid, tok in (
                ("read_token", self._read_id, self.core_cfg.read_token),
                ("write_token", self._write_id, self.core_cfg.write_token),
            ):
                if tid is None or (unk is not None and tid == unk):
                    raise ValueError(f"model.{name}={tok!r} is not a single in-vocabulary token (got id={tid}).")
            if self._read_id == self._write_id:
                raise ValueError("model.read_token and model.write_token must differ")
            logging.info(
                "ScriptSTTModel: read/write gate ON — read=%r(%d) write=%r(%d)",
                self.core_cfg.read_token,
                self._read_id,
                self.core_cfg.write_token,
                self._write_id,
            )

        # Lazily resolved leading-space token used to guarantee a word boundary at
        # the start of a chunk; see _get_word_start_insert_id.
        self._word_start_insert_id: Optional[int] = None

        self._val_system_prompt = self.core_cfg.val_system_prompt
        if self._val_system_prompt is None and data_cfg is not None:
            self._val_system_prompt = data_cfg.get("system_prompt", None)
        if self._val_system_prompt is None:
            self._val_system_prompt = "Transcribe the audio into text."

        logging.info(
            "ScriptSTTModel: audio delimiters %d / %d, eot_id=%d, " "audio_history_chunks=%d, audio_window_frames=%d",
            self._vision_start_id,
            self._vision_end_id,
            self._eot_id,
            self._audio_history_chunks,
            self._audio_window_frames,
        )

    # ------------------------------------------------------------------
    # Input construction
    # ------------------------------------------------------------------

    def _build_input_embeds_indexed(
        self, input_tokens: Tensor, audios: Tensor, audio_lens: Tensor, audio_frame_index: Tensor
    ) -> Tensor:
        """Fill audio slots by EXPLICIT global frame index rather than by cumsum.

        Needed when ``audio_history_chunks > 0``: a branch's window spans several
        chunks and the same encoder frame appears in more than one branch, so the
        1:1 positional mapping the cumsum fill assumes no longer holds.
        Out-of-range indices (the final chunk's ceiling past the real audio)
        gather a zero-padded frame, which is exactly what the decoder pads to.
        """
        audio_mask = input_tokens == AUDIO_TOKEN_IDX  # (B, L)
        text_tokens = input_tokens.where(~audio_mask, torch.zeros_like(input_tokens))
        text_embeds = self._embed_tokens(text_tokens)  # (B, L, H)
        audio_embs, _ = self.perception(input_signal=audios, input_signal_length=audio_lens)  # (B, T_enc, H)

        B, L = input_tokens.shape
        H = audio_embs.shape[2]
        T_enc = audio_embs.shape[1]
        max_idx = int(audio_frame_index.max().item()) if audio_frame_index.numel() else -1
        if max_idx >= T_enc:
            audio_embs = F.pad(audio_embs, (0, 0, 0, max_idx - T_enc + 1))
        gather_idx = audio_frame_index.clamp(min=0).unsqueeze(-1).expand(B, L, H)
        audio_at = torch.gather(audio_embs, dim=1, index=gather_idx)  # (B, L, H)
        return torch.where(audio_mask.unsqueeze(-1), audio_at, text_embeds)

    def _build_input_embeds_compressed(
        self, input_tokens: Tensor, audios: Tensor, audio_lens: Tensor, window_start: Tensor, window_end: Tensor
    ) -> Tensor:
        """Fill each branch's single audio slot with the compressor's summary of its window.

        ``window_start`` / ``window_end`` are per-token (B, L), meaningful at audio
        slots: the half-open global encoder-frame range the slot stands for. Frames
        at or past the utterance's real encoder length are marked invalid, which is
        what the decoder does for the final partial chunk.
        """
        audio_mask = input_tokens == AUDIO_TOKEN_IDX
        text_tokens = input_tokens.where(~audio_mask, torch.zeros_like(input_tokens))
        text_embeds = self._embed_tokens(text_tokens)  # (B, L, H)
        audio_embs, enc_lens = self.perception(input_signal=audios, input_signal_length=audio_lens)  # (B, T_enc, H)
        b_idx, l_idx = audio_mask.nonzero(as_tuple=True)
        if b_idx.numel() == 0:
            return text_embeds
        lo, hi = window_start[b_idx, l_idx], window_end[b_idx, l_idx]  # (N,)
        W = int((hi - lo).max().item())
        offs = torch.arange(W, device=lo.device)
        fidx = lo[:, None] + offs[None, :]  # (N, W)
        valid = (offs[None, :] < (hi - lo)[:, None]) & (fidx < enc_lens[b_idx][:, None])
        frames = audio_embs[b_idx[:, None], fidx.clamp(max=audio_embs.shape[1] - 1)]  # (N, W, H)
        cdtype = next(self.audio_compressor.parameters()).dtype
        z = self.audio_compressor(frames.to(cdtype), valid)[:, 0]  # (N, H)
        out = text_embeds.clone()
        out[b_idx, l_idx] = z.to(out.dtype)
        return out

    def _window_compressor_fn(self):
        """Decoder-side handle on the compressor: ``(N, W, H), (N, W) -> (N, 1, H)``."""
        if self.audio_compressor is None:
            return None
        comp = self.audio_compressor

        def fn(frames: Tensor, valid: Tensor) -> Tensor:
            p = next(comp.parameters())
            return comp(frames.to(p.dtype), valid).to(frames.dtype)

        return fn

    def _script_input_embeds(self, batch: ScriptBatch) -> Tensor:
        """Interleave encoder frames into the packed ``AUDIO_TOKEN_IDX`` slots."""
        if self._compress_audio:
            if batch.audio_window_end is None:
                raise ValueError("compress_audio is on but the batch has no audio_window_end; set data compress_audio")
            return self._build_input_embeds_compressed(
                batch.input_tokens, batch.audios, batch.audio_lens, batch.audio_frame_index, batch.audio_window_end
            )
        if batch.audio_frame_index is not None:
            return self._build_input_embeds_indexed(
                batch.input_tokens, batch.audios, batch.audio_lens, batch.audio_frame_index
            )
        return self._build_input_embeds(batch.input_tokens, batch.audios, batch.audio_lens)["input_embeds"]

    # ------------------------------------------------------------------
    # Attention backend
    # ------------------------------------------------------------------

    @contextmanager
    def _attn_implementation(self, name: str):
        """Temporarily switch the LLM's attention backend.

        Training may use flex/structured attention, but DECODING must not: the
        decode loop passes an ordinary 2-D padding mask, which those backends do
        not interpret. Scoping the switch to the training forward keeps
        ``generate()`` on plain SDPA without a second model.
        """
        llm = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
        prev = getattr(llm.config, "_attn_implementation", None)
        if prev == name:
            yield
            return
        llm.set_attn_implementation(name)
        try:
            yield
        finally:
            if prev is not None:
                llm.set_attn_implementation(prev)

    @staticmethod
    def _script_mask_mod_local(batch: ScriptBatch, bidirectional_audio: bool = False, text_blind: bool = False):
        """The SCRIPT rule with audio confined to its OWN modality.

        Identical to :meth:`_script_mask_mod` except that an AUDIO query may only
        attend to audio keys inside the same branch. Non-audio queries (the spine, and
        the emitted span tokens within a branch) keep the ordinary rule, so the text
        side is untouched.

        Dropping the branch->spine term for audio is the whole point: that term is what
        currently lets a chunk's audio read the emitted-text prefix, and this makes the
        early layers do acoustics without that context.
        """
        if batch.order_ids is None:
            raise ValueError(
                "ScriptBatch.order_ids is None -- the modality-local mask is built from the "
                "same structural indices as the full rule and cannot fall back to RoPE geometry."
            )
        if batch.is_audio is None:
            raise ValueError(
                "modality_local_layers > 0 requires ScriptBatch.is_audio: without it the mask "
                "cannot tell audio from text and would silently train the ordinary rule."
            )
        seg, pos, pref, val, aud = (
            batch.seg_ids,
            batch.order_ids,
            batch.prefix_len,
            batch.valid,
            batch.is_audio,
        )

        def mask_mod(b, h, q, kv):
            qs, ks = seg[b, q], seg[b, kv]
            qp, kp = pos[b, q], pos[b, kv]
            q_spine, k_spine = qs == 0, ks == 0
            causal = kp <= qp
            same_branch = (qs == ks) & (~q_spine)
            q_aud = aud[b, q]
            # Audio queries: own branch, audio keys only. Causal unless the arm trains
            # bidirectional audio, in which case the window is visible both ways -- the
            # same choice the full rule makes.
            audio_rule = same_branch & aud[b, kv] & (causal if not bidirectional_audio else (kp == kp))
            # Everything else keeps the ordinary SCRIPT rule.
            own = same_branch & causal
            other_rule = (q_spine & k_spine & causal) | ((~q_spine) & k_spine & (kp < pref[b, q])) | own
            if text_blind:
                # Fully disjoint streams: a text query never reads an audio key.
                other_rule = other_rule & (~aud[b, kv])
            return ((q_aud & audio_rule) | ((~q_aud) & other_rule)) & val[b, kv]

        return mask_mod

    @staticmethod
    def _script_mask_mod(batch: ScriptBatch, bidirectional_audio: bool = False):
        """The SCRIPT rule as a FlexAttention predicate.

        A direct transcription of :func:`build_script_mask`; the equality of the
        two is asserted in the tests.
        """
        # order_ids, NOT position_ids: masking is structural.
        if batch.order_ids is None:
            raise ValueError(
                "ScriptBatch.order_ids is None -- the dataset did not populate the structural "
                "indices the mask is built from. Without them the mask would silently fall back "
                "to RoPE geometry, which is exactly what position schemes are allowed to change."
            )
        seg, pos, pref, val = batch.seg_ids, batch.order_ids, batch.prefix_len, batch.valid
        aud = batch.is_audio if bidirectional_audio else None
        if bidirectional_audio and aud is None:
            raise ValueError(
                "bidirectional_audio is set but ScriptBatch.is_audio is None -- without it the "
                "flex predicate would silently fall back to the causal rule while the dense path "
                "used the bidirectional one, and the two backends would train different models."
            )

        def mask_mod(b, h, q, kv):
            qs, ks = seg[b, q], seg[b, kv]
            qp, kp = pos[b, q], pos[b, kv]
            q_spine, k_spine = qs == 0, ks == 0
            causal = kp <= qp
            same_branch = (qs == ks) & (~q_spine)
            own = same_branch & causal
            if aud is not None:
                own = own | (same_branch & aud[b, q] & aud[b, kv])
            return ((q_spine & k_spine & causal) | ((~q_spine) & k_spine & (kp < pref[b, q])) | own) & val[b, kv]

        return mask_mod

    def _reject_fsm_with_bidirectional_audio(self, state_machine: bool) -> None:
        """The FSM decode path cannot implement bidirectional audio.

        It ingests the window ONE FRAME AT A TIME behind a KV cache, so an early
        frame can never see a later one whatever mask it is handed -- that is the
        point of the state machine. Silently decoding a bidirectionally-trained
        model that way is a train/decode mismatch that would surface only as an
        unexplained WER gap, so refuse instead.
        """
        if state_machine and self._bidirectional_audio:
            raise ValueError(
                "use_state_machine_inference is incompatible with bidirectional_audio: the FSM "
                "ingests the window one frame at a time behind a KV cache, so an early frame can "
                "never see a later one no matter what mask it is given. Use the default decode "
                "path, or train with bidirectional_audio=false."
            )

    def _llm_forward(self, **kwargs):
        """Refuse a mask PAIR that never passed through :meth:`_per_layer_masks`.

        ``_training_attention`` returns ``(local, full)`` when modality_local_layers > 0.
        If a caller forwards that straight to the LLM, HF would treat the tuple as one
        attention mask: at best it raises somewhere deep, at worst a single mask is used
        for every layer and the arm trains a rule nobody asked for while the config still
        says modality_local_layers=n. Fail loudly at the boundary instead.
        """
        if isinstance(kwargs.get("attention_mask"), tuple):
            raise ValueError(
                "a (local, full) mask pair reached _llm_forward -- the caller did not enter "
                "_per_layer_masks(), so modality_local_layers would be silently wrong."
            )
        mask = kwargs.get("attention_mask")
        if self._gemma4 and isinstance(mask, Tensor) and mask.dim() == 4:
            # SCRIPT's own 4D mask would otherwise be used by EVERY layer, turning Gemma's sliding-window layers global.
            kwargs["attention_mask"] = per_layer_type_masks(
                mask, kwargs["position_ids"], int(self.llm.config.sliding_window)
            )
        return super()._llm_forward(**kwargs)

    @contextmanager
    def _per_layer_masks(self, masks):
        """Give layers [0, n) the modality-local mask and the rest the full one.

        HF passes ONE attention_mask to every decoder layer, so a per-depth rule has to
        intercept the layer call itself. Each layer's forward is wrapped to substitute
        its own mask; the originals are restored on exit, including on exception, so a
        failed step cannot leave the model permanently patched.

        ``masks`` is None or a single mask (nothing to do) or the (local, full) pair.
        """
        if not isinstance(masks, tuple):
            yield
            return
        local_mask, full_mask = masks
        n_local = int(getattr(self.core_cfg, "modality_local_layers", 0) or 0)
        layers = list(self._llm_core_layers())
        if n_local > len(layers):
            raise ValueError(f"modality_local_layers={n_local} exceeds the LLM's {len(layers)} layers")
        originals = [lyr.forward for lyr in layers]
        try:
            for i, lyr in enumerate(layers):
                chosen = local_mask if i < n_local else full_mask
                lyr.forward = _mask_substituting_forward(originals[i], chosen)
            yield
        finally:
            for lyr, fwd in zip(layers, originals):
                lyr.forward = fwd

    def _llm_core_layers(self):
        """The decoder layer list, under whatever PEFT/wrapper nesting is present."""
        llm = self.llm
        if hasattr(llm, "base_model") and hasattr(llm.base_model, "model"):
            llm = llm.base_model.model
        core = llm.model if hasattr(llm, "model") else llm
        return core.layers

    @contextmanager
    def _publish_is_audio(self, mask):
        """Expose ``mask`` to the audio q/k/v hooks for the duration of the block."""
        prev = self._cur_is_audio
        self._cur_is_audio = mask
        try:
            yield
        finally:
            self._cur_is_audio = prev

    def _training_llm_out(self, batch: ScriptBatch):
        """The LLM forward of one flat-layout training batch: embeddings -> masks -> (two-stream) layers -> logits."""
        if getattr(self, "_tower", None) is not None:
            out = self._tower_training_forward(batch)
        else:
            input_embeds = self._script_input_embeds(batch)
            impl, mask = self._training_attention(batch, input_embeds.dtype)
            plan = getattr(batch, "attn_plan", None)
            if self._attn_backend == "script" and plan is None:
                # The structured backend needs the plan to know the block layout; with
                # none active it falls through to plain SDPA, which is BOTH causal and
                # blind to the cross-branch rule the whole design rests on. Refuse
                # rather than train a silently different model.
                raise ValueError(
                    "attn_backend='script' but the batch carries no attn_plan, so the structured "
                    "kernel would fall back to unmasked SDPA -- branches would attend each other. "
                    "Use attn_backend='dense' or 'flex', or populate batch.attn_plan via "
                    "script_attention.build_attention_plan()."
                )
            if plan is not None and self._bidirectional_audio:
                plan = replace(plan, bidirectional_audio=True)
            # Activation checkpointing recomputes this forward during backward(), by
            # which time the context manager below has already restored the previous
            # implementation. The recompute would then run under a DIFFERENT attention
            # backend than the forward -- torch compares the saved tensors' metadata and
            # raises CheckpointError (or, with flex, the BlockMask reaches SDPA and dies
            # on .ndim). Record what this step trained under so backward() can re-enter it.
            self._train_attn_ctx = (impl, plan if self._attn_backend == "script" else None)
            with (
                self._attn_implementation(impl),
                _maybe_plan(plan if self._attn_backend == "script" else None),
                self._per_layer_masks(mask),
                self._modality_mask_published(batch),
            ):
                out = self._llm_forward(
                    inputs_embeds=input_embeds,
                    attention_mask=_top_level_mask(mask),
                    position_ids=batch.position_ids,
                    use_cache=False,
                    return_dict=True,
                )
        return out

    def _setup_modality_layers(self, n_local: int) -> None:
        """Install the two-stream lower layers the config asks for (text-blind, bypass, audio LoRA, whole-sequence)."""
        self._modality = None
        self._text_blind = bool(getattr(self.core_cfg, "modality_text_blind", False))
        bypass = bool(getattr(self.core_cfg, "audio_bypass_local", False))
        lora_rank = int(getattr(self.core_cfg, "modality_lora_rank", 0) or 0)
        n_top = int(getattr(self.core_cfg, "train_top_layers", -1))
        self._tower = None
        whole = bool(getattr(self.core_cfg, "audio_whole_sequence", False))
        if whole:
            if bypass or lora_rank <= 0 or not self._text_blind:
                raise ValueError(
                    "audio_whole_sequence needs modality_lora_rank > 0, modality_text_blind and no bypass"
                )
            if str(self.core_cfg.attn_backend or "dense").lower() != "dense":
                raise ValueError("audio_whole_sequence is implemented for attn_backend='dense' only")
            if str(self.core_cfg.loss_type or "forced").lower() != "forced" or getattr(
                self.core_cfg, "twod_layout", False
            ):
                raise ValueError("audio_whole_sequence needs the flat layout and forced loss")
            if int(getattr(self.core_cfg, "audio_history_chunks", 0) or 0) != 0 or int(
                getattr(self.core_cfg, "audio_window_frames", 0) or 0
            ):
                raise ValueError("audio_whole_sequence needs audio_history_chunks=0 and no fixed audio window")
            if self.core_cfg.train_mask_modes:
                raise ValueError("audio_whole_sequence does not support train_mask_modes")
        if self._text_blind or bypass or lora_rank > 0:
            if n_local <= 0:
                raise ValueError(
                    "modality_text_blind / audio_bypass_local / modality_lora_rank need modality_local_layers > 0"
                )
            if not self._text_blind:
                raise ValueError("audio_bypass_local / modality_lora_rank require modality_text_blind=true")
            if bypass and lora_rank > 0:
                raise ValueError("audio_bypass_local and modality_lora_rank are separate arms; set only one")
            if str(self.core_cfg.attn_backend or "dense").lower() not in ("flex", "dense"):
                raise ValueError("modality_text_blind is implemented for attn_backend='flex' and 'dense' only")
            if getattr(self.core_cfg, "twod_layout", False) or getattr(self.core_cfg, "bidirectional_audio", False):
                raise ValueError("modality_text_blind does not support twod_layout or bidirectional_audio")
        if n_top >= 0:
            from nemo.collections.speechlm2.parts.script_modality import freeze_all_but_top_layers

            _llm = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
            freeze_all_but_top_layers(_llm.model if hasattr(_llm, "model") else _llm, self._llm_core_layers(), n_top)
            logging.info(
                "train_top_layers=%d: LLM body frozen except the last %d layers and the final norm", n_top, n_top
            )
        if whole:
            from nemo.collections.speechlm2.parts.script_modality import TwoTower

            _llm = self.llm.get_base_model() if hasattr(self.llm, "get_base_model") else self.llm
            self._tower = TwoTower(
                _llm,
                self._llm_core_layers(),
                n_local,
                lora_rank,
                lora_alpha=float(getattr(self.core_cfg, "modality_lora_alpha", 0.0) or 0.0),
                lora_targets=getattr(self.core_cfg, "modality_lora_targets", None),
            )
            # registered so the optimizer, DDP and checkpoints see the audio stream's LoRA
            self.audio_tower_lora = self._tower.lower_lora
            logging.info(
                "audio_whole_sequence: K=%d, audio stream = one causal sequence per utterance, LoRA r=%d (+%.1fM params)",
                n_local,
                lora_rank,
                sum(p_.numel() for p_ in self._tower.parameters()) / 1e6,
            )
        elif bypass or lora_rank > 0:
            from nemo.collections.speechlm2.parts.script_modality import ModalityLayers

            self._modality = ModalityLayers(
                self._llm_core_layers(),
                n_local,
                mask_fn=lambda: self._cur_is_audio,
                bypass=bypass,
                lora_rank=lora_rank,
                lora_alpha=float(getattr(self.core_cfg, "modality_lora_alpha", 0.0) or 0.0),
                lora_targets=getattr(self.core_cfg, "modality_lora_targets", None),
                skip_layers=int(getattr(self.core_cfg, "audio_skip_layers", 0) or 0),
                lora_top=bool(getattr(self.core_cfg, "modality_lora_top", True)),
            )
            logging.info(
                "two-stream lower layers: K=%d skip=%d bypass=%s lora_rank=%d (+%.1fM trainable LoRA params)",
                n_local,
                self._modality.n_skip,
                bypass,
                lora_rank,
                sum(p_.numel() for p_ in self._modality.parameters()) / 1e6,
            )

    def _tower_training_forward(self, batch: ScriptBatch):
        """Run c: audio as one causal stream per utterance and text as a compact stream, merged at layer K."""
        if batch.is_audio is None or batch.order_ids is None:
            raise ValueError("audio_whole_sequence needs ScriptBatch.is_audio and order_ids")
        enc, enc_lens = self.perception(input_signal=batch.audios, input_signal_length=batch.audio_lens)
        frame_index = batch.audio_frame_index
        if frame_index is None:  # history 0: audio slots are the frames in order, one slot per frame
            frame_index = batch.is_audio.long().cumsum(dim=1) - 1
        impl, mask = self._training_attention(batch, enc.dtype)
        self._train_attn_ctx = (impl, None)
        with self._attn_implementation(impl):
            return self._tower.forward(
                self._embed_tokens,
                self._llm_forward,
                enc,
                enc_lens,
                batch.input_tokens,
                batch.seg_ids,
                batch.order_ids,
                batch.prefix_len,
                batch.valid,
                batch.is_audio,
                frame_index,
                batch.position_ids,
                mask,
            )

    def _audio_tower_fn(self):
        """Decoder handle for run C's audio stream: ``(frames (N, Lp, H), lens (N,)) -> (N, Lp, H)``."""

        def fn(frames: Tensor, lens: Tensor) -> Tensor:
            valid = torch.arange(frames.shape[1], device=frames.device)[None] < lens[:, None]
            return self._tower.audio_stream(frames, valid)

        return fn

    def _modality_decode_ctx(self, q_audio: Tensor, k_audio: Tensor, k_valid: Tensor, inject: Optional[Tensor] = None):
        """Context for ONE decoder LLM call under text-blind lower layers (see parts/script_modality.py).

        Publishes which query rows are audio and gives layers [0, K) the disjoint-stream mask. With text_blind
        but no bypass/LoRA (a pure mask arm) there is nothing to publish, only the mask to swap.
        """
        dtype = self._embed_tokens(torch.zeros(1, 1, dtype=torch.long, device=q_audio.device)).dtype
        if self._tower is not None:
            return self._tower.decode_context(q_audio, k_audio, k_valid, dtype, inject=inject)
        if self._modality is not None:
            return self._modality.decode_context(self._publish_is_audio, q_audio, k_audio, k_valid, dtype)
        from nemo.collections.speechlm2.parts.script_modality import ModalityLayers, local_additive_mask

        helper = ModalityLayers.__new__(ModalityLayers)
        helper.layers = list(self._llm_core_layers())
        helper.n_local = int(self.core_cfg.modality_local_layers)
        return helper.local_mask(local_additive_mask(q_audio, k_audio, k_valid, dtype))

    @contextmanager
    def _modality_mask_published(self, batch: ScriptBatch):
        """Expose ``batch.is_audio`` to the audio q/k/v hooks for one forward.

        Cleared on exit so a later forward cannot silently reuse a stale batch's mask;
        the hooks treat None as 'shared projections', so a decode path that never sets
        it behaves exactly like modality_specific_qkv=False.
        """
        if not (bool(getattr(self.core_cfg, "modality_specific_qkv", False)) or self._modality is not None):
            yield
            return
        if batch.is_audio is None:
            raise ValueError(
                "modality_specific_qkv=True but ScriptBatch.is_audio is None -- audio would "
                "be projected by the TEXT weights while the config claims otherwise."
            )
        # Recorded for backward(): with activation checkpointing the LLM forward is
        # REPLAYED inside backward, long after this block has exited. If the replay saw
        # _cur_is_audio=None it would project audio with the SHARED weights while the
        # original forward used the private ones, and torch compares the saved tensors'
        # metadata and raises CheckpointError. This is the same hazard the attention
        # implementation already works around via _train_attn_ctx.
        self._train_is_audio = batch.is_audio
        with self._publish_is_audio(batch.is_audio):
            yield

    def _training_attention(self, batch: ScriptBatch, dtype):
        """(attn_implementation, attention_mask) for this batch's backend."""
        if self._bidirectional_audio and batch.is_audio is None:
            raise ValueError(
                "bidirectional_audio is set but ScriptBatch.is_audio is None -- the mask would "
                "silently fall back to the causal rule, so the model would train under a rule it "
                "was not configured for and nothing would say so."
            )
        if self._attn_backend == "flex":
            from torch.nn.attention.flex_attention import create_block_mask

            B, T = batch.seg_ids.shape
            block_mask = create_block_mask(
                self._script_mask_mod(batch, self._bidirectional_audio),
                B=B,
                H=None,
                Q_LEN=T,
                KV_LEN=T,
                device=batch.seg_ids.device,
            )
            n_local = int(getattr(self.core_cfg, "modality_local_layers", 0) or 0)
            if n_local > 0:
                local_mask = create_block_mask(
                    self._script_mask_mod_local(batch, self._bidirectional_audio, getattr(self, "_text_blind", False)),
                    B=B,
                    H=None,
                    Q_LEN=T,
                    KV_LEN=T,
                    device=batch.seg_ids.device,
                )
                # Two masks, swapped at layer n_local by _per_layer_masks().
                return "flex_attention", (local_mask, block_mask)
            return "flex_attention", block_mask
        if self._attn_backend == "script":
            return "script", None
        mode = getattr(self, "_mask_mode", "normal")
        if mode == "no_history":
            prefix_len = history_free_prefix_len(batch.prefix_len, batch.seg_ids, batch.valid)
        else:
            prefix_len = batch.prefix_len
        if mode == "no_audio" and batch.is_audio is None:
            raise ValueError("train mask mode 'no_audio' needs ScriptBatch.is_audio, and it is None")
        full = build_script_mask(
            batch.seg_ids,
            batch.order_ids,
            prefix_len,
            batch.valid,
            dtype,
            is_audio=batch.is_audio if (self._bidirectional_audio or mode == "no_audio") else None,
            text_only=(mode == "no_audio"),
            bidirectional_audio=self._bidirectional_audio,
        )
        if getattr(self, "_text_blind", False) and getattr(self, "_tower", None) is None:
            if mode != "normal" or batch.is_audio is None:
                raise ValueError("modality_text_blind needs ScriptBatch.is_audio and the 'normal' train mask mode")
            # Layers [0, K): the two modalities are disjoint streams. Swapped in by _per_layer_masks().
            local = build_script_mask(
                batch.seg_ids,
                batch.order_ids,
                prefix_len,
                batch.valid,
                dtype,
                is_audio=batch.is_audio,
                text_only=True,
                bidirectional_audio=False,
            )
            return "eager", (local, full)
        return "eager", full

    # ------------------------------------------------------------------
    # 2-D layout: spine forwarded once, branches on a batch axis
    # ------------------------------------------------------------------

    def _twod_branch_embeds(self, branch_ids: Tensor, branch_frame_index: Tensor, utt_frames: Tensor) -> Tensor:
        """Embed one utterance's branches, splicing in its encoder frames.

        Args:
            branch_ids: (N, b) tokens; audio slots hold ``AUDIO_TOKEN_IDX``.
            branch_frame_index: (N, b) global frame index at audio slots, -1 elsewhere.
            utt_frames: (T_enc, H) this utterance's encoder output.
        """
        audio_mask = branch_ids == AUDIO_TOKEN_IDX
        text_ids = branch_ids.where(~audio_mask, torch.zeros_like(branch_ids))
        embeds = self._embed_tokens(text_ids)  # (N, b, H)
        # A branch window may run past the real audio on the final chunk; those
        # slots gather a zero frame, matching the flat path's padded gather.
        need = int(branch_frame_index.max().item()) + 1
        if need > utt_frames.shape[0]:
            utt_frames = F.pad(utt_frames, (0, 0, 0, need - utt_frames.shape[0]))
        gathered = utt_frames[branch_frame_index.clamp(min=0)]  # (N, b, H)
        return torch.where(audio_mask.unsqueeze(-1), gathered, embeds)

    def _twod_spine_cache(self, two, dtype):
        """Forward every utterance's spine once and return the shared K/V cache.

        The spine is plain causal text -- exactly its role in the flat layout,
        where spine tokens never attend audio.
        """
        spine_embeds = self._embed_tokens(two.spine_ids)
        out = self._llm_forward(
            inputs_embeds=spine_embeds,
            attention_mask=build_spine_mask(two.spine_positions, two.spine_valid, dtype),
            position_ids=two.spine_positions,
            use_cache=True,
            return_dict=True,
        )
        return out.past_key_values

    def _branch_loss_sum(self, two, audio_embs, cache, dtype, i: int, lo: int, hi: int) -> Tensor:
        """Summed cross-entropy for branches ``[lo, hi)`` of utterance ``i``.

        Returning the SUM (not the mean) lets the caller divide once by the
        batch-wide target count, so any micro-batch split gives the same loss.

        Kept as one function so it can be wrapped in ``torch.utils.checkpoint``:
        the logits are ``(hi-lo, b, vocab)`` and the vocabulary is ~152k, so
        materialising every branch's logits at once is the single largest term in
        the step. Under checkpointing only one micro-batch's worth exists at a
        time, recomputed during backward.
        """
        n = hi - lo
        # This utterance's REAL spine length: the batched spine forward pads to the
        # batch maximum, and the branches must see only the real columns.
        spine_len = int(two.spine_lens[i])
        valid = two.branch_valid[i, lo:hi]
        embeds = self._twod_branch_embeds(two.branch_ids[i, lo:hi], two.branch_frame_index[i, lo:hi], audio_embs[i])
        out = self._llm_forward(
            inputs_embeds=embeds,
            attention_mask=build_twod_branch_mask(
                two.branch_prefix[i, lo:hi],
                valid,
                int(two.spine_lens[i]),
                dtype,
                # Audio slots still hold the placeholder id at this point, so the
                # branch grid identifies them without a separate field.
                branch_is_audio=((two.branch_ids[i, lo:hi] == AUDIO_TOKEN_IDX) if self._bidirectional_audio else None),
            ),
            position_ids=two.branch_positions[i, lo:hi],
            # Fresh shallow copy per micro-batch, so nothing downstream can mutate
            # the shared spine cache that later micro-batches still need.
            past_key_values=broadcast_spine_cache(cache, i, n, spine_len),
            use_cache=False,
            return_dict=True,
        )
        targets = two.branch_targets[i, lo:hi]
        # Padding slots already carry IGNORE_INDEX, so they contribute nothing.
        with loss_parallel():
            return F.cross_entropy(
                out["logits"].flatten(0, 1),
                targets.flatten(0, 1),
                reduction="sum",
                ignore_index=IGNORE_INDEX,
            )

    def on_train_batch_end(self, outputs, batch, batch_idx: int) -> None:
        """Drive the training-WER decode AFTER the step is completely finished.

        It must not live inside training_step. Doing so ran extra forward passes
        and toggled module train/eval state between the forward and its
        recomputation, which corrupts activation checkpointing:

            torch.utils.checkpoint: Recomputed values for the following tensors
            have different metadata than during the forward pass.

        Both DFW SCRIPT arms died that way at exactly step 500 -- the first step
        where train_wer_every_n_steps fired. By on_train_batch_end the backward
        and optimizer step are done, so nothing this does can perturb them.
        """
        super().on_train_batch_end(outputs, batch, batch_idx)
        self._maybe_log_training_wer(batch)

    def _maybe_log_training_wer(self, batch: ScriptBatch) -> None:
        """Log ``training_batch_wer`` on a bounded sample of the training batch.

        Named to match the ASR collection so CHAT and SCRIPT land on one wandb
        panel, and like CHAT's it is a real decode rather than a teacher-forced
        score, so the two measure the same thing.

        Deliberately cheap and deliberately noisy: a handful of utterances every
        few hundred steps is enough to see a training curve diverge from
        validation, and not enough to slow the run. It is NOT a substitute for
        val_wer -- it is measured on whatever chunk size this batch drew, which for
        a multi chunk-size arm varies step to step.

        Module train/eval flags are saved and restored EXACTLY, per module. A bare
        self.train() afterwards would be wrong: _training_step_inner deliberately
        puts frozen submodules back into eval, and clobbering that would silently
        re-enable dropout in a frozen encoder for every later step.

        Any failure is swallowed: a metric must never be able to kill a run.
        """
        every = int(getattr(self.core_cfg, "train_wer_every_n_steps", 0) or 0)
        if every <= 0 or self._trainer is None:
            return
        step = int(self.trainer.global_step)
        if step == 0 or step % every != 0:
            return

        n = max(int(getattr(self.core_cfg, "train_wer_max_utts", 4) or 4), 1)
        refs = [t for t in (batch.text or [])][:n]
        if not refs or batch.audios is None:
            return

        was_training = {name: m.training for name, m in self.named_modules()}
        try:
            self.eval()
            with torch.no_grad():
                hyps = self.generate(
                    audios=batch.audios[: len(refs)],
                    audio_lens=batch.audio_lens[: len(refs)],
                    system_prompt=self._val_system_prompt,
                    max_new_tokens=self.val_max_new_tokens_per_chunk,
                    chunk_size_override=batch.chunk_size,
                )
            metric = WER(normalize=False, verbose=False)
            metric.update("train", refs=refs, hyps=[str(h) for h in hyps])
            for name, value in metric.compute().items():
                if name == "wer":
                    self.log("training_batch_wer", value.to(self.device), on_step=True)
        except Exception as e:  # pragma: no cover - never let a metric kill training
            logging.warning("training_batch_wer skipped: %r", e)
        finally:
            for name, m in self.named_modules():
                if name in was_training:
                    m.train(was_training[name])
            # generate() may have retuned the encoder's look-ahead; put it back.
            if getattr(self, "_last_chunk_size", None) is not None:
                self._set_encoder_att_context(self._last_chunk_size)

    # ------------------------------------------------------------------
    # Banded loss: exact memory reduction (branch groups + chunked read-out)
    # ------------------------------------------------------------------
    def _branch_span_bounds(self, batch: ScriptBatch, lat):
        """``(start, end, real)`` per (row, lattice segment), derived from the lattice.

        Batch size 1 hides the hard part: after collation each utterance keeps its own
        spine length and per-chunk span widths, so lattice segment ``n`` sits at a
        DIFFERENT absolute position in every row, and rows with fewer chunks have no
        segment there at all. A single shared slice would cut different content out of
        each row -- which is what the seg_ids-based version did.

        A segment is ``[vs][audio x w][ve][span x kt][eot]`` and ``branch_ve_abs``
        points at its ``<ve>``, so::

            start = ve_abs - 1 - w        end = ve_abs + span_len + 2

        ``collate_packed_banded_examples`` fills padded entries with ``ve_abs = 0``,
        and no real ``<ve>`` can land on 0 (the spine is there), so ``ve_abs > 0`` is
        an exact test for "this row actually has this segment".
        """
        hist = int(getattr(self.core_cfg, "audio_history_chunks", 0) or 0)
        win = int(getattr(self.core_cfg, "audio_window_frames", 0) or 0)
        if hist or win:
            raise NotImplementedError(
                "branch_group_size does not support audio_history_chunks / "
                "audio_window_frames yet: those make the audio window per-chunk, so a "
                "segment's width is no longer chunk_size and these bounds would be wrong."
            )
        w = int(batch.chunk_size)
        ve = lat.branch_ve_abs
        start = ve - 1 - w
        end = ve + lat.branch_span_len + 2
        return start, end, ve > 0

    def _readout_logprobs(self, hidden: Tensor, idx: Tensor, tgt: Tensor, chunk: int) -> Tuple[Tensor, Tensor]:
        """``log P(target)`` and ``log P(<eot>)`` at the scored positions only.

        Two things this avoids, both measured to dominate peak memory:
          * the ``(B, L, V)`` logits tensor -- only ``idx`` is ever read, so the head
            runs on gathered hidden states instead of the whole sequence;
          * the float32 copy of that tensor for the logsumexp -- rows are processed
            ``chunk`` at a time, so only ``chunk x V`` floats exist at once.

        At band 3 / chunk 2 on Qwen3-0.6B the vocab projection was 63% of peak.
        """
        B, M = idx.shape
        H = hidden.shape[-1]
        head = self._lm_head_module
        if head is None:
            raise RuntimeError("no lm_head module; cannot read out scored positions")
        hs = hidden.gather(1, idx.unsqueeze(-1).expand(B, M, H))
        step = int(chunk) if chunk and chunk > 0 else M
        tok_parts, stop_parts = [], []
        for i in range(0, M, step):
            lg = softcap(head(hs[:, i : i + step]).float(), getattr(self.llm.config, "final_logit_softcapping", None))
            lse = torch.logsumexp(lg, dim=-1)
            stop_parts.append(lg[..., self._eot_id] - lse)
            t = tgt[:, i : i + step]
            tk = lg.gather(-1, t.clamp(min=0).unsqueeze(-1)).squeeze(-1) - lse
            tok_parts.append(torch.where(t == IGNORE_INDEX, torch.zeros_like(tk), tk))
        return torch.cat(tok_parts, dim=1), torch.cat(stop_parts, dim=1)

    @contextmanager
    def _llm_layer_checkpointing_disabled(self):
        """HF's per-layer gradient checkpointing OFF for the duration.

        WHY: ``_banded_logprobs_grouped`` wraps each group in
        ``torch.utils.checkpoint``. With ``activation_checkpointing=true`` the LLM
        ALSO checkpoints every decoder layer, so the group checkpoint nests around
        28 inner ones -- and the two do not compose. The inner frames save a
        different tensor sequence on the recompute than on the forward, and the
        outer frame's metadata check fails the step:

            torch.utils.checkpoint: Recomputed values for the following tensors
            have different metadata than during the forward pass

        Job 22363647 died this way at step 0 on all 12 ranks. Ablated locally:
        the trigger is activation_checkpointing alone (PASS at 0 for both fp32
        and bf16, FAIL at 1 for both) -- not precision, and not the band.

        WHERE IT MUST GO: INSIDE the checkpointed callable. ``checkpoint`` re-runs
        that callable during backward(), long after a context entered around the
        calling loop has exited -- so setting it there would leave the forward
        with inner checkpointing off and the recompute with it on, the identical
        mismatch with the sign flipped.

        Costs nothing in peak memory: the enclosing group checkpoint already
        discards the whole group's activations, so the live set is one group
        either way -- which is precisely what branch_group_tokens bounds.
        """
        mods = [m for m in self.llm.modules() if getattr(m, "gradient_checkpointing", False)]
        for m in mods:
            m.gradient_checkpointing = False
        try:
            yield
        finally:
            for m in mods:
                m.gradient_checkpointing = True

    def _init_dual_vocab(self) -> None:
        """Build both vocabulary bundles and register both tables.

        Both stay registered so both keep optimizer state and both are seen by
        DDP. Only one is pointed at by ``self.embed_tokens`` / ``llm.lm_head``
        at a time; the other's parameters simply receive no gradient for that
        batch, which the banded path's manual all-reduce already handles by
        filling missing grads with zeros.
        """
        from nemo.collections.speechlm2.parts.dual_vocab import (
            VocabBundle,
            build_asr_vocab_bundle,
            resolve_special_ids,
            validate_chunk_split,
        )

        chunks = (
            list(self.core_cfg.chunk_size)
            if isinstance(self.core_cfg.chunk_size, (list, tuple))
            else [int(self.core_cfg.chunk_size)]
        )
        small = list(getattr(self.core_cfg, "small_vocab_chunks", None) or [])
        large_chunks = validate_chunk_split(chunks, small)
        self._small_vocab_chunks = {int(c) for c in small}

        ids = resolve_special_ids(
            self.tokenizer, ScriptSTTDataset.audio_open_token, ScriptSTTDataset.audio_close_token
        )
        large = VocabBundle(
            name="llm",
            tokenizer=self.tokenizer,
            embed=self.embed_tokens,
            head=self._lm_head_module,
            **ids,
        )
        smallb = build_asr_vocab_bundle(
            self.core_cfg.pretrained_asr,
            self.tokenizer,
            self.embed_tokens.weight.data,
            ScriptSTTDataset.audio_open_token,
            ScriptSTTDataset.audio_close_token,
        )
        self._vocab_bundles = {"llm": large, "asr": smallb}
        # Registered under their own names so BOTH sets of parameters exist for
        # the optimizer and for DDP, regardless of which one embed_tokens points
        # at right now.
        self._vocab_tables = torch.nn.ModuleDict(
            {"llm_embed": large.embed, "asr_embed": smallb.embed, "asr_head": smallb.head}
        )
        self._active_vocab = "llm"
        logging.info(
            "dual-vocab: chunks %s -> small (%d pieces), chunks %s -> large (%d pieces)",
            sorted(self._small_vocab_chunks),
            len(smallb),
            large_chunks,
            len(large),
        )

    # --- dual vocab: keep the ALIASES canonical in checkpoints -------------
    #
    # embed_tokens and llm.lm_head are re-pointed per batch, so they appear in
    # the state_dict with whatever shape was active when the checkpoint was
    # written -- chunk 2 saves 1050 rows, chunk 14 saves 151936. A restart
    # constructs the model with the LARGE vocabulary active and then dies with
    #   size mismatch for llm.lm_head.weight: copying a param with shape
    #   [1050, 2048] ... current model is [151936, 2048]
    # which is how cmp_script_dualvocab failed on every resume after its first
    # leg. The canonical tables live under _vocab_tables.* and are always
    # correct; these two hooks make the aliases agree with them in both
    # directions, so a checkpoint is readable whatever was active at save time.

    def on_save_checkpoint(self, checkpoint) -> None:
        super().on_save_checkpoint(checkpoint)
        if getattr(self, "_dual_vocab", False) and checkpoint.get("state_dict", None):
            from nemo.collections.speechlm2.parts.dual_vocab import canonicalize_saved_aliases

            canonicalize_saved_aliases(checkpoint["state_dict"], self._vocab_bundles["llm"].embed.weight.detach())

    def on_load_checkpoint(self, checkpoint) -> None:
        if getattr(self, "_dual_vocab", False) and checkpoint.get("state_dict", None):
            from nemo.collections.speechlm2.parts.dual_vocab import repair_loaded_aliases

            if repair_loaded_aliases(checkpoint["state_dict"]):
                logging.info("dual-vocab: repaired aliased embed/lm_head keys from the canonical table")
        super().on_load_checkpoint(checkpoint)

    def _select_vocab_for_chunk(self, chunk_size) -> None:
        """Point the model at the vocabulary this batch's chunk size uses.

        Re-points the two attributes every read goes through -- embed_tokens
        (``_embed_tokens``, ``_embed_ref_tensor``) and llm.lm_head
        (``_lm_head_module``) -- plus the tokenizer and the ids the packed
        layout is built from. Anything that reads those picks up the change with
        no further plumbing.
        """
        if not self._dual_vocab:
            return
        want = "asr" if int(chunk_size) in self._small_vocab_chunks else "llm"
        if want == getattr(self, "_active_vocab", None):
            return
        b = self._vocab_bundles[want]
        self.embed_tokens = b.embed
        self.llm.lm_head = b.head
        self.llm.config.vocab_size = len(b)
        self.tokenizer = b.tokenizer
        self._vision_start_id, self._vision_end_id = b.vision_start_id, b.vision_end_id
        self._eot_id = b.eot_id
        # text_pad_id is a PROPERTY derived from self.tokenizer, so it follows
        # the line above on its own -- assigning it raises (no setter), and the
        # bundle's pad_id is kept only so the dataset side can be checked
        # against it.
        self._active_vocab = want

    def _forward_branch_group(
        self,
        batch: ScriptBatch,
        idx: Tensor,
        keep_valid: Tensor,
        ve_abs: Tensor,
        k1: int,
        last: Tensor,
    ):
        """Run ``[spine | this group's segments]`` per row and score just those segments.

        EXACT, and the mask is why: a branch query attends to spine keys below its own
        ``prefix_len`` and to its own segment, never to another branch; a spine query
        attends only to spine. So branches are conditionally independent given the
        spine, and a group sees exactly what it saw in the fused forward.

        The spine is re-run per group -- small next to the branches it replaces.
        """
        gather = lambda t, fill: (None if t is None else t.gather(1, idx).masked_fill(~keep_valid, fill))
        sub = replace(
            batch,
            input_tokens=gather(batch.input_tokens, self.text_pad_id),
            position_ids=gather(batch.position_ids, 0),
            order_ids=gather(batch.order_ids, 0),
            seg_ids=gather(batch.seg_ids, -1),
            prefix_len=gather(batch.prefix_len, 0),
            target_tokens=gather(batch.target_tokens, IGNORE_INDEX),
            is_audio=gather(batch.is_audio, False),
            audio_frame_index=gather(batch.audio_frame_index, -1),
            valid=batch.valid.gather(1, idx) & keep_valid,
        )
        # attn_plan is an optional attribute, not a field, and it indexes the FULL
        # packed sequence; carrying it over would mask the wrong pairs.
        try:
            sub.attn_plan = None
        except Exception:
            pass
        embeds = self._script_input_embeds(sub)
        impl, mask = self._training_attention(sub, embeds.dtype)
        with (
            self._llm_layer_checkpointing_disabled(),
            self._attn_implementation(impl),
            self._per_layer_masks(mask),
            self._modality_mask_published(sub),
        ):
            out = self._llm_forward(
                inputs_embeds=embeds,
                attention_mask=_top_level_mask(mask),
                position_ids=sub.position_ids,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
        hidden = out["hidden_states"][-1]
        seq_len = hidden.shape[1]
        gidx = ve_abs.unsqueeze(-1) + torch.arange(k1, device=hidden.device)
        gidx = torch.minimum(gidx, last).clamp(min=0, max=seq_len - 1).reshape(hidden.shape[0], -1)
        tgt = sub.target_tokens.gather(1, gidx)
        return self._readout_logprobs(hidden, gidx, tgt, int(self.core_cfg.logit_chunk))

    def _banded_training_step(self, batch: ScriptBatch, batch_idx: int):
        """Marginalise the loss over every in-band word-to-chunk assignment.

        Runs the ORDINARY flat packed forward -- same embeds, same SCRIPT mask,
        one fused call -- and differs only in the reduction. The batch carries
        ``C`` branch segments per chunk instead of one; the mask needs no change,
        because it already gives each segment its own history through
        ``kp < prefix_len[q]`` and the candidates differ only in ``prefix_len``.

        The flat layout rather than the 2-D one is a measured choice. At one node
        the 2-D path cost 5.11 s/step against flat's 0.55 s/step for the SAME
        objective (``band_words=0`` is exactly the forced loss), because the 2-D
        premise that the spine K/V is broadcast and never copied is defeated by
        transformers' ``DynamicLayer.update``, which concatenates the stride-0
        expansion once per branch. Flat has no spine cache at all.
        """
        lat = batch.banded
        k1 = int(lat.span_len) + 1
        last = (lat.branch_ve_abs + lat.branch_span_len).unsqueeze(-1)  # (B, N, 1)

        group = int(getattr(self.core_cfg, "branch_group_size", 0) or 0)
        tokens = int(getattr(self.core_cfg, "branch_group_tokens", 0) or 0)
        if group > 0 or tokens > 0:
            # Disarm UNCONDITIONALLY whenever the feature is on -- even for batches that
            # end up not grouping. Whether a batch needs grouping depends on its own
            # segment count, so a per-batch decision would leave some ranks using DDP's
            # bucket all-reduces and others the manual one: rank-dependent collectives,
            # which is precisely what deadlocked 19470955.
            self._disarm_ddp_reducer()
            start, end, real = self._branch_span_bounds(batch, lat)
            plan = self._plan_groups(start, end, real, int(start.shape[1]), group)
            if len(plan) > 1:
                tok_lp, stop_lp = self._banded_logprobs_grouped(batch, lat, k1, last, plan, start, end, real)
                return self._banded_loss_from_logprobs(tok_lp, stop_lp, lat, batch, batch_idx)
            # ONE group means the whole utterance fits the budget, so grouping buys
            # nothing and costs a checkpoint recompute plus a spine re-run. Fall through
            # to the single fused forward.
            #
            # This is what made multi-lookahead slow: at chunk 14 and 7 the band is 1
            # (C=3) and the utterance fits easily, yet every such batch -- two thirds of
            # the mix -- was still paying group machinery it never needed. Only chunk 2
            # at band 4 has to group.

        input_embeds = self._script_input_embeds(batch)
        impl, mask = self._training_attention(batch, input_embeds.dtype)
        plan = getattr(batch, "attn_plan", None)
        if self._attn_backend == "script" and plan is None:
            raise ValueError(
                "attn_backend='script' but the batch carries no attn_plan, so the structured "
                "kernel would fall back to unmasked SDPA -- branches would attend each other."
            )
        if plan is not None and self._bidirectional_audio:
            plan = replace(plan, bidirectional_audio=True)
        # Activation checkpointing recomputes this forward during backward(), by
        # which time the context manager below has already restored the previous
        # implementation. The recompute would then run under a DIFFERENT attention
        # backend than the forward -- torch compares the saved tensors' metadata and
        # raises CheckpointError (or, with flex, the BlockMask reaches SDPA and dies
        # on .ndim). Record what this step trained under so backward() can re-enter it.
        self._train_attn_ctx = (impl, plan if self._attn_backend == "script" else None)
        with (
            self._attn_implementation(impl),
            _maybe_plan(plan if self._attn_backend == "script" else None),
            self._per_layer_masks(mask),
            self._modality_mask_published(batch),
        ):
            out = self._llm_forward(
                inputs_embeds=input_embeds,
                attention_mask=_top_level_mask(mask),
                position_ids=batch.position_ids,
                use_cache=False,
                return_dict=True,
            )

        logits = out["logits"]  # (B, L, V) -- left in bf16 on purpose
        b_size, seq_len, vocab = logits.shape

        # Absolute <ve> index per segment; segments differ in width because the
        # audio window narrows for early chunks, so this cannot be derived.
        # Segments are NOT uniform width any more: each is sized to its own chunk's
        # span length, which is what stopped one dense chunk from inflating the
        # whole utterance. So clamp each segment's reads to its OWN last position
        # rather than to the sequence end -- otherwise a short segment would read
        # forward into the next one and silently score the wrong tokens.
        #
        # The over-read positions are harmless: span_valid marks every k beyond the
        # segment's real length invalid, and span_scores' cumsum is prefix-only, so
        # a valid k never depends on a garbage k' > k.
        idx = lat.branch_ve_abs.unsqueeze(-1) + torch.arange(k1, device=logits.device)
        idx = torch.minimum(idx, last).clamp(max=seq_len - 1).reshape(b_size, -1)  # (B, N * k1)

        # Only the (B, L) logsumexp is upcast; .float() on (B, L, 151936) would
        # allocate gigabytes and be recomputed under activation checkpointing.
        lse = torch.logsumexp(logits, dim=-1).float()
        lse_sel = lse.gather(1, idx)
        stop_lp = logits[..., self._eot_id].float().gather(1, idx) - lse_sel

        # Row and column together, so no (B, N * k1, vocab) intermediate exists.
        tgt = batch.target_tokens.gather(1, idx)
        rows = (torch.arange(b_size, device=logits.device).unsqueeze(1) * seq_len + idx).reshape(-1)
        tok_lp = logits.reshape(-1, vocab)[rows, tgt.clamp(min=0).reshape(-1)].view(b_size, -1).float() - lse_sel
        tok_lp = torch.where(tgt == IGNORE_INDEX, torch.zeros_like(tok_lp), tok_lp)

        return self._banded_loss_from_logprobs(tok_lp, stop_lp, lat, batch, batch_idx)

    def _plan_groups(self, start: Tensor, end: Tensor, real: Tensor, n_seg: int, cap: int):
        """Pack lattice segments into groups under a POSITION budget.

        Returns ``[(g0, g1)]`` half-open segment ranges.

        Why positions rather than a segment count. Memory follows the packed length of
        a group, and a segment's width is ``w + K_t + 3`` -- ``K_t`` varies per chunk,
        so a fixed segment count maps to wildly different memory. Observed on
        band 7 / chunk 2: 128 segments/group overflowed 79 GiB by 1.31 GiB, while 32
        fit easily but produced ~59 tiny groups per utterance and ran at 9.35s/step
        against a 3.0s floor -- launch-overhead bound, not memory bound. A budget in
        positions removes that guesswork and re-tunes itself when band or chunk change.

        Widths are taken as the MAX across rows, since a group's cost is set by its
        longest row. The plan therefore depends only on the batch, not on the device,
        so every rank groups identically for a given utterance -- no new straggler.
        """
        budget = int(getattr(self.core_cfg, "branch_group_tokens", 0) or 0)
        if budget <= 0:
            cap = max(1, int(cap))
            return [(g, min(g + cap, n_seg)) for g in range(0, n_seg, cap)]

        widths = torch.where(real, end - start, torch.zeros_like(start)).max(dim=0).values
        # The BUDGET is authoritative when set. branch_group_size would otherwise cap
        # group size first and the budget would never bind -- a sweep over budgets then
        # returns the identical plan at every value, which is exactly what it did.
        cap = n_seg
        plan, g0, acc = [], 0, 0
        for n in range(n_seg):
            w = int(widths[n])
            if n > g0 and (acc + w > budget or (n - g0) >= cap):
                plan.append((g0, n))
                g0, acc = n, 0
            acc += w
        plan.append((g0, n_seg))
        return plan

    def _banded_logprobs_grouped(self, batch: ScriptBatch, lat, k1: int, last: Tensor, plan, start, end, real):
        """Score branch segments in groups of ``group``, one group resident at a time.

        The lattice DP couples every segment, so per-group losses cannot simply be
        summed the way RNN-T's fused path sums per-utterance losses. The coupling runs
        ONLY through the span logprobs -- a few KiB -- so each group is wrapped in
        ``checkpoint``: its activations are freed after the forward and recomputed in
        backward, while the small logprobs stay live.

        Per row, a group is ``[that row's spine | that row's copies of these segments]``.
        Rows differ in spine length and in which segments exist, so the gather index is
        built per row and right-padded; padded columns are marked invalid.

        Measured at band 5 / chunk 2 / Qwen3-0.6B with backward: OOM fused, 9.31 GiB at
        32 groups, loss identical to 1e-4.
        """
        B, N = start.shape
        dev = batch.input_tokens.device
        # each row's spine ends where its first segment begins
        spine_len = torch.where(real[:, 0], start[:, 0], torch.zeros_like(start[:, 0]))
        if not bool(real[:, 0].all()):
            raise ValueError("a row has no segment 0; cannot locate its spine")

        tok_parts, stop_parts = [], []
        for g0, g1 in plan:
            gn = g1 - g0
            idx_rows, ve_rows = [], torch.zeros((B, gn), dtype=torch.long, device=dev)
            for b in range(B):
                pieces = [torch.arange(int(spine_len[b]), device=dev)]
                cur = int(spine_len[b])
                for n in range(g0, g1):
                    if not bool(real[b, n]):
                        continue  # this row has no such segment; ve stays 0 like collate
                    s0, e0 = int(start[b, n]), int(end[b, n])
                    pieces.append(torch.arange(s0, e0, device=dev))
                    ve_rows[b, n - g0] = cur + (int(lat.branch_ve_abs[b, n]) - s0)
                    cur += e0 - s0
                idx_rows.append(torch.cat(pieces))
            Lg = max(int(r.numel()) for r in idx_rows)
            idx = torch.zeros((B, Lg), dtype=torch.long, device=dev)
            keep_valid = torch.zeros((B, Lg), dtype=torch.bool, device=dev)
            for b, r in enumerate(idx_rows):
                idx[b, : r.numel()] = r
                keep_valid[b, : r.numel()] = True
            last_g = ve_rows + lat.branch_span_len[:, g0:g1]

            args = (batch, idx, keep_valid, ve_rows, k1, last_g.unsqueeze(-1))
            if torch.is_grad_enabled():
                tok_g, stop_g = torch.utils.checkpoint.checkpoint(
                    self._forward_branch_group, *args, use_reentrant=False
                )
            else:
                tok_g, stop_g = self._forward_branch_group(*args)
            tok_parts.append(tok_g)
            stop_parts.append(stop_g)

        return torch.cat(tok_parts, dim=1), torch.cat(stop_parts, dim=1)

    def _banded_loss_from_logprobs(self, tok_lp, stop_lp, lat, batch, batch_idx: int):
        """Lattice DP and reduction. Shared by the fused and grouped paths so the two
        can only ever differ in HOW the logprobs were produced, never in what is done
        with them."""
        b_size = tok_lp.shape[0]
        k1 = int(lat.span_len) + 1
        t_max, n_cand = int(lat.cut.shape[1]), int(lat.n_cand)
        tok_lp = tok_lp.view(b_size, t_max, n_cand, k1)
        stop_lp = stop_lp.view(b_size, t_max, n_cand, k1)

        span_logprob = span_scores(tok_lp[..., :-1], stop_lp)
        span_logprob = torch.where(lat.span_valid, span_logprob, span_logprob.new_full((), NEG_INF))

        nll = banded_forward(span_logprob, lat.cut, lat.cut_valid, lat.n_chunks, lat.n_tokens)

        # An utterance no in-band path can complete would otherwise contribute
        # -NEG_INF and swamp the batch. Drop it, loudly.
        finite = nll < (-NEG_INF / 2)
        n_targets = int(lat.n_tokens[finite].sum()) if bool(finite.any()) else 0
        if n_targets == 0:
            logging.warning("Batch %d has no reachable in-band path — skipping (zero loss).", batch_idx)
            zero = sum(p.sum() for p in self.parameters() if p.requires_grad)
            return {"loss": zero * 0.0}
        if not bool(finite.all()):
            logging.warning(
                "Batch %d: %d/%d utterances had no reachable in-band path and were dropped.",
                batch_idx,
                int((~finite).sum()),
                b_size,
            )

        loss = nll[finite].sum() / n_targets
        self.log_dict(
            {
                "train_loss": loss,
                "learning_rate": torch.as_tensor(
                    self.trainer.optimizers[0].param_groups[0]["lr"] if self._trainer is not None else 0.0
                ),
            },
            on_step=True,
        )
        return {"loss": loss}

    def _twod_training_step(self, batch: ScriptBatch, batch_idx: int):
        two = batch.twod
        audio_embs, _ = self.perception(input_signal=batch.audios, input_signal_length=batch.audio_lens)
        dtype = audio_embs.dtype
        cache = self._twod_spine_cache(two, dtype)

        # Counted up front so every micro-batch is scaled by the SAME denominator;
        # the result is then a single mean over all supervised positions in the
        # batch, identical to the flat path regardless of how branches are split.
        n_targets = int((two.branch_targets != IGNORE_INDEX).sum())

        mb = max(int(self.core_cfg.twod_branch_micro_batch), 0)
        use_ckpt = mb > 0 and torch.is_grad_enabled()

        total = None
        for i in range(two.spine_ids.shape[0]):
            n = int(two.branch_counts[i])
            if n == 0:
                continue
            step = mb if mb > 0 else n
            for lo in range(0, n, step):
                hi = min(lo + step, n)
                if use_ckpt:
                    s = torch.utils.checkpoint.checkpoint(
                        self._branch_loss_sum, two, audio_embs, cache, dtype, i, lo, hi, use_reentrant=False
                    )
                else:
                    s = self._branch_loss_sum(two, audio_embs, cache, dtype, i, lo, hi)
                total = s if total is None else total + s

        if n_targets == 0 or total is None:
            logging.warning("Batch %d has no supervised targets — skipping (zero loss).", batch_idx)
            return {"loss": torch.zeros((), device=batch.audios.device, requires_grad=True)}

        loss = total / n_targets
        self.log_dict(
            {
                "train_loss": loss,
                "learning_rate": torch.as_tensor(
                    self.trainer.optimizers[0].param_groups[0]["lr"] if self._trainer is not None else 0.0
                ),
            },
            on_step=True,
        )
        return {"loss": loss}

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_step(self, batch: ScriptBatch, batch_idx: int):
        """OOM-tolerant wrapper around :meth:`_training_step_inner`.

        WHY THIS EXISTS. SCRIPT draws ``chunk_size`` per batch from
        ``[2, 4, 7, 10, 14, 28]`` while ``bucket_batch_size`` is keyed on DURATION
        only, so a batch sized to fit at chunk 14 can be ~7x more branches at
        chunk 2. Job 13380534 died in Qwen3's ``lm_head`` after 3h50m and 32k
        steps when that draw finally coincided with a long-audio bucket -- a tail
        event that costs a whole 8-node block each time it lands.

        WHY A PLAIN try/except WOULD HANG. Under DDP every rank must reach the
        same collectives in the same order. One rank returning early while the
        other 63 run backward leaves the gradient all-reduce waiting forever --
        no traceback, no checkpoint, the entire block burned. Strictly worse than
        crashing. Lightning also rejects the obvious shortcut: returning ``None``
        from ``training_step`` raises "Skipping the training_step by returning
        None in distributed training is not supported".

        So the verdict is ALL-REDUCED and every rank then takes the same branch,
        returning a graph-connected zero built from the PARAMETERS -- which keeps
        DDP seeing a gradient for each one instead of aborting on unused
        parameters. Same shape as the CHAT non-finite guard in
        ``nemo/collections/asr/models/chat_bpe_models.py``.

        FORWARD ONLY. An OOM during backward is not recovered: DDP overlaps
        all-reduce with gradient computation, so NCCL collectives are already in
        flight and the process group may be inconsistent. Those still crash, by
        design. The observed failure is in the forward pass.

        Skips are COUNTED and logged, because a zero loss is indistinguishable
        from a model that has learned the task perfectly -- and because the
        batches that OOM are systematically the long-audio, small-chunk ones, so
        a rising count means training on a quietly easier distribution. After
        ``oom_skip_limit`` consecutive skips it re-raises rather than limping on.
        """
        oom = False
        result = None
        try:
            result = self._training_step_inner(batch, batch_idx)
        except torch.cuda.OutOfMemoryError as e:
            oom = True
            self._last_oom = repr(e)[:200]

        # UNCONDITIONAL, on every rank and every step: a rank that succeeded has
        # no other way to learn that a peer did not, and if it proceeds to
        # backward alone the collective waits forever. The cost is one 4-byte
        # all-reduce per step, which is a sync point DDP would reach at backward
        # anyway.
        if self._any_rank_oom(oom):
            # EVERY rank drops the batch, including ranks whose forward
            # succeeded -- their loss is discarded so the whole batch is dropped
            # coherently rather than leaving one rank contributing zeros into an
            # otherwise real gradient average.
            del result
            return self._skip_oom_batch(batch_idx)
        return result

    def _any_rank_oom(self, local: bool) -> bool:
        """All-reduce the OOM verdict so every rank takes the same branch."""
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return local
        flag = torch.tensor([1 if local else 0], device=self.device, dtype=torch.int32)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        return bool(flag.item())

    # REINSTATED after the revert. The revert was right on the evidence then --
    # zero catches in two 4-hour runs, one NCCL deadlock caused. The evidence
    # changed within two runs: a FATAL backward OOM at chunk_size=2 and another
    # at chunk_size=7, the latter missing by 80 MB on a 79 GiB card, once in
    # ~8,280 steps. They are rare, marginal, and unrecoverable without this.
    #
    # The deadlock that justified the revert was a bug in _allreduce_grads, not
    # in the idea: the flat buffer's size depended on which parameters had
    # populated grads, so ranks reduced mismatched shapes. That is fixed and
    # regression-tested (test_allreduce_buffer_shape_is_rank_invariant).
    # ------------------------------------------------------------------
    # Backward-pass OOM guard
    # ------------------------------------------------------------------
    #
    # training_step's guard covers the FORWARD only: Lightning runs backward
    # after training_step returns, inside the optimizer closure, so an OOM there
    # escapes entirely. Measured on the multi-lookahead arms, that is the actual
    # killer -- an uncaught torch.OutOfMemoryError in _engine_run_backward takes
    # down one rank (e.g. rank 19), the other 63 tasks block in the gradient
    # collective, and Slurm SIGKILLs the step. It reads as a silent hang because
    # the traceback is on a rank nobody thinks to read. 100% of these OOMs occur
    # at chunk_size=2, the smallest-chunk/longest-audio corner.
    #
    # WHY no_sync IS REQUIRED AND NOT AN OPTIMISATION. DDP normally all-reduces
    # gradient buckets *during* backward. If a rank aborts partway, its peers are
    # already blocked waiting on buckets it will never contribute -- so catching
    # the exception locally is not enough; they deadlock before any vote can be
    # taken. Running backward under no_sync() removes every collective from
    # backward, which makes the failure purely local and therefore recoverable.
    # Gradients are then reduced explicitly below, once all ranks agree the step
    # is sound.
    #
    # THE COST IS REAL: one flat all-reduce per step instead of bucketed
    # all-reduces overlapped with backward compute. That trades some throughput
    # for not losing the entire job, which on an arm that was failing 12 times a
    # day is a large net win -- but it is a genuine slowdown on every step, not
    # only the rare OOM ones.
    def _disarm_ddp_reducer(self) -> None:
        """Stop DDP from all-reducing gradient buckets during backward.

        MUST be called before the forward, not before backward. DDP decides whether to
        arm its reducer inside ``DistributedDataParallel.forward``; ``no_sync()`` around
        backward alone is too late, because the reducer is already armed.

        Why branch grouping needs this. Each group is checkpointed, so every parameter
        accumulates a gradient once PER GROUP -- and DDP fires its post-accumulate hooks
        on each accumulation, marking buckets ready and launching an all-reduce. The
        group count follows the utterance's segment count, so it differs across ranks,
        and the ranks then issue DIFFERENT NUMBERS of collectives.

        That is what killed 19470955: every rank stalled on the SAME
        ``WorkNCCL(SeqNum=406, ALLREDUCE, NumelIn=6295552)`` -- 6295552 x 4B = 25 MB,
        DDP's default bucket -- rather than one rank lagging. Step time was a healthy
        4-6s, so this was never a throughput problem.

        Gradients are still synchronised: ``backward()`` calls ``_allreduce_grads()``
        afterwards, which reduces every trainable parameter in a fixed, rank-invariant
        order. This is the same reason the backward-OOM guard reduces manually.
        """
        # self.trainer is a Lightning PROPERTY that raises when unattached, so
        # getattr(self, "trainer", None) propagates instead of returning the default.
        # _ddp_module's original caller (backward) always has a Trainer; this one runs
        # in training_step, which offline verifiers call directly.
        try:
            ddp = self._ddp_module()
        except RuntimeError:
            return
        if ddp is not None:
            ddp.require_backward_grad_sync = False

    def _ddp_module(self):
        """The DistributedDataParallel wrapper, if DDP is the active strategy."""
        for obj in (getattr(getattr(self, "trainer", None), "strategy", None), getattr(self, "trainer", None)):
            m = getattr(obj, "model", None)
            if m is not None and hasattr(m, "no_sync"):
                return m
        return None

    def backward(self, *args, **kwargs):
        ddp = self._ddp_module()
        oom = False
        # With activation checkpointing the LLM forward is REPLAYED inside this call.
        # Replay it under the same attention implementation (and structured plan) the
        # original forward used -- see the note at the training forward.
        impl, plan = self._train_attn_ctx or (None, None)
        try:
            with ExitStack() as stack:
                if impl is not None:
                    stack.enter_context(self._attn_implementation(impl))
                    stack.enter_context(_maybe_plan(plan))
                # Same reason as the attention implementation above: the replayed
                # forward must project audio with the same weights the original did.
                if getattr(self, "_train_is_audio", None) is not None:
                    stack.enter_context(self._publish_is_audio(self._train_is_audio))
                if ddp is not None:
                    with ddp.no_sync():
                        super().backward(*args, **kwargs)
                else:
                    super().backward(*args, **kwargs)
        except torch.cuda.OutOfMemoryError as e:
            oom = True
            self._last_oom = repr(e)[:200]

        if self._any_rank_oom(oom):
            # Drop the step on EVERY rank. set_to_none=False so the buffers stay
            # allocated and the optimizer sees a well-formed (zero) gradient
            # rather than a missing one.
            self.zero_grad(set_to_none=False)
            torch.cuda.empty_cache()
            self._skip_optimizer_step = True
            self._record_oom_skip(batch_idx=-1, phase="backward")
            return

        self._skip_optimizer_step = False
        if ddp is not None:
            self._allreduce_grads()

    def _allreduce_grads(self):
        """Average gradients across ranks -- the sync no_sync() suppressed.

        Flattened into one buffer per dtype: 948M trainable parameters issued as
        individual all-reduces would cost far more in launch latency than the
        bucketing this replaces.
        """
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return
        world = torch.distributed.get_world_size()
        if world == 1:
            return
        from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

        # EVERY TRAINABLE PARAMETER, on every rank, whether or not backward
        # populated its gradient.
        #
        # Filtering on `prm.grad is not None` made the flat buffer's SIZE depend
        # on which parameters a rank's batch happened to exercise -- and on
        # whether the previous step was skipped, which sets grads to None. Ranks
        # then all-reduced tensors of different shapes and NCCL blocked forever:
        # "Watchdog caught collective operation timeout: WorkNCCL(OpType=ALLREDUCE)"
        # at step 510, with no Python error because nothing raised. Real DDP
        # tolerates unused parameters; this hand-rolled replacement must do so
        # explicitly.
        #
        # Materialising a zero grad is the correct value as well as the safe one:
        # a parameter that received no gradient contributes zero to the average.
        by_dtype = defaultdict(list)
        for prm in self.parameters():
            if not prm.requires_grad:
                continue
            if prm.grad is None:
                prm.grad = torch.zeros_like(prm)
            by_dtype[prm.grad.dtype].append(prm)
        for params in by_dtype.values():
            grads = [prm.grad.data for prm in params]
            flat = _flatten_dense_tensors(grads)
            torch.distributed.all_reduce(flat)
            flat.div_(world)
            for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
                g.copy_(synced)

    def optimizer_step(self, *args, **kwargs):
        """Skip the update when the step was dropped for OOM.

        Zeroed gradients are NOT equivalent to skipping: Adam still advances its
        moment estimates and the LR schedule on a zero grad, so a dropped batch
        would quietly decay the model rather than be a no-op.

        THE CLOSURE MUST STILL RUN. Lightning's automatic optimization requires
        ``optimizer_step`` to execute ``optimizer_closure`` -- it is the closure
        that runs training_step and backward -- and asserts afterwards that it
        did. Returning early without calling it kills the run with

            MisconfigurationException: The closure hasn't been executed

        which is how job 22365485 died at step 45: a real backward OOM was caught
        and dropped correctly on every rank, and then THIS hook turned a
        recoverable skip into a fatal error. The guard had never actually worked
        -- cmp_script_band logged zero skips in 78000 steps, so it never fired --
        so every SCRIPT arm was one unlucky batch from dying.

        Known wart, deliberately left alone: the flag is set DURING the closure
        (inside backward), so it is read on the FOLLOWING batch. The OOM batch
        itself therefore still takes one zero-gradient Adam step, and the batch
        after it is computed and discarded. That is wasteful but harmless, and
        fixing it means running the closure here instead of delegating to
        ``super()``, which would take gradient clipping (gradient_clip_val=1.0)
        out of Lightning's hands on a path every arm shares.
        """
        if getattr(self, "_skip_optimizer_step", False):
            self._skip_optimizer_step = False
            closure = kwargs.get("optimizer_closure")
            if closure is None and len(args) > 3:
                closure = args[3]
            if closure is not None:
                closure()
            self.zero_grad(set_to_none=True)
            return
        out = super().optimizer_step(*args, **kwargs)
        # An update actually landed, so the streak is broken. This is the only
        # place that can truthfully say so: it is reached only when forward AND
        # backward both completed on every rank.
        self._oom_streak = 0
        return out

    def _record_oom_skip(self, batch_idx: int, phase: str) -> None:
        """Shared accounting for forward- and backward-pass OOM skips."""
        self._oom_skips = getattr(self, "_oom_skips", 0) + 1
        self._oom_streak = getattr(self, "_oom_streak", 0) + 1
        limit = int(getattr(self.core_cfg, "oom_skip_limit", 25) or 25)
        if self._oom_streak >= limit:
            raise RuntimeError(
                f"{self._oom_streak} consecutive OOM batches (limit {limit}) at the {phase} pass. This is no "
                f"longer a rare draw -- the batch size does not fit this configuration. Scale "
                f"bucket_batch_size for this recipe, or drop the smallest chunk size. "
                f"Last error: {getattr(self, '_last_oom', '')}"
            )
        logging.error(
            "CUDA OOM in %s pass (batch %s, chunk_size=%s); dropping the step on all ranks. "
            "total skipped=%d, consecutive=%d. Last: %s",
            phase,
            batch_idx,
            getattr(self, "_last_chunk_size", "?"),
            self._oom_skips,
            self._oom_streak,
            getattr(self, "_last_oom", ""),
        )
        self.log("train_batches_skipped_oom", float(self._oom_skips), prog_bar=True, on_step=True)

    def _skip_oom_batch(self, batch_idx: int):
        """Drop the batch on EVERY rank, keeping DDP in lockstep."""
        # ONE memory summary, on the FIRST OOM only, before empty_cache() erases
        # the evidence.
        #
        # The OOM message says how much was in use but never WHAT was holding it,
        # which left the banded arm's repeated failures to be answered by guessing
        # at bucket_batch_size -- four cuts, four more failures. This prints the
        # allocator's own breakdown (params vs activations vs fragmentation) so the
        # next decision is made on evidence. Rank 0 only and once per process, so
        # it cannot flood the log.
        if not getattr(self, "_oom_summary_logged", False):
            self._oom_summary_logged = True
            try:
                if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                    logging.error(
                        "FIRST CUDA OOM -- allocator state before empty_cache():\n%s",
                        torch.cuda.memory_summary(abbreviated=True),
                    )
            except Exception:  # pragma: no cover - diagnostics must never add a failure
                pass

        # Release whatever the failed forward left behind before the next batch.
        torch.cuda.empty_cache()

        self._record_oom_skip(batch_idx, phase="forward")

        # Graph-connected zero that TOUCHES every trainable parameter, so DDP
        # still receives a gradient for each and does not abort on unused ones.
        zero = sum(p.sum() for p in self.parameters() if p.requires_grad)
        return {"loss": zero * 0.0}

    def _training_step_inner(self, batch: ScriptBatch, batch_idx: int):
        # Keep frozen modules in eval mode (disables dropout / BN updates).
        for m in (self.perception.preprocessor, self.perception.encoder, self.llm):
            if is_frozen(m):
                m.eval()

        # Pin the encoder look-ahead to this batch's chunk size so a frame's
        # receptive field never crosses its chunk boundary.
        # Text grid and encoder grid must move TOGETHER: shifting the branch
        # boundaries without shifting the mask would leave each branch's right
        # context ending at the wrong frame.
        # Vocabulary and encoder look-ahead are both functions of THIS batch's
        # chunk size and must move together: the targets in the batch were
        # tokenized by whichever vocabulary the dataset used for this chunk.
        self._select_vocab_for_chunk(batch.chunk_size)
        # JOINT streaming + offline: the dataset draws the mode per batch and
        # reports it here. A full-context batch gets an unlimited encoder window
        # for this step only; the next streaming batch restores the chunk-limited
        # one. getattr keeps older batches (no field) on the streaming path.
        self._set_encoder_att_context(
            batch.chunk_size,
            first_chunk_size=getattr(batch, "first_chunk_size", None),
            full_context=bool(getattr(batch, "full_context", False)),
        )
        self._last_chunk_size = batch.chunk_size

        if self._mask_modes is not None:
            self._mask_mode = sample_mask_mode(
                self._mask_modes, self._mask_probs, int(getattr(self, "global_step", 0)), self.core_cfg.train_mask_seed
            )
            self.log("train_mask_mode", float(MASK_MODES.index(self._mask_mode)), on_step=True)

        if self._loss_type == "banded":
            return self._banded_training_step(batch, batch_idx)
        if self._twod_layout:
            return self._twod_training_step(batch, batch_idx)

        out = self._training_llm_out(batch)
        logits = out["logits"]  # (B, T, V)

        target_ids = batch.target_tokens
        num_targets = (target_ids != IGNORE_INDEX).long().sum()
        if num_targets == 0:
            logging.warning("Batch %d has no supervised targets — skipping (zero loss).", batch_idx)
            return {"loss": torch.zeros((), device=logits.device, requires_grad=True)}

        with loss_parallel():
            loss = F.cross_entropy(
                logits.flatten(0, 1),
                target_ids.flatten(0, 1),
                reduction="mean",
                ignore_index=IGNORE_INDEX,
            )

        metrics = {
            "train_loss": loss,
            "learning_rate": torch.as_tensor(
                self.trainer.optimizers[0].param_groups[0]["lr"] if self._trainer is not None else 0.0
            ),
        }
        if self.core_cfg.log_detailed_train_metrics:
            B, T = batch.input_tokens.shape
            metrics.update(
                {
                    "num_targets": num_targets.float(),
                    "sequence_length": float(T),
                    "target_to_input_ratio": num_targets / (B * T),
                }
            )
        # NOT reset here: a forward that succeeds can still OOM in backward, so
        # resetting on forward success would make oom_skip_limit unreachable for
        # backward OOMs -- the job would skip every step forever while logging a
        # zero loss. The reset lives in optimizer_step, where an update landed.
        self.log_dict(metrics, on_step=True)
        return {"loss": loss}

    # ------------------------------------------------------------------
    # Validation — decode-only WER
    # ------------------------------------------------------------------

    @property
    def val_chunk_size(self) -> Optional[int]:
        """Chunk size for the validation decode.

        With multi chunk-size training the largest candidate may imply a
        look-ahead configuration that is slow or unsupported for streaming, so
        validation pins one well-supported size instead.
        """
        if not getattr(self, "_chunk_size_candidates", None):
            return None
        configured = self.core_cfg.val_chunk_size
        if configured is not None:
            return int(configured)
        return 14 if 14 in self._chunk_size_candidates else max(self._chunk_size_candidates)

    @property
    def val_max_new_tokens_per_chunk(self) -> int:
        """Per-chunk autoregressive cap for validation."""
        configured = self.core_cfg.val_max_new_tokens_per_chunk
        if configured is not None:
            if configured <= 0:
                raise ValueError("val_max_new_tokens_per_chunk must be positive")
            return int(configured)
        return self.val_chunk_size or 64

    def _validation_system_prompts(self, batch) -> Union[str, List[str]]:
        if getattr(batch, "cuts", None) is None:
            return self._val_system_prompt
        return [(cut.custom or {}).get(self.core_cfg.val_prompt_field, self._val_system_prompt) for cut in batch.cuts]

    def on_validation_epoch_start(self) -> None:
        self._partial_wer_refs: dict = defaultdict(list)
        self._partial_wer_hyps: dict = defaultdict(list)
        self._partial_wer_refs_offline: dict = defaultdict(list)
        self._partial_wer_hyps_offline: dict = defaultdict(list)

    def on_validation_epoch_end(self) -> None:
        # Gather the decoded strings and compute a true corpus WER. Averaging
        # rank-local WERs would be wrong when ranks see different word counts.
        local = {
            name: {"refs": self._partial_wer_refs[name], "hyps": self._partial_wer_hyps[name]}
            for name in self._partial_wer_refs
        }
        if torch.distributed.is_initialized():
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, local)
        else:
            gathered = [local]

        # TWO normalizations over the SAME decoded strings, because one number
        # cannot serve both purposes.
        #
        #   val_wer          Whisper-normalised. speechlm2's historical default and
        #                    this model's checkpoint monitor, so its meaning must
        #                    not change -- every existing run's save_top_k was
        #                    selected against it.
        #   val_wer_verbatim raw text, no normalisation. This is what the ASR
        #                    collection (and therefore the CHAT models) reports as
        #                    its val_wer.
        #
        # Logging both makes the families comparable on a like-for-like axis. They
        # were NOT before: CHAT reading ~0.15 and SCRIPT ~0.087 on the same
        # manifest was mostly the normaliser, not the model, and that gap was read
        # as a real quality difference more than once.
        #
        # The second metric is nearly free -- it re-scores strings that are already
        # decoded and gathered, with no extra forward pass.
        wer = WER(normalize=True, verbose=False)
        wer_verbatim = WER(normalize=False, verbose=False)
        has_data = False
        for rank_data in gathered:
            for name, values in rank_data.items():
                has_data = has_data or bool(values["refs"])
                wer.update(name, refs=values["refs"], hyps=values["hyps"])
                wer_verbatim.update(name, refs=values["refs"], hyps=values["hyps"])
        if has_data:
            for metric_name, metric_value in wer.compute().items():
                log_name = "val_wer" if metric_name == "wer" else f"val_{metric_name}"
                self.log(log_name, metric_value.to(self.device), on_epoch=True, sync_dist=False)
            for metric_name, metric_value in wer_verbatim.compute().items():
                log_name = "val_wer_verbatim" if metric_name == "wer" else f"val_{metric_name}_verbatim"
                self.log(log_name, metric_value.to(self.device), on_epoch=True, sync_dist=False)

        # Same corpus-WER treatment for the second operating point, logged under
        # val_wer_offline. Deliberately NOT the checkpoint monitor: save_top_k for
        # every existing run was selected against val_wer and that must not change.
        if getattr(self.core_cfg, "val_offline_chunk_size", None) and self._partial_wer_refs_offline:
            local_off = {
                name: {
                    "refs": self._partial_wer_refs_offline[name],
                    "hyps": self._partial_wer_hyps_offline[name],
                }
                for name in self._partial_wer_refs_offline
            }
            if torch.distributed.is_initialized():
                gathered_off = [None] * torch.distributed.get_world_size()
                torch.distributed.all_gather_object(gathered_off, local_off)
            else:
                gathered_off = [local_off]
            wer_off = WER(normalize=True, verbose=False)
            for rank_data in gathered_off:
                for name, values in rank_data.items():
                    wer_off.update(name, refs=values["refs"], hyps=values["hyps"])
            for metric_name, metric_value in wer_off.compute().items():
                log_name = "val_wer_offline" if metric_name == "wer" else f"val_{metric_name}_offline"
                self.log(log_name, metric_value.to(self.device), on_epoch=True, sync_dist=False)

        self._partial_wer_refs.clear()
        self._partial_wer_hyps.clear()
        self._partial_wer_refs_offline.clear()
        self._partial_wer_hyps_offline.clear()

    def validation_step(self, batch, batch_idx: int):
        if isinstance(batch, dict):  # multiple validation dataloaders
            for name, dataset_batch in batch.items():
                if dataset_batch is not None:
                    self._eval_step(dataset_batch, name, batch_idx)
        else:
            self._eval_step(batch, "val", batch_idx)

    def _eval_step(self, batch, name: str, batch_idx: int = 0) -> None:
        # Validation is decode-only: autoregressive WER needs neither word
        # alignments nor constructed target turns, just audio and reference text.
        refs = list(batch.text)
        # A prompt-controlled model decodes at a fixed validation operating point.
        # Restyle the references to that same style, or WER would count the model
        # honouring the requested style as an error on every word.
        if self.core_cfg.prompt_control:
            refs = [apply_text_style(r, self.core_cfg.val_capitalization, self.core_cfg.val_punctuation) for r in refs]
        hyps = self.generate(
            audios=batch.audios,
            audio_lens=batch.audio_lens,
            system_prompt=self._validation_system_prompts(batch),
            max_new_tokens=self.val_max_new_tokens_per_chunk,
            generation_config=GenerationConfig(do_sample=False),
            chunk_size_override=self.val_chunk_size,
        )
        self._partial_wer_refs[name].extend(refs)
        self._partial_wer_hyps[name].extend(hyps)

        # Second operating point, same batch and same references. Decoding both in
        # one pass is what makes them comparable: identical utterances, identical
        # reference styling, differing ONLY in chunk size.
        off_chunk = getattr(self.core_cfg, "val_offline_chunk_size", None)
        if off_chunk:
            off_tokens = getattr(self.core_cfg, "val_offline_max_new_tokens", None)
            if not off_tokens:
                raise ValueError(
                    "val_offline_chunk_size is set but val_offline_max_new_tokens is not. "
                    "The token budget is PER CHUNK, so reusing the primary budget would "
                    "truncate a whole-utterance decode and report truncation as WER."
                )
            off_hyps = self.generate(
                audios=batch.audios,
                audio_lens=batch.audio_lens,
                system_prompt=self._validation_system_prompts(batch),
                max_new_tokens=int(off_tokens),
                generation_config=GenerationConfig(do_sample=False),
                chunk_size_override=int(off_chunk),
            )
            self._partial_wer_refs_offline[name].extend(refs)
            self._partial_wer_hyps_offline[name].extend(off_hyps)

        if batch_idx % self.core_cfg.log_every_n_steps == 0 and refs and hyps:
            logging.info(
                "[%s] decode batch %d (max %d tokens/chunk)\n  ref: `%s`\n  hyp: `%s`",
                name,
                batch_idx,
                self.val_max_new_tokens_per_chunk,
                refs[0],
                hyps[0],
            )

    def on_test_epoch_start(self) -> None:
        return self.on_validation_epoch_start()

    def on_test_epoch_end(self) -> None:
        return self.on_validation_epoch_end()

    def test_step(self, *args, **kwargs):
        return self.validation_step(*args, **kwargs)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _is_word_start(self, token_id: int) -> bool:
        """Whether ``token_id``'s surface form begins a new word.

        Both the GPT-2/Qwen byte-level marker (``Ġ``) and the SentencePiece
        marker (``▁``) are recognised, so this works across tokenizer families.
        """
        tok = self.tokenizer.tokenizer.convert_ids_to_tokens(int(token_id))
        return isinstance(tok, str) and (tok.startswith("Ġ") or tok.startswith("▁"))

    def _get_word_start_insert_id(self) -> Optional[int]:
        """Token id of a lone leading-space subword, cached after first lookup.

        Inserted in front of a chunk's first token when that token is not itself a
        word start, so the chunk cannot merge onto the previous chunk's last word
        ("border ruffian" -> "bordereruffian"). Returns ``None`` — disabling the
        guard — if the tokenizer has no such standalone token.
        """
        if self._word_start_insert_id is None:
            hf_tok = self.tokenizer.tokenizer
            unk = getattr(hf_tok, "unk_token_id", None)
            self._word_start_insert_id = -1  # sentinel: resolved but absent
            for marker in ("Ġ", "▁"):
                tid = hf_tok.convert_tokens_to_ids(marker)
                if tid is not None and tid >= 0 and (unk is None or tid != unk) and self._is_word_start(tid):
                    self._word_start_insert_id = int(tid)
                    break
            if self._word_start_insert_id == -1:
                logging.warning(
                    "ScriptSTTModel: tokenizer has no standalone word-start token; "
                    "chunk-start word-boundary insertion is disabled."
                )
        return self._word_start_insert_id if self._word_start_insert_id != -1 else None

    def encode_frames(self, audios: Tensor, audio_lens: Tensor, chunk_size: int) -> List[Tensor]:
        """Encode a batch of waveforms into per-utterance encoder-frame sequences.

        The encoder's right context is pinned to ``chunk_size - 1`` first, so
        each output frame depends only on audio up to its own chunk's boundary —
        the same dependency structure as frame-by-frame streaming. Computing all
        frames in one pass is purely a batching optimization.

        Sub-batched because a single full-batch encode of long, length-sorted
        clips can overflow 32-bit CUDA indexing in the subsampling convolution.
        """
        self._select_vocab_for_chunk(chunk_size)
        self._set_encoder_att_context(chunk_size)
        B = audios.shape[0]
        frames: List[Optional[Tensor]] = [None] * B
        step = max(1, int(self.core_cfg.encode_batch_size))
        for i in range(0, B, step):
            hi = min(i + step, B)
            idx = torch.arange(i, hi, device=audio_lens.device)
            lens = audio_lens[idx]
            sig = audios[idx, : int(lens.max().item())]
            emb, emb_len = self.perception(input_signal=sig, input_signal_length=lens)  # (b, T_enc, H)
            for j, b in enumerate(range(i, hi)):
                frames[b] = emb[j, : int(emb_len[j].item())].clone()
        return frames

    @torch.no_grad()
    def generate(
        self,
        audios: Tensor,
        audio_lens: Tensor,
        system_prompt: Union[str, List[str]] = "Transcribe the audio into text.",
        max_new_tokens: int = 64,
        generation_config: Optional[GenerationConfig] = None,
        chunk_size_override: Optional[int] = None,
        history_text: Optional[Union[str, List[str]]] = None,
        frame_range: Optional[Tuple[int, int]] = None,
        precomputed_frames: Optional[List[Tensor]] = None,
        prompt_suffix: Optional[str] = None,
        **generation_kwargs,
    ) -> List[str]:
        """Chunk-by-chunk streaming transcription.

        Encodes the audio once (see :meth:`encode_frames` on why that does not
        weaken the streaming constraint), then runs the batched greedy
        spine+branch decode: for each chunk every active stream is shown its
        compact text history plus that chunk's audio window, exactly as in
        training.

        Args:
            audios / audio_lens: waveforms ``(B, T)`` and sample counts ``(B,)``.
            system_prompt: one instruction, or one per utterance. For a
                prompt-controlled model this is the BASE instruction; the control
                sentence is appended here, so callers pass the same base string
                the recipe trained with.
            max_new_tokens: cap on tokens decoded per chunk.
            chunk_size_override: decode at this chunk size instead of the
                configured / representative one.
            history_text: text to seed the spine history with, as if the model
                had already emitted it. The spine is ``[instruction][history]``,
                so this is appended to the instruction tokens -- the model sees
                exactly the sequence it would have built itself. Used by
                multi-front decoding to re-condition a fast front on text a
                slower front has committed.
            precomputed_frames: encoder output to decode, instead of encoding
                ``audios`` again. The encoder depends only on the chunk size, so
                a caller decoding the same utterance repeatedly at one operating
                point (multi-front decoding walks it block by block) can encode
                ONCE and reuse it. Must match ``chunk_size_override``, or the
                decode silently runs on features from a different look-ahead.
            prompt_suffix: free text appended AFTER the rendered control clauses.
                For inference-time experiments (context biasing); the model was
                trained on a fixed template, so anything here is out of
                distribution and may perturb the controls rather than help.
            frame_range: ``(lo, hi)`` -- decode only encoder frames ``[lo, hi)``.
                The ENCODER still runs over the whole utterance, so left context
                is unchanged; only the decode window is narrowed. Slicing the
                waveform instead would silently shorten the encoder's context.
            num_delay_frames / capitalization / punctuation: prompt-controlled
                models only — the operating point to request. Default to the
                ``val_*`` config values. Ignored when ``prompt_control`` is off.

        Returns:
            ``B`` transcripts.
        """
        cs = self._resolve_inference_chunk_size(chunk_size_override)
        if cs <= 0:
            raise ValueError(f"SCRIPT generate requires a positive chunk size, got {cs}")

        B = audios.shape[0]
        if isinstance(system_prompt, str):
            system_prompt = [system_prompt] * B

        # Prompt control: state the operating point in the instruction, using the
        # SAME renderer the dataset used during training.
        asked = {
            k: generation_kwargs.pop(k)
            for k in ("num_delay_frames", "capitalization", "punctuation")
            if k in generation_kwargs
        }
        if self.core_cfg.prompt_control:
            controls = ScriptControls(
                chunk_size=cs,
                num_delay_frames=int(asked.get("num_delay_frames", self.core_cfg.val_num_delay_frames)),
                capitalization=bool(asked.get("capitalization", self.core_cfg.val_capitalization)),
                punctuation=bool(asked.get("punctuation", self.core_cfg.val_punctuation)),
            )
            _inc_cs = bool(getattr(self.core_cfg, "prompt_include_chunk_size", True))
            system_prompt = [render_control_prompt(p, controls, include_chunk_size=_inc_cs) for p in system_prompt]
        elif asked:
            # Silently ignoring these would look like the knobs work when the model
            # never learned them, which is the expensive kind of mistake.
            raise ValueError(
                f"generate() got {sorted(asked)} but this model has prompt_control=False, so it was never "
                "trained to honour them. Set model.prompt_control=true (and train that way) or drop these arguments."
            )

        if prompt_suffix:
            # AFTER the control clauses, so the trained template ends exactly as
            # it did in training. Appending before them was enough to make the
            # model stop honouring the punctuation clause.
            system_prompt = [f"{p.rstrip()} {prompt_suffix}" for p in system_prompt]

        # FSM decode knobs. Separable on purpose: streaming_encode swaps the
        # OFFLINE encode for the cache-aware one (the change that was worth 12
        # WER points on the interleaved model), state_machine swaps the bulk
        # prefill for explicit per-stream stepping. Either can be used alone.
        streaming_encode = bool(generation_kwargs.pop("streaming_encode", False))
        state_machine = bool(generation_kwargs.pop("use_state_machine_inference", False))
        max_history_tokens = int(generation_kwargs.pop("max_history_tokens", self.core_cfg.max_history_tokens))
        rolling_history_tokens = int(generation_kwargs.pop("rolling_history_tokens", 0))
        if rolling_history_tokens and (state_machine or history_text is not None):
            raise ValueError("rolling_history_tokens requires batched decoding without a supplied history_text")
        # Chunk-synchronous joint decoding with a CHAT transducer. Off unless a
        # scorer is supplied, so the production decode path is unchanged.
        chat_fusion = generation_kwargs.pop("chat_fusion", None)
        fusion_lam = float(generation_kwargs.pop("fusion_lam", 0.5))
        fusion_margin_threshold = float(generation_kwargs.pop("fusion_margin_threshold", float("inf")))
        fusion_stats = generation_kwargs.pop("fusion_stats", None)
        fusion_skip_threshold = float(generation_kwargs.pop("fusion_skip_threshold", float("inf")))
        fusion_skipped = generation_kwargs.pop("fusion_skipped", None)
        # Guarantee that each chunk's first emitted token starts a new word. On by
        # default: without it a chunk whose first token is a continuation merges
        # onto the previous chunk's last word.
        force_word_start = bool(generation_kwargs.pop("force_word_start", self.core_cfg.force_word_start))
        insert_word_start_id = self._get_word_start_insert_id() if force_word_start else None

        if precomputed_frames is not None:
            if streaming_encode:
                raise ValueError("precomputed_frames and streaming_encode are mutually exclusive")
            frames_list = precomputed_frames
        elif streaming_encode:
            frames_list = streaming_encode_frames(self, audios, audio_lens, cs)
        else:
            frames_list = self.encode_frames(audios, audio_lens, cs)
        if frame_range is not None:
            lo, hi = int(frame_range[0]), int(frame_range[1])
            if lo < 0 or hi < lo:
                raise ValueError(f"frame_range must be a non-empty (lo, hi) with 0 <= lo <= hi, got {frame_range}")
            frames_list = [f[lo:hi] for f in frames_list]
        # Same instruction/history separator the dataset uses when building the spine.
        instruction_ids_list = [self.tokenizer.text_to_ids(system_prompt[b] + "\n") for b in range(B)]
        if history_text is not None:
            # The spine is [instruction][emitted so far]; appending the history
            # tokens here reproduces exactly what the decoder would have
            # accumulated, so a re-conditioned front is indistinguishable from
            # one that emitted the text itself.
            hist = [history_text] * B if isinstance(history_text, str) else list(history_text)
            if len(hist) != B:
                raise ValueError(f"history_text has {len(hist)} entries but the batch has {B}")
            instruction_ids_list = [
                ids + (self.tokenizer.text_to_ids(h) if h else []) for ids, h in zip(instruction_ids_list, hist)
            ]

        # Inference-only: a per-emission-index word-insertion penalty (bonus on
        # <eot>). Popped here so a model that ignores it never sees the kwarg.
        emission_penalty_lambda = float(generation_kwargs.pop("emission_penalty_lambda", 0.0) or 0.0)
        emission_penalty = generation_kwargs.pop("emission_penalty", None)
        if emission_penalty is not None:
            emission_penalty = [float(x) for x in emission_penalty]
        return_chunk_ids = bool(generation_kwargs.pop("return_chunk_ids", False))
        if return_chunk_ids and state_machine:
            raise ValueError(
                "return_chunk_ids is not supported by the state-machine decode path; it emits "
                "per-stream rather than per-chunk, so a chunk index would be meaningless."
            )
        self._reject_fsm_with_bidirectional_audio(state_machine)
        if state_machine and self._compress_audio:
            raise ValueError("compress_audio is not supported by the state-machine decoder")
        if state_machine and self._text_blind:
            raise ValueError("modality_text_blind is not supported by the state-machine decoder")
        decode_fn = fsm_stream_decode_script if state_machine else batched_stream_decode_script
        if chat_fusion is not None and state_machine:
            # The FSM decoder has its own emission logic and no fusion hook, so it
            # would silently IGNORE chat_fusion and report a SCRIPT-only number as
            # if it were a joint one.
            raise ValueError(
                "chat_fusion is not supported with use_state_machine_inference=True; "
                "the FSM decoder has no fusion hook and would silently ignore it."
            )
        # full_context: keep the ENCODER at chunk size `cs` (already applied by
        # encode_frames) but hand the decoder a chunk large enough that every
        # utterance is a single branch -- the LLM then sees all the audio at once.
        decode_chunk = cs
        if self.core_cfg.full_context:
            decode_chunk = max(1, max((int(f.shape[0]) for f in frames_list), default=1))
            # Do NOT cap this to the training max_duration. The dataset builds
            # exactly ONE branch per utterance whatever its length, so the model
            # has never seen a multi-branch full-context example: splitting a
            # long utterance is far more out of distribution than extrapolating
            # a single long branch. Measured 2026-12-06 -- capping at 250 frames
            # took cmp_script_fullctx from 5.67 to 8.45 (VoxPopuli 2.90 -> 12.47).
        emitted = decode_fn(
            llm=self.llm,
            embed_tokens=self._embed_tokens,
            instruction_ids_list=instruction_ids_list,
            frames_list=frames_list,
            chunk_size=decode_chunk,
            vision_start_id=self._vision_start_id,
            vision_end_id=self._vision_end_id,
            eot_id=self._eot_id,
            read_id=self._read_id,
            write_id=self._write_id,
            gate_in_history=self._gate_in_history,
            position_scheme=self._decode_position_scheme,
            pad_id=self.text_pad_id,
            max_new_tokens=max_new_tokens,
            device=self.device,
            audio_history_chunks=self._audio_history_chunks,
            audio_window_frames=self._audio_window_frames,
            max_history_tokens=max_history_tokens,
            chat_fusion=chat_fusion,
            **({"window_compressor": self._window_compressor_fn()} if self._compress_audio else {}),
            **({"modality_ctx": self._modality_decode_ctx} if self._text_blind else {}),
            **({"audio_tower": self._audio_tower_fn()} if self._tower is not None else {}),
            fusion_lam=fusion_lam,
            fusion_margin_threshold=fusion_margin_threshold,
            fusion_stats=fusion_stats,
            fusion_skip_threshold=fusion_skip_threshold,
            fusion_skipped=fusion_skipped,
            is_word_start=self._is_word_start if insert_word_start_id is not None else None,
            insert_word_start_id=insert_word_start_id,
            **({"bidirectional_audio": True} if self._bidirectional_audio else {}),
            **({"return_chunk_ids": True} if return_chunk_ids else {}),
            **({"emission_penalty": emission_penalty} if emission_penalty else {}),
            **({"emission_penalty_lambda": emission_penalty_lambda} if emission_penalty_lambda else {}),
            **({"rolling_history_tokens": rolling_history_tokens} if rolling_history_tokens else {}),
        )
        chunk_ids = None
        if return_chunk_ids:
            emitted, chunk_ids = emitted
        # The history may legitimately contain gate tokens (gate_in_history);
        # they are conditioning, not transcript, so never let them reach the text.
        drop = {t for t in (self._read_id, self._write_id) if t is not None}
        if drop:
            if chunk_ids is None:
                emitted = [[t for t in ids if t not in drop] for ids in emitted]
            else:
                # Filter tokens and their chunk labels TOGETHER, or the two lists
                # silently desync and every word after a gate is attributed to
                # the wrong chunk.
                kept = [[(t, k) for t, k in zip(ids, ks) if t not in drop] for ids, ks in zip(emitted, chunk_ids)]
                emitted = [[t for t, _ in pair] for pair in kept]
                chunk_ids = [[k for _, k in pair] for pair in kept]
        texts = [self.tokenizer.ids_to_text(ids) if ids else "" for ids in emitted]
        if not return_chunk_ids:
            return texts
        # Per chunk, the text it emitted -- so a word can be located inside its
        # chunk. Detokenised per group rather than sliced out of `texts`, because
        # the tokenizer's word-start convention makes offsets unreliable.
        per_chunk = []
        for ids, ks in zip(emitted, chunk_ids):
            groups: Dict[int, List[int]] = {}
            for t, k in zip(ids, ks):
                groups.setdefault(int(k), []).append(t)
            per_chunk.append([[k, self.tokenizer.ids_to_text(v) if v else ""] for k, v in sorted(groups.items())])
        return texts, per_chunk
