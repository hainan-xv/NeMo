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
"""Two-stream streaming ASR: a frozen text LLM plus gated cross-attention onto a trained audio encoder.

A thin subclass of :class:`ScriptSTTModel`: the dataset, the encoder + ``perception`` projection, validation, checkpoints
and the optimizer plumbing are reused unchanged. What differs is that the LLM never sees audio. The model reads the SCRIPT
packed batch only to recover (a) each utterance's text with its chunk boundaries and (b) which encoder frame belongs
to which chunk, then trains one causal text pass whose cross-attention adapters read the chunk-visible frames.
See :mod:`nemo.collections.speechlm2.parts.xattn_stream` for the design and the streaming guarantee.

Enable with a ``model.xattn`` block::

    model:
      xattn: {layers: null, every: 4, heads: 16, num_rel: 8, zero_init: out, left_chunks: 0, lr_mult: 1.0}
"""
import os
from contextlib import contextmanager
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import GenerationConfig

from nemo.collections.speechlm2.data.script_dataset import ScriptBatch, ScriptSTTDataset
from nemo.collections.speechlm2.data.streaming_stt_dataset import IGNORE_INDEX
from nemo.collections.speechlm2.models.script_model import ScriptSTTModel
from nemo.collections.speechlm2.parts.optim_setup import is_frozen
from nemo.collections.speechlm2.parts.script_fsm import streaming_encode_frames
from nemo.collections.speechlm2.parts.script_prompt import ScriptControls, render_control_prompt
from nemo.collections.speechlm2.parts.xattn_stream import (
    CrossAttnAdapters,
    build_text_example,
    collate_text_and_frames,
    example_chunk_targets,
    extract_text_examples,
    freeze_except_adapters,
    match_frame_counts,
    pad_frames,
    perturb_chunk_targets,
    xattn_greedy_decode,
    xattn_logits,
)
from nemo.utils import logging

_UNSUPPORTED_CFG = {
    "twod_layout": False,
    "compress_audio": False,
    "bidirectional_audio": False,
    "modality_text_blind": False,
    "audio_bypass_local": False,
    "audio_whole_sequence": False,
    "dual_vocab": False,
    "full_context": False,
}


class XAttnSTTModel(ScriptSTTModel):
    """Frozen text LLM + gated cross-attention adapters over the streaming audio encoder."""

    # K-path band loss (``xattn.band_paths``); 1 = plain forced loss. Class defaults so that a model assembled without
    # __init__ (unit tests) trains the plain loss.
    _band_paths = 1
    _band_p_late = 0.2
    _band_p_early = 0.05
    _band_stats = None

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
        xcfg = cfg.get("xattn", None) if hasattr(cfg, "get") else None
        if xcfg is None:
            raise ValueError("XAttnSTTModel requires a `model.xattn` block (layers/every, heads, num_rel, ...).")
        for key, expected in _UNSUPPORTED_CFG.items():
            if bool(cfg.get(key, expected)) != expected:
                raise ValueError(f"XAttnSTTModel does not support {key}={cfg.get(key)!r}")
        if str(self.core_cfg.attn_backend or "dense").lower() != "dense":
            raise ValueError(
                "XAttnSTTModel runs the LLM as an ordinary causal text model; set attn_backend=dense "
                f"(got {self.core_cfg.attn_backend!r})"
            )
        self._xattn_replay = None
        # BAND LOSS (approximate, K paths). The forced aligner commits some words a chunk early, and the chunk-marked
        # history makes the exact banded DP invalid (path-dependent states). Instead: score K nearby alignments (the
        # forced one plus K-1 boundary jitters) with no gradient, SAMPLE one in proportion to its sequence likelihood,
        # and train on it. E_k~w[grad(-log p_k)] = grad(-log sum_k p_k): an unbiased gradient of the K-path marginal.
        # K = 1 is exactly the forced loss.
        self._band_paths = int(xcfg.get("band_paths", 1))
        self._band_p_late = float(xcfg.get("band_p_late", 0.2))
        self._band_p_early = float(xcfg.get("band_p_early", 0.05))
        if self._band_paths < 1:
            raise ValueError(f"xattn.band_paths must be >= 1, got {self._band_paths}")
        if min(self._band_p_late, self._band_p_early) < 0 or self._band_p_late + self._band_p_early > 1:
            raise ValueError("xattn.band_p_late / band_p_early must be >= 0 and sum to <= 1")
        # OFFLINE encoder: every frame attends the whole utterance (bidirectional, no chunking). The text<->audio
        # interface is unchanged: a token of chunk k still reads only the frames of chunks <= k, so the decode loop and
        # the training mask are the same; only what each frame has already "heard" differs. Not streamable.
        self._enc_full = bool(xcfg.get("encoder_full_context", False))
        # BOUNDED bidirectional alternative to the unlimited window: every frame attends +-W frames, whatever the
        # utterance length. ``[L, R]`` is a symmetric/asymmetric sliding window (style switched to "regular").
        win = xcfg.get("encoder_window", None)
        self._enc_window = None if win is None else [int(win[0]), int(win[1])]
        if self._enc_window is not None:
            if self._enc_full:
                raise ValueError("set only one of xattn.encoder_full_context and xattn.encoder_window")
            if min(self._enc_window) < 0:
                raise ValueError(
                    f"xattn.encoder_window must be non-negative (use encoder_full_context for unlimited): {win}"
                )
        if self._loss_type != "forced":
            raise ValueError(
                "XAttnSTTModel trains the chunk-aligned text with a plain next-token loss; use loss_type=forced"
            )
        if self._audio_history_chunks or self._audio_window_frames:
            raise ValueError(
                "XAttnSTTModel needs audio_history_chunks=0 and audio_window_frames=0 (a branch is one chunk)"
            )
        if self._read_id is not None or self._write_id is not None:
            raise ValueError("XAttnSTTModel does not support read/write gate tokens")

        n_layers = len(self._llm_core_layers())
        layers = xcfg.get("layers", None)
        if layers is None:
            every = int(xcfg.get("every", 4))
            layers = list(
                range(every - 1, n_layers, every)
            )  # after layers every-1, 2*every-1, ...: the last is included
        layers = [int(i) for i in layers]
        if not layers or min(layers) < 0 or max(layers) >= n_layers:
            raise ValueError(f"xattn layers {layers} must be within 0..{n_layers - 1}")
        hidden = int(self.llm.config.hidden_size)
        heads = int(xcfg.get("heads", 16))
        if hidden % heads:
            raise ValueError(f"hidden size {hidden} is not divisible by xattn heads {heads}")
        self.xattn = CrossAttnAdapters(
            self._llm_core_layers(),
            layers,
            audio_dim=hidden,  # perception projects the encoder output to the LLM width
            num_heads=heads,
            left_chunks=int(xcfg.get("left_chunks", 0)),
            zero_init=str(xcfg.get("zero_init", "out")),
            num_rel=int(xcfg.get("num_rel", 8)),
        )
        n_train = freeze_except_adapters(self.llm, self.xattn)
        # A `model.lora` block makes the parent install PEFT LoRA before this point; freezing "the whole LLM" above
        # would freeze those weights too, so give them back. Without the block the LLM stays exactly frozen.
        n_lora = 0
        if "lora" in cfg:
            for n_, p_ in self.llm.named_parameters():
                if "lora_" in n_:
                    p_.requires_grad_(True)
                    n_lora += p_.numel()
            if n_lora == 0:
                raise ValueError("`model.lora` is set but the LLM has no LoRA parameters (did PEFT install it?)")
            logging.info("XAttn: LoRA on the text LLM is trainable (+%.1fM params)", n_lora / 1e6)
            n_train += n_lora
        # the embedding table is moved out of self.llm (see StreamingSTTModel._embed_tokens), so freeze it here too:
        # the text stream must stay exactly the pretrained LLM
        for p_ in self.embed_tokens.parameters():
            p_.requires_grad_(False)
        logging.info(
            "XAttn: adapters after LLM layers %s (%d), heads=%d, zero_init=%s, num_rel=%d, left_chunks=%d; "
            "LLM frozen, %.1fM adapter params",
            layers,
            len(layers),
            heads,
            xcfg.get("zero_init", "out"),
            int(xcfg.get("num_rel", 8)),
            int(xcfg.get("left_chunks", 0)),
            n_train / 1e6,
        )

    # ------------------------------------------------------------------
    # Encoder context
    # ------------------------------------------------------------------
    def _set_encoder_att_context(self, chunk_size, *args, full_context: bool = False, **kwargs) -> None:
        """Every encoder-context change (training step, encode_frames, the training-WER restore) comes through here, so
        ``encoder_full_context`` cannot be bypassed by a call site that forgets it."""
        window = getattr(self, "_enc_window", None)
        if window is not None:
            # The streaming encoder is "chunked_limited", where [L, R] would mean BLOCKS of R+1 frames that look ahead
            # only to the block end. A sliding window needs the "regular" style, which the mask reads at every forward.
            enc = self.perception.encoder
            enc.att_context_style = "regular"
            enc.att_chunk_offset = 0
            enc.att_context_size = list(window)
            if not getattr(self, "_logged_enc_window", False):
                logging.info(
                    "Encoder attention context: sliding window %s (style=regular, bidirectional, length-independent)",
                    window,
                )
                self._logged_enc_window = True
            return
        enc_full = bool(getattr(self, "_enc_full", False))
        if enc_full and not getattr(self, "_logged_enc_full", False):
            logging.info("Encoder attention context: FULL (att_context_size=[-1, -1], bidirectional, offline encoder)")
            self._logged_enc_full = True
        super()._set_encoder_att_context(chunk_size, *args, full_context=full_context or enc_full, **kwargs)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _xattn_inputs(self, batch: ScriptBatch):
        """Text + chunk ids + encoder frames for one packed batch: ``(XAttnBatch, audio)``."""
        examples, frame_chunks = extract_text_examples(
            batch.input_tokens.cpu(),
            batch.seg_ids.cpu(),
            batch.is_audio.cpu(),
            batch.prefix_len.cpu(),
            self._vision_end_id,
            self._vision_start_id,  # <c> reuses the (frozen-vocab) vision-start token as the chunk marker
            self._eot_id,
        )
        frames, _ = self.perception(input_signal=batch.audios, input_signal_length=batch.audio_lens)  # (B, T_enc, H)
        need = max(int(f.numel()) for f in frame_chunks)
        if frames.shape[1] < need:  # the last chunk's ceiling past the real audio: a zero frame, as the decoder pads
            frames = F.pad(frames, (0, 0, 0, need - frames.shape[1]))
        self._band_stats = None
        if self._band_paths > 1 and self.training:
            examples = self._band_choose(examples, frame_chunks, frames)
        xb = collate_text_and_frames(examples, frame_chunks, pad_id=self.text_pad_id, device=frames.device)
        return xb, frames[:, : xb.frame_chunk.shape[1]]

    def _band_choose(self, examples, frame_chunks, frames):
        """Replace each utterance's forced alignment by one sampled from the K candidate alignments (see __init__)."""
        marker, eot = self._vision_start_id, self._eot_id
        cands = [list(examples)]
        for _ in range(self._band_paths - 1):
            alt = []
            for ex in examples:
                instruction, targets = example_chunk_targets(ex, marker, eot)
                new = perturb_chunk_targets(targets, self._is_word_start, self._band_p_late, self._band_p_early)
                alt.append(build_text_example(instruction, new, marker, eot))
            cands.append(alt)
        nll = []
        with torch.no_grad():
            for exs in cands:
                xbk = collate_text_and_frames(exs, frame_chunks, pad_id=self.text_pad_id, device=frames.device)
                logits = xattn_logits(
                    self.llm, self.xattn, xbk, frames[:, : xbk.frame_chunk.shape[1]].detach(), embed=self._embed_tokens
                )
                tok = F.cross_entropy(
                    logits.flatten(0, 1).float(), xbk.labels.flatten(0, 1), ignore_index=IGNORE_INDEX, reduction="none"
                ).view(xbk.labels.shape)
                nll.append(tok.sum(1))  # (B,) sequence NLL = -log p(path)
                del logits, tok
            logp = -torch.stack(nll)  # (K, B)
            pick = torch.multinomial(torch.softmax(logp, dim=0).t(), 1).squeeze(1)  # (B,)
            n_tok = max(int((xbk.labels != IGNORE_INDEX).sum()), 1)
            self._band_stats = {
                "band_marginal_nll": -torch.logsumexp(logp, dim=0).sum() / n_tok,
                "band_forced_nll": -logp[0].sum() / n_tok,
                "band_forced_weight": torch.softmax(logp, dim=0)[0].mean(),
            }
        chosen = [cands[int(k)][b] for b, k in enumerate(pick.tolist())]
        # a candidate identical to the forced path (e.g. nothing was movable) does not count as a move
        moved = [not torch.equal(c.chunk_ids, e.chunk_ids) for c, e in zip(chosen, examples)]
        self._band_stats["band_moved_frac"] = torch.tensor(sum(moved) / max(len(moved), 1))
        return chosen

    def _training_step_inner(self, batch: ScriptBatch, batch_idx: int):
        for m in (self.perception.preprocessor, self.perception.encoder, self.llm):
            if is_frozen(m):
                m.eval()
        self._select_vocab_for_chunk(batch.chunk_size)
        self._set_encoder_att_context(
            batch.chunk_size, first_chunk_size=getattr(batch, "first_chunk_size", None), full_context=False
        )
        self._last_chunk_size = batch.chunk_size

        xb, audio = self._xattn_inputs(batch)
        # With activation checkpointing the layer forward (hooks included) is REPLAYED inside backward(), after the
        # context below has exited; keep what the adapters need so backward() can re-publish it.
        self._xattn_replay = (audio, xb.frame_chunk, xb.chunk_ids, xb.frame_valid)
        logits = xattn_logits(self.llm, self.xattn, xb, audio, embed=self._embed_tokens)
        # position p predicts labels[p] (labels are aligned to the INPUT position)
        num_targets = (xb.labels != IGNORE_INDEX).long().sum()
        if num_targets == 0:
            logging.warning("Batch %d has no supervised targets — skipping (zero loss).", batch_idx)
            return {"loss": torch.zeros((), device=logits.device, requires_grad=True)}
        loss = F.cross_entropy(logits.flatten(0, 1).float(), xb.labels.flatten(0, 1), ignore_index=IGNORE_INDEX)
        metrics = {
            "train_loss": loss,
            "learning_rate": torch.as_tensor(
                self.trainer.optimizers[0].param_groups[0]["lr"] if self._trainer is not None else 0.0
            ),
        }
        # the adapter gates/biases are the earliest sign of whether the audio is being used at all
        for key, adapter in self.xattn.adapters.items():
            if adapter.gate is not None:
                metrics[f"xattn_gate_{key}"] = adapter.gate.detach().float().abs().mean()
            metrics[f"xattn_oproj_rms_{key}"] = adapter.o_proj.weight.detach().float().pow(2).mean().sqrt()
        if self._band_stats is not None:
            metrics.update({k: v.detach().float() for k, v in self._band_stats.items()})
        self.log_dict(metrics, on_step=True)
        return {"loss": loss}

    @contextmanager
    def _xattn_replay_ctx(self):
        """Publish the last training forward's audio to the adapters, for the replayed forward inside backward()."""
        if self._xattn_replay is None:
            yield
            return
        try:
            with self.xattn.audio(*self._xattn_replay):
                yield
        finally:
            self._xattn_replay = None

    def backward(self, *args, **kwargs):
        with self._xattn_replay_ctx():
            return super().backward(*args, **kwargs)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _offline_frame_counts(self, audios: Tensor, audio_lens: Tensor) -> List[int]:
        """Frames the one-shot encoder returns per utterance (mel length through the subsampling formula)."""
        from nemo.collections.asr.parts.submodules.subsampling import calc_length

        p = self.perception
        _, mel_len = p.preprocessor(input_signal=audios, length=audio_lens)
        pe = p.encoder.pre_encode
        n = calc_length(
            mel_len,
            all_paddings=pe._left_padding + pe._right_padding,
            kernel_size=pe._kernel_size,
            stride=pe._stride,
            ceil_mode=pe._ceil_mode,
            repeat_num=pe._sampling_num,
        )
        return [int(x) for x in n]

    @torch.no_grad()
    def generate(
        self,
        audios: Tensor,
        audio_lens: Tensor,
        system_prompt: Union[str, List[str]] = "Transcribe the audio into text.",
        max_new_tokens: int = 64,
        generation_config: Optional[GenerationConfig] = None,
        chunk_size_override: Optional[int] = None,
        num_delay_frames: Optional[int] = None,
        capitalization: Optional[bool] = None,
        punctuation: Optional[bool] = None,
        force_word_start: Optional[bool] = None,
        return_chunk_ids: bool = False,
        streaming_encode: bool = False,
        **unsupported,
    ):
        """Chunk-synchronous greedy streaming decode. Returns ``B`` transcripts, or ``(texts, per_chunk)`` with
        ``return_chunk_ids`` (``per_chunk[b] = [[chunk_index, text_emitted_in_that_chunk], ...]``, as SCRIPT's)."""
        if unsupported:
            raise ValueError(
                f"XAttnSTTModel.generate does not support {sorted(unsupported)}; refusing to silently ignore them"
            )
        if generation_config is not None and getattr(generation_config, "do_sample", False):
            raise ValueError("XAttnSTTModel decodes greedily; do_sample=True is not supported")
        cs = self._resolve_inference_chunk_size(chunk_size_override)
        if cs <= 0:
            raise ValueError(f"generate requires a positive chunk size, got {cs}")
        B = audios.shape[0]
        prompts = [system_prompt] * B if isinstance(system_prompt, str) else list(system_prompt)
        asked = {"num_delay_frames": num_delay_frames, "capitalization": capitalization, "punctuation": punctuation}
        asked = {k: v for k, v in asked.items() if v is not None}
        if self.core_cfg.prompt_control:
            # the SAME renderer the dataset used in training
            controls = ScriptControls(
                chunk_size=cs,
                num_delay_frames=int(asked.get("num_delay_frames", self.core_cfg.val_num_delay_frames)),
                capitalization=bool(asked.get("capitalization", self.core_cfg.val_capitalization)),
                punctuation=bool(asked.get("punctuation", self.core_cfg.val_punctuation)),
            )
            inc = bool(getattr(self.core_cfg, "prompt_include_chunk_size", True))
            prompts = [render_control_prompt(p, controls, include_chunk_size=inc) for p in prompts]
        elif asked:
            raise ValueError(
                f"generate() got {sorted(asked)} but prompt_control=False, so the model never learned them"
            )
        instr = [self.tokenizer.text_to_ids(p + "\n") for p in prompts]  # same separator the dataset uses
        if streaming_encode:
            # The cache-aware encoder run chunk by chunk (what a deployed stream does), in place of the default one-shot
            # masked forward. A sliding-window / full-context encoder has no chunk-causal streaming form.
            if getattr(self, "_enc_window", None) is not None or getattr(self, "_enc_full", False):
                raise ValueError(
                    "streaming_encode needs a chunk-limited encoder; this model's encoder is windowed/full"
                )
            if hasattr(self, "_select_vocab_for_chunk"):
                self._select_vocab_for_chunk(cs)
            frames = streaming_encode_frames(self, audios, audio_lens, cs, flush_frames=1)
            frames = match_frame_counts(frames, self._offline_frame_counts(audios, audio_lens))
            if os.environ.get("XATTN_ENC_DIFF"):  # TEMPORARY diagnostic: streaming vs one-shot masked frames
                off = self.encode_frames(audios, audio_lens, cs)
                self._set_encoder_att_context(cs, recompute_streaming=True)
                for b in range(len(off)):  # TEMPORARY: XATTN_ENC_MIX=k keeps the first k chunks' OFFLINE frames
                    k = int(os.environ.get("XATTN_ENC_MIX", "0")) * cs
                    frames[b] = torch.cat([off[b][:k], frames[b][k:]], 0)[: frames[b].shape[0]]
                    kl = int(os.environ.get("XATTN_ENC_MIXLAST", "0")) * cs  # TEMPORARY: offline frames for the TAIL
                    if kl:
                        n = frames[b].shape[0]
                        frames[b] = torch.cat([frames[b][: n - kl], off[b][n - kl : n]], 0)
                for b in range(min(2, len(off))):
                    n = min(off[b].shape[0], frames[b].shape[0])
                    errs = [
                        round(
                            ((frames[b][i : i + cs] - off[b][i : i + cs]).norm() / off[b][i : i + cs].norm()).item(), 3
                        )
                        for i in range(0, n, cs)
                    ]
                    logging.warning(
                        "ENCDIFF cs=%d utt=%d frames(stream/off)=%d/%d per-chunk rel err=%s",
                        cs,
                        b,
                        frames[b].shape[0],
                        off[b].shape[0],
                        errs[:3] + errs[-5:],
                    )
        else:
            frames = self.encode_frames(audios, audio_lens, cs)
        force_ws = self.core_cfg.force_word_start if force_word_start is None else bool(force_word_start)
        insert_id = self._get_word_start_insert_id() if force_ws else None
        emitted, chunk_ids = xattn_greedy_decode(
            self.llm,
            self.xattn,
            instr,
            frames,
            cs,
            marker_id=self._vision_start_id,
            eot_id=self._eot_id,
            pad_id=self.text_pad_id,
            max_new_tokens=max_new_tokens,
            embed=self._embed_tokens,
            return_chunk_ids=True,
        )
        if insert_id is not None:
            # Same chunk-start repair SCRIPT applies: a chunk whose first token is not a word start would merge onto
            # the previous chunk's last word ("border ruffian" -> "bordereruffian"). It edits the OUTPUT only; the
            # model's own tokens stay in its cache, so what it conditions on is untouched.
            for b in range(B):
                toks, chunks = [], []
                for t, k in zip(emitted[b], chunk_ids[b]):
                    if toks and (not chunks or chunks[-1] != k) and not self._is_word_start(t):
                        toks.append(insert_id)
                        chunks.append(k)
                    toks.append(t)
                    chunks.append(k)
                emitted[b], chunk_ids[b] = toks, chunks
        texts = [self.tokenizer.ids_to_text(ids) if ids else "" for ids in emitted]
        if not return_chunk_ids:
            return texts
        per_chunk = []
        for ids, ks in zip(emitted, chunk_ids):
            groups = {}
            for t, k in zip(ids, ks):
                groups.setdefault(int(k), []).append(t)
            per_chunk.append([[k, self.tokenizer.ids_to_text(v) if v else ""] for k, v in sorted(groups.items())])
        return texts, per_chunk
