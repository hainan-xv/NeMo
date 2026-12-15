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

"""SCRIPT (slow) and a CTC head (fast) trained jointly on ONE shared encoder.

One cache-aware encoder runs ONCE; its frames are stacked at the end (the
modality adapter, e.g. ``StackingConnector`` factor 2 -> 160 ms frames) and those
same frames feed two heads::

    frames --+--> projector -> Qwen3 LLM with SCRIPT   (slow; cased + punctuated)
             |
             +--> Linear -> CTC over a small SentencePiece (fast; cased + punctuated)

    L = L_script + ctc_loss_weight * L_ctc

Nothing about the fast head needs alignments: CTC marginalises over them, so there
is no forced alignment, no band, and no per-step chunk for it. The encoder's
look-ahead is fixed (``encoder_chunk_size``), so it is the same for both heads
regardless of the SCRIPT chunk drawn for the batch.

Compared with :class:`JointChatScriptModel` this drops the RNNT decoder and joiner
(and the ~151k-vocab joint logits that made its backward memory-bound) for a
single linear layer over a ~1k vocabulary.
"""

from collections import defaultdict
from typing import List, Optional

import torch
from torch import nn

from nemo.collections.speechlm2.data.script_dataset import ScriptBatch, ScriptSTTDataset
from nemo.collections.speechlm2.models.script_model import ScriptSTTModel
from nemo.collections.speechlm2.parts.ctc_head import ctc_greedy_decode, ctc_token_loss
from nemo.collections.speechlm2.parts.metrics.wer import WER
from nemo.collections.speechlm2.parts.optim_setup import is_frozen
from nemo.collections.speechlm2.parts.script_prompt import apply_text_style
from nemo.collections.speechlm2.parts.script_stack import ScriptConformerStack
from nemo.utils import logging


class JointCTCScriptModel(ScriptSTTModel):
    """:class:`ScriptSTTModel` with a CTC head on the same (stacked) encoder frames."""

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

        ctc_cfg = cfg.get("ctc", None) if hasattr(cfg, "get") else None
        if ctc_cfg is None:
            raise ValueError(
                "JointCTCScriptModel requires a `model.ctc` block (tokenizer_model, loss_weight, feat_in)."
            )
        tok_path = ctc_cfg.get("tokenizer_model", None)
        if not tok_path:
            raise ValueError("model.ctc.tokenizer_model must point at a SentencePiece tokenizer.model")

        import sentencepiece as spm

        self._ctc_sp = spm.SentencePieceProcessor(model_file=str(tok_path))
        self.ctc_vocab_size = int(self._ctc_sp.get_piece_size())
        # Blank is the id AFTER the last piece, so every piece id keeps its SentencePiece value.
        self.ctc_blank = self.ctc_vocab_size
        self.ctc_loss_weight = float(ctc_cfg.get("loss_weight", 1.0))
        # PHASE 1 = CTC ONLY. script_loss_weight 0 skips the whole SCRIPT path: no packed
        # LLM forward, no SCRIPT decode in validation or training WER. The encoder still
        # runs (with grad) and the CTC head trains on its frames. Phase 2 is a fresh run
        # with SCRIPT on, warm-started from this one.
        self.script_loss_weight = float(cfg.get("script_loss_weight", 1.0))
        self._script_enabled = self.script_loss_weight > 0.0
        if not self._script_enabled and self.ctc_loss_weight <= 0.0:
            raise ValueError("script_loss_weight and ctc.loss_weight are both 0: nothing would train")

        feat_in = ctc_cfg.get("feat_in", None)
        if not feat_in:
            adapter = self.perception.modality_adapter
            feat_in = getattr(adapter, "d_model", None) or getattr(self.perception.encoder, "d_model", None)
        if not feat_in:
            raise ValueError("could not infer the CTC head's input size; set model.ctc.feat_in")
        self.ctc_head = nn.Linear(int(feat_in), self.ctc_vocab_size + 1)

        # The CTC head reads the modality adapter's OUTPUT -- the very frames the LLM
        # receives -- so it is hooked there rather than at the encoder. A forward hook
        # rather than a plumbed return value because perception is reached from
        # several SCRIPT call paths; the hook covers all of them.
        # script_grad_to_encoder=False: the frames SCRIPT consumes are DETACHED, so only the CTC loss
        # trains the encoder (and the adapter) while SCRIPT's gradient stops at proj and updates the
        # LLM side only. Without this, a fresh LLM's large early SCRIPT gradients drag the shared
        # encoder away from what the CTC head was fit to.
        self.script_grad_to_encoder = bool(ctc_cfg.get("script_grad_to_encoder", True))
        # Two optional per-head Conformer branches on top of the shared encoder trunk:
        #   ctc.branch_layers = k   the encoder's LAST k layers become the CTC branch (same [left, enc_chunk-1]
        #                           window the encoder always used); the trunk below is shared and trained by
        #                           BOTH losses. Because the branch IS the old tail, trunk -> branch reproduces the
        #                           original encoder exactly and a phase-1 CTC head still fits it.
        #   ctc.script_stack.layers extra layers for the SCRIPT branch, wider look-ahead (e.g. [70, 13]),
        #                           starting as a copy of the same tail. Trained by SCRIPT loss; with
        #                           script_grad_to_encoder=False its input is detached (SCRIPT-only), with True the
        #                           gradient continues into the trunk.
        # Both are built from the encoder AS CONSTRUCTED (pretrained weights); a warm start then overwrites them
        # through extra_init_keys().
        stack_cfg = ctc_cfg.get("script_stack", None)
        branch_k = int(ctc_cfg.get("branch_layers", 0) or 0)
        self.script_stack = None
        self.ctc_branch = None
        self._skip_script_stack = False
        self._enc_total_layers = len(self.perception.encoder.layers)
        self._ctc_branch_layers = 0
        self._script_stack_layers = 0
        if self._script_enabled and stack_cfg is not None and int(stack_cfg.get("layers", 0) or 0) > 0:
            self._script_stack_layers = int(stack_cfg.get("layers", 4))
            self.script_stack = ScriptConformerStack(
                self.perception.encoder,
                n_layers=self._script_stack_layers,
                att_context_size=list(stack_cfg.get("att_context_size", [70, 13])),
            )
            logging.info(
                "script_stack: %d extra Conformer layers, att_context_size=%s, %.1fM params, SCRIPT grad into trunk=%s",
                self._script_stack_layers,
                list(stack_cfg.get("att_context_size", [70, 13])),
                sum(p.numel() for p in self.script_stack.parameters()) / 1e6,
                self.script_grad_to_encoder,
            )
        if branch_k > 0:
            enc_chunk = getattr(self.core_cfg, "encoder_chunk_size", None)
            if not enc_chunk or int(enc_chunk) <= 0 or self.core_cfg.att_context_size is None:
                raise ValueError("ctc.branch_layers needs model.encoder_chunk_size and model.att_context_size")
            ctx = [int(self.core_cfg.att_context_size[0]), int(enc_chunk) - 1]
            self.ctc_branch = ScriptConformerStack(self.perception.encoder, n_layers=branch_k, att_context_size=ctx)
            self._ctc_branch_layers = branch_k
            enc = self.perception.encoder
            keep = self._enc_total_layers - branch_k
            enc.layers = nn.ModuleList(list(enc.layers)[:keep])
            enc.layer_drop_probs = list(enc.layer_drop_probs)[:keep]
            logging.info(
                "ctc_branch: encoder trunk = first %d layers (shared); last %d layers -> CTC branch, att_context_size=%s",
                keep,
                branch_k,
                ctx,
            )
        self._cap_enc: Optional[torch.Tensor] = None
        self._cap_enc_len: Optional[torch.Tensor] = None
        self.perception.modality_adapter.register_forward_hook(self._capture_frames)

        # Hypotheses accumulate exactly as SCRIPT's do, so epoch end scores BOTH heads
        # with the same WER class over the same references.
        self._partial_wer_refs_ctc = defaultdict(list)
        self._partial_wer_hyps_ctc = defaultdict(list)
        self._train_enc = None
        self._train_enc_len = None

    # ------------------------------------------------------------------
    # Frame capture and CTC pieces
    # ------------------------------------------------------------------

    def _capture_frames(self, _module, _args, output):
        """Split the adapter's ``(B, D, T)`` output between the two heads.

        * CTC stash: the trunk frames, through the CTC branch when there is one. It keeps its graph.
        * What perception goes on to hand the LLM: the trunk frames, through the SCRIPT stack when there is
          one, and DETACHED when ``script_grad_to_encoder`` is False (SCRIPT gradient then stops there).
        """
        if not (isinstance(output, (tuple, list)) and len(output) >= 2):
            return None
        frames, lengths = output[0], output[1]
        if self.ctc_branch is not None:
            cap, _ = self.ctc_branch(frames, lengths)
        else:
            cap = frames
        self._cap_enc, self._cap_enc_len = cap, lengths
        src = frames if self.script_grad_to_encoder else frames.detach()
        if self.script_stack is not None and not self._skip_script_stack:
            out, lengths_out = self.script_stack(src, lengths)
            return (out, lengths_out, *output[2:])
        if self.ctc_branch is not None and not self._skip_script_stack:
            # perception's own consumer must see TRUNK frames' successor; without a SCRIPT stack that is the
            # CTC branch output, as it was when the encoder was one block.
            return (cap if self.script_grad_to_encoder else cap.detach(), lengths, *output[2:])
        if not self.script_grad_to_encoder:
            return (frames.detach(), *output[1:])
        return None

    def extra_init_keys(self, src: dict) -> dict:
        """Warm-start helper for script_train._init_from_ckpt.

        A phase-1 checkpoint stores the encoder as ONE stack, ``perception.encoder.layers.{0..N-1}``. After the
        split, layers ``N-k..N-1`` live in the branches, so copy those weights across by index. Without this the
        branches would start from the ORIGINAL pretrained tail instead of the fine-tuned one the CTC head was fit
        to.
        """
        n, out = self._enc_total_layers, {}
        prefix = "perception.encoder.layers."
        for key, val in src.items():
            if not key.startswith(prefix):
                continue
            idx_s, rest = key[len(prefix) :].split(".", 1)
            i = int(idx_s)
            for count, name in ((self._ctc_branch_layers, "ctc_branch"), (self._script_stack_layers, "script_stack")):
                if count and i >= n - count:
                    out[f"{name}.enc.layers.{i - (n - count)}.{rest}"] = val
        return out

    def _ctc_logits(self, enc: torch.Tensor) -> torch.Tensor:
        """``(B, D, T)`` frames -> ``(B, T, V+1)`` logits."""
        return self.ctc_head(enc.transpose(1, 2).to(self.ctc_head.weight.dtype))

    @staticmethod
    def _cut_text(cut) -> str:
        return " ".join(s.text for s in (cut.supervisions or []) if s.text)

    def _ctc_targets(self, batch: ScriptBatch) -> List[List[int]]:
        if batch.cuts is None:
            raise ValueError("batch.cuts is required: the CTC head reads the reference transcript from them.")
        return [self._ctc_sp.encode(self._cut_text(c)) for c in batch.cuts]

    def _ctc_loss(self, batch: ScriptBatch) -> torch.Tensor:
        enc, enc_len = self._cap_enc, self._cap_enc_len
        if enc is None or enc_len is None:
            raise RuntimeError(
                "No frames were captured for this step. The CTC head scores the SAME frames the "
                "SCRIPT head consumed, so a missing capture means the two losses would disagree "
                "about the audio rather than merely about the model."
            )
        targets = self._ctc_targets(batch)
        if enc.shape[0] != len(targets):
            raise RuntimeError(
                f"captured {enc.shape[0]} utterances of frames but the batch has {len(targets)}; "
                "perception was called on a sub-batch, so the CTC head would be scored on the wrong audio."
            )
        loss, n_bad, n_tot = ctc_token_loss(self._ctc_logits(enc), enc_len, targets, self.ctc_blank)
        self._ctc_infeasible_frac = n_bad / max(n_tot, 1)
        return loss

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _training_step_inner(self, batch: ScriptBatch, batch_idx: int):
        # Same reducer discipline as the CHAT joint model: SCRIPT's manual flat
        # all-reduce owns gradient sync, and DDP's own bucket reducer must be disarmed
        # BEFORE the forward (see ScriptSTTModel._disarm_ddp_reducer).
        self._disarm_ddp_reducer()
        self._cap_enc = self._cap_enc_len = None

        if self._script_enabled:
            out = super()._training_step_inner(batch, batch_idx)
            script_loss = out["loss"]
        else:
            # CTC-only step: run the shared encoder WITH grad and skip SCRIPT's packed
            # forward entirely. Frozen modules must be put back in eval() because the
            # skipped path is what normally does that.
            for m in (self.perception.preprocessor, self.perception.encoder, self.llm):
                if is_frozen(m):
                    m.eval()
            chunk = int(batch.chunk_size)
            self._set_encoder_att_context(chunk, first_chunk_size=getattr(batch, "first_chunk_size", None))
            self._last_chunk_size = chunk
            self.perception(input_signal=batch.audios, input_signal_length=batch.audio_lens)
            out, script_loss = {}, None
        ctc_loss = self._ctc_loss(batch)
        loss = self.ctc_loss_weight * ctc_loss
        if script_loss is not None:
            loss = self.script_loss_weight * script_loss + loss

        # Only when the WER decode is actually due; holding these every step would
        # pin a (B, D, T) tensor for the whole run for nothing.
        every = int(getattr(self.core_cfg, "train_wer_every_n_steps", 0) or 0)
        if every > 0 and (self.global_step + 1) % every == 0:
            self._train_enc = self._cap_enc.detach()
            self._train_enc_len = self._cap_enc_len.detach()
        else:
            self._train_enc = self._train_enc_len = None

        logs = {
            "train_loss_joint": loss.detach(),
            "train_loss_ctc": ctc_loss.detach(),
            "train_ctc_infeasible_frac": torch.tensor(self._ctc_infeasible_frac, device=loss.device),
        }
        if script_loss is not None:
            # Omitted rather than zeroed in CTC-only mode: a 0 would read as a perfectly
            # fit SCRIPT head instead of an absent one.
            logs["train_loss_script"] = script_loss.detach()
        self.log_dict(logs, on_step=True)
        out["loss"] = loss
        return out

    def on_train_batch_end(self, outputs, batch, batch_idx: int) -> None:
        if self._script_enabled:
            super().on_train_batch_end(outputs, batch, batch_idx)
        # global_step is POST-increment here; the stash in _training_step_inner saw the
        # PRE-increment value and tests (global_step + 1). They line up on the same batch.
        every = int(getattr(self.core_cfg, "train_wer_every_n_steps", 0) or 0)
        if every <= 0 or self.global_step == 0 or self.global_step % every != 0:
            return
        enc, enc_len = self._train_enc, self._train_enc_len
        if enc is None or enc_len is None or batch.cuts is None:
            return
        try:
            n = max(int(getattr(self.core_cfg, "train_wer_max_utts", 4) or 4), 1)
            hyps = self._ctc_decode(enc[:n], enc_len[:n])
            refs = [self._cut_text(c) for c in list(batch.cuts)[:n]]
            metric = WER(normalize=True, verbose=False)
            metric.update("train", refs=refs, hyps=hyps)
            for name, value in metric.compute().items():
                if name == "wer":
                    self.log("training_batch_wer_ctc", value.to(self.device), on_step=True)
        except Exception as e:  # never let a metric kill a training step
            logging.warning("training_batch_wer_ctc skipped: %r", e)

    # ------------------------------------------------------------------
    # CTC decode, validation
    # ------------------------------------------------------------------

    def _ctc_decode(self, enc: torch.Tensor, enc_len: torch.Tensor) -> List[str]:
        with torch.no_grad():
            seqs = ctc_greedy_decode(self._ctc_logits(enc), enc_len, self.ctc_blank)
        return [self._ctc_sp.decode(s) for s in seqs]

    def _encode_for_ctc(self, batch, chunk: int):
        """Frames at ``chunk``'s look-ahead, as ``(B, D, T)`` + lengths."""
        self._set_encoder_att_context(int(chunk))
        self._cap_enc = self._cap_enc_len = None
        self._skip_script_stack = True  # the CTC head reads the frames BELOW the stack; don't compute it
        try:
            with torch.no_grad():
                self.perception(input_signal=batch.audios, input_signal_length=batch.audio_lens)
        finally:
            self._skip_script_stack = False
        return self._cap_enc, self._cap_enc_len

    def _eval_step(self, batch, name: str, batch_idx: int = 0) -> None:
        if self._script_enabled:
            super()._eval_step(batch, name, batch_idx)
        if batch.cuts is None:
            return
        try:
            enc, enc_len = self._encode_for_ctc(batch, int(self.val_chunk_size))
            if enc is None:
                return
            # The SAME references SCRIPT is scored against, restyled identically.
            refs = list(batch.text)
            if self.core_cfg.prompt_control:
                refs = [
                    apply_text_style(r, self.core_cfg.val_capitalization, self.core_cfg.val_punctuation) for r in refs
                ]
            hyps = self._ctc_decode(enc, enc_len)
            self._partial_wer_refs_ctc[name].extend(refs)
            self._partial_wer_hyps_ctc[name].extend(hyps)
            if batch_idx % self.core_cfg.log_every_n_steps == 0 and refs and hyps:
                logging.info("[%s] CTC decode batch %d\n  ref: `%s`\n  hyp: `%s`", name, batch_idx, refs[0], hyps[0])
        except Exception as e:
            logging.warning("val_wer_ctc skipped for batch %d: %r", batch_idx, e)

    def on_validation_epoch_end(self) -> None:
        # SCRIPT's metrics first; it clears its own buffers at the end.
        local = {
            name: {"refs": self._partial_wer_refs_ctc[name], "hyps": self._partial_wer_hyps_ctc[name]}
            for name in self._partial_wer_refs_ctc
        }
        super().on_validation_epoch_end()

        if torch.distributed.is_initialized():
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, local)
        else:
            gathered = [local]

        wer = WER(normalize=True, verbose=False)
        has_data = False
        for rank_data in gathered:
            for name, values in rank_data.items():
                has_data = has_data or bool(values["refs"])
                wer.update(name, refs=values["refs"], hyps=values["hyps"])
        if has_data:
            for metric_name, metric_value in wer.compute().items():
                log_name = "val_wer_ctc" if metric_name == "wer" else f"val_{metric_name}_ctc"
                self.log(log_name, metric_value.to(self.device), on_epoch=True, sync_dist=False)

        self._partial_wer_refs_ctc.clear()
        self._partial_wer_hyps_ctc.clear()
