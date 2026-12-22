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
"""Train the SCRIPT streaming SpeechLM (packed spine + per-chunk branches).

Mirrors ``streaming_stt_train.py`` but instantiates ``ScriptSTTModel`` /
``ScriptSTTDataset``. Run with, e.g.::

    python examples/speechlm2/script_train.py \
        --config-path=examples/speechlm2/conf \
        --config-name=streaming_stt_granary2_lora_script
"""

import os
from copy import deepcopy

import torch
from lightning.pytorch import Trainer
from omegaconf import DictConfig, OmegaConf, open_dict

from nemo.collections.speechlm2 import DataModule, ScriptSTTDataset, ScriptSTTModel
from nemo.collections.speechlm2.data.script_dataset import DualVocabScriptSTTDataset
from nemo.collections.speechlm2.models.joint_chat_script_model import JointChatScriptModel
from nemo.collections.speechlm2.models.joint_ctc_script_model import JointCTCScriptModel
from nemo.collections.speechlm2.models.twostream_model import TwoStreamSTTModel
from nemo.collections.speechlm2.models.xattn_stt_model import XAttnSTTModel
from nemo.collections.speechlm2.parts.dual_vocab import split_dataset_cfg
from nemo.core.config import hydra_runner
from nemo.utils import logging
from nemo.utils.exp_manager import exp_manager
from nemo.utils.trainer_utils import resolve_trainer_cfg

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def _init_from_chat_nemo(model, path: str) -> None:
    """Seed the SHARED encoder and the CHAT head from a trained CHAT ``.nemo``.

    The joint model otherwise starts its 203M CHAT head from random, which is the
    asymmetry the measurements kept running into: at init the CHAT loss pushed on
    the shared encoder ~3000x more weakly than SCRIPT's, and val_wer_chat was still
    0.665 at step 60k while SCRIPT sat at 0.109. A trained donor gives the
    transducer a real starting point AND hands the shared encoder a representation
    that already serves the CHAT objective.

    Mapping (the donor is a plain EncDecCHATBPEModel, so its top-level groups line
    up one-for-one with ours):

        encoder.*  ->  perception.encoder.*     the SHARED encoder
        decoder.*  ->  chat.decoder.*           RNNT prediction network
        joint.*    ->  chat.joint.*             RNNT attention joint

    SCRIPT's own stack is deliberately NOT touched: its LLM stays at base Qwen3 and
    its projector stays random, so the only thing it inherits is the encoder.

    Applied AFTER construction, so it overwrites the nemotron donor that
    setup_perception loaded.
    """
    import io
    import tarfile

    with tarfile.open(path) as tf:
        members = [n for n in tf.getnames() if n.endswith("model_weights.ckpt")]
        if not members:
            raise ValueError(f"{path} contains no model_weights.ckpt (members: {tf.getnames()[:8]})")
        donor = torch.load(io.BytesIO(tf.extractfile(members[0]).read()), map_location="cpu", weights_only=False)
        cfg_members = [n for n in tf.getnames() if n.endswith("model_config.yaml")]
        donor_cfg = (
            OmegaConf.load(io.StringIO(tf.extractfile(cfg_members[0]).read().decode())) if cfg_members else None
        )
    donor = donor.get("state_dict", donor)

    # ADOPT THE DONOR'S FEATURE NORMALISATION ALONG WITH ITS ENCODER.
    #
    # The perception block carries no preprocessor of its own, so setup_perception
    # inherits one from `pretrained_asr` (nemotron-0.6b, normalize='NA'). The CHAT
    # donor was trained on 'per_feature'-normalised log-mel. Seeding its encoder
    # while feeding it nemotron's features produced an encoder output that differed
    # from the donor's own by as much as the signal itself (mean |diff| 3.3e-2 vs
    # mean |x| 3.4e-2), so a 0.082-WER donor decoded '' or 'Uh-huh.'.
    #
    # Nothing errored: frame counts and every tensor shape matched exactly. The
    # encoder and the features it expects have to travel together.
    want = None if donor_cfg is None else donor_cfg.get("preprocessor", {}).get("normalize", None)
    if want is not None:
        feat = getattr(model.perception.preprocessor, "featurizer", None)
        have = getattr(feat, "normalize", None)
        if feat is None:
            raise ValueError("perception.preprocessor has no featurizer; cannot align feature normalisation")
        if have != want:
            logging.warning(
                "init_chat_from_nemo: feature normalisation %r -> %r to match the donor's encoder", have, want
            )
            feat.normalize = want

    # ALIGN xscaling TOO, for the same reason and with sharper teeth.
    #
    # xscaling multiplies the encoder input by sqrt(d_model) inside the positional
    # encoding. The donor trained with it ON; nemotron-0.6b (which builds our
    # perception encoder) has it OFF. That is a 32x scale difference entering
    # layer 0 -- with byte-identical weights and byte-identical features, the
    # donor's own layer-0 output differed from ours by 90% of the signal, while
    # pre_encode (which runs BEFORE the positional encoding) matched exactly.
    #
    # Nothing about this is visible in a shape check or a state_dict diff: xscale
    # is a plain float attribute, not a parameter.
    if donor_cfg is not None:
        import math

        enc = model.perception.encoder
        d_model = int(donor_cfg.encoder.get("d_model", getattr(enc, "d_model", 0)) or 0)
        want_x = math.sqrt(d_model) if bool(donor_cfg.encoder.get("xscaling", False)) and d_model else None
        pos_enc = getattr(enc, "pos_enc", None)
        if pos_enc is None:
            raise ValueError("perception.encoder has no pos_enc; cannot align xscaling with the donor")
        have_x = getattr(pos_enc, "xscale", None)
        if (have_x is None) != (want_x is None) or (
            have_x is not None and want_x is not None and abs(have_x - want_x) > 1e-6
        ):
            logging.warning(
                "init_chat_from_nemo: pos_enc.xscale %r -> %r to match the donor's encoder", have_x, want_x
            )
            pos_enc.xscale = want_x
            enc.xscale = want_x

    groups = {"encoder.": "perception.encoder.", "decoder.": "chat.decoder.", "joint.": "chat.joint."}
    own = model.state_dict()
    remapped, skipped = {}, []
    counts = {g: 0 for g in groups}
    for k, v in donor.items():
        for src, dst in groups.items():
            if k.startswith(src):
                nk = dst + k[len(src) :]
                if nk not in own:
                    skipped.append((nk, "absent from model"))
                elif own[nk].shape != v.shape:
                    skipped.append((nk, f"shape {tuple(v.shape)} vs {tuple(own[nk].shape)}"))
                else:
                    remapped[nk] = v
                    counts[src] += 1
                break

    # A group matching ZERO tensors means the donor is not the model we think it is,
    # and load_state_dict(strict=False) would accept that silently -- training would
    # then run from random weights under a name that says otherwise.
    empty = [g for g, c in counts.items() if c == 0]
    if empty:
        raise ValueError(
            f"init_chat_from_nemo matched no tensors for group(s) {empty} in {path}. "
            f"Donor top-level prefixes: {sorted({k.split('.')[0] for k in donor})}"
        )

    model.load_state_dict(remapped, strict=False)
    logging.info(
        "init_chat_from_nemo: %s -> encoder %d, chat.decoder %d, chat.joint %d (%d skipped)",
        path,
        counts["encoder."],
        counts["decoder."],
        counts["joint."],
        len(skipped),
    )
    for nk, why in skipped[:10]:
        logging.warning("init_chat_from_nemo: skipped %s (%s)", nk, why)


def _init_from_ckpt(model, path: str, include_prefixes=None) -> None:
    """Load WEIGHTS ONLY from a training checkpoint, discarding optimizer state.

    This is an INITIALISATION, not a resume: the step counter, LR schedule and
    optimizer moments are all left at their fresh values, so the new arm starts
    its own schedule from step 0 with the donor arm's parameters. Use
    exp_manager's resume_if_exists when you actually want to continue a run.

    Shapes are checked per tensor and mismatches are skipped rather than fatal,
    so a checkpoint from a sibling arm with a different head can still seed the
    shared trunk. But a checkpoint that matches NOTHING raises: a silent no-op
    here would look exactly like a successful warm start while actually training
    from scratch, and that failure mode has already cost this project a run.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    src = ckpt.get("state_dict", ckpt)
    if include_prefixes:
        # A donor with a DIFFERENT LLM (e.g. a Qwen run seeding a Gemma one): take only the named parts. Without
        # this, any donor tensor that happens to share a name AND a shape would silently overwrite the new LLM.
        prefixes = tuple(str(p) for p in include_prefixes)
        kept = {k: v for k, v in src.items() if k.startswith(prefixes)}
        logging.info("init_from_ckpt: %d/%d donor tensors kept by prefixes %s", len(kept), len(src), list(prefixes))
        src = kept
    tgt = model.state_dict()
    extra = getattr(model, "extra_init_keys", None)
    if extra is not None:
        src = {**src, **extra(src)}

    loaded, skipped, missing = {}, [], []
    for k, v in src.items():
        if k in tgt and tgt[k].shape == v.shape:
            loaded[k] = v
        elif k in tgt:
            skipped.append(f"{k} {tuple(v.shape)} != {tuple(tgt[k].shape)}")
        else:
            missing.append(k)

    if not loaded:
        raise ValueError(
            f"init_from_ckpt matched ZERO parameters from {path}. "
            f"{len(skipped)} shape mismatches, {len(missing)} keys absent from the model. "
            "Refusing to train from scratch under the guise of a warm start."
        )

    model.load_state_dict(loaded, strict=False)
    logging.info(
        "init_from_ckpt: loaded %d/%d tensors from %s (%d shape-mismatched, %d unknown keys)",
        len(loaded),
        len(tgt),
        path,
        len(skipped),
        len(missing),
    )
    for line in skipped[:10]:
        logging.warning("init_from_ckpt: shape mismatch, left at init: %s", line)


def _val_tokenizer(cfg, model, val_cfg):
    """The tokenizer matching the chunk size validation decodes at.

    Validation pins ONE chunk (val_dataset_overrides.chunk_size). Under
    dual_vocab that chunk determines the vocabulary, and getting it wrong would
    tokenize the references with a vocabulary the model will not be using --
    val_wer would measure a tokenization mismatch rather than recognition.
    """
    if not bool(cfg.model.get("dual_vocab", False)):
        return model.tokenizer
    small = {int(c) for c in (cfg.model.get("small_vocab_chunks", None) or [])}
    vc = val_cfg.get("chunk_size", None)
    vc = int(vc[0]) if isinstance(vc, (list, tuple)) else int(vc)
    name = "asr" if vc in small else "llm"
    logging.info("dual-vocab val: chunk %d -> %s vocabulary", vc, name)
    return model._vocab_bundles[name].tokenizer


@hydra_runner(config_path="conf", config_name="streaming_stt_granary2_lora_script")
def train(cfg):
    OmegaConf.resolve(cfg)
    torch.distributed.init_process_group(backend="nccl")
    torch.set_float32_matmul_precision("medium")
    trainer = Trainer(**resolve_trainer_cfg(cfg.trainer))
    log_dir = exp_manager(trainer, cfg.get("exp_manager", None))
    OmegaConf.save(cfg, log_dir / "exp_config.yaml")

    dataset_cfg = cfg.data.dataset

    # The audio-window settings must agree between the model and the dataset: the
    # dataset builds each branch's window from them, and the model rebuilds the
    # same window at inference. A mismatch trains and decodes on different
    # conditioning, which is silent and hard to spot, so fail loudly here.
    # prompt_control is in the same category: the dataset writes the control
    # sentence into the instruction, the model rewrites it at inference. If only
    # one side has it on, every decode is out of distribution.
    for key in (
        "audio_history_chunks",
        "audio_window_frames",
        "compress_audio",
        "twod_layout",
        "prompt_control",
        "prompt_include_chunk_size",
        "read_write",
        "gate_in_history",
        "full_context",
        "respell_targets",
        "band_words",
    ):
        model_val = int(cfg.model.get(key, 0) or 0)
        data_val = int(dataset_cfg.get(key, 0) or 0)
        if model_val != data_val:
            raise ValueError(
                f"model.{key} ({model_val}) != data.dataset.{key} ({data_val}); they must match. "
                f"Set data.dataset.{key}: ${{model.{key}}} in the config."
            )

    # position_scheme is a STRING, so it cannot ride the int() loop above.
    ps_model = str(cfg.model.get("position_scheme", "branch"))
    ps_data = str(dataset_cfg.get("position_scheme", "branch"))
    if ps_model != ps_data:
        raise ValueError(
            f"model.position_scheme ({ps_model}) != data.dataset.position_scheme ({ps_data}); "
            "they must match, or training and inference lay out RoPE positions differently."
        )
    if ps_model not in ("branch", "continuous", "sampled"):
        raise ValueError(f"position_scheme must be 'branch', 'continuous' or 'sampled', got {ps_model!r}")

    # loss_type and target_construction are strings too, and they are the pair the
    # banded loss stands on: the dataset decides how the spine is tokenized and
    # which candidate cuts exist, the model runs the dynamic program over them. If
    # only one side is banded, the batch and the loss disagree about what a branch
    # even is.
    # band_unit rides here too: it decides whether band_words counts WORDS or
    # CHUNKS, and the two differ by 2.6-7x in candidate cuts at the chunk sizes
    # in use. The dataset builds the candidates and the model runs the DP over
    # them, so a silent disagreement is a silently different objective.
    for key, default in (
        ("loss_type", "forced"),
        ("target_construction", "legacy"),
        ("band_side", "later"),
        ("band_unit", "word"),
    ):
        m_val = str(cfg.model.get(key, default) or default).lower()
        d_val = str(dataset_cfg.get(key, default) or default).lower()
        if m_val != d_val:
            raise ValueError(
                f"model.{key} ({m_val}) != data.dataset.{key} ({d_val}); they must match. "
                f"Set data.dataset.{key}: ${{model.{key}}} in the config."
            )

    # Validation dataset config = training config with val_dataset_overrides on
    # top (e.g. pinning a single chunk_size for the decode-only WER pass).
    val_dataset_overrides = cfg.data.get("val_dataset_overrides", None)
    if val_dataset_overrides is not None:
        val_dataset_cfg = deepcopy(dataset_cfg)
        if not isinstance(val_dataset_cfg, DictConfig):
            val_dataset_cfg = OmegaConf.create(val_dataset_cfg)
        with open_dict(val_dataset_cfg):
            val_dataset_cfg.update(val_dataset_overrides)
    else:
        val_dataset_cfg = None

    with trainer.init_module():
        # TWO-STREAM opt-in. Same data path and same lattice; the difference is
        # that text and audio meet only in the LLM's final layer(s), so the band
        # selects lattice cells instead of adding packed segments.
        # JOINT CHAT+SCRIPT opt-in. A `model.chat` block mounts a CHAT transducer
        # head on the SAME encoder; both losses are summed on every step and the
        # per-batch chunk draw drives the latency of both.
        if cfg.model.get("chat", None) is not None:
            _cls = JointChatScriptModel
        # JOINT CTC+SCRIPT opt-in. A `model.ctc` block mounts a linear CTC head over a
        # small SentencePiece vocabulary on the SAME (stacked) encoder frames; no
        # alignments are involved.
        elif cfg.model.get("ctc", None) is not None:
            _cls = JointCTCScriptModel
        # TWO-STREAM by cross-attention: a frozen text LLM plus gated cross-attention onto the audio encoder.
        elif cfg.model.get("xattn", None) is not None:
            _cls = XAttnSTTModel
        elif bool(cfg.model.get("two_stream", False)):
            _cls = TwoStreamSTTModel
        else:
            _cls = ScriptSTTModel
        logging.info("Instantiating %s", _cls.__name__)
        model = _cls(
            OmegaConf.to_container(cfg.model, resolve=True),
            data_cfg=dataset_cfg,
            val_data_cfg=val_dataset_cfg,
            dataset_cls=ScriptSTTDataset,
        )

    if bool(cfg.model.get("dual_vocab", False)):
        _all = [int(c) for c in cfg.model.chunk_size]
        _small = [int(c) for c in (cfg.model.get("small_vocab_chunks", None) or [])]
        _large = [c for c in _all if c not in set(_small)]
        # The model already built and validated both bundles; take the tokenizers
        # from it rather than rebuilding, so the dataset cannot tokenize with a
        # vocabulary the model does not have a table for.
        _tok_small = model._vocab_bundles["asr"].tokenizer
        _tok_large = model._vocab_bundles["llm"].tokenizer
        logging.info("dual-vocab data: chunks %s -> small vocab, %s -> large vocab", _small, _large)
        dataset = DualVocabScriptSTTDataset(
            ScriptSTTDataset(cfg=split_dataset_cfg(dataset_cfg, _small, _all), tokenizer=_tok_small),
            ScriptSTTDataset(cfg=split_dataset_cfg(dataset_cfg, _large, _all), tokenizer=_tok_large),
            seed=int(dataset_cfg.get("chunk_size_seed", 1234) or 1234),
        )
    else:
        dataset = ScriptSTTDataset(cfg=dataset_cfg, tokenizer=model.tokenizer)
    val_dataset = (
        ScriptSTTDataset(cfg=val_dataset_cfg, tokenizer=_val_tokenizer(cfg, model, val_dataset_cfg))
        if val_dataset_cfg is not None
        else None
    )
    datamodule = DataModule(cfg.data, tokenizer=model.tokenizer, dataset=dataset, val_dataset=val_dataset)

    chat_nemo = cfg.get("init_chat_from_nemo", None)
    if chat_nemo:
        _init_from_chat_nemo(model, str(chat_nemo))

    init_ckpt = cfg.get("init_from_ckpt", None)
    if init_ckpt:
        _init_from_ckpt(model, str(init_ckpt), cfg.get("init_from_ckpt_prefixes", None))

    trainer.fit(model, datamodule)


if __name__ == "__main__":
    train()
