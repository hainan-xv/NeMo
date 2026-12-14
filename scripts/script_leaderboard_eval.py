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
"""Open-ASR-Leaderboard evaluation for the SCRIPT streaming SpeechLM.

Reads a PRE-STAGED on-disk dataset cache (see ``scripts/stage_leaderboard_cache.py``)
rather than downloading anything: compute nodes run with ``HF_HUB_OFFLINE=1``, and
eight processes racing to populate an HF cache is both slow and unsafe.

Two modes:

* **decode** (default) --- decode one shard of the pooled utterance list and append
  ``{"key", "reference", "hypothesis"}`` records to a per-shard JSONL. Every
  dataset is pooled and globally shuffled with a shared seed before being split
  ``pos % num_shards``, so each GPU gets a length-balanced mix rather than whole
  datasets; within a shard, utterances are sorted by duration so batches are
  homogeneous. Run one process per GPU.
* **aggregate** (``--aggregate``) --- reduce every shard JSONL under
  ``--output_dir`` into per-dataset WER plus an unweighted macro average. Needs no
  GPU and no model.

Scoring uses the vendored Open-ASR-Leaderboard normalizer and ``kaldialign``'s
compound-aware error rate (``scripts/leaderboard_wer.py``), so numbers are
comparable with the public leaderboard.

Usage (decode one shard):

    python scripts/script_leaderboard_eval.py \\
        --ckpt_path /path/to/model.ckpt --cache_dir /path/to/leaderboard_cache \\
        --num_shards 8 --shard_index 0 --device 0 --output_dir /path/to/shards

Usage (reduce):

    python scripts/script_leaderboard_eval.py --aggregate --output_dir /path/to/shards
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from typing import List

import torch
from tqdm import tqdm

# leaderboard_common sits next to this file; sys.path[0] is the script's own
# directory, so a plain import works when run as a script. Sharing these with
# nemotron_leaderboard_eval.py is what makes the two systems' numbers comparable.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leaderboard_common import (  # noqa: E402
    DEFAULT_DATASETS,
    _log,
    aggregate_results,
    build_global_items,
    load_audio_batch,
    select_shard,
)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def _hubify(path: str) -> str:
    """Map a local ``.../huggingface/<org>/<name>`` path to its hub id.

    Checkpoints record the absolute paths of the machine that trained them; on a
    different filesystem those do not exist, but the hub id usually resolves from
    the local HF cache.
    """
    parts = path.rstrip("/").split("/")
    if "huggingface" in parts:
        i = parts.index("huggingface")
        if len(parts) >= i + 3:
            return "/".join(parts[i + 1 : i + 3])
    return path


def load_model(
    ckpt_path: str,
    model_class_path: str,
    device: torch.device,
    dtype: torch.dtype,
    prompt_control: bool = False,
    pretrained_llm: str = "",
    pretrained_asr: str = "",
    cfg_overrides: "list[str] | None" = None,
):
    """Rebuild the model from a Lightning checkpoint's own hyper-parameters.

    Deliberately not ``load_from_checkpoint``: we want to override a few config
    entries (skip re-downloading base LLM weights that the checkpoint already
    carries, repair stale absolute paths) before instantiating.
    """
    from nemo.utils.model_utils import import_class_by_path

    _log(f"==> Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["hyper_parameters"]["cfg"]
    state_dict = ckpt["state_dict"]

    # The checkpoint holds the adapted LLM weights, so skip loading base weights.
    cfg["load_llm_weights"] = False

    # Prompt control is NOT recorded in these checkpoints -- granary2_script_promptctl's
    # saved hyper_parameters carry 23 keys and none of them is prompt_control. Without
    # this, core_cfg.prompt_control defaults to False, generate() skips
    # render_control_prompt entirely, and the model decodes on a BARE instruction it
    # never saw in training. The --capitalization/--punctuation/--num_delay_frames flags
    # are accepted and then quietly discarded, so the run looks healthy and the WER is
    # simply understated. Opt in explicitly instead.
    if prompt_control:
        cfg["prompt_control"] = True
        _log("    prompt_control=True (controls will be rendered into the instruction)")
    for key, override in (("pretrained_llm", pretrained_llm), ("pretrained_asr", pretrained_asr)):
        if override:
            # An explicit local path beats _hubify. The hub id only resolves if the HF
            # cache already holds the model; compute nodes here have no internet, so a
            # checkpoint recording a path from ANOTHER filesystem (e.g. llmservice) dies
            # with "couldn't connect to huggingface.co" rather than anything informative.
            _log(f"    {key}: {cfg.get(key, '')} -> {override}  (explicit override)")
            cfg[key] = override
            continue
        p = cfg.get(key, "")
        if p and not os.path.exists(p):
            new = _hubify(p)
            if new != p:
                _log(f"    {key}: {p} -> {new}")
                cfg[key] = new

    # Older checkpoints may omit lora.target_modules; recover it from the weights.
    if "lora" in cfg and cfg["lora"] and "target_modules" not in cfg["lora"]:
        mods = sorted({k.split(".")[-4] for k in state_dict if ".lora_A." in k})
        cfg["lora"]["target_modules"] = mods or "all-linear"
        _log(f"    recovered lora.target_modules: {cfg['lora']['target_modules']}")

    # Generic KEY=VALUE config injection, applied LAST so it beats every repair above.
    #
    # Needed for settings that live on modules rather than in the state_dict --
    # notably encoder_feature_norm / encoder_xscaling for a CHAT-seeded joint model.
    # A checkpoint written before those keys existed carries weights that depend on
    # them, and rebuilding without them is silent, not an error.
    for item in cfg_overrides or []:
        if "=" not in item:
            raise ValueError(f"--cfg_override expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        if v.lower() in ("true", "false"):
            parsed = v.lower() == "true"
        elif v.lower() in ("none", "null"):
            parsed = None
        else:
            try:
                parsed = int(v)
            except ValueError:
                try:
                    parsed = float(v)
                except ValueError:
                    parsed = v
        _log(f"    cfg override: {k} = {parsed!r}  (was {cfg.get(k, '<unset>')!r})")
        cfg[k] = parsed

    cls = import_class_by_path(model_class_path)
    model = cls(cfg=cfg)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        _log(f"    [warn] {len(missing)} missing keys (first 5): {list(missing)[:5]}")
    if unexpected:
        _log(f"    [warn] {len(unexpected)} unexpected keys (first 5): {list(unexpected)[:5]}")
    return model.eval().to(dtype).to(device)


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


def _generate(
    model,
    audios,
    audio_lens,
    gen_kwargs,
    min_batch_size: int,
    chat_model=None,
    fusion_lam: float = 0.5,
    fusion_skip: float = float("inf"),
):
    """Decode one batch, halving on CUDA OOM down to ``min_batch_size``.

    When ``chat_model`` is given, each batch is also encoded by the CHAT
    transducer and the two models are fused inside SCRIPT's decode loop
    (chunk-synchronous joint decoding). The scorer is built HERE rather than
    passed in because it holds that batch's encoder output -- and because the
    OOM path below re-enters with sub-batches, which must each get a scorer
    matching their own audio. A scorer built once outside would index the parent
    batch's rows and silently score the wrong utterance.
    """
    n = int(audios.shape[0])
    if chat_model is not None:
        from nemo.collections.speechlm2.parts.chat_fusion import ChatFusionScorer

        with torch.inference_mode():
            proc, proc_len = chat_model.preprocessor(input_signal=audios, length=audio_lens)
            enc, enc_len = chat_model.encoder(audio_signal=proc, length=proc_len)
        gen_kwargs = {
            **gen_kwargs,
            "chat_fusion": ChatFusionScorer(chat_model, enc.transpose(1, 2), enc_len),
            "fusion_lam": fusion_lam,
            "fusion_skip_threshold": fusion_skip,
        }
    try:
        with torch.inference_mode():
            return model.generate(audios=audios, audio_lens=audio_lens, **gen_kwargs)
    except torch.cuda.OutOfMemoryError:
        if n <= min_batch_size:
            raise
    # Retry OUTSIDE the except block, so the failed batch's traceback -- and the
    # tensors it still references -- are released before we allocate again.
    torch.cuda.empty_cache()
    gen_kwargs = {k: v for k, v in gen_kwargs.items() if k not in ("chat_fusion", "fusion_lam", "fusion_skip_threshold")}
    half = max(min_batch_size, n // 2)
    _log(f"    [oom] retrying {n} utts as sub-batches of {half}")
    # generate() returns a plain list of texts, or (texts, per_chunk) when
    # return_chunk_ids is set. Accumulate whichever shape came back -- extending
    # a list of strings with a tuple would silently produce garbage.
    out: List = []
    out_chunks: List = []
    tupled = bool(gen_kwargs.get("return_chunk_ids"))
    for i in range(0, n, half):
        sl = slice(i, min(i + half, n))
        sub_lens = audio_lens[sl]
        # Trim to the sub-batch's own longest clip; keeping the parent batch's
        # padding width would defeat the point of splitting.
        sub_audios = audios[sl, : int(sub_lens.max().item())]
        res = _generate(model, sub_audios, sub_lens, gen_kwargs, min_batch_size, chat_model, fusion_lam, fusion_skip)
        if tupled:
            texts, chunks = res
            out.extend(texts)
            out_chunks.extend(chunks)
        else:
            out.extend(res)
    return (out, out_chunks) if tupled else out


def build_gen_kwargs(args) -> dict:
    from transformers import GenerationConfig

    kwargs = dict(
        system_prompt=args.system_prompt,
        max_new_tokens=args.max_new_tokens,
        generation_config=GenerationConfig(do_sample=False),
        chunk_size_override=(args.chunk_size if args.chunk_size and args.chunk_size > 0 else None),
        force_word_start=args.force_word_start,
    )
    if args.max_history_tokens > 0:
        kwargs["max_history_tokens"] = args.max_history_tokens
    if args.rolling_history_tokens:
        kwargs["rolling_history_tokens"] = args.rolling_history_tokens
    if args.emit_chunk_ids:
        kwargs["return_chunk_ids"] = True
    if args.emission_penalty_lambda:
        kwargs["emission_penalty_lambda"] = args.emission_penalty_lambda
    if args.emission_penalty:
        kwargs["emission_penalty"] = args.emission_penalty
    # Prompt-control knobs are forwarded ONLY when explicitly requested. A
    # non-prompt-controlled model raises on them, which is what we want: it means
    # "this checkpoint cannot honour that request" rather than silently ignoring it.
    if args.state_machine:
        kwargs["use_state_machine_inference"] = True
    if args.streaming_encode:
        kwargs["streaming_encode"] = True
    if args.num_delay_frames is not None:
        kwargs["num_delay_frames"] = args.num_delay_frames
    if args.capitalization is not None:
        kwargs["capitalization"] = args.capitalization
    if args.punctuation is not None:
        kwargs["punctuation"] = args.punctuation
    return kwargs


def evaluate_shard(model, args, device) -> None:
    items = build_global_items(args)
    shard = select_shard(items, args.num_shards, args.shard_index, args.shuffle_seed)
    suffix = ""
    if args.subshard_count > 1:
        # Strided so each slice keeps the duration-sorted mix; contiguous slices
        # would hand one GPU all the long clips.
        shard = shard[args.subshard_index :: args.subshard_count]
        suffix = f"_sub{args.subshard_index}of{args.subshard_count}"
    _log(f"==> shard {args.shard_index}/{args.num_shards}{suffix}: " f"{len(shard)} of {len(items)} pooled utts")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"shard{args.shard_index}_of{args.num_shards}{suffix}.generations.jsonl")
    gen_kwargs = build_gen_kwargs(args)

    done = defaultdict(int)
    total = defaultdict(int)
    for it in shard:
        total[it["key"]] += 1

    t0 = time.time()
    with open(out_path, "w") as fout:
        bar = tqdm(
            range(0, len(shard), args.batch_size), mininterval=args.progress_interval, desc=f"shard{args.shard_index}"
        )
        for i in bar:
            batch = shard[i : i + args.batch_size]
            paths = [b["path"] for b in batch]
            try:
                audios, audio_lens = load_audio_batch(paths, args.pad_extra_seconds)
                out = _generate(
                    model,
                    audios.to(device),
                    audio_lens.to(device),
                    gen_kwargs,
                    args.min_batch_size,
                    getattr(args, "_chat_model", None),
                    float(getattr(args, "fusion_lam", 0.5)),
                    float(getattr(args, "fusion_skip_threshold", float("inf"))),
                )
                # generate() returns (texts, per_chunk) under --emit_chunk_ids and
                # a bare list otherwise. Unpack explicitly: zipping the tuple
                # itself writes the whole batch's texts as ONE record.
                hyps, chunks = out if args.emit_chunk_ids else (out, [None] * len(batch))
            except Exception as e:  # a bad batch must not kill the whole shard
                _log(f"    [WARN] batch at {i} failed ({type(e).__name__}: {e}); emitting empty hypotheses")
                hyps = [""] * len(batch)
                chunks = [None] * len(batch)
            for b, hyp, ch in zip(batch, hyps, chunks):
                rec = {"key": b["key"], "reference": b["ref"], "hypothesis": hyp}
                if ch is not None:
                    rec["chunks"] = ch  # [[chunk_index, text], ...]
                fout.write(json.dumps(rec) + "\n")
                done[b["key"]] += 1
            fout.flush()
            bar.set_postfix_str(" ".join(f"{k.split('/')[0]}:{done[k]}/{total[k]}" for k in sorted(total)))

    _log(f"==> shard {args.shard_index} wrote {out_path} in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument("--ckpt_path", type=str, default=None, help="Lightning .ckpt to evaluate")
    p.add_argument(
        "--cfg_override",
        action="append",
        default=[],
        help="KEY=VALUE applied to the checkpoint's model cfg before instantiation (repeatable).",
    )
    p.add_argument(
        "--model_class",
        type=str,
        default="nemo.collections.speechlm2.models.script_model.ScriptSTTModel",
        help="dotted path of the model class",
    )
    p.add_argument("--cache_dir", type=str, default=None, help="pre-staged leaderboard cache root")
    p.add_argument("--datasets", type=str, default=",".join(DEFAULT_DATASETS), help="comma-separated name:split list")
    p.add_argument("--output_dir", type=str, default=None, help="where shard JSONLs are written/read")

    p.add_argument("--device", type=int, default=0, help="GPU index (each shard sees one GPU as cuda:0)")
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")

    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_index", type=int, default=0)
    # Recovery: re-decode ONE shard split across several GPUs. Used when a GPU
    # dies mid-run -- its shard is redistributed over the survivors rather than
    # the whole eval being thrown away (or, worse, scored with empty hypotheses).
    p.add_argument("--subshard_count", type=int, default=1, help="split the selected shard this many ways")
    p.add_argument("--subshard_index", type=int, default=0, help="which slice of the split to decode")
    p.add_argument(
        "--shuffle_seed",
        type=int,
        default=1234,
        help="must be identical across shards or the union is not the full set",
    )

    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--min_batch_size", type=int, default=1, help="floor for OOM batch halving")
    p.add_argument("--max_eval_samples", type=int, default=0, help="cap per dataset; 0 = all")

    # Decode knobs. These mirror ScriptSTTModel.generate.
    p.add_argument(
        "--system_prompt",
        type=str,
        default="Transcribe the audio into text.",
        help="MUST match the model's training instruction; drift is out-of-distribution",
    )
    p.add_argument("--max_new_tokens", type=int, default=64, help="per-chunk decode cap")
    p.add_argument(
        "--chunk_size", type=int, default=None, help="decode chunk size in encoder frames; omit for the model default"
    )
    p.add_argument(
        "--max_history_tokens", type=int, default=0, help="cap conditioning history; 0 = model config default"
    )
    p.add_argument(
        "--rolling_history_tokens", type=int, default=0, help="cap transcript context at every token; 0 = off"
    )
    p.add_argument(
        "--emission_penalty_lambda",
        type=float,
        default=0.0,
        help=(
            "position-dependent word-insertion penalty, linear form: the k-th word of a chunk "
            "(0-based) gets a logit bonus of k*lambda on <eot>. 0 = off. This is the knob to use"
        ),
    )
    p.add_argument(
        "--emission_penalty",
        type=float,
        nargs="+",
        default=None,
        help=(
            "position-dependent word-insertion penalty: logit bonus added to <eot> before the "
            "1st, 2nd, ... word of each chunk (last value repeats). e.g. '0 0.5 1.0'. "
            "Inference-only; omit for unchanged behaviour"
        ),
    )
    p.add_argument(
        "--emit_chunk_ids",
        action="store_true",
        help="also record which chunk emitted each word (adds a 'chunks' field) for locating errors within a chunk",
    )
    p.add_argument(
        "--force_word_start",
        dest="force_word_start",
        action="store_true",
        default=True,
        help="insert a word-start token when a chunk's first token is a continuation (default on)",
    )
    p.add_argument("--no_force_word_start", dest="force_word_start", action="store_false")
    p.add_argument(
        "--pad_extra_seconds",
        type=float,
        default=0.5,
        help="trailing silence appended per clip; match training's pad_extra_duration",
    )

    # Prompt-controlled models only. Left as None so they are not forwarded at
    # all unless asked for -- a model trained without prompt control rejects them.
    # FSM decode. Separable so a difference can be attributed to one or the other.
    p.add_argument(
        "--state_machine",
        action="store_true",
        default=False,
        help="decode via the per-stream state machine (one frame/token per step) instead of bulk prefill",
    )
    p.add_argument(
        "--streaming_encode",
        action="store_true",
        default=False,
        help="encode with the CACHE-AWARE streaming encoder chunk by chunk instead of one offline pass. "
        "On the interleaved model this distinction was worth 12 WER points, so it is the prime suspect.",
    )
    p.add_argument(
        "--num_delay_frames", type=int, default=None, help="[prompt-controlled] emission delay to request, in frames"
    )
    p.add_argument(
        "--capitalization",
        dest="capitalization",
        action="store_true",
        default=None,
        help="[prompt-controlled] ask for capitalized output",
    )
    p.add_argument("--no_capitalization", dest="capitalization", action="store_false")
    p.add_argument(
        "--punctuation",
        dest="punctuation",
        action="store_true",
        default=None,
        help="[prompt-controlled] ask for punctuated output",
    )
    p.add_argument("--no_punctuation", dest="punctuation", action="store_false")
    p.add_argument("--pretrained_llm", type=str, default="", help="override the checkpoint's LLM path")
    p.add_argument("--pretrained_asr", type=str, default="", help="override the checkpoint's ASR path")
    p.add_argument(
        "--prompt_control",
        action="store_true",
        help="force cfg.prompt_control=True before building the model. Required for "
        "prompt-controlled checkpoints: they do not record the flag, so the control "
        "options would otherwise be accepted and ignored.",
    )

    p.add_argument(
        "--chat_nemo",
        type=str,
        default="",
        help="CHAT .nemo to fuse with (chunk-synchronous joint decoding). Empty = SCRIPT alone.",
    )
    p.add_argument("--fusion_lam", type=float, default=0.5, help="weight on CHAT; 0 = SCRIPT alone, 1 = CHAT alone")
    p.add_argument(
        "--fusion_skip_threshold",
        type=float,
        default=float("inf"),
        help="ON-DEMAND fusion: decode each chunk with CHAT alone first and invoke SCRIPT only for "
        "streams whose weakest step fell below this CHAT margin (nats). inf = always fuse. Saves real "
        "compute: a skipped chunk never builds a SCRIPT prompt.",
    )
    p.add_argument("--aggregate", action="store_true", help="reduce shard JSONLs; no GPU or model needed")
    p.add_argument("--progress_interval", type=float, default=5.0, help="tqdm mininterval (log-friendly)")
    p.add_argument("--verbose", action="store_true", help="print sample normalized ref/hyp pairs")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if args.aggregate:
        if not args.output_dir:
            _log("ERROR: --aggregate requires --output_dir")
            return 1
        return aggregate_results(args)

    for required in ("ckpt_path", "cache_dir", "output_dir"):
        if not getattr(args, required):
            _log(f"ERROR: --{required} is required for decoding")
            return 1
    if not (0 <= args.shard_index < args.num_shards):
        _log(f"ERROR: --shard_index {args.shard_index} out of range for --num_shards {args.num_shards}")
        return 1

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.device}")
    else:
        _log("WARNING: CUDA unavailable; falling back to CPU (this will be very slow)")
        device = torch.device("cpu")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    # Refuse to silently ignore control flags on a model that will not use them.
    _asked_controls = [
        n
        for n, v in (
            ("--num_delay_frames", args.num_delay_frames),
            ("--capitalization/--no_capitalization", args.capitalization),
            ("--punctuation/--no_punctuation", args.punctuation),
        )
        if v is not None
    ]
    if _asked_controls and not args.prompt_control:
        raise SystemExit(
            "Control flags given (" + ", ".join(_asked_controls) + ") but --prompt_control is not set.\n"
            "generate() only renders them when core_cfg.prompt_control is true, and these checkpoints\n"
            "do not record it -- they would be accepted and discarded, understating the model."
        )
    model = load_model(
        args.ckpt_path,
        args.model_class,
        device,
        dtype,
        prompt_control=args.prompt_control,
        pretrained_llm=args.pretrained_llm,
        pretrained_asr=args.pretrained_asr,
        cfg_overrides=args.cfg_override,
    )
    args._chat_model = None
    if getattr(args, "chat_nemo", ""):
        from omegaconf import open_dict

        from nemo.collections.asr.models.chat_bpe_models import EncDecCHATBPEModel

        _log(f"==> joint decoding with CHAT {args.chat_nemo} (lam={args.fusion_lam})")
        ccfg = EncDecCHATBPEModel.restore_from(restore_path=args.chat_nemo, return_config=True)
        _tok = str(ccfg.tokenizer.get("dir", "") or "")
        # Hubify ONLY when the recorded path is gone. On the cluster that trained
        # the model the lustre path is REAL and resolvable; rewriting it to a hub
        # id there breaks it, because the container runs with HF_HUB_OFFLINE and
        # has no hub cache -- which is exactly how both fusion runs of job
        # 18751303 died ("couldn't connect to huggingface.co"). Locally the path
        # is absent and the hub id is what works. So the test is existence, not
        # the machine.
        if _tok and not os.path.isdir(_tok):
            with open_dict(ccfg):
                ccfg.tokenizer.dir = _hubify(_tok)
            _log(f"    tokenizer {_tok} is absent here -> {ccfg.tokenizer.dir}")
        cm = EncDecCHATBPEModel.restore_from(
            restore_path=args.chat_nemo, map_location=device, override_config_path=ccfg
        )
        args._chat_model = cm.eval().to(device)
    _log(f"==> system_prompt: {args.system_prompt!r}")
    _log(
        f"==> chunk_size={args.chunk_size} force_word_start={args.force_word_start} "
        f"pad_extra_seconds={args.pad_extra_seconds}"
    )
    evaluate_shard(model, args, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
