#!/bin/bash
# Account deliberately nemotron_speech_asr, NOT nemotron_speechprod_asr.
# Both are available to this user on OCI with the same QOS list, but fairshare
# differs sharply because prod carries the usage: 0 raw usage / 0.893 fairshare
# here versus 26.4M / 0.731 on prod (measured 2026-12-10). Priority is dominated
# by the fairshare component (73,073 of 123,073), so this is worth ~+16k
# priority, ~13%. EXP_NAME is unchanged, so the run still resumes from its
# existing checkpoints rather than starting over.
#SBATCH -A nemotron_speech_asr
#SBATCH -J nemotron_speech_asr:qwen4b-stream-mc-chat
# DFW's default GPU partition. Unlike OCI there is ONE pool of 1850 nodes rather
# than batch_block1/3/4, so no comma-list is needed.
# oci-iad-slurm-1 (the 2026-12 migration target) has a single `batch`
# partition -- the old draco-oci-iad block names do not exist here.
#SBATCH -p batch
#SBATCH -N 4
#SBATCH --gpus-per-node=8
#SBATCH -t 04:00:00
#SBATCH --time-min 04:00:00
#SBATCH --exclusive
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --mail-type=FAIL
#SBATCH --ntasks-per-node=8
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#
# ---------------------------------------------------------------------------
# Qwen3-4B instead of Qwen3-1.7B. fullenc, precomputed alignments, delay 0 --
# otherwise matched to oci_fullenc_d3_precomp so the LLM size is the variable.
#
# SIZING, and why the batch is cut ~3x:
#   strategy is DDPStrategy with precision bf16-true, so NOTHING is sharded --
#   every GPU holds a full copy of weights + grads + AdamW moments. Params go
#   2.3B -> 4.6B (4B LLM + 0.6B encoder), so that fixed cost roughly doubles
#   (~28GB -> ~55GB of an 80GB card) and the activation budget drops from ~50GB
#   to ~25GB. Activations per token also grow with hidden size (2048 -> 2560).
#   [38,29,...] would OOM. Starting at /3 and raising later beats losing three
#   launches to OOM the way the chunk-band sizing did.
#
#   Qwen3-4B: hidden 2560, 36 layers, vocab 151936 (vocab UNCHANGED, so
#   logit_chunk=1024 still caps the (B,L,151936) logits the same way).
#
# IF THIS OOMs: the next lever is FSDP rather than a smaller batch -- at 4.6B
# with DDP the fixed cost alone is most of the card, and shrinking the batch
# further just buys batch-of-1 inefficiency.
#
# NOT step-comparable to the 1.7B arms: different batch size means different
# samples/step. Compare on samples consumed.
# ---------------------------------------------------------------------------
#
# ---------------------------------------------------------------------------
# BACK TO 4 NODES. The 8-node variants were measured, not assumed, and they do
# not pay for themselves.
#
# Startup-free steady-state (two snapshots 25 min apart), samples/h vs 4 nodes:
#   bandlater 1.69x | d3_precomp 1.26x | lora_all 1.11x | stream_scratch 0.79x
# Aggregate across all four arms: 1.18x throughput for 2x the hardware. One arm
# was slower than at 4 nodes.
#
# Why: AIStore aggregate BANDWIDTH is the ceiling, not per-node connection
# concurrency. Zero retries at 8 nodes proved only that AIStore was not
# REFUSING connections -- it was still not delivering bytes any faster. The
# arms compete with each other for the same endpoint, so adding nodes splits
# the same pie.
#
# Keeping global batch at the 4-node value also restores comparability with the
# DFW arms, since bucket_batch_size is PER RANK.
# ---------------------------------------------------------------------------
#
# ---------------------------------------------------------------------------
# FRESH d3 fullenc on PRECOMPUTED alignments -- the matched control for
# fullenc_d0_precomp (5.12 @18k).
#
# Why it is needed: the d0-vs-d3 claim currently rests on 5.55 @14k / 5.85 @22k
# from cmp_script_fullenc, whose early checkpoints have since ROTATED OUT
# (earliest retained is now step 50000), so that comparison cannot be repaired
# from what exists. This arm regenerates the d3 line from scratch.
#
# NOTE: an OCI step is ~1.5x a DFW step in samples, so compare against the DFW
# d0 arm on samples/hours consumed, not step counts.
# ---------------------------------------------------------------------------
#
# ---------------------------------------------------------------------------
# PRECOMPUTED-ALIGNMENT band fullenc on OCI IAD.
#
# CHAT/distilled alignments help STREAMING, but for a full-context encoder with
# CHUNKED text the step-matched evidence runs the other way: at step=14000,
# single checkpoint, chunk14_d3_c1_p1_single, precomputed scored 5.55 against
# 5.77 for distilled.
#
# No ALIGNMENT_OVERLAY_ROOT here, and that is the whole change. The OCI data
# config already names the ORIGINAL tn_raw/qwen_aligned manifests; the overlay
# was what swapped their timings for the distilled ones at read time. Dropping
# it therefore trains on the forced-aligner alignments with no other difference.
#
# Delay is back to 3: the d0 ablation came back neutral-to-negative (7.17 vs
# 7.09 at an exact step match), and d3 keeps this comparable to the 5.07 line.
# ---------------------------------------------------------------------------
#
# ---------------------------------------------------------------------------
# NO-DELAY ablation of oci_fullenc_band. ONE variable: the emission delay.
#
# Why: this arm runs att_context_size=null, so the parakeet donor keeps its
# non-causal [-1,-1] window and ALL right context is visible at every chunk.
# The emission delay exists to buy right-context audio before committing a word
# (see script_messages.py) -- with a full-context encoder there is none left to
# buy, so delay only shifts words into a later chunk for no gain. Drawing it per
# example from [1,2,3,4] was strictly worse: the same utterance got four
# different word->chunk segmentations, selected by a prompt token with no
# acoustic correlate.
#
# band_words=1 already absorbs ~+-1 word of boundary ambiguity, which is likely
# why the delay never showed up as an outright training failure.
#
# val_num_delay_frames is forced to 0 too. The config default is 3, and prompt
# control IS on in cmp_script_distil_band, so leaving it would validate against
# a delay this arm never trains on. (The "prompt_control is off in both" comment
# further up is inherited from a different recipe and does not apply here.)
# ---------------------------------------------------------------------------
# Known-bad node, excluded by the reference DFW recipe.
# pool0-01815 carries an old NVIDIA driver (12020) and fails torch's CUDA init
# outright; it killed job 18686485 in 103s. pool0-00407 is the reference recipe's
# known-bad node.


# ============================================================================
# FULL-CORPUS ALIGNMENT EXPERIMENT -- CONTROL ARM.    (header added for this run;
# the inherited recipe notes follow below and still describe the model.)
#
# Does distilling word->chunk alignments from the CHAT model's RNN-T posteriors
# beat the shipped forced-aligner timestamps, at full scale?
#
#   ctl    : granary_v2_en_full_d0.5_b0.5_dfw_qwen_aligned.yaml   (as shipped)
#   distil : granary_v2_en_full_DISTILLED.yaml                    (CHAT-derived)
#
# The two launchers differ in EXACTLY three lines: job name, EXP_NAME and
# TRAIN_INPUT_CFG. Same seed (42), max_steps, warmup, LR schedule, chunk size,
# bucketing and batch sizes -- alignments are the only variable. Audio is
# shared: only manifest_filepath differs, tarred_audio_filepaths is identical.
#
# The manifests are byte-identical apart from word end_time: 101,661,440 of
# 106,280,671 records rewritten (95.65%), moving 18.42% of words to a different
# chunk. Records where the tokeniser and the aligner disagree on word count are
# deliberately left untouched -- pairing them positionally would misalign every
# word in the utterance.
#
# WHY FULL SCALE. The 2,302h version gave 6.51 vs 6.74 (step-matched, chunk 14),
# but both arms overfit hard past ~8k steps: val_wer bottomed at 6-8k and climbed
# to 0.19 by 68k, and the leaderboard tracked it (within-run r=+0.987). At
# 346,580h overfitting does not bind, so this run can actually settle it.
#
# CHUNK_SIZES=[14], NOT the [1,2,7,14,28,42] of cmp_script/cmp_script_band.
# Deliberate: the alignments were distilled AT CHUNK 14 (delay 3), and for every
# word where the model disagreed with the aligner the new timestamp is the centre
# of a chunk-14 bin. Training multi-chunk would apply chunk-14-derived timestamps
# at five other chunk sizes, where word->chunk assignment falls differently, which
# would dilute the treatment. Both arms share this setting, so ctl-vs-distil stays
# valid; it does mean these numbers are NOT directly comparable to the multi-chunk
# board entries (cmp_script 5.83, cmp_script_band 5.60).
#
# Everything else matches the prior full-data SCRIPT runs: max_steps 500000,
# warmup 10000, lr 1e-4, max_duration 20, val_check_interval 2000, seed 42.
#
# ONE SEED each. The subset result rested on a single seed and was ~2% relative;
# a seed replicate is what would separate the alignment effect from seed noise.
# ============================================================================

# ============================================================================
# SCRIPT / TWO-STREAM HYBRID -- FULL-DEPTH FUSION. band_words=0, 4 nodes.
#
# From SCRIPT: audio and text meet at layer 0, so they interact through all 28
# layers rather than only the last one. joint_layers=28 makes the joint the whole
# stack, and the text stream's input to it is then just the embeddings -- no
# separate LLM pass (running one would compute 28 layers and discard all of them).
#
# From two-stream: text appears ONCE in the tensor. The band's candidates live in
# the mask and in position_ids, which are assigned independently of tensor order
# (audio_position_mode=left: audio in a fixed slot, text shifted right by w).
#
# THE INVARIANT THIS RESTS ON: text never attends to audio. Verified structurally
# -- mask[text_queries, audio_keys].sum() == 0. Audio-dependent text would
# invalidate the text KV cache on every new frame and force a full prefix
# recompute per chunk at decode time; keeping text audio-free is what makes the
# cache reusable. It also means one text copy is trivially correct rather than an
# approximation.
#
# Consequence, stated plainly: text is a pure LM prior with no acoustic
# conditioning. All audio->text influence happens at the audio blocks' read-out.
# That is the price of the cache property, not an oversight.
#
# extra_joint_layer=false: a dedicated layer would REPLACE the whole-stack joint.
# joint_text_context=full: audio sees the whole prefix, the SCRIPT-like choice.
# MULTI-LOOKAHEAD BANDED SCRIPT: chunk_size [14,7,2] with per-chunk bands [1,1,3]
# (per side). delay 3, lr 1e-4, Qwen3-1.7B, validates at chunk 14.
#
# Why the band must vary with the chunk: chunk 2 cuts the transcript ~7x more often
# than chunk 14, so the aligner's boundary constrains far less and the band has to be
# wider to cover plausible word-to-chunk assignments. A single scalar either starves
# chunk 2 or makes chunk 14 pay packed length for a band it does not need -- and the
# band is exactly what multiplies packed length.
#
# This needed a code change: data.dataset.band_words_by_chunk is a list PARALLEL to
# chunk_size, resolved per batch AFTER the chunk size is sampled. Mis-pairing raises
# rather than silently falling back to the scalar.
#
# Feasible only because of branch grouping: chunk 2 at band 4 is the expensive corner,
# and BRANCH_GROUP_SIZE=32 is the value that got chunk 2 / band 7 training after
# group=128 OOM'd at 78/79 GiB. Band 4 is strictly cheaper than the 7 that value was
# tuned for, so it carries margin.
#
# (inherited) v2 after 19469481 died on a NCCL COLLECTIVE TIMEOUT (not OOM -- grouping worked).
#
#   Rank 2: ALLREDUCE NumelIn=1 ran 600040ms; other ranks last enqueued 190 vs its 146.
#   train_step_timing = 59.10s.
#
# One straggler blew the 600s watchdog. Cause: this file inherited the CHUNK-14
# matched recipe's data settings -- max_duration 40 and batch [4,3,2,...] -- which are
# right there and wrong at chunk 2, where an utterance has 7x more chunks. At 40s /
# chunk 2 that is ~250 chunks x 15 candidates = ~3750 segments, so ~30 sequential
# groups per utterance, and the group count varies with utterance length, so ranks did
# very different amounts of work.
#
# This project's own chunk-2 arm (dfw_granary2_script_chunk2_band2) used max_duration
# 20 and batch [2,1,1,...] and ran at 2.41 s/step. Matched here. TORCH_NCCL_TIMEOUT_SEC
# is already 3600 in this launcher but the watchdog still fired at 600s, so the env var
# is not reaching the process group -- reducing the variance is the reliable fix, not
# raising the limit.
#
# (original) SCRIPT at band_words=7, chunk_size=2 -- the configuration that could not be
# trained before. delay 3, lr 1e-4, otherwise the matched recipe.
#
# WHY IT WAS IMPOSSIBLE, measured: the flat packed layout carries one branch segment
# per (chunk, candidate), so a 20s utterance at chunk 2 / band 7 is 36 790 positions.
# That OOMs at 48 GiB with Qwen3-1.7B AND with Qwen3-0.6B -- shrinking the LLM does
# not help, because the (L x 151936) logits are 48-63% of peak and do not depend on
# hidden size.
#
# WHAT MAKES IT POSSIBLE, and it is EXACT -- same model, same loss:
#   branch_group_size : score segments in groups, checkpointing each. Legitimate
#                       because the mask lets a branch see spine keys below its own
#                       prefix_len and its own segment, never another branch, so
#                       branches are conditionally independent given the spine.
#   logit_chunk       : run the vocab projection on gathered scored positions, in
#                       slices, so (B, L, V) and its float32 copy never exist.
# Verified against the fused path at batch 1 and batch 3 (mixed durations, so rows
# have different spine lengths and segment widths): losses agree to <= 1e-4.
# Measured band 5 / chunk 2 / bs 3: fused OOM, 32 groups 36.90 GiB.
#
# WATCH THE STEP TIME. Grouping trades wall-clock for memory: ~1 extra forward per
# group plus re-running the spine per group. At max_duration 40 and chunk 2 there are
# ~250 chunks x 15 candidates = ~3750 segments, so ~30 groups per utterance. If steps
# are too slow, raise BRANCH_GROUP_SIZE (fewer, larger groups) until memory binds.
#
# (inherited) SCRIPT ARCHITECTURE CONTROL for dfw_twostream_band0_fulldepth_matched_delay3.
#
# Same data, logging, optimiser, schedule and donor checkpoint as that arm. The ONLY
# difference is model.two_stream=false, which makes script_train.py build
# ScriptSTTModel instead of TwoStreamSTTModel (script_train.py:166).
#
# Fixed chunk 14, NOT the multi-lookahead mix: matched_delay3 (chunk 14) reached
# 0.1092 while fullmatch ([2,7,10,14]) reached only 0.1186, so the mix was not
# helping at val_chunk_size=14 and it is one fewer thing to vary.
#
# Carried over verbatim: lr 1e-4, warmup 5000, cosine, 4x8, max_duration 40, 18
# bucket bins, batch [4,3,2,...], num_delay_frames 3, band_words 0, val_chunk 14,
# same init_from_ckpt donor.
#
# Two-stream-only knobs are REMOVED rather than left at defaults: ScriptSTTModelConfig
# has no such fields and to_dataclass would silently drop them with a warning that is
# easy to miss.
#
# This is the architecture comparison the confound-matching exercise was building
# toward -- everything else is identical by construction.
#
# (inherited) LATENCY-MATCHED TOO: num_delay_frames=3, as dfw_granary2_script_baseline uses.
#
# script_messages.py:23 defines the delay as
#     ready_frame = ceil(word.end_time / frame_length) + num_delay_frames
# i.e. every word MAY BE EMITTED 3 encoder frames after its acoustic end. The
# baseline therefore sees 3 extra frames of evidence before committing to each
# word, while our delay=0 arms must emit the moment the word ends. At the same
# nominal val_chunk_size=14 the baseline was running at strictly MORE latency, so
# the 0.0918 vs 0.1251 headline was never latency-matched -- and it was unfair in
# the baseline's favour, the direction that would make us wrongly blame our
# architecture.
#
# One variable from dfw_twostream_band0_fulldepth_matched (delay 0 -> 3).
#
# STILL UNMATCHED after this: train chunk_size. The baseline trains on the mix
# [2,7,10,14] and validates at 14; we train only at 14. That cuts both ways --
# matched train/test favours us, multi-lookahead as augmentation favours them --
# so it is not signed.
#
# STALE (inherited): the claim that prompt_control is off does NOT hold for
# cmp_script_distil_band -- it IS on here, so val_num_delay_frames does engage.
# This arm therefore sets it explicitly to 0 via VAL_DELAY; see the header.
#
# (inherited) DATA-MATCHED TO dfw_granary2_script_baseline. Full-depth hybrid, lr 1e-4.
#
# The last two confounds against the reference are removed here. max_duration,
# bucket_duration_bins and bucket_batch_size are copied VERBATIM from that run's
# exp_config.yaml:
#     max_duration      20 -> 40
#     bucket_batch_size [2,1,...x14]  ->  [4,3,2,2,2,2,2,1,...x18]
#     bucket bins       14 bins       ->  18 bins (out to 39.6s)
# Node count already matched (4 x 8). num_delay_frames stays 0 (a task change,
# not a hyperparameter) -- the one remaining difference.
#
# WHY: the baseline reached our best-ever val_wer (0.1251) at its THIRD validation
# and plateaued at 0.0918. At matched validation count it was 0.0973 vs our 0.1251.
# Its larger batch/duration meant ~2-3x more audio per step, which is the last
# cheap explanation for that gap; this removes it. What remains after this is
# attributable to architecture.
#
# LR 1e-4: best of the full-depth ladder (0.1251, vs 0.1391 at 2e-4 and 0.1550 at
# 5e-5 -- though 5e-5 was still descending when measured at 5 validations).
#
# OOM RISK, stated up front: two-stream memory scales with n_cells*w, and n_cells
# grows with token count, so 40s utterances at batch 4 is a large step up from 20s
# at batch 2. activation checkpointing is on and the model has forward+backward OOM
# guards, so expect skipped batches rather than a crash -- but watch the skip count;
# heavy skipping would silently shrink the effective batch and undo the matching.
#
# (superseded) LR 1e-4: the OTHER half of the full-depth LR pair. Exactly one variable from
# dfw_twostream_band0_fulldepth (2e-4); everything else identical, same donor ckpt.
#
# Why re-check rather than reuse 2e-4: that optimum was measured on the
# single-layer-joint 'lasttok' architecture, whose trainable set differs (it had a
# 50.34M dedicated joint layer; this has extra_joint_layer=false, so LoRA +
# encoder + embeddings). No reason its LR optimum transfers. 1e-4 also matches
# dfw_granary2_script_baseline, so this arm is LR-matched to the reference too.
#
# COST: the joint now runs 28 layers over tu + n_cells*w instead of 1. Local probe
# says it trains (13.26 -> 1.97 over 5 steps, vs 24.7 -> 9.3 for the 1-layer joint)
# but expect step time well above the 0.21s of the last-layer arms.
# TWO-STREAM SCRIPT, band_words=0, 4 nodes. RNN-T-STYLE JOINER.
#
# LR 2e-4: DOUBLE dfw_granary2_script_baseline, 4x this arm's original 5e-5.
# Past the matched-baseline point on purpose, to see whether the joint keeps
# benefiting from a larger step or starts to come apart. The 50.34M fully
# trainable joint layer is the exposed part -- a local probe already spiked
# grad_norm to ~1300 at 5e-5, so divergence here is a live possibility rather
# than a theoretical one. Watch the first few hundred steps.
#
# (superseded note) LR MATCHED TO dfw_granary2_script_baseline: 1e-4, not the 5e-5 this arm's
# ancestor defaulted to. That baseline is the fair reference -- same 4 nodes x 8
# devices, near-identical step time (0.166s vs 0.21s), same warmup_steps=5000,
# same CosineAnnealing/min_lr/max_steps -- so steps are comparable units and the
# 2x LR gap was NOT masked by batch size or parallelism.
#
# Deliberately NOT matched to that baseline, and why:
#   max_duration      20 vs its 40   -- 20 was chosen for two-stream's memory
#                                       profile (n_cells*w audio duplication);
#                                       raising it risks the OOMs we already hit.
#   bucket_batch_size [2,1,...] vs its [4,3,2,...] -- same reason.
#   num_delay_frames  0  vs its 3    -- a task change, not a hyperparameter; the
#                                       two-stream arms are designed at delay 0.
# Those three remain open confounds against that baseline.
#
# Exactly ONE change from dfw_twostream_band0_leftpos: joint_text_context=last.
# The joint attends to a SINGLE text key -- the most recent history token -- instead
# of the whole prefix before the cut. The text stream is causal, so that one vector
# already summarises everything before the cut; this makes the summary the only
# channel rather than letting the joint re-read the prefix token by token. The joint
# becomes f(audio frames, text state), i.e. an RNN-T joiner.
#
# Deliberately one change from leftpos so the pair IS attributable, unlike leftpos
# vs v3 which moved three things at once.
#
# Inherited from leftpos (see that file for the full rationale):
#
# 1. audio_position_mode=left. Audio sits in a FIXED attention slot before all
#    text instead of at base = m + p. Implemented by shifting text right by w, so
#    every index stays >= 0 -- RoPE sees only relative offsets, so this is exactly
#    "audio at -w..-1" without negative position_ids. Cells of one chunk now share
#    identical positions, which is what later allows one block per chunk instead of
#    one per cell (n_cells*w -> T*w + n_cells).
#    Trade-off accepted knowingly: audio->text offsets become negative in relative
#    terms and the most RECENT text token becomes the most distant key.
#
# 2. The within-block mask is now causal. It was anti-causal (a stray .T), so the
#    read-out position saw only ITSELF -- 1 audio frame per chunk instead of w=14,
#    with no indirect path through a single joint layer.
#
# 3. The dedicated joint layer actually takes effect now. In the previous arm
#    (19353886) the config never reached core_cfg -- TwoStreamSTTModelConfig was
#    missing @dataclass AND ScriptSTTModel hardcodes to_dataclass(ScriptSTTModelConfig),
#    so extra_joint_layer silently stayed False and that run was a duplicate of v3.
#    Confirmed by trainable=948096000, byte-identical to the baseline.
#
# These are THREE simultaneous changes; a win is not attributable without follow-ups.
#
# Differs from dfw_twostream_band0.sh in exactly one respect: the joint gets its
# own fully trainable decoder layer (50.34M params, warm-started from the LLM's
# last layer) instead of borrowing that layer while frozen.
#
# Why: with the borrowed layer, ALL audio-text interaction was carried by r=128
# LoRA on q_proj/v_proj of a single frozen layer -- 917,504 trainable params,
# under 0.1% of the 948M trainable total. The dedicated layer is 55x that.
#
# A second, independent gain: the text stream previously read hidden_states[-2],
# so the borrowed layer's output never reached it and the text representation was
# a 27-layer Qwen rather than 28. With a dedicated joint, text uses all 28 layers
# and the joint reads the last layer's PRE-norm residual stream via a hook
# (hidden_states[-1] is post-norm; feeding that in would double-normalise).
#
# Warm start comes from the SAME donor checkpoint as band0_v3, so the two arms
# are comparable from step 0 apart from the joint.
#
# NOTE: these are TWO changes at once (joint capacity and text depth). If this
# arm wins, which one did it is not yet separable.
#
#   sbatch launch/dfw_twostream_band0.sh
#
# Promotion of the 1-node smoke test, which reached ~900 steps with the loss
# falling 46.9 -> 26.5 and no errors. Still band 0 (the lattice degenerates to
# the aligner's single assignment, i.e. exactly the forced loss) and chunk 14,
# so this measures the ARCHITECTURE, not the band and not the small-chunk memory
# problem. Widening the band is the next experiment.
#
# loss_reduction=mean_volume: SUM of per-utterance NLL over SUM of target tokens,
# matching packed SCRIPT and NeMo's RNN-T convention, so every token carries
# equal weight regardless of which utterance it came from.
#
# EXPECTED LOSS AT INIT. Locally, with the fix and a stand-in encoder, the loss
# starts near 2x log(V) (~24 against log V = 11.93) and falls below log(V) within
# a few steps. A start in the hundreds means the read-out is broken again.
#
# NOTE ON THE REPORTED LOSS. The lattice scores tokens AND one <eot> per chunk,
# but mean_volume divides by tokens only. num_emissions is logged alongside
# num_targets so that gap is visible rather than silently inflating the
# per-token figure.
# ============================================================================
set -uo pipefail

mkdir -p slurm_out

CLUSTER=dfw
GPUS_PER_NODE=8
LUSTRE=/lustre/fsw/portfolios/nemotron/users
HEH=/lustre/fsw/portfolios/nemotron/users/heh
MYDIR=/lustre/fsw/portfolios/nemotron/users/hainanx

CONTAINER="${CONTAINER:-/lustre/fsw/portfolios/llmservice/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
CODE_DIR="${CODE_DIR:-${MYDIR}/NeMo_SCRIPT_cc}"
# New wandb project for the DFW era, separate from OCI's SpeechlmScriptCC. It
# also separates the results tree, so a DFW run can never be confused with --
# or resumed from -- an OCI one of the same arm name.
# Fresh project: new results tree AND new wandb project, so this controlled
# pair is not mixed in with the older runs that used differing settings.
PROJECT_NAME="${PROJECT_NAME:-SpeechlmScript2}"

# --- the banded recipe, identical to the OCI arm ---
CONFIG_PATH=/code/examples/speechlm2/conf
# BAND: the only difference between cmp_script_full_distil (5.46) and
# cmp_script_full_distilband (5.33) is this config name.
CONFIG_NAME="${CONFIG_NAME:-cmp_script_distil}"
# v2: FIRST run with a correct read-out. Everything before this trained with
# lm_head applied WITHOUT model.norm, which made the logits garbage -- measured
# on Qwen3-1.7B predicting its own next token, 175.37 nats/token without the norm
# against 4.43 with it. A fresh EXP_NAME so those curves do not sit in the same
# wandb series as this one; they are not comparable.
# v3: FIRST run whose WER is meaningful. Everything earlier decoded validation
# through the INHERITED packed-SCRIPT generate (audio at layer 0, all N layers)
# at val_chunk_size=7 while training at 14 -- so dev_wer described a different
# architecture at a look-ahead the model never trained on. Fresh EXP_NAME because
# the metric changes MEANING here, not just value; the old points must not sit in
# the same series.
#
# Weights carry over via init_from_ckpt (weights only, optimiser reset): the
# earlier runs' LOSS was valid -- they already had the normalised read-out -- so
# the ~1h of training they did is worth keeping even though their WER was not.
# Name encodes MODE and ALIGNMENT, not the grid: streaming multi-chunk
# (chunk_size=[14,28,42], att_context [84,1], delay 3) on the CHAT alignment.
EXP_NAME="${EXP_NAME:-qwen4b_stream_mc_chat}"

MAX_STEPS="${MAX_STEPS:-500000}"
# --- v2 CHANGES: rebalanced buckets, smaller LR ------------------------------
#
# NOT a flat multiplier, unlike the CHAT v2 arms. SCRIPT cannot take one.
# Measured on the v1 arms: 49.2-65.3 GiB of 81.5 GiB per GPU, i.e. 80%
# utilisation, against CHAT's 37%. SCRIPT is ACTIVATION-dominated (fixed cost is
# only ~18-20 GiB for 948M trainable of 2.36B) where CHAT is fixed-cost
# dominated, so a 2x applied here would OOM outright.
#
# WHAT IS ACTUALLY FREE. Per-step audio load is wildly unbalanced: the long-tail
# buckets carry 39.6 audio-seconds per step while the short buckets carry 11-21.
# Peak memory is set by the LONG buckets, which sit at batch 1 and cannot be
# reduced. So the short buckets are leaving memory idle that the peak already
# reserves -- raising them toward the same audio-per-step costs nothing in PEAK,
# it only stops wasting the reservation. The long tail is left at 1 throughout.
#
# The target is deliberately under 39.6: 28 audio-s, leaving margin because
# SCRIPT's cost tracks token count (packed spine + per-chunk branches), which
# correlates with duration but is not determined by it. Cross-rank spread on the
# v1 arms was 33% at identical nominal batch, which is that effect.
#
# HISTORY, because this list has been wrong in both directions. It was cut four
# times chasing OOMs -- [38,29,25,...] -> [12,9,8,...] -> [13,9,8,...] ->
# [7,5,4,...] -> [4,3,2,...] -- and those OOMs were later traced to global-K
# padding, fixed by per-chunk K sizing. The cuts were never walked back, so the
# current list is roughly a tenth of the original for a reason that no longer
# applies.
# MEMORY, RESIZED FOR CHUNK 2. The inherited DFW schedule is sized for chunk 14:
# 18 bins, batches up to 6, and no max_duration cap (so 40s). The packed sequence
# scales with chunks x candidates-per-chunk, and at 80ms frames chunk 2 gives 500
# chunks for a 40s clip against chunk 14's 36, while a two-sided band_words=2
# gives 5 candidates against 3. That is ~2500 packed units where 375 already OOMs.
#
# These are the OCI chunk-2 settings: cap at 20s and one utterance per bucket
# (two in the shortest). 125 chunks x 5 = 625 units, ~1.7x the OOMing config --
# still tight, which is why OOM skips are expected and why the backward-pass
# guard in script_model.py matters here.
# CHUNK 7, NOT 2 -- and the full 20s range restored.
#
# The chunk-2 attempt does not fit. At 12s it ran with 504 MiB free of 79.11 GiB,
# took 4 caught forward OOMs plus a FATAL backward one, and step time spiked to
# 102s as the allocator thrashed. Batch was already at the floor, so the only
# remaining levers were cutting max_duration below 12s or giving up the wider
# band -- either of which changes the experiment rather than running it.
#
# Packed sequence scales with chunks x candidates. At 80ms frames a 20s clip is
# 250 encoder frames: 36 chunks at chunk 7 against 125 at chunk 2. With a
# two-sided band_words=2 giving 5 candidates that is 36 x 5 = 180 units, against
# the 375 that OOMs -- so chunk 7 needs no duration cut at all.
#
# KEEPING 20s ALSO PROTECTS THE COMPARISON: script_multi trains at
# max_duration=20, so cutting it here would confound the band change with a
# training-distribution change.
#
# The gap at cs7 is real but tractable: on the official board script_multi scores
# 6.119 against nemotron's 5.446. At cs2 the gap is 3.05 but unrunnable at this
# band width.
#
# Batch stays at the floor for this first run even though 180 units leaves ~2x
# headroom. Raising it is the obvious throughput win once the arm is confirmed
# stable; a failed launch costs more than a slow one, and this arm has burned
# three already.
#
# LR 1e-4 -> 5e-5, matching the CHAT v2 arms. These are WARM STARTS from a
# converged model, but 1e-4 with a 5000-step warmup is a from-scratch schedule;
# on trained weights that is large enough to walk the initialisation back.
LR="${LR:-1e-4}"
# ---------------------------------------------------------------------------

VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:-2000}"
# delay 3 to match the multichunk reference arm stream_distil_c14_28_42_b4
# (its _d0 twin exists if the delay-0 variant is wanted instead).
DELAY="${DELAY:-3}"
WARMUP_STEPS="${WARMUP_STEPS:-10000}"
# wandb logging. Training does NOT need it: val_wer lives in checkpoint
# FILENAMES, not in wandb, so a run with this off loses live curves only.
CREATE_WANDB="${CREATE_WANDB:-true}"

# --- Data sizing: the YAML's BATCHES, the proven DURATION RANGE -------------
# Two failures bracket this setting, and the fix has to avoid both.
#
#  v1  max_duration 20 + batch [2,1,1,...]  (inherited from the banded recipe,
#      where chunk-2 is memory-bound) -> 32 GPUs doing batch-of-1 work. The idle
#      reaper killed it at 100% and 75% waste.
#  v2  dropped all overrides, taking the YAML's max_duration 54 + batch [38..4]
#      -> DynamicBucketingSampler stalled 29 of 31 minutes and never produced a
#      training step. Reaper again, 31% waste.
#
# Why v2 stalled: the YAML's bins run to 39.6s, and its last four buckets
# (22.4/29.44/35.0/39.6) hold the rarest clips. The sampler fills buckets before
# yielding a first batch, so those four gated startup -- on half the intended
# workers. The first 14 bins are byte-identical to the ones that filled quickly
# for every arm on this data, so the duration range is kept at 20 and only the
# BATCH SIZES are taken from the YAML: 10-19x v1, with a bucket profile already
# proven on this input_cfg.
MAX_DURATION="${MAX_DURATION:-20}"
BUCKET_BINS="${BUCKET_BINS:-[4.32,6.0,7.04,7.92,8.8,9.6,10.4,11.12,11.89,12.66,13.47,14.8,16.92,20.0]}"
# 4B sizing, carried over deliberately. cmp_script_distil.yaml defaults to
# [38,29,25,...] which is tuned for Qwen3-1.7B; a 4B model at those batches
# will OOM. Chunk 42 also builds longer branches than the fullenc arm these
# numbers were tuned on, so this is the first thing to cut if it OOMs.
BUCKET_BATCH_SIZE="${BUCKET_BATCH_SIZE:-[12,9,8,7,6,6,5,5,4,4,4,3,3,2]}"
# Six chunks; 84 is divisible by every one. Superset of the CHAT arm's {7,14}.
# THE COMPLEMENTARY ABLATION to cmp_script_fullctx. Exactly one constraint is
# lifted here, and it is the OTHER one:
#
#   arm                    encoder          text
#   cmp_script_full_ctl    chunk-limited    chunked   5.70   (streaming)
#   cmp_script_fullenc     FULL CONTEXT     chunked   <-- this arm
#   cmp_script_fullctx     FULL CONTEXT     one turn         (offline)
#
# So full_ctl -> fullenc isolates the cost of RESTRICTED ACOUSTIC CONTEXT, and
# fullenc -> fullctx isolates the cost of INCREMENTAL EMISSION. Together they
# decompose the streaming penalty; neither alone did.
#
# full_context stays OFF: the LLM still emits chunk by chunk, so this arm DOES
# consume word alignments (unlike cmp_script_fullctx, which is alignment-free).
# Alignments are the original forced-aligner ones, matching cmp_script_full_ctl,
# so the encoder is the only variable against 5.70.
#
# Not deployable either: a non-causal encoder needs the whole utterance, so
# there is no streaming latency for this arm despite the chunked emission.
# STREAMING, not full-context. [84,1] is the config default; the model
# overwrites the right context per batch with chunk_size-1, and the encoder
# enforces att_context_size[0] %% (right+1) == 0. Left 84 is divisible by 14,
# 28 and 42, which is exactly why the multichunk arms use it -- a different
# left context would ValueError on at least one of the three chunk sizes.
ATT_CONTEXT_SIZE="${ATT_CONTEXT_SIZE:-[84,1]}"
# MULTI-CHUNK: one size drawn per batch, matching stream_distil_c14_28_42_b4.
CHUNK_SIZES="${CHUNK_SIZES:-[14,28,42]}"
# val_chunk_size must stay a single int and match the train chunk here.
VAL_CHUNK_SIZE="${VAL_CHUNK_SIZE:-14}"
VAL_DELAY="${VAL_DELAY:-0}"
# Scalar fallback only; BAND_BY_CHUNK below is what actually applies.
# PER-CHUNK bands, parallel to CHUNK_SIZES: 14->1, 7->1, 2->4 (per side).
# Bands per side, parallel to CHUNK_SIZES: 14->1, 7->1, 2->3.
# Narrower at chunk 2 than the [1,1,4] arm: C = 2B+1 drops 9 -> 7, so chunk-2
# batches carry ~22% fewer branch segments. Those are the tail that dominates
# step time (p90 2.80s, max 10.10s while p50 is 0.227s), so this trades band
# width for throughput on exactly the batches that cost the most.

# --- exact memory reduction for the banded loss (see script_model.py) ---
# Branch SEGMENTS per group. Branches are conditionally independent given the
# spine (the mask permits spine keys below prefix_len and own-segment only),
# so [spine | subset of segments] is the SAME computation on fewer segments.
# Each group is checkpointed, so only the tiny span-logprob tensor stays live.
# Verified exact against the fused path: deltas <= 1e-4 at batch 1 and 3.
# 0: the POSITION budget governs. A segment count cannot know how wide its segments
# are (K_t varies per chunk), so it needs re-tuning per (band, chunk) pair.
BRANCH_GROUP_SIZE="${BRANCH_GROUP_SIZE:-0}"
# Packed positions per group. Batches whose whole utterance fits this budget take the
# ORIGINAL fused forward -- no per-group gather, no checkpoint recompute, no spine
# re-run. That matters most here: at chunk 14 and 7 the band is 1 (C=3) and the
# utterance fits easily, so two thirds of this mix now skips the group machinery.
# Measured locally, 13.7s utterance, Qwen3-1.7B:
#     chunk 14 band 1:  grouped 1.57s  ->  fused 0.54s   (2.90x)
#     chunk  2 band 7:  59 groups 9.35s -> ~4 groups 4.41s (1.59x)
BRANCH_GROUP_TOKENS="${BRANCH_GROUP_TOKENS:-2000}"
# Rows of the vocab projection materialised at once. The (B, L, 151936)
# logits and their float32 copy measured 48-63% of peak; this caps them.
LOGIT_CHUNK="${LOGIT_CHUNK:-1024}"
# How many trailing LLM layers see audio. 1 is the design point; a knob because
# last-layer-only fusion is a bet, not a known quantity.
JOINT_LAYERS="${JOINT_LAYERS:-28}"
# Validation MUST decode at the chunk size this arm trains at. It was pinned to 7
# here, inherited from the chunk-7 launcher this was copied from, while training
# ran at 14 -- so val_wer described a look-ahead the model never saw. A
# CONFIGURED val_chunk_size beats the auto-default, so copying a launcher and
# changing CHUNK_SIZES alone is not enough.
VAL_MAX_NEW_TOKENS="${VAL_MAX_NEW_TOKENS:-24}"
# THE POINT OF THIS ARM: a candidate cut may land inside a word, anywhere within
# the same word-defined band. The word-atomic rule makes a 2-frame chunk emit an
# entire multi-token word in one 0.16 s step; letting the cut fall mid-word
# spreads those tokens over the chunks whose audio actually carries them.
# Costs ~1.2-1.35x candidates per chunk, so ~25% more packed positions.
# EVAL MUST pass FORCE_WORD_START=0 or decoding re-imposes what this relaxes.
# Band counted in CHUNKS, applied PER TOKEN: a token may be emitted at most B
# chunks from the aligner's placement, so chunk t's cut ranges over
# [aligner_cut_{t-B}, aligner_cut_{t+B}] and EVERY token index between is legal --
# a word may therefore be split across chunks. BAND_BY_CHUNK below is in CHUNKS.
# band_token_cuts is ignored when BAND_UNIT=chunk.

# --- Prompt control -------------------------------------------------------
# Max delay is 4 (was 8): the chunk grid now reaches 42 frames (3.36 s), so a
# large frame delay on top of a long chunk would push emission far past what any
# streaming use wants.
# A SINGLE delay: the prompt states cap, punct and one delay, and never the
# chunk size. Naming the chunk size makes two operating points diverge at that
# digit and destroys the shared KV prefix self-correction depends on.
# Variable delay, surfaced in the prompt. The prompt carries capitalisation,
# punctuation and delay but NOT chunk size (prompt_include_chunk_size=false).
DELAY_CANDIDATES="${DELAY_CANDIDATES:-[0]}"
CAP_PROB="${CAP_PROB:-0.5}"
PUNCT_PROB="${PUNCT_PROB:-0.5}"
ACT_CKPT="${ACT_CKPT:-true}"
ATTN_BACKEND="${ATTN_BACKEND:-dense}"
# 8, matching the YAML. The 4 here was inherited from the banded recipe and
# halved the prefetch available to fill buckets.
# 4, not the inherited 8. DFW nodes have 128 CPUs against OCI's 248, so 8 ranks x 8
# workers = 64 readers starves the host and the loader dies with
#   RuntimeError: DataLoader worker (pid ...) is killed by signal: Killed
# which is how job 21138375 failed after 13 minutes. Lowering this is what made
# every other DFW arm in this project train.
NUM_WORKERS="${NUM_WORKERS:-4}"

# Tokenise in the DATALOADER WORKERS, not the main process.
#
# v2 and v3 both stalled ~24-29 minutes at "Creating a Lhotse
# DynamicBucketingSampler" and produced ZERO training steps before the idle
# reaper killed them. v3 ruled out max_duration (it used the proven 20s/14-bucket
# range), leaving batch size as the only difference from the arm that trained.
#
# The mechanism: with pretokenize=True the sampler tokenises every cut it
# inspects while filling buckets, serially in the main process. v1 needed ~2
# cuts per bucket to emit a batch; v3 needs 38 across 14 buckets -- ~20x the
# serial tokeniser work before the FIRST batch exists, with Qwen3's large
# tokenizer. Hence minutes of idle GPUs.
#
# Cost: disables token-per-second filtering and 2D bucketing. This recipe uses
# 1D bucketing (bucket_duration_bins only), so only the t/s filter is lost.
PRETOKENIZE="${PRETOKENIZE:-false}"

# WARM START from the standard SCRIPT arm rather than from the donor ASR + fresh
# LoRA. Weights only -- step counter, LR schedule and optimizer moments all start
# fresh, so this arm runs its own schedule from step 0 with trained parameters.
# The seed arm is loss_type=forced on the SAME Qwen LLM and perception stack, so
# every tensor matches; script_train.py REFUSES if none do, which is the failure
# mode that otherwise masquerades as a successful warm start.
# WARM START FROM DFW'S OWN BANDED BOTH-SIDE ARM (val_wer 0.0882), hard-linked
# so save_top_k cannot rotate it away mid-run. Same banded objective and same
# band_side, differing only in chunk size and band width -- the closest start
# available on this grid. band_words is a LOSS-side knob, so 1 -> 2 transfers.
# Warm start from DFW's own promptctl84 arm (best val_wer 0.0901). Both arms of
# this pair use the SAME checkpoint so n is the only variable between them.
# No SCRIPT warm start: only the encoder comes from nemotron (via
# pretrained_asr), matching how the CHAT arm is initialised.
INIT_CKPT="${INIT_CKPT:-none}"

# DFW-side data and model paths. These are the ONLY substantive config
# differences from the OCI arm, so they are overrides rather than a forked YAML
# -- a second config would drift, and the model/dataset mirror asserts in
# script_train.py exist precisely because that drift is hard to see.
PRETRAINED_LLM=/lustre/fsw/portfolios/nemotron/users/hainanx/pretrained_models/huggingface/Qwen/Qwen3-4B
# FULL-CONTEXT DONOR ENCODER, same as cmp_script_fullctx: parakeet-tdt-0.6b-v2
# is non-causal (att_context_size_all == [[-1,-1]]).
PRETRAINED_ASR=${MYDIR}/pretrained_models/nvidia/parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2.nemo
# DISTILLED: timestamps from cmp_chat_rnnt1k's RNN-T emission posteriors.
# Same manifests as the control except the ~19% of words the model moved.
# DISTILLED alignments -- the same set cmp_script_full_distil/distilband use.
# The original forced-aligner manifests cost ~0.24 WER on every streaming arm
# measured, so running the full-context arms on them handicapped them.
# OCI has the ORIGINAL manifests, not the 1.8TB rewritten DISTILLED tree. The
# distilled timings are swapped in as each record is read, from the 200GB
# sidecar copied from DFW -- proven byte-identical to the rewrite.
# OCI: identical to the DFW config except tarred_audio_filepaths are rewritten from
# /lustre/.../data/ASR/<X>/ to s3://<X>/ so audio is served by AIStore. Manifest paths
# (tn_raw, on Lustre here too) are UNCHANGED, so the alignment-overlay keys still match.
TRAIN_INPUT_CFG=${MYDIR}/data_configs/granary_v2_en_full_oci_s3.yaml

# CHAT ALIGNMENT on OCI = the ORIGINAL qwen_aligned manifests named by the data
# config above, PLUS this overlay, which swaps their word timings for the
# distilled (CHAT-derived) ones at read time. No separate distilled manifest
# tree is needed on this grid -- that tree is 61,323 shards / hundreds of GB and
# exists only on DFW. Omitting this variable is exactly what made the previous
# OCI arm precomputed.
ALIGNMENT_OVERLAY_ROOT="${ALIGNMENT_OVERLAY_ROOT:-/lustre/fsw/portfolios/nemotron/users/hainanx/distill/overlay_chunk}"
VAL_MANIFEST=${HEH}/data/mcv11_en_dev_aligned/mcv11_dev_clean_pcstrip_en_2k_qwen_aligned.json

# A 1-node allocation writes to a DIFFERENT EXP_NAME so an interactive probe can
# never resume from, or overwrite, the real 8-node run's checkpoints.
DESIGN_NODES="$(grep -m1 -E '^#SBATCH[[:space:]]+-N[[:space:]]+[0-9]+' "$0" 2>/dev/null | grep -oE '[0-9]+$' || true)"
DESIGN_NODES="${DESIGN_NODES:-2}"
ACTUAL_NODES="${SLURM_JOB_NUM_NODES:-$DESIGN_NODES}"
if [[ "${SKIP_NODE_SUFFIX:-0}" != "1" && "$ACTUAL_NODES" -ne "$DESIGN_NODES" ]]; then
    EXP_NAME="${EXP_NAME}_n${ACTUAL_NODES}"
    echo "==> Allocation is ${ACTUAL_NODES} node(s), not the designed ${DESIGN_NODES}; EXP_NAME -> ${EXP_NAME}"
fi

# Hydra's override grammar cannot parse a VALUE containing "=", and every
# checkpoint this project writes is named "step=NNNN-val_wer=N.NNNN-last.ckpt".
# Passing the path directly dies with "mismatched input '=' expecting <EOF>"
# before the model is even built. A symlink under a clean name is the simplest
# thing that cannot be broken by a future filename scheme.
INIT_ARG=""
if [[ "${INIT_CKPT}" == "none" || -z "${INIT_CKPT}" ]]; then
    echo "==> NO warm start: SCRIPT state trains from scratch (base LLM + ASR encoder still pretrained)"
else
    INIT_LINK=${MYDIR}/init_ckpts/${EXP_NAME}_init.ckpt
    mkdir -p "$(dirname "$INIT_LINK")"
    if [[ ! -e "$INIT_CKPT" ]]; then
        echo "ERROR: warm-start checkpoint not found: ${INIT_CKPT}" >&2
        exit 1
    fi
    ln -sfn "$INIT_CKPT" "$INIT_LINK"
    echo "==> warm start: ${INIT_LINK} -> ${INIT_CKPT}"
    INIT_ARG="++init_from_ckpt=${INIT_LINK}"
fi

RESULTS_DIR=${MYDIR}/results/${PROJECT_NAME}/${EXP_NAME}
HFCACHE=${MYDIR}/hf_cache
mkdir -p "$RESULTS_DIR" "$HFCACHE"
OUTFILE=${RESULTS_DIR}/slurm-%j-%n.out
ERRFILE=${RESULTS_DIR}/error-%j-%n.out

read_required_token() {
    local path="$1"
    if [[ ! -r "$path" ]]; then
        echo "ERROR: required token file is missing or unreadable: $path" >&2
        exit 1
    fi
    tr -d '\r\n' < "$path"
}
WANDB="$(read_required_token "$HOME/.wandb_token")"
# Personal entity by request, not the corporate one.
WANDB_ENTITY_NAME="${WANDB_ENTITY_NAME:-hainanx}"
HF_TOKEN="$(read_required_token "$HOME/.hf_token")"
AIS_TOKEN="$(read_required_token "$HOME/.ais_authn_token")"

LHOTSE_RND_SEED="${1:-42}"

# IDENTITY mounts of both project roots the data config references, because the
# manifests and tar paths inside it are ABSOLUTE lustre paths -- they have to
# resolve to the same string inside the container as outside.
#
# There are exactly two roots, confirmed by scanning the input_cfg rather than
# assumed: the manifests live under nemotron_speechprod_asr/users/heh, and the
# AUDIO TARS live under llmservice_nemo_speechlm. Mounting only the first is what
# failed job 18615569 -- it sailed through the sanity check (which uses the mcv11
# val manifest, a plain .json under the mounted root) and then died on the first
# TRAINING batch with FileNotFoundError on .../ASR/YTC/en12/audio_52.tar.
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm

# THIRD root, and not optional. ${LUSTRE} is nemotron/PROJECTS/...; the granary
# manifests live under nemotron/USERS/heh/manifests and are a different mount.
# Without this the job reaches the training loop and dies on the first shard with
#   [Errno 2] No such file or directory: .../nemotron/users/heh/manifests/granary_...
# which is exactly how jobs 21132207/21132208 failed after 30 minutes.
NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
# MOUNT /scratch, NOT /lustre. On oci-iad-slurm-1 compute nodes /lustre is a
# SYMLINK to /scratch, and the real path is several hops deeper
# (/scratch/fs12/portfolios/nemotron/projects/nemotron_speechprod_asr/users/...).
# Binding /lustre/... succeeds on the host but the container has no /scratch and
# no symlink chain, so every path silently resolves to nothing -- transformers
# then treats the Qwen PATH as a hub REPO ID and dies with HFValidationError.
# Mounting /scratch once and recreating the symlink inside covers every path.
# /code, /results, /hfcache are fine as DESTINATIONS (plain dirs in the image);
# the host resolves their /lustre sources. Only a /lustre DESTINATION breaks.
MOUNTS="--container-mounts=/scratch:/scratch,${CODE_DIR}:/code,${RESULTS_DIR}:/results,${HFCACHE}:/hfcache"

# Do NOT enable xtrace: the command below contains expanded token values.
read -r -d '' cmd <<EOF
echo "*******STARTING********" \
&& nvidia-smi \
&& echo "*** RECIPE: ${CONFIG_NAME} (DFW, SCRIPT banded | promptctl delays=${DELAY_CANDIDATES} cap=${CAP_PROB} punct=${PUNCT_PROB} | chunk ${CHUNK_SIZES} | delay ${DELAY}) ***" \
&& export WANDB_API_KEY=${WANDB} \
&& export WANDB_ENTITY=${WANDB_ENTITY_NAME} \
&& export HF_HOME="/hfcache/" \
&& export HF_TOKEN=${HF_TOKEN} \
&& export HF_HUB_OFFLINE=1 \
&& export AIS_ENDPOINT=http://asr.iad.oci.aistore.nvidia.com:51080 \
&& export AIS_AUTHN_TOKEN=${AIS_TOKEN} \
&& export HYDRA_FULL_ERROR=1 \
&& export PYTORCH_ALLOC_CONF=expandable_segments:True \
&& export TORCH_NCCL_TIMEOUT_SEC=3600 \
&& export OMP_NUM_THREADS=1 \
&& export MKL_NUM_THREADS=1 \
&& export TORCH_NCCL_USE_COMM_NONBLOCKING=0 \
&& export TORCH_FR_BUFFER_SIZE=0 \
&& export TORCH_NCCL_ENABLE_MONITORING=0 \
&& export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=240 \
&& export NCCL_IB_TIMEOUT=22 \
&& export NCCL_IB_RETRY_CNT=10 \
&& ln -sfn /scratch /lustre 2>/dev/null || true && export PYTHONPATH="/code/.:\${PYTHONPATH}" \
&& cd /code \
&& git rev-parse HEAD \
&& python /code/examples/speechlm2/script_train.py \
    --config-path=${CONFIG_PATH} \
    --config-name=${CONFIG_NAME} \
    model.pretrained_llm=${PRETRAINED_LLM} \
    model.pretrained_asr=${PRETRAINED_ASR} \
    model.optimizer.lr=${LR} \
    model.lr_scheduler.warmup_steps=${WARMUP_STEPS} \
    model.chunk_size="${CHUNK_SIZES}" \
    model.prompt_include_chunk_size=false \
    ++model.modality_local_layers=0 \
    ++model.two_stream=false \
    ++model.branch_group_size=${BRANCH_GROUP_SIZE} \
    ++model.branch_group_tokens=${BRANCH_GROUP_TOKENS} \
    ++model.logit_chunk=${LOGIT_CHUNK} \
    data.dataset.delay_candidates=${DELAY_CANDIDATES} \
    data.dataset.capitalization_prob=${CAP_PROB} \
    data.dataset.punctuation_prob=${PUNCT_PROB} \
    ++model.activation_checkpointing=${ACT_CKPT} \
    ++model.attn_backend=${ATTN_BACKEND} \
    data.dataset.num_delay_frames=${DELAY} \
    ++model.att_context_size=${ATT_CONTEXT_SIZE} \
    ${INIT_ARG} \
    data.train_ds.input_cfg=${TRAIN_INPUT_CFG} \
    ++data.train_ds.alignment_overlay_root=${ALIGNMENT_OVERLAY_ROOT} \
    data.train_ds.num_workers=${NUM_WORKERS} \
    ++data.train_ds.pretokenize=${PRETOKENIZE} \
    ++data.train_ds.max_duration=${MAX_DURATION} \
    ++data.train_ds.bucket_duration_bins="${BUCKET_BINS}" \
    data.train_ds.bucket_batch_size="${BUCKET_BATCH_SIZE}" \
    ++model.val_chunk_size=${VAL_CHUNK_SIZE} \
    ++model.val_num_delay_frames=${VAL_DELAY} \
    ++model.val_max_new_tokens_per_chunk=${VAL_MAX_NEW_TOKENS} \
    data.train_ds.seed=${LHOTSE_RND_SEED} \
    data.validation_ds.datasets.mcv_11_dev.manifest_filepath=${VAL_MANIFEST} \
    ++trainer.limit_train_batches=${VAL_CHECK_INTERVAL} \
    ++trainer.val_check_interval=${VAL_CHECK_INTERVAL} \
    trainer.max_steps=${MAX_STEPS} \
    trainer.devices=${GPUS_PER_NODE} \
    trainer.num_nodes=${SLURM_JOB_NUM_NODES} \
    trainer.log_every_n_steps=10 \
    ++exp_manager.exp_dir=/results/ \
    ++exp_manager.create_wandb_logger=${CREATE_WANDB} \
    ++exp_manager.create_tensorboard_logger=false \
    ++exp_manager.max_time_per_run=00:03:55:00 \
    ++exp_manager.name=${EXP_NAME} \
    ++exp_manager.wandb_logger_kwargs.name=${EXP_NAME} \
    ++exp_manager.wandb_logger_kwargs.project=${PROJECT_NAME} \
    ++exp_manager.wandb_logger_kwargs.entity=${WANDB_ENTITY_NAME}
EOF

srun -o "$OUTFILE" -e "$ERRFILE" --container-image="$CONTAINER" $MOUNTS bash -c "${cmd}"
