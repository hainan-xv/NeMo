#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speech_asr:oci-librispeech-fc-large-chat-stream-sp-gate-mc-off
#SBATCH -p batch
#SBATCH --qos=interactive
#SBATCH -N 2
#SBATCH --gpus-per-node=8
#SBATCH -t 04:00:00
#SBATCH --exclusive
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --mail-type=FAIL
#SBATCH --ntasks-per-node=8
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#
# ---------------------------------------------------------------------------
# RELAUNCH of oci_librispeech_fc_large_chat_stream_sp_gate_mc, which PLATEAUED: train_loss ~3.2-3.3 from step ~1000 to 5900 and val_wer exactly 1.0 (empty
# hypotheses) at steps 2k-5k, while the single-chunk gate arm (same LR) was at val_wer 0.34 by step 2000 and the multi-chunk RNN-T arm escaped its plateau at ~1100
# steps. Two changes, made together on purpose: (1) joint.attn_gate_chunk_offset=true -- the gate offset is -log(CURRENT chunk size) with the learned bias starting
# at 0 (identical to the old -log(14) init at chunk 14, but gates start open at chunk 1 instead of ~1/15 of an already-1-frame chunk); (2) peak LR 2e-3 -> 1e-3
# (min 1e-4). Untested which of the two matters; a clean ablation would need a second job.
#
# MULTI-CHUNK arm: ONE cache-aware streaming model trained at chunk sizes 1, 2, 7 and 14 encoder frames (80 ms, 160 ms, 560 ms, 1.12 s), i.e. encoder
# right context 0/1/6/13 with left context 70, each training batch drawing one size uniformly. Everything else (data, warm start from the full-context RNN-T
# encoder, schedule, sp tokenizer, normal QOS) is as in the single-chunk sibling arm. Validation always runs at the FIRST candidate (chunk 14) so val_wer is
# comparable with the single-chunk arms. Decode at the other sizes by setting the encoder look-ahead to the wanted chunk (att_context_size [70, chunk-1]).
# MEMORY: the joint at chunk 1 is a full RNN-T lattice (T = 12.5 frames/s). Measured joint-only peak at B=60 x 200 frames x 60 labels: gate CHAT 17.2 GB at
# chunk 1 vs 15.2 GB for the plain RNNTJoint (chunk 14: 1.5 GB). If this OOMs it shows up in error-*.out as a bare SIGTERM; lower BATCH_DURATION then.
#
# SIGMOID-GATE JOINT ARM (model.joint.attn_gate=true). Identical to oci_librispeech_fc_large_chat_stream_sp_encinit (same data, warm start, schedule,
# tokenizer, chunk 14) except the CHAT joiner's attention: per-frame sigmoid gates (learned per-head bias, init -log(14)) with the all-zero frame masked
# out, instead of a softmax over [chunk frames + zero frame]. The joiner can attend to nothing with no fake frame, and a 1-frame chunk is a real gate.
# Compare against the sp_encinit arm at MATCHED STEPS (it has trained far longer). Normal QOS: the interactive QOS is full (4 nodes/user) with the
# two running CHAT arms.
#
# STREAMING FastConformer-Large CHAT RNN-T (cache-aware encoder att_context_size [70,13] = chunk 14, joint chunk 14), trained FROM SCRATCH on LibriSpeech 960 h, 2 nodes (16x A100-80GB).
#
#   sbatch launch/oci_librispeech_fc_large_chat_stream_sp_gate_mc_off.sh
#
# Deliberately the stock recipe: examples/asr/conf/fastconformer/fast-conformer_transducer_bpe.yaml (d_model 512, 17 layers, 8 heads,
# 8x CAUSAL depthwise-striding subsampling, chunked_limited attention [70,13], 80-bin log-mel, RNNTDecoder 1x640 + RNNTJoint 640, SpecAugment 2x27 / 10x0.05)
# trained by examples/asr/asr_transducer/speech_to_text_chat_bpe.py with the plain RNN-T loss (loss_type=rnnt). Encoder = cache-aware streaming FastConformer (att_context_size [70,13]); joint = RNNTAttJoint, chunk_size 14
# (config examples/asr/conf/fastconformer/librispeech_chat_streaming_large_rnnt.yaml). No Granary, no alignments.
#
# QOS interactive (priority ~3x normal; max 4 nodes/user across ALL interactive jobs): the normal-QOS queue wait was ~8 h. Same partition (batch),
# same 2 nodes, same experiment name.
# WARM START (replaces the from-scratch run oci_librispeech_fc_large_chat_stream_sp, which COLLAPSED: train_loss stuck at ~3.3 from step ~1000
# for 22k steps, every validation hypothesis empty, val_wer 1.0 -- identically in both tokenizer arms, so not a tokenizer effect). The streaming
# encoder is initialised from the trained FULL-CONTEXT RNN-T encoder (init_from_ptl_ckpt, include=encoder.), as chat_encinit did for the
# non-streaming CHAT arm. Every encoder tensor matches except encoder.pre_encode.out (the causal subsampling flattens a different number of frequency
# rows), which is excluded and starts fresh; the BatchNorm running stats of the donor have no counterpart (layer_norm) and are ignored.
# EXP_NAME is NEW on purpose: the old dir holds the collapsed checkpoints and resume_if_exists=true would silently continue them.
#
# TOKENIZER ARM: BOTH streaming CHAT arms use the SAME 1024-piece SentencePiece vocabulary (tokenizers/librispeech_spe_bpe_1024) and the same
# everything else; they differ ONLY in how text is segmented into that vocabulary's pieces when building the training targets:
#   sp      standard SentencePiece BPE segmentation (merge order).
#
# DATA   launch/data/librispeech_960h_oci.yaml: NeMo_ASR_SET v4.0 LibriSpeech tarred shards (train-clean-100/360, train-other-500), original
#        lowercase unpunctuated transcripts. Read through Lhotse with dynamic bucketing.
# TOKEN  1024-piece SentencePiece BPE trained on those same transcripts (built once by the prep step, then reused from a stable dir).
# VAL    LibriSpeech dev-clean + dev-other (librispeech_eval/librivox-dev-*.json, 2703+2864 utts) merged into ONE manifest -> one val_wer.
#        Test sets are never used for monitoring or checkpoint selection.
# PARTITION: OCI has no `interactive` partition (sinfo: batch, batch_long, cpu, cpu_datamover), so this goes to plain `batch`, 2 nodes.
# The wall limit is 4 h; the run exits COMPLETED at max_time_per_run just under it and RESUMES from its last checkpoint when resubmitted.
# Nothing here resubmits it (no --dependency chain, no loop): auto.sh owns that, and it only tracks arms that existed when it started.
#
# SCHEDULE  global batch = 16 GPUs x BATCH_DURATION s x ACCUM = ~16,000 s (~1.3 k utterances), ~215 steps per 960 h epoch.
#           AdamW lr 2e-3, 3000 warmup steps, cosine to lr/10, MAX_STEPS 500000. All overridable via env.
# ---------------------------------------------------------------------------

GPUS_PER_NODE=8
LUSTRE=/lustre/fsw/portfolios/nemotron
HEH=/lustre/fsw/portfolios/llmservice/users/heh
COREAI=/lustre/fsw/portfolios/coreai
MYDIR=${LUSTRE}/users/hainanx

PROJECT_NAME="${PROJECT_NAME:-LibriSpeechFCRNNT}"
EXP_NAME="${EXP_NAME:-oci_librispeech_fc_large_chat_stream_sp_gate_mc_off}"
CONTAINER="${CONTAINER:-${HEH}/containers/nemo-26.02-streaming-speechlm.sqsh}"
CODE_DIR="${CODE_DIR:-${MYDIR}/NeMo_SCRIPT_cc}"

CONFIG_PATH=/code/examples/asr/conf/fastconformer
CONFIG_NAME=librispeech_chat_streaming_large_rnnt
TRAIN_INPUT_CFG=/code/launch/data/librispeech_960h_oci.yaml

# Stable dirs OUTSIDE the per-EXP results tree, so a fresh EXP_NAME reuses them.
INIT_CKPT="${INIT_CKPT:-${MYDIR}/init_ckpts/librispeech_rnnt_for_chat_epoch40.ckpt}"   # ENCODER weights only, from the full-context RNN-T run (hard link, safe from rotation)
TOKENIZER_DIR="${TOKENIZER_DIR:-${MYDIR}/tokenizers/librispeech_spe_bpe_1024}"
VAL_DIR="${VAL_DIR:-${MYDIR}/data/librispeech_val}"
LS_EVAL=${COREAI}/projects/coreai_dlalgo_ci/data/ASR/librispeech_eval
LS_MANIFESTS=${COREAI}/projects/coreai_dlalgo_ci/data/ASR/NeMo_ASR_SET/English/v4.0/LibriSpeech

VOCAB_SIZE="${VOCAB_SIZE:-1024}"
BATCH_DURATION="${BATCH_DURATION:-1000}"
ACCUM="${ACCUM:-1}"   # 2 nodes x 8 GPUs: accum 1 keeps the global batch of the old 1-node accum-2 setting
NUM_BUCKETS="${NUM_BUCKETS:-30}"
LR="${LR:-1e-3}"
MIN_LR="${MIN_LR:-1e-4}"
WARMUP_STEPS="${WARMUP_STEPS:-3000}"
MAX_STEPS="${MAX_STEPS:-500000}"
EPOCH_STEPS="${EPOCH_STEPS:-1000}"        # validate/checkpoint every this many MICRO-batches (= EPOCH_STEPS/ACCUM optimizer steps)
NUM_WORKERS="${NUM_WORKERS:-8}"
MAX_TIME_PER_RUN="${MAX_TIME_PER_RUN:-00:03:55:00}"

RESULTS_DIR=${MYDIR}/results/${PROJECT_NAME}/${EXP_NAME}
HFCACHE=${MYDIR}/hf_cache
mkdir -p "$RESULTS_DIR" "$HFCACHE" slurm_out
OUTFILE=${RESULTS_DIR}/slurm-%j-%n.out
ERRFILE=${RESULTS_DIR}/error-%j-%n.out

read_required_token() {
    [[ -r "$1" ]] || { echo "ERROR: required token file is missing or unreadable: $1" >&2; exit 1; }
    tr -d '\r\n' < "$1"
}
WANDB="$(read_required_token "$HOME/.wandb_token")"
# The corporate key defaults to the `nvidia` entity; pin the personal one explicitly.
WANDB_ENTITY_NAME="${WANDB_ENTITY_NAME:-hainanx}"

MOUNTS="--container-mounts=${CODE_DIR}:/code,${RESULTS_DIR}:/results,${HFCACHE}:/hfcache,${LUSTRE}:${LUSTRE},${COREAI}:${COREAI},${HEH}:${HEH}"

# ---------------------------------------------------------------------------
# STEP 1 (one task): tokenizer + validation manifest. Idempotent; the training step below assumes both exist.
# ---------------------------------------------------------------------------
read -r -d '' prep <<EOF
set -e
cd /code && export PYTHONPATH="/code/.:\${PYTHONPATH}"
if [ -s '${TOKENIZER_DIR}/tokenizer.model' ]; then
  echo '==> reusing tokenizer ${TOKENIZER_DIR}'
else
  echo '==> building the ${VOCAB_SIZE}-piece BPE tokenizer from the LibriSpeech 960h transcripts'
  mkdir -p '${TOKENIZER_DIR}'
  python - <<'PY'
import glob, json
n = 0
with open('${TOKENIZER_DIR}/train_text.txt', 'w') as out:
    for sub in ('train-clean-100', 'train-clean-360', 'train-other-500'):
        for p in sorted(glob.glob('${LS_MANIFESTS}/%s/en/sharded_manifests/manifest_*.json' % sub)):
            for line in open(p):
                t = json.loads(line)['text'].strip()
                if t:
                    out.write(t + '\n'); n += 1
print('transcripts written:', n)
assert n > 250000, 'expected ~281k LibriSpeech training utterances, got %d' % n
PY
  python scripts/tokenizers/process_asr_text_tokenizer.py --data_file='${TOKENIZER_DIR}/train_text.txt' --data_root='${TOKENIZER_DIR}/_build' \
      --vocab_size=${VOCAB_SIZE} --tokenizer=spe --spe_type=bpe --spe_character_coverage=1.0 --log
  cp '${TOKENIZER_DIR}/_build/tokenizer_spe_bpe_v${VOCAB_SIZE}/'* '${TOKENIZER_DIR}/'
  test -s '${TOKENIZER_DIR}/tokenizer.model'
fi
if [ -s '${VAL_DIR}/val_dev_clean_other.json' ]; then
  echo '==> reusing validation manifest ${VAL_DIR}/val_dev_clean_other.json'
else
  echo '==> building the merged dev-clean + dev-other validation manifest'
  mkdir -p '${VAL_DIR}'
  python - <<'PY'
import json, os, re
n = 0
with open('${VAL_DIR}/val_dev_clean_other.json', 'w') as out:
    for split in ('dev-clean', 'dev-other'):
        for line in open('${LS_EVAL}/librivox-%s.json' % split):
            d = json.loads(line)
            text = re.sub(r"[^a-z' ]", ' ', d['text'].lower())
            text = ' '.join(text.split())
            wav = d['audio_filepath'].replace('/data/ASR/librispeech_eval', '${LS_EVAL}')
            assert os.path.isfile(wav), wav
            out.write(json.dumps({'audio_filepath': wav, 'duration': d['duration'], 'text': text}) + '\n'); n += 1
print('validation utterances:', n)
assert n == 5567, n
PY
fi
EOF

srun --ntasks=1 --nodes=1 -o "${RESULTS_DIR}/prep-%j.out" -e "${RESULTS_DIR}/prep-error-%j.out" \
    --container-image="$CONTAINER" $MOUNTS bash -c "${prep}" || { echo "ERROR: prep step failed; see ${RESULTS_DIR}/prep-error-*.out" >&2; exit 1; }

# ---------------------------------------------------------------------------
# STEP 2: training.
# ---------------------------------------------------------------------------
read -r -d '' cmd <<EOF
echo "*******STARTING********" \
&& echo "*** FastConformer-Large CHAT RNN-T (streaming, chunk 14), LibriSpeech 960h, from scratch, ${SLURM_JOB_NUM_NODES:-1} node(s) ***" \
&& echo "*** batch=${GPUS_PER_NODE}x${BATCH_DURATION}s x accum ${ACCUM}; lr=${LR}->${MIN_LR} warmup=${WARMUP_STEPS} max_steps=${MAX_STEPS} ***" \
&& nvidia-smi \
&& export WANDB_API_KEY=${WANDB} WANDB_ENTITY=${WANDB_ENTITY_NAME} \
&& cd /code && export PYTHONPATH="/code/.:\${PYTHONPATH}" \
&& echo "CODE COMMIT:" && git rev-parse HEAD \
&& export HF_HOME="/hfcache/" HF_HUB_OFFLINE=1 HYDRA_FULL_ERROR=1 \
&& export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
&& export PYTORCH_ALLOC_CONF=expandable_segments:True \
&& export TORCH_NCCL_TIMEOUT_SEC=3600 TORCH_NCCL_ENABLE_MONITORING=0 NCCL_IB_TIMEOUT=22 NCCL_IB_RETRY_CNT=10 \
&& python /code/examples/asr/asr_transducer/speech_to_text_chat_bpe.py \
    --config-path=${CONFIG_PATH} \
    --config-name=${CONFIG_NAME} \
    name=${EXP_NAME} \
    model.tokenizer.dir=${TOKENIZER_DIR} \
    model.tokenizer.type=bpe \
    ++init_from_ptl_ckpt.enc.path=${INIT_CKPT} \
    ++init_from_ptl_ckpt.enc.include=[encoder.] \
    ++init_from_ptl_ckpt.enc.exclude=[encoder.pre_encode.out] \
    model.chunk_size_candidates=[14,7,2,1] \
    ++model.joint.attn_gate=true \
    ++model.joint.attn_gate_chunk_offset=true \
    ++model.train_ds.use_lhotse=true \
    ++model.train_ds.input_cfg=${TRAIN_INPUT_CFG} \
    model.train_ds.manifest_filepath=null \
    model.train_ds.batch_size=null \
    ++model.train_ds.batch_duration=${BATCH_DURATION} \
    ++model.train_ds.use_bucketing=true \
    ++model.train_ds.num_buckets=${NUM_BUCKETS} \
    ++model.train_ds.bucket_buffer_size=30000 \
    ++model.train_ds.shard_seed=randomized \
    ++model.train_ds.force_iterable_dataset=true \
    ++model.train_ds.seed=42 \
    model.train_ds.shuffle=true \
    model.train_ds.num_workers=${NUM_WORKERS} \
    ++model.validation_ds.use_lhotse=true \
    model.validation_ds.manifest_filepath=${VAL_DIR}/val_dev_clean_other.json \
    model.validation_ds.batch_size=16 \
    model.validation_ds.num_workers=4 \
    model.optim.lr=${LR} \
    model.optim.sched.min_lr=${MIN_LR} \
    model.optim.sched.warmup_steps=${WARMUP_STEPS} \
    trainer.devices=${GPUS_PER_NODE} \
    trainer.num_nodes=\${SLURM_JOB_NUM_NODES} \
    trainer.accelerator=gpu \
    trainer.max_epochs=-1 \
    trainer.max_steps=${MAX_STEPS} \
    ++trainer.limit_train_batches=${EPOCH_STEPS} \
    trainer.val_check_interval=${EPOCH_STEPS} \
    trainer.accumulate_grad_batches=${ACCUM} \
    trainer.gradient_clip_val=1.0 \
    trainer.precision=bf16-mixed \
    ++trainer.use_distributed_sampler=false \
    trainer.log_every_n_steps=50 \
    ++exp_manager.exp_dir=/results/ \
    ++exp_manager.name=${EXP_NAME} \
    ++exp_manager.max_time_per_run=${MAX_TIME_PER_RUN} \
    ++exp_manager.resume_if_exists=true \
    ++exp_manager.resume_ignore_no_checkpoint=true \
    ++exp_manager.create_tensorboard_logger=false \
    ++exp_manager.create_checkpoint_callback=true \
    ++exp_manager.checkpoint_callback_params.monitor=val_wer \
    ++exp_manager.checkpoint_callback_params.mode=min \
    ++exp_manager.checkpoint_callback_params.save_top_k=5 \
    ++exp_manager.create_wandb_logger=true \
    ++exp_manager.wandb_logger_kwargs.name=${EXP_NAME} \
    ++exp_manager.wandb_logger_kwargs.project=${PROJECT_NAME} \
    ++exp_manager.wandb_logger_kwargs.entity=${WANDB_ENTITY_NAME}
EOF

srun -o "$OUTFILE" -e "$ERRFILE" --container-image="$CONTAINER" $MOUNTS bash -c "${cmd}"
