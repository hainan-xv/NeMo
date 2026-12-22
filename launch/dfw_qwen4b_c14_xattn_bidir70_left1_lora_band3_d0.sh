#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:qwen4b-c14-xattn-bidir70-left1-lora-band3-d0-dfw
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
#SBATCH --exclude=pool0-00407,pool0-01815

# ----------------------------------------------------------------------------
# THIS RUN (left1_lora_band3_d0): left1_lora_d0 PLUS the K-path band loss (xattn.band_paths=BAND_PATHS, default 3): each step
# scores the forced alignment and K-1 boundary jitters with no gradient, then trains on one sampled in proportion to its
# likelihood (an unbiased gradient of the K-path marginal; ~1+K/3 x step cost). band_p_late/band_p_early are untuned guesses.
# Same as left1_lora_d0 otherwise: a token reads the audio of its OWN chunk only (xattn.left_chunks=1, as in left1_d0), AND LoRA (q,k,v,o,gate,up,down) on EVERY layer of the text LLM, trained alongside the adapters and encoder
# (the pretrained LLM weights stay frozen; LoRA is a no-op at init). Adapters keep xattn_lr_mult; LoRA trains at the base LR.
# All earlier xattn runs left the LLM entirely frozen. Delay 0 (the base bidir70 run used delay 3).
# TWO-STREAM by gated cross-attention (XAttnSTTModel), chunk 14, BOUNDED BIDIRECTIONAL ENCODER (+-70 frames).
# Identical to dfw_qwen4b_c14_xattn.sh except every encoder frame attends the 70 frames on EACH side (5.6 s), in training
# and decode, whatever the utterance length. Unlike the unlimited [-1,-1] window of dfw_qwen4b_c14_xattn_fullctx.sh the
# receptive field does not grow with length, so an utterance longer than any seen in training sees the same attention
# pattern. The streaming encoder is "chunked_limited", so the model switches the encoder to the "regular" style for this
# (see XAttnSTTModel._set_encoder_att_context); with chunked_limited, [70,70] would mean 71-frame BLOCKS instead.
# The text<->audio interface is still chunked (a token of chunk k reads frames of chunks <= k). Not streamable.
#
#   * TEXT stream: the frozen pretrained Qwen3-4B, fed TEXT ONLY (instruction, then per chunk `<c> words <eot>`). Its text
#     ability cannot degrade: no LLM weight trains, and audio never enters its residual stream.
#   * AUDIO stream: the chunk-streaming FastConformer + perception projection (warm-started from the c14 average),
#     trained as its own network. The LLM never runs on audio.
#   * COUPLING: a gated cross-attention adapter after every XATTN_EVERY-th LLM layer; text states are the queries,
#     encoder frames the keys/values. A token of chunk k reads only the frames of chunks <= k (plus a learned bias on
#     the chunk distance, which is how it tells the new frames from old). The output projection starts at zero, so step 0
#     IS the frozen LLM. Adapters get XATTN_LR_MULT x the base LR (they train from scratch).
#   * Same data, alignment (distilled), prompt control and validation as the SCRIPT arms, but DELAY 0 (train, candidates
#     [0], validation): never delay a full-context/bidirectional encoder (CLAUDE.md).
# Previous single-stream attempts (late injection A, LoRA B/B'/B'') are in dfw_qwen4b_c14_*.sh.
# ----------------------------------------------------------------------------


set -uo pipefail

mkdir -p slurm_out

CLUSTER=dfw
GPUS_PER_NODE=8
LUSTRE=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
HEH=${LUSTRE}/users/heh
MYDIR=${LUSTRE}/hainanx

CONTAINER="${CONTAINER:-${HEH}/containers/nemo-26.02-streaming-speechlm.sqsh}"
CODE_DIR="${CODE_DIR:-${MYDIR}/NeMo_SCRIPT_cc}"
PROJECT_NAME="${PROJECT_NAME:-SpeechlmScript2}"

CONFIG_PATH=/code/examples/speechlm2/conf
CONFIG_NAME="${CONFIG_NAME:-cmp_script_distil}"
EXP_NAME="${EXP_NAME:-qwen4b_c14_xattn_bidir70_left1_lora_band3_d0_dfw}"

MAX_STEPS="${MAX_STEPS:-500000}"
LR="${LR:-1e-4}"

VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:-2000}"
DELAY="${DELAY:-0}"   # NO emission delay: the +-70 encoder already sees the right context (see CLAUDE.md)
WARMUP_STEPS="${WARMUP_STEPS:-2000}"
# Qwen3-4B: hidden 2560 = 20 heads x 128; an adapter after every 4th of its 36 layers = 9 adapters.
XATTN_EVERY="${XATTN_EVERY:-4}"
XATTN_HEADS="${XATTN_HEADS:-20}"
XATTN_NUM_REL="${XATTN_NUM_REL:-8}"
XATTN_LR_MULT="${XATTN_LR_MULT:-10}"
LORA_RANK="${LORA_RANK:-64}"
BAND_PATHS="${BAND_PATHS:-3}"
BAND_P_LATE="${BAND_P_LATE:-0.2}"
BAND_P_EARLY="${BAND_P_EARLY:-0.05}"
CREATE_WANDB="${CREATE_WANDB:-true}"

MAX_DURATION="${MAX_DURATION:-20}"
BUCKET_BINS="${BUCKET_BINS:-[4.32,6.0,7.04,7.92,8.8,9.6,10.4,11.12,11.89,12.66,13.47,14.8,16.92,20.0]}"
BUCKET_BATCH_SIZE="${BUCKET_BATCH_SIZE:-[12,9,8,7,6,6,5,5,4,4,4,3,3,2]}"
CHUNK_SIZES="${CHUNK_SIZES:-[14]}"
VAL_CHUNK_SIZE="${VAL_CHUNK_SIZE:-14}"

JOINT_LAYERS="${JOINT_LAYERS:-28}"
VAL_MAX_NEW_TOKENS="${VAL_MAX_NEW_TOKENS:-24}"

DELAY_CANDIDATES="${DELAY_CANDIDATES:-[0]}"
CAP_PROB="${CAP_PROB:-0.5}"
PUNCT_PROB="${PUNCT_PROB:-0.5}"
ACT_CKPT="${ACT_CKPT:-false}"
ATTN_BACKEND="${ATTN_BACKEND:-dense}"
NUM_WORKERS="${NUM_WORKERS:-4}"

PRETOKENIZE="${PRETOKENIZE:-false}"

INIT_CKPT="${INIT_CKPT:-${MYDIR}/results/SpeechlmScript2/ev_q4b_stream_avg_20261212T160000Z/ev_q4b_stream_avg_20261212T160000Z/checkpoints/ev_q4b_stream_avg_20261212T160000Z-averaged.ckpt}"

PRETRAINED_LLM=${MYDIR}/pretrained_models/huggingface/Qwen/Qwen3-4B
PRETRAINED_ASR=${HEH}/pretrained_models/huggingface/nvidia/nemotron-speech-streaming-en-0.6b/nemotron-speech-streaming-en-0.6b.nemo
TRAIN_INPUT_CFG=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr/hainanx/distill/cfg/granary_v2_en_full_DISTILLED.yaml
VAL_MANIFEST=${HEH}/data/mcv11_en_dev_aligned/mcv11_dev_clean_pcstrip_en_2k_qwen_aligned.json

DESIGN_NODES="$(grep -m1 -E '^#SBATCH[[:space:]]+-N[[:space:]]+[0-9]+' "$0" 2>/dev/null | grep -oE '[0-9]+$' || true)"
DESIGN_NODES="${DESIGN_NODES:-2}"
ACTUAL_NODES="${SLURM_JOB_NUM_NODES:-$DESIGN_NODES}"
if [[ "${SKIP_NODE_SUFFIX:-0}" != "1" && "$ACTUAL_NODES" -ne "$DESIGN_NODES" ]]; then
    EXP_NAME="${EXP_NAME}_n${ACTUAL_NODES}"
    echo "==> Allocation is ${ACTUAL_NODES} node(s), not the designed ${DESIGN_NODES}; EXP_NAME -> ${EXP_NAME}"
fi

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
WANDB_ENTITY_NAME="${WANDB_ENTITY_NAME:-hainanx}"
HF_TOKEN="$(read_required_token "$HOME/.hf_token")"

LHOTSE_RND_SEED="${1:-42}"

DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm

NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
MOUNTS="--container-mounts=${CODE_DIR}:/code,${RESULTS_DIR}:/results,${HFCACHE}:/hfcache,${LUSTRE}:${LUSTRE},${DATA_ROOT}:${DATA_ROOT},${NEMO_USERS}:${NEMO_USERS}"

read -r -d '' cmd <<EOF
echo "*******STARTING********" \
&& nvidia-smi \
&& echo "*** RECIPE: ${CONFIG_NAME} (DFW, SCRIPT banded | promptctl delays=${DELAY_CANDIDATES} cap=${CAP_PROB} punct=${PUNCT_PROB} | chunk ${CHUNK_SIZES} | delay ${DELAY}) ***" \
&& export WANDB_API_KEY=${WANDB} \
&& export WANDB_ENTITY=${WANDB_ENTITY_NAME} \
&& export HF_HOME="/hfcache/" \
&& export HF_TOKEN=${HF_TOKEN} \
&& export HF_HUB_OFFLINE=1 \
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
&& export PYTHONPATH="/code/.:\${PYTHONPATH}" \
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
    ++model.xattn.every=${XATTN_EVERY} \
    ++model.xattn.heads=${XATTN_HEADS} \
    ++model.xattn.num_rel=${XATTN_NUM_REL} \
    ++model.xattn.zero_init=out \
    ++model.xattn.encoder_window=[70,70] \
    ++model.xattn.left_chunks=1 \
    ++model.xattn.band_paths=${BAND_PATHS} \
    ++model.xattn.band_p_late=${BAND_P_LATE} \
    ++model.xattn.band_p_early=${BAND_P_EARLY} \
    +model.lora.task_type=CAUSAL_LM \
    +model.lora.r=${LORA_RANK} \
    +model.lora.lora_alpha=$((2 * LORA_RANK)) \
    +model.lora.lora_dropout=0.01 \
    "+model.lora.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]" \
    ++model.xattn_lr_mult=${XATTN_LR_MULT} \
    model.freeze_embed_tokens=true \
    model.freeze_llm_head=true \
    model.audio_history_chunks=0 \
    data.dataset.delay_candidates=${DELAY_CANDIDATES} \
    data.dataset.capitalization_prob=${CAP_PROB} \
    data.dataset.punctuation_prob=${PUNCT_PROB} \
    ++model.activation_checkpointing=${ACT_CKPT} \
    ++model.attn_backend=${ATTN_BACKEND} \
    data.dataset.num_delay_frames=${DELAY} \
    ${INIT_ARG} \
    "++init_from_ckpt_prefixes=[perception.]" \
    data.train_ds.input_cfg=${TRAIN_INPUT_CFG} \
    data.train_ds.num_workers=${NUM_WORKERS} \
    ++data.train_ds.pretokenize=${PRETOKENIZE} \
    ++data.train_ds.max_duration=${MAX_DURATION} \
    ++data.train_ds.bucket_duration_bins="${BUCKET_BINS}" \
    data.train_ds.bucket_batch_size="${BUCKET_BATCH_SIZE}" \
    ++model.val_chunk_size=${VAL_CHUNK_SIZE} \
    ++model.val_num_delay_frames=0 \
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
