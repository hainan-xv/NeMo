#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:qwen4b-c14-twostream-lora-dfw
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
# SCRIPT with a TWO-STREAM LOWER STACK + LoRA (run B), chunk 14.
#
# Same recipe as dfw_qwen4b_stream_mc_chat.sh (Qwen3-4B, nemotron-speech-streaming encoder, DISTILLED granary-v2
# alignments, delay 3, prompt-control delays [1,2,3,4], bucketed batches) with exactly these differences:
#   * CHUNK_SIZES=[14] (the base was multi-chunk [14,28,42]); plain SCRIPT layout, NO window compression;
#   * LOWER LAYERS ARE TWO DISJOINT STREAMS: for layers [0, LOCAL_LAYERS) text never reads audio and audio reads only
#     its own branch's audio (modality_local_layers + modality_text_blind); the streams meet at layer LOCAL_LAYERS.
#   * The frozen LLM is shared by both streams. Text runs on the unchanged weights; audio runs on the same weights PLUS
#     a rank-64 LoRA on q,k,v,o,gate,up,down applied at AUDIO positions only (text rows are bit-identical to the frozen
#     LLM). In layers [32, 36) the LoRA applies to every position. The whole LLM body is frozen except the LoRA
#     (train_top_layers=0); the encoder/adapter/projector train. Embeddings and lm_head frozen.
#   * The LLM is the PRETRAINED Qwen3-4B (frozen where stated), not the base run's finetuned one. Only the audio side
#     (perception: encoder, adapter, projector) is warm-started from the base run's 5-checkpoint average, via
#     init_from_ckpt_prefixes=[perception.]. WARMUP_STEPS is 2000 (the base used 10000) because the LLM side starts cold.
#   * WANDB entity pinned to hainanx.
# Compare against the base run at chunk 14, not its multi-chunk average. val_wer is the c14 MCV11 dev set.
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
EXP_NAME="${EXP_NAME:-qwen4b_c14_twostream_lora_dfw}"

MAX_STEPS="${MAX_STEPS:-500000}"
LR="${LR:-1e-4}"

VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:-2000}"
DELAY="${DELAY:-3}"
WARMUP_STEPS="${WARMUP_STEPS:-2000}"
# Qwen3-4B has 36 decoder layers; the top 4 are shared, the lower 32 are two disjoint streams.
LOCAL_LAYERS="${LOCAL_LAYERS:-32}"
CREATE_WANDB="${CREATE_WANDB:-true}"

MAX_DURATION="${MAX_DURATION:-20}"
BUCKET_BINS="${BUCKET_BINS:-[4.32,6.0,7.04,7.92,8.8,9.6,10.4,11.12,11.89,12.66,13.47,14.8,16.92,20.0]}"
BUCKET_BATCH_SIZE="${BUCKET_BATCH_SIZE:-[12,9,8,7,6,6,5,5,4,4,4,3,3,2]}"
CHUNK_SIZES="${CHUNK_SIZES:-[14]}"
VAL_CHUNK_SIZE="${VAL_CHUNK_SIZE:-14}"

BRANCH_GROUP_SIZE="${BRANCH_GROUP_SIZE:-0}"
BRANCH_GROUP_TOKENS="${BRANCH_GROUP_TOKENS:-2000}"
LOGIT_CHUNK="${LOGIT_CHUNK:-1024}"
JOINT_LAYERS="${JOINT_LAYERS:-28}"
VAL_MAX_NEW_TOKENS="${VAL_MAX_NEW_TOKENS:-24}"

DELAY_CANDIDATES="${DELAY_CANDIDATES:-[1,2,3,4]}"
CAP_PROB="${CAP_PROB:-0.5}"
PUNCT_PROB="${PUNCT_PROB:-0.5}"
ACT_CKPT="${ACT_CKPT:-true}"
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
    ++model.modality_local_layers=${LOCAL_LAYERS} \
    ++model.modality_text_blind=true \
    ++model.modality_lora_rank=64 \
    ++model.modality_lora_alpha=128 \
    ++model.train_top_layers=0 \
    model.freeze_embed_tokens=true \
    model.freeze_llm_head=true \
    model.audio_history_chunks=0 \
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
    ${INIT_ARG} \
    "++init_from_ckpt_prefixes=[perception.]" \
    data.train_ds.input_cfg=${TRAIN_INPUT_CFG} \
    data.train_ds.num_workers=${NUM_WORKERS} \
    ++data.train_ds.pretokenize=${PRETOKENIZE} \
    ++data.train_ds.max_duration=${MAX_DURATION} \
    ++data.train_ds.bucket_duration_bins="${BUCKET_BINS}" \
    data.train_ds.bucket_batch_size="${BUCKET_BATCH_SIZE}" \
    ++model.val_chunk_size=${VAL_CHUNK_SIZE} \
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
