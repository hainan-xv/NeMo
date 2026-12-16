#!/bin/bash
#SBATCH -A nemotron_speech_asr
#SBATCH -J nemotron_speech_asr:oci-gemma4e2b-script-heh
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
# ============================================================================
# OCI SCRIPT run that mimics the colleague's job setup (/lustre/.../users/heh/scripts/streaming_speechlm/oci_script_phpee_*.sh), to compare against
# oci_gemma4e2b_script.sh. SAME model recipe (config, LR, warmup, chunks, delay, prompt); only the input pipeline / infra changes:
#   1. data config  heh's ..._qwen_aligned_iad.yaml: 38% of the sampling weight read from Lustre (coreai_dlalgo_ci), 62% from s3://.
#                   Ours is 100% s3:// via AIStore. Same corpora and weights.
#   2. libraries    heh's lhotse checkout (2.0.0a6) and AIStore `main` first on PYTHONPATH, instead of the container's (AIStore SDK 1.22.1).
#   3. batch        4x our bucket batch sizes: ~100 s of audio per GPU per step instead of ~25 s. His recipe uses ~215-240 s per GPU but trains LoRA;
#                   full fine-tuning of 5.2B params holds ~28 GB of weights/grads/optimizer, so his sizes would likely OOM. 4x is an ESTIMATE
#                   (local profile: ~8 GB activations per 48 s of audio without checkpointing), not an OOM-optimizer result.
#   4. NCCL_RAS_ENABLE=0 as in his scripts.
# Confounded on purpose (all four changed together); it answers "does his setup train faster", not which piece helps.
# ============================================================================
# Gemma 4 E2B, SCRIPT -- batch, 4 node(s).   sbatch launch/dfw_gemma4e2b_script.sh
#
# Recipe shared by the two Gemma 4 E2B models of this project (independent of the joint CTC+SCRIPT work): pretrained Nemotron
# streaming encoder + base Gemma, trained with the LM loss only, no CTC, no warm start. They differ ONLY in the model class:
#   SCRIPT       dfw_gemma4e2b_script[_interactive].sh        config streaming_stt_gemma4_script.yaml
#   interleaved  dfw_gemma4e2b_interleaved[_interactive].sh   config streaming_stt_granary2_full_interleaved_gemma4.yaml
# and what that class needs (Gemma special tokens + compact template for interleaved). Identical: encoder chunked_limited [84, x]
# (x = chunk - 1 per batch; 84 % 14 == 84 % 28 == 84 % 42 == 0), chunks 14/28/42 drawn per batch, delay 3, LR 5e-5, warmup 2000,
# data, validation decode at chunk 28 over the whole 2k manifest, top-5 checkpoints on val_wer, and the same wandb metrics
# (train_loss, learning_rate, training_batch_wer, val_wer, val_wer_verbatim). WandB project SpeechlmGemma, entity hainanx.
# Needs the one-time setup (weights + transformers 5.x overlay): sbatch launch/dfw_setup_gemma4.sh
#
# SCRIPT: Gemma specifics live in nemo/collections/speechlm2/parts/gemma4.py (per-layer-embedding lookup, per-layer-type masks, softcap).
# ============================================================================
set -uo pipefail
mkdir -p slurm_out

CLUSTER=oci
GPUS_PER_NODE=8
LUSTRE=/lustre/fsw/portfolios/nemotron/users
HEH=/lustre/fsw/portfolios/nemotron/users/heh
MYDIR=${LUSTRE}/hainanx

CONTAINER="${CONTAINER:-/lustre/fsw/portfolios/llmservice/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
CODE_DIR="${CODE_DIR:-${MYDIR}/NeMo_SCRIPT_gemma}"   # fresh clone of branch SCRIPT_cc; the old OCI checkout has local edits that block sync
PROJECT_NAME="${PROJECT_NAME:-SpeechlmGemma}"
WANDB_ENTITY_NAME="${WANDB_ENTITY_NAME:-hainanx}"   # per user: runs stay under the hainanx entity (corporate token)

CONFIG_PATH=/code/examples/speechlm2/conf
CONFIG_NAME="${CONFIG_NAME:-streaming_stt_gemma4_script}"
EXP_NAME="${EXP_NAME:-oci_gemma4e2b_script_hehsetup_n4}"

MAX_STEPS="${MAX_STEPS:-500000}"
LR="${LR:-5e-5}"
WARMUP_STEPS="${WARMUP_STEPS:-2000}"
VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:-2000}"
CREATE_WANDB="${CREATE_WANDB:-true}"

CHUNK_SIZES="${CHUNK_SIZES:-[14,28,42]}"      # 80 ms frames: 1.12 / 2.24 / 3.36 s
VAL_CHUNK_SIZE="${VAL_CHUNK_SIZE:-28}"

DELAY="${DELAY:-3}"
DELAY_CANDIDATES="${DELAY_CANDIDATES:-[3]}"
CAP_PROB="${CAP_PROB:-0.5}"
PUNCT_PROB="${PUNCT_PROB:-0.5}"

MAX_DURATION="${MAX_DURATION:-20}"
BUCKET_BINS="${BUCKET_BINS:-[4.32,6.0,7.04,7.92,8.8,9.6,10.4,11.12,11.89,12.66,13.47,14.8,16.92,20.0]}"
# Sized like the Qwen3-4B arms (proven on this hardware): E2B has ~1.9B transformer + 0.4B embedding parameters and a
# 262k vocabulary, so the logit readout is chunked (LOGIT_CHUNK). NOT tuned for Gemma -- oomptimizer it before trusting it.
BUCKET_BATCH_SIZE="${BUCKET_BATCH_SIZE:-[24,20,16,16,12,12,12,12,8,8,8,8,8,4]}"
BRANCH_GROUP_SIZE="${BRANCH_GROUP_SIZE:-0}"
BRANCH_GROUP_TOKENS="${BRANCH_GROUP_TOKENS:-2000}"
LOGIT_CHUNK="${LOGIT_CHUNK:-1024}"
VAL_MAX_NEW_TOKENS="${VAL_MAX_NEW_TOKENS:-24}"
ACT_CKPT="${ACT_CKPT:-false}"
ATTN_BACKEND="${ATTN_BACKEND:-dense}"
# 4 workers per rank: DFW nodes have 128 CPUs, so 8 ranks x 8 workers starves the host.
NUM_WORKERS="${NUM_WORKERS:-4}"
PRETOKENIZE="${PRETOKENIZE:-false}"

PRETRAINED_LLM=${MYDIR}/pretrained_models/huggingface/google/gemma-4-E2B
# transformers 5.x overlay (the container's 4.57 has no Gemma 4); built by launch/dfw_setup_gemma4.sh
TF_OVERLAY=${MYDIR}/py_overlay/transformers5
PRETRAINED_ASR=${HEH}/pretrained_models/huggingface/nvidia/nemotron-speech-streaming-en-0.6b/nemotron-speech-streaming-en-0.6b.nemo
TRAIN_INPUT_CFG=${HEH}/data_configs/granary_v2_en_full_d0.5_b0.5_qwen_aligned_iad.yaml   # heh's: 38% Lustre / 62% s3 by weight
VAL_MANIFEST=${HEH}/data/mcv11_en_dev_aligned/mcv11_dev_clean_pcstrip_en_2k_qwen_aligned.json

for f in "$PRETRAINED_LLM/config.json" "$PRETRAINED_ASR" "$TRAIN_INPUT_CFG" "$VAL_MANIFEST"; do
    [[ -e "$f" ]] || { echo "ERROR: missing input: $f " >&2; exit 1; }
done

# A job on a different node count writes to a DIFFERENT EXP_NAME so an interactive probe can
# never resume from, or overwrite, the full run's checkpoints.
DESIGN_NODES="$(grep -m1 -E '^#SBATCH[[:space:]]+-N[[:space:]]+[0-9]+' "$0" 2>/dev/null | grep -oE '[0-9]+$' || true)"
DESIGN_NODES="${DESIGN_NODES:-2}"
ACTUAL_NODES="${SLURM_JOB_NUM_NODES:-$DESIGN_NODES}"
if [[ "${SKIP_NODE_SUFFIX:-0}" != "1" && "$ACTUAL_NODES" -ne "$DESIGN_NODES" ]]; then
    EXP_NAME="${EXP_NAME}_n${ACTUAL_NODES}"
    echo "==> Allocation is ${ACTUAL_NODES} node(s), not the designed ${DESIGN_NODES}; EXP_NAME -> ${EXP_NAME}"
fi

RESULTS_DIR=${MYDIR}/results/${PROJECT_NAME}/${EXP_NAME}
HFCACHE=${MYDIR}/hf_cache
mkdir -p "$RESULTS_DIR" "$HFCACHE"
OUTFILE=${RESULTS_DIR}/slurm-%j-%n.out
ERRFILE=${RESULTS_DIR}/error-%j-%n.out

read_required_token() {
    local path="$1"
    [[ -r "$path" ]] || { echo "ERROR: required token file is missing or unreadable: $path" >&2; exit 1; }
    tr -d '\r\n' < "$path"
}
WANDB="$(read_required_token "$HOME/.wandb_token")"
HF_TOKEN="$(read_required_token "$HOME/.hf_token")"
AIS_TOKEN="$(read_required_token "$HOME/.ais_authn_token")"

LHOTSE_RND_SEED="${1:-42}"

# Identity mounts: the data config holds ABSOLUTE lustre paths for manifests (nemotron/users/heh)
# and audio tars (llmservice_nemo_speechlm); both must resolve to the same string in the container.
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
MOUNTS="--container-mounts=/scratch:/scratch,${CODE_DIR}:/code,${RESULTS_DIR}:/results,${HFCACHE}:/hfcache,${HEH}/code/lhotse:/lhotse,${HEH}/code/aistore:/aistore"

# Do NOT enable xtrace: the command below contains expanded token values.
read -r -d '' cmd <<EOF
echo "*******STARTING********" \
&& nvidia-smi \
&& echo "*** RECIPE: ${CONFIG_NAME} (OCI, pure SCRIPT, Gemma 4 E2B | chunks ${CHUNK_SIZES} | enc [84,x] | delay=${DELAY}) ***" \
&& export WANDB_API_KEY=${WANDB} WANDB_ENTITY=${WANDB_ENTITY_NAME} \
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
&& ln -sfn /scratch /lustre 2>/dev/null || true \
&& export NCCL_RAS_ENABLE=0 \
&& export PYTHONPATH="${TF_OVERLAY}:/lhotse/.:/code/.:/aistore/python/.:\${PYTHONPATH}" \
&& cd /code \
&& git rev-parse HEAD \
&& python -c "import lhotse, aistore; print('lhotse', lhotse.__version__, 'aistore', aistore.__version__, lhotse.__file__)" \
&& python /code/examples/speechlm2/script_train.py \
    --config-path=${CONFIG_PATH} \
    --config-name=${CONFIG_NAME} \
    model.pretrained_llm=${PRETRAINED_LLM} \
    model.pretrained_asr=${PRETRAINED_ASR} \
    '++model.audio_open_token="<|audio>"' \
    '++model.audio_close_token="<audio|>"' \
    '++data.dataset.audio_open_token="<|audio>"' \
    '++data.dataset.audio_close_token="<audio|>"' \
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
    data.dataset.num_delay_frames=${DELAY} \
    ++model.val_num_delay_frames=${DELAY} \
    ++model.activation_checkpointing=${ACT_CKPT} \
    ++model.attn_backend=${ATTN_BACKEND} \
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
