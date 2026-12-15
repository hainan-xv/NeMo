#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:gemma4e2b-branch-dfw-i2
#SBATCH -p interactive
#SBATCH -N 2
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
# ============================================================================
# GEMMA 4 E2B variant of the joint CTC + SCRIPT branch recipe (dfw_joint_ctc_script_branch_interactive.sh): the LLM is
# google/gemma-4-E2B instead of Qwen3-0.6B. Needs the one-time setup job (weights + transformers 5.x overlay):
#   sbatch launch/dfw_setup_gemma4.sh
# Warm start takes ONLY perception.* and ctc_head.* from the Qwen-based phase-1 donor (init_from_ckpt_prefixes), so the
# donor's LLM tensors cannot touch Gemma. See nemo/collections/speechlm2/parts/gemma4.py for what Gemma changes.
#
# FAST + SLOW: CTC head (fast) + SCRIPT (slow) on ONE shared cache-aware encoder, PLUS a SCRIPT-only
# stack of extra Conformer layers ([70,13], chunks of 14) on top of the CTC encoder's frames. The
# encoder below trains on CTC loss alone; the stack and LLM side train on SCRIPT loss alone.
#
#   sbatch launch/dfw_gemma4e2b_script_branch_interactive.sh
#
# Config: streaming_stt_granary2_full_joint_ctc_script_fastslow.yaml (read its header).
#   encoder  nemotron-speech-streaming-en-0.6b, FIXED chunked_limited [70,1], 80 ms frames (no stacking yet)
#   slow     Qwen3-0.6B + SCRIPT, chunks 14/28/42 frames (80 ms), delay 3, cased + PnC
#   fast     Linear -> CTC over the CHAT 1k SentencePiece, cased + punctuated like SCRIPT
#   loss     L_script + CTC_LOSS_WEIGHT * L_ctc, summed every step
# Fresh start: pretrained encoder + base Qwen3-0.6B only; no warm start.
#
# WandB: training_batch_wer / val_wer (SCRIPT) next to training_batch_wer_ctc / val_wer_ctc (CTC);
# train_loss_script / train_loss_ctc; train_ctc_infeasible_frac (utterances CTC could not align).
# ============================================================================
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
CONFIG_NAME="${CONFIG_NAME:-streaming_stt_granary2_full_joint_ctc_script_fastslow}"
EXP_NAME="${EXP_NAME:-dfw_gemma4e2b_script_branch4_n2}"   # distinct from the 4-node arm: same dir would resume/overwrite it

MAX_STEPS="${MAX_STEPS:-500000}"
LR="${LR:-5e-5}"
WARMUP_STEPS="${WARMUP_STEPS:-2000}"
# true: SCRIPT gradient flows into the shared trunk (both losses train it). The two HEADS own their top layers:
#   CTC branch    = the encoder's last CTC_BRANCH_LAYERS layers, [70,1] (identical to the old encoder tail)
#   SCRIPT stack  = SCRIPT_STACK_LAYERS extra layers, [70,13]
SCRIPT_GRAD_TO_ENCODER="${SCRIPT_GRAD_TO_ENCODER:-true}"
# Extra SCRIPT-only Conformer layers (wider look-ahead) over the shared trunk's frames.
# [70,13] = chunks of 14 frames (=the smallest SCRIPT chunk) with 5 chunks of left context.
CTC_BRANCH_LAYERS="${CTC_BRANCH_LAYERS:-4}"
SCRIPT_STACK_LAYERS="${SCRIPT_STACK_LAYERS:-4}"
SCRIPT_STACK_CONTEXT="${SCRIPT_STACK_CONTEXT:-[70,13]}"
VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:-2000}"
CREATE_WANDB="${CREATE_WANDB:-true}"

CHUNK_SIZES="${CHUNK_SIZES:-[14,28,42]}"      # 80 ms frames: 1.12 / 2.24 / 3.36 s
VAL_CHUNK_SIZE="${VAL_CHUNK_SIZE:-28}"
CTC_LOSS_WEIGHT="${CTC_LOSS_WEIGHT:-1.0}"
CTC_TOKENIZER="${CTC_TOKENIZER:-${MYDIR}/tokenizers/chat_1k_spe/tokenizer.model}"

DELAY="${DELAY:-3}"
DELAY_CANDIDATES="${DELAY_CANDIDATES:-[3]}"
CAP_PROB="${CAP_PROB:-0.5}"
PUNCT_PROB="${PUNCT_PROB:-0.5}"

MAX_DURATION="${MAX_DURATION:-20}"
BUCKET_BINS="${BUCKET_BINS:-[4.32,6.0,7.04,7.92,8.8,9.6,10.4,11.12,11.89,12.66,13.47,14.8,16.92,20.0]}"
# Sized like the Qwen3-4B arms (proven on this hardware): E2B has ~1.9B transformer + 0.4B embedding parameters and a
# 262k vocabulary, so the logit readout is chunked (LOGIT_CHUNK). NOT tuned for Gemma -- oomptimizer it before trusting it.
BUCKET_BATCH_SIZE="${BUCKET_BATCH_SIZE:-[12,9,8,7,6,6,5,5,4,4,4,3,3,2]}"
BRANCH_GROUP_SIZE="${BRANCH_GROUP_SIZE:-0}"
BRANCH_GROUP_TOKENS="${BRANCH_GROUP_TOKENS:-2000}"
LOGIT_CHUNK="${LOGIT_CHUNK:-1024}"
VAL_MAX_NEW_TOKENS="${VAL_MAX_NEW_TOKENS:-24}"
ACT_CKPT="${ACT_CKPT:-true}"
ATTN_BACKEND="${ATTN_BACKEND:-dense}"
# 4 workers per rank: DFW nodes have 128 CPUs, so 8 ranks x 8 workers starves the host.
NUM_WORKERS="${NUM_WORKERS:-4}"
PRETOKENIZE="${PRETOKENIZE:-false}"

PRETRAINED_LLM=${MYDIR}/pretrained_models/huggingface/google/gemma-4-E2B
# transformers 5.x overlay (the container's 4.57 has no Gemma 4); built by launch/dfw_setup_gemma4.sh
TF_OVERLAY=${MYDIR}/py_overlay/transformers5
PRETRAINED_ASR=${HEH}/pretrained_models/huggingface/nvidia/nemotron-speech-streaming-en-0.6b/nemotron-speech-streaming-en-0.6b.nemo
TRAIN_INPUT_CFG=${HEH}/data_configs/granary_v2_en_full_d0.5_b0.5_dfw_qwen_aligned.yaml
VAL_MANIFEST=${HEH}/data/mcv11_en_dev_aligned/mcv11_dev_clean_pcstrip_en_2k_qwen_aligned.json

for f in "$CTC_TOKENIZER" "$PRETRAINED_LLM/config.json" "$PRETRAINED_ASR" "$TRAIN_INPUT_CFG" "$VAL_MANIFEST"; do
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

# Warm start (weights only, optimizer/schedule fresh) from a phase-1 CTC-only run. The default is
# the 4-node phase-1 arm's LATEST last.ckpt. That file keeps being overwritten while the arm runs,
# so it is snapshotted ONCE (cp -n) under ckpt_backup/ and the snapshot is what init_from_ckpt reads:
# an auto.sh resubmission then initialises from the same weights, not from a moved target.
# INIT_CKPT=none trains from scratch. Hydra cannot parse "=" in a value, hence the clean-named symlink.
P1_CKPT_DIR=${MYDIR}/results/SpeechlmScript2/dfw_joint_ctc_phase1_pnc_q06/dfw_joint_ctc_phase1_pnc_q06/checkpoints
# Same step-19958 phase-1 weights as dfw_joint_ctc_script_from_p1_q06_n2, so this arm and the other joint arms differ ONLY in
# the head-specific branches (this arm lets both losses train the shared trunk). Use INIT_CKPT=latest for the newest phase-1 last.ckpt.
INIT_CKPT="${INIT_CKPT-${MYDIR}/results/SpeechlmScript2/ckpt_backup/dfw_joint_ctc_script_from_p1_q06_n2_init.ckpt}"
INIT_ARG=""
if [[ "${INIT_CKPT}" == "none" || -z "${INIT_CKPT}" ]]; then
    echo "==> NO warm start: training from scratch"
else
    SNAP=${MYDIR}/results/SpeechlmScript2/ckpt_backup/${EXP_NAME}_init.ckpt
    if [[ ! -e "$SNAP" ]]; then
        if [[ "${INIT_CKPT}" == "latest" ]]; then
            INIT_CKPT="$(ls -t "${P1_CKPT_DIR}"/*-last.ckpt 2>/dev/null | head -1)"
        fi
        if [[ -z "${INIT_CKPT}" || ! -e "${INIT_CKPT}" ]]; then
            echo "ERROR: warm-start checkpoint not found (${INIT_CKPT:-no *-last.ckpt in ${P1_CKPT_DIR}})" >&2
            exit 1
        fi
        mkdir -p "$(dirname "$SNAP")"
        cp -n "$INIT_CKPT" "$SNAP.tmp" && mv "$SNAP.tmp" "$SNAP"
        echo "==> snapshotted ${INIT_CKPT} -> ${SNAP}"
    fi
    INIT_LINK=${MYDIR}/init_ckpts/${EXP_NAME}_init.ckpt
    mkdir -p "$(dirname "$INIT_LINK")"
    ln -sfn "$SNAP" "$INIT_LINK"
    echo "==> warm start: ${INIT_LINK} -> ${SNAP}"
    INIT_ARG="++init_from_ckpt=${INIT_LINK}"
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

LHOTSE_RND_SEED="${1:-42}"

# Identity mounts: the data config holds ABSOLUTE lustre paths for manifests (nemotron/users/heh)
# and audio tars (llmservice_nemo_speechlm); both must resolve to the same string in the container.
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
MOUNTS="--container-mounts=${CODE_DIR}:/code,${RESULTS_DIR}:/results,${HFCACHE}:/hfcache,${LUSTRE}:${LUSTRE},${DATA_ROOT}:${DATA_ROOT},${NEMO_USERS}:${NEMO_USERS}"

# Do NOT enable xtrace: the command below contains expanded token values.
read -r -d '' cmd <<EOF
echo "*******STARTING********" \
&& nvidia-smi \
&& echo "*** RECIPE: ${CONFIG_NAME} (DFW, CTC fast + SCRIPT slow, shared encoder | ctc_w=${CTC_LOSS_WEIGHT} | chunks ${CHUNK_SIZES} | enc [70,1] | delay=${DELAY}) ***" \
&& export WANDB_API_KEY=${WANDB} \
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
&& export PYTHONPATH="${TF_OVERLAY}:/code/.:\${PYTHONPATH}" \
&& cd /code \
&& git rev-parse HEAD \
&& python /code/examples/speechlm2/script_train.py \
    --config-path=${CONFIG_PATH} \
    --config-name=${CONFIG_NAME} \
    model.pretrained_llm=${PRETRAINED_LLM} \
    model.pretrained_asr=${PRETRAINED_ASR} \
    ${INIT_ARG} \
    '++init_from_ckpt_prefixes=[perception.,ctc_head.]' \
    '++model.audio_open_token="<|audio>"' \
    '++model.audio_close_token="<audio|>"' \
    '++data.dataset.audio_open_token="<|audio>"' \
    '++data.dataset.audio_close_token="<audio|>"' \
    model.ctc.tokenizer_model=${CTC_TOKENIZER} \
    ++model.ctc.loss_weight=${CTC_LOSS_WEIGHT} \
    ++model.ctc.script_grad_to_encoder=${SCRIPT_GRAD_TO_ENCODER} \
    ++model.ctc.branch_layers=${CTC_BRANCH_LAYERS} \
    ++model.ctc.script_stack.layers=${SCRIPT_STACK_LAYERS} \
    ++model.ctc.script_stack.att_context_size=${SCRIPT_STACK_CONTEXT} \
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
    ++exp_manager.wandb_logger_kwargs.project=${PROJECT_NAME}
EOF

srun -o "$OUTFILE" -e "$ERRFILE" --container-image="$CONTAINER" $MOUNTS bash -c "${cmd}"
