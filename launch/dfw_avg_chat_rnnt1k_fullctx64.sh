#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:avg-chat-rnnt1k-fullctx64
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --mem=200G
#SBATCH -t 01:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815

# ============================================================================
# Average the TOP-5 checkpoints (by val_wer) of the full-context [64,64] CHAT RNN-T 1k arm on the grid and STOP --
# no eval here. The averaged .nemo is then copied down and scored locally with launch/eval_local.sh chat_fullctx64.
#
#   sbatch launch/dfw_avg_chat_rnnt1k_fullctx64.sh
#
# Output: ${RUN_DIR}/averaged/top5-averaged.nemo, i.e.
#   /lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr/hainanx/results/SpeechlmCmp/chat_rnnt1k_fullctx64_n2/averaged/
#
# The averaging itself runs on CPU (average_model_checkpoints.py, trainer.accelerator=cpu), so this goes to the cpu partition
# with no GPU request. The arm is still training with save_top_k, so eval_chat.sh hard-links the
# selected checkpoints before reading them (see "PIN the selected checkpoints" there).
#
# Averaging CONSTRUCTS the model from the training config, so the overrides below must match training:
# loss_type=rnnt (the checkpoint's hyper_parameters are cross-checked and a mismatch aborts).
#
# ENV  TOPK (default 5)   FORCE_AVERAGE=1 to rebuild an existing .nemo
# ============================================================================
set -euo pipefail

mkdir -p slurm_out

DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
export OUTPUT_PREFIX="${OUTPUT_PREFIX:-${DFW}/hainanx}"
export CODE_DIR="${CODE_DIR:-${OUTPUT_PREFIX}/NeMo_SCRIPT_cc}"
export CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
export H_DIR="${H_DIR:-${DFW}/users/heh}"
export PROJECT="${PROJECT:-SpeechlmCmp}"
# Mounted so the averaging step can reach the tokenizer (an unmounted path is read as a hub repo id).
export EXTRA_MOUNTS="${EXTRA_MOUNTS:-${DFW}:${DFW}}"

export ARM_EXP_NAME=chat_rnnt1k_fullctx64_n2
export ARM_CONFIG_NAME=cmp_chat_rnnt1k_fullctx64
export ARM_TOKENIZER_DIR="${DFW}/hainanx/results/SpeechlmCmp/cmp_chat_rnnt1k/tokenizer"
export ARM_MODEL_OVERRIDES="model.loss_type=rnnt"
export TOPK="${TOPK:-5}"
export FORCE_AVERAGE="${FORCE_AVERAGE:-0}"
export AVERAGE_ONLY=1

# Under sbatch $0 is a copy in Slurm's spool dir, and on a REQUEUE SLURM_SUBMIT_DIR can be the scratch root.
resolve_launch_dir() {
    if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
        [[ -f "${SLURM_SUBMIT_DIR}/eval_chat.sh" ]] && { echo "${SLURM_SUBMIT_DIR}"; return; }
        [[ -f "${SLURM_SUBMIT_DIR}/launch/eval_chat.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    fi
    [[ -f "${CODE_DIR}/launch/eval_chat.sh" ]] && { echo "${CODE_DIR}/launch"; return; }
    echo "ERROR: cannot locate eval_chat.sh" >&2
    exit 1
}
exec bash "$(resolve_launch_dir)/eval_chat.sh"
