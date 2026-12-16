#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 03:55:00
#SBATCH --time-min 02:00:00
#SBATCH -J nemotron_speechprod_asr:gemma4e2b-interleaved-lb
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
# Open-ASR leaderboard eval of the INTERLEAVED Gemma 4 E2B model (StreamingSTTModel, driver speechlm_leaderboard_eval.py).
#   sbatch -J nemotron_speechprod_asr:gemma4e2b-interleaved-lb-fsm launch/dfw_gemma4e2b_interleaved_lb.sh      # STATE_MACHINE=1 default
#   STATE_MACHINE=0 sbatch --export=ALL -J ...-chunked launch/dfw_gemma4e2b_interleaved_lb.sh
# NOT averaged: the run keeps only the best-val_acc checkpoint (step 10k) plus the rolling last, so there is nothing to average
# over -- eval the last (a snapshot COPY in _lb; a later save cannot overwrite it mid-eval). Trained at chunk 14 ONLY, so only
# chunk 14 is evaluated (single-chunk arms collapse at other sizes). The decode mode changes the results dir (_sm suffix).
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
export OUTPUT_PREFIX="${OUTPUT_PREFIX:-${DFW}/hainanx}"
export CODE_DIR="${CODE_DIR:-${OUTPUT_PREFIX}/NeMo_SCRIPT_cc}"
export CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
export CACHE_DIR="${CACHE_DIR:-${OUTPUT_PREFIX}/leaderboard_cache}"
export H_DIR="${H_DIR:-${DFW}/users/heh}"
export PROJECT="${PROJECT:-SpeechlmGemma}"
export PYTHONPATH_PREFIX="${PYTHONPATH_PREFIX:-${OUTPUT_PREFIX}/py_overlay/transformers5}"
PRETRAINED_LLM="${PRETRAINED_LLM:-${OUTPUT_PREFIX}/pretrained_models/huggingface/google/gemma-4-E2B}"
PRETRAINED_ASR="${PRETRAINED_ASR:-${DFW}/users/heh/pretrained_models/huggingface/nvidia/nemotron-speech-streaming-en-0.6b/nemotron-speech-streaming-en-0.6b.nemo}"

export EXP_NAME="dfw_gemma4e2b_interleaved_n2_lb"
export CHUNK_SIZE=14
export CKPT="${CKPT:-${OUTPUT_PREFIX}/results/${PROJECT}/${EXP_NAME}/${EXP_NAME}/checkpoints/step=20000-last.ckpt}"
export EVAL_DRIVER=speechlm_leaderboard_eval.py
export MODEL_CLASS=nemo.collections.speechlm2.models.streaming_stt_model.StreamingSTTModel
export SYSTEM_PROMPT="${SYSTEM_PROMPT:-Transcribe the audio into text.}"   # data.dataset.system_prompt of the interleaved config
export EVAL_TAG="gemma4e2b_interleaved_c14"
export STATE_MACHINE="${STATE_MACHINE:-1}"

EXTRA="--emit_delay_frames 0 --pretrained_llm ${PRETRAINED_LLM} --pretrained_asr ${PRETRAINED_ASR} --streaming_embs"
[[ "$STATE_MACHINE" == "1" ]] && EXTRA="${EXTRA} --state_machine"
export EXTRA_EVAL_ARGS="${EXTRA}"

for p in "${CACHE_DIR}" "${PYTHONPATH_PREFIX}/transformers" "${PRETRAINED_LLM}/config.json" "${CKPT}"; do
    [[ -e "$p" ]] || { echo "ERROR: missing ${p} (run launch/dfw_gemma4e2b_lb_snapshot.sh first)" >&2; exit 1; }
done
echo "==> Gemma 4 E2B interleaved, chunk 14, STATE_MACHINE=${STATE_MACHINE}, ckpt ${CKPT}"

resolve_launch_dir() {
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}"; return; }
    [[ -f "${CODE_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${CODE_DIR}/launch"; return; }
    echo "ERROR: cannot locate eval_leaderboard.sh" >&2; exit 1
}
exec bash "$(resolve_launch_dir)/eval_leaderboard.sh"
