#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 03:55:00
#SBATCH --time-min 02:00:00
#SBATCH -J nemotron_speechprod_asr:gemma4e2b-interleaved-eval
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
# Open-ASR leaderboard eval of the INTERLEAVED Gemma 4 E2B model (StreamingSTTModel, driver speechlm_leaderboard_eval.py), on an
# top-5 average done in-job by the harness; chunk 14|28|42 as positional arg (trained multi-chunk); state machine by default.
#   sbatch -J nemotron_speechprod_asr:gemma4e2b-interleaved-eval-c28 launch/dfw_gemma4e2b_interleaved_eval.sh 28
# STATE_MACHINE=0 gives bulk-prefill (worse: 9.04 vs 6.80 macro at chunk 14 on the old run); the mode changes the results dir (_sm suffix). Gemma 4 needs the transformers overlay.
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

export EXP_NAME="${EXP_NAME:-gemma4e2b_interleaved_n4}"
export CHUNK_SIZE="${1:-${CHUNK_SIZE:-14}}"     # 14 | 28 | 42 (trained multi-chunk)
export RUN_AVERAGING=1   # harness averages the top-5 in-job; later chunks reuse the cached file
export EVAL_DRIVER=speechlm_leaderboard_eval.py
export MODEL_CLASS=nemo.collections.speechlm2.models.streaming_stt_model.StreamingSTTModel
export SYSTEM_PROMPT="${SYSTEM_PROMPT:-Transcribe the audio into text.}"   # data.dataset.system_prompt of the interleaved config
export EVAL_TAG="${EXP_NAME}_c${CHUNK_SIZE}"
export PAD_EXTRA_SECONDS="${PAD_EXTRA_SECONDS:-0}"   # trained without trailing pad
export STATE_MACHINE="${STATE_MACHINE:-1}"

EXTRA="--emit_delay_frames 0 --pretrained_llm ${PRETRAINED_LLM} --pretrained_asr ${PRETRAINED_ASR} --streaming_embs"
[[ "$STATE_MACHINE" == "1" ]] && EXTRA="${EXTRA} --state_machine"
export EXTRA_EVAL_ARGS="${EXTRA}"

for p in "${CACHE_DIR}" "${PYTHONPATH_PREFIX}/transformers" "${PRETRAINED_LLM}/config.json"; do
    [[ -e "$p" ]] || { echo "ERROR: missing ${p}" >&2; exit 1; }
done
echo "==> Gemma 4 E2B interleaved, chunk ${CHUNK_SIZE}, STATE_MACHINE=${STATE_MACHINE}"

resolve_launch_dir() {
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}"; return; }
    [[ -f "${CODE_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${CODE_DIR}/launch"; return; }
    echo "ERROR: cannot locate eval_leaderboard.sh" >&2; exit 1
}
exec bash "$(resolve_launch_dir)/eval_leaderboard.sh"
