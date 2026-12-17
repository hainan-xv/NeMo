#!/bin/bash
#SBATCH -A nemotron_speech_asr
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 03:55:00
#SBATCH --time-min 02:00:00
#SBATCH -J nemotron_speech_asr:oci-gemma4e2b-script-fullenc-eval
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# Open-ASR leaderboard eval (DFW harness, same scorer and DFW-copied cache as the DFW Gemma evals) of the BIDIRECTIONAL (parakeet [64,64], delay 0) SCRIPT Gemma 4 E2B model on OCI,
# top-5 averaged in-job by the harness.   sbatch -J nemotron_speech_asr:oci-gemma4e2b-script-fullenc-eval-c28 launch/oci_gemma4e2b_script_fullenc_eval.sh 28    # 14 | 28 | 42
# Default partition is interactive (2-node cap per user); pass `-p batch -t 04:00:00` for fan-out. Later chunks of a model that is still
# TRAINING should set CKPT=<exp>-averaged.ckpt (explicit CKPT disables averaging) so every chunk scores the same average.
# Gemma 4 needs the transformers overlay (PYTHONPATH_PREFIX).
set -euo pipefail
mkdir -p slurm_out
MY=/scratch/fsw/portfolios/nemotron/users/hainanx
HEH=/scratch/fsw/portfolios/nemotron/users/heh
# LUSTRE_BIND binds the fs at BOTH /scratch and /lustre: checkpoint configs carry absolute /lustre paths.
export LUSTRE_BIND="/scratch:/scratch,/scratch:/lustre"
export OUTPUT_PREFIX="${OUTPUT_PREFIX:-${MY}}"
export CODE_DIR="${CODE_DIR:-${MY}/NeMo_SCRIPT_gemma}"
export CONTAINER="${CONTAINER:-${HEH}/containers/nemo-26.02-streaming-speechlm.sqsh}"
export CACHE_DIR="${CACHE_DIR:-${MY}/leaderboard_cache_dfw}"   # DFW-copied cache: the OCI default differs on earnings22/spgispeech
export H_DIR="${H_DIR:-${HEH}}"
export PROJECT="${PROJECT:-SpeechlmGemma}"
export PYTHONPATH_PREFIX="${PYTHONPATH_PREFIX:-${MY}/py_overlay/transformers5}"
export PRETRAINED_LLM="${PRETRAINED_LLM:-${MY}/pretrained_models/huggingface/google/gemma-4-E2B}"
export PRETRAINED_ASR="${PRETRAINED_ASR:-${MY}/pretrained_models/nvidia/parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2.nemo}"
export CHUNK_SIZE="${1:-${CHUNK_SIZE:-14}}"
export EXP_NAME="${EXP_NAME:-oci_gemma4e2b_script_fullenc_n4}"
export RUN_AVERAGING=1
export EVAL_TAG="${EXP_NAME}_c${CHUNK_SIZE}"
export PAD_EXTRA_SECONDS="${PAD_EXTRA_SECONDS:-0}"
export SYSTEM_PROMPT="${SYSTEM_PROMPT:-Transcribe the audio into text.}"
export MODEL_CLASS="${MODEL_CLASS:-nemo.collections.speechlm2.models.script_model.ScriptSTTModel}"
if [[ "${STATE_MACHINE:-}" == "1" ]]; then export EMIT_CHUNK_IDS=""; else export EMIT_CHUNK_IDS=1; fi
export PROMPT_CONTROL="${PROMPT_CONTROL:-1}"
export NUM_DELAY_FRAMES="${NUM_DELAY_FRAMES:-0}"
export CAPITALIZATION="${CAPITALIZATION:-1}"
export PUNCTUATION="${PUNCTUATION:-1}"
export FORCE_WORD_START="${FORCE_WORD_START:-1}"

for p in "${CACHE_DIR}" "${PYTHONPATH_PREFIX}/transformers" "${PRETRAINED_LLM}/config.json" "${PRETRAINED_ASR}" \
         "${OUTPUT_PREFIX}/results/${PROJECT}/${EXP_NAME}/${EXP_NAME}/checkpoints"; do
    [[ -e "$p" ]] || { echo "ERROR: missing ${p}" >&2; exit 1; }
done
echo "==> the BIDIRECTIONAL (parakeet [64,64], delay 0) SCRIPT Gemma 4 E2B model on OCI, top-5 averaged, chunk ${CHUNK_SIZE}"
# sbatch copies $0 into Slurm's spool dir, so resolve siblings via SLURM_SUBMIT_DIR.
resolve_launch_dir() {
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}"; return; }
    [[ -f "${CODE_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${CODE_DIR}/launch"; return; }
    echo "ERROR: cannot locate eval_leaderboard.sh" >&2; exit 1
}
exec bash "$(resolve_launch_dir)/eval_leaderboard.sh"
