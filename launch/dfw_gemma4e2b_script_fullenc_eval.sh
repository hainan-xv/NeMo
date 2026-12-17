#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 03:55:00
#SBATCH --time-min 02:00:00
#SBATCH -J nemotron_speechprod_asr:gemma4e2b-script-fullenc-eval
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
# BIDIRECTIONAL-encoder variant (parakeet [64,64], delay 0; see dfw_gemma4e2b_script_fullenc.sh). Open-ASR leaderboard eval of the pure-SCRIPT Gemma 4 E2B model at one decode chunk size, on the LATEST checkpoint
# (the rolling *-last.ckpt) read straight from the live results dir -- no averaging, no copies.
#   sbatch -J nemotron_speechprod_asr:gemma4e2b-script-eval-c28 launch/dfw_gemma4e2b_script_eval.sh 28     # 14 | 28 | 42
# The model trained at chunks [14,28,42] (multi-chunk), so all three are in-distribution; do not eval other sizes.
# AVERAGE=1 averages the top-5 instead (the harness then WRITES <exp>-averaged.ckpt into the live checkpoint dir and re-averages
# whenever a newer checkpoint appears -- only safe once training has stopped).
# Gemma 4 needs transformers >= 5.5, which the container lacks: PYTHONPATH_PREFIX puts the overlay built by dfw_setup_gemma4.sh first.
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
export PRETRAINED_LLM="${PRETRAINED_LLM:-${OUTPUT_PREFIX}/pretrained_models/huggingface/google/gemma-4-E2B}"
export PRETRAINED_ASR="${PRETRAINED_ASR:-${OUTPUT_PREFIX}/pretrained_models/nvidia/parakeet-tdt-0.6b-v2/parakeet-tdt-0.6b-v2.nemo}"   # non-streaming donor; [64,64] exact context comes from the checkpoint cfg

export CHUNK_SIZE="${1:-${CHUNK_SIZE:-14}}"
export EXP_NAME="${EXP_NAME:-gemma4e2b_script_fullenc_n4}"
# Default: harness averages the top-5 in-job (cached, atomic write; later chunks reuse it). LAST=1 -> rolling -last.ckpt instead.
if [[ "${LAST:-0}" == "1" ]]; then export RUN_AVERAGING=0 USE_LAST=1; else export RUN_AVERAGING=1; fi
# generate() rejects return_chunk_ids together with the state machine, so chunk ids are only recorded for the bulk decode.
if [[ "${STATE_MACHINE:-}" == "1" ]]; then export EMIT_CHUNK_IDS=""; else export EMIT_CHUNK_IDS=1; fi
# Same decode controls as the other SCRIPT evals; this arm trained with delay 0 (non-causal encoder) and cap/punct sampled at 0.5.
export PROMPT_CONTROL="${PROMPT_CONTROL:-1}"
export NUM_DELAY_FRAMES="${NUM_DELAY_FRAMES:-0}"
export CAPITALIZATION="${CAPITALIZATION:-1}"
export PUNCTUATION="${PUNCTUATION:-1}"
export FORCE_WORD_START="${FORCE_WORD_START:-1}"
export EVAL_TAG="${EXP_NAME}_c${CHUNK_SIZE}"
export MODEL_CLASS="${MODEL_CLASS:-nemo.collections.speechlm2.models.script_model.ScriptSTTModel}"
# The training system prompt (streaming_stt_gemma4_script.yaml data.dataset.system_prompt), same as the interleaved model.
# Training has no trailing pad (pad_extra_duration removed), so eval pads none either. Evals of checkpoints from BEFORE that change
# (old long prompt + 0.5 s pad) need SYSTEM_PROMPT and PAD_EXTRA_SECONDS=0.5 restored.
export PAD_EXTRA_SECONDS="${PAD_EXTRA_SECONDS:-0}"
export SYSTEM_PROMPT="${SYSTEM_PROMPT:-Transcribe the audio into text.}"

for p in "${CACHE_DIR}" "${PYTHONPATH_PREFIX}/transformers" "${PRETRAINED_LLM}/config.json" \
         "${OUTPUT_PREFIX}/results/${PROJECT}/${EXP_NAME}/${EXP_NAME}/checkpoints"; do
    [[ -e "$p" ]] || { echo "ERROR: missing ${p} (run launch/dfw_setup_gemma4.sh first)" >&2; exit 1; }
done
echo "==> Gemma 4 E2B pure SCRIPT, $([[ "${LAST:-0}" != "1" ]] && echo top-5 averaged || echo latest checkpoint), chunk ${CHUNK_SIZE}"

# sbatch copies $0 into Slurm's spool dir, so resolve siblings via SLURM_SUBMIT_DIR.
resolve_launch_dir() {
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}"; return; }
    [[ -f "${CODE_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${CODE_DIR}/launch"; return; }
    echo "ERROR: cannot locate eval_leaderboard.sh" >&2; exit 1
}
exec bash "$(resolve_launch_dir)/eval_leaderboard.sh"
