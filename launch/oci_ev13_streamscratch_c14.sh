#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 03:55:00
#SBATCH --time-min 02:00:00
#SBATCH -J nemotron_speechprod_asr:ev13_streamscratch_c14
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# Eval of oci_stream_chat_d0_scratch_n8 at chunk 14, delay 0.
# CACHE_DIR is the DFW-copied cache -- the OCI default resolves to the
# llmservice build, which differs on earnings22 and spgispeech and would
# silently reintroduce a ~0.05 macro offset.
# LUSTRE_BIND binds the fs at BOTH /scratch and /lustre: checkpoint configs
# carry absolute /lustre paths and are invisible with only /scratch bound.
export LUSTRE_BIND="/scratch:/scratch,/scratch:/lustre"
export OUTPUT_PREFIX="${OUTPUT_PREFIX:-/scratch/fsw/portfolios/nemotron/users/hainanx}"
export CODE_DIR="${CODE_DIR:-/scratch/fsw/portfolios/nemotron/users/hainanx/NeMo_SCRIPT_cc}"
export CONTAINER="${CONTAINER:-/scratch/fsw/portfolios/nemotron/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
export CACHE_DIR="/scratch/fsw/portfolios/nemotron/users/hainanx/leaderboard_cache_dfw"
export H_DIR="${H_DIR:-/scratch/fsw/portfolios/nemotron/users/heh}"
export PROJECT="${PROJECT:-SpeechlmScript2}"
export EXP_NAME="ev13_streamscratch_c14"
export RUN_AVERAGING=1
export EMIT_CHUNK_IDS=1
export PROMPT_CONTROL="${PROMPT_CONTROL:-1}"
export NUM_DELAY_FRAMES="0"
export CAPITALIZATION="${CAPITALIZATION:-1}"
export PUNCTUATION="${PUNCTUATION:-1}"
export FORCE_WORD_START="${FORCE_WORD_START:-1}"
export CHUNK_SIZE="14"
export EVAL_TAG="ev13_streamscratch_c14"
export MODEL_CLASS="${MODEL_CLASS:-nemo.collections.speechlm2.models.script_model.ScriptSTTModel}"
export SYSTEM_PROMPT="${SYSTEM_PROMPT:-You are doing streaming speech recognition. Given the transcript so far and the representation of the next audio chunk, output the words spoken in that chunk.}"
resolve_launch_dir() {
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    [[ -f "${CODE_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${CODE_DIR}/launch"; return; }
    echo "ERROR: cannot locate eval_leaderboard.sh" >&2; exit 1
}
exec bash "$(resolve_launch_dir)/eval_leaderboard.sh"
