#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 03:55:00
#SBATCH --time-min 02:00:00
#SBATCH -J nemotron_speechprod_asr:ev-q4b-offline-ctx70-c128-12012
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
set -euo pipefail

# Single offline-arm checkpoint, chunk 128, delay 0. Training ignored att_context_exact.
# Seven-corpus leaderboard. Immutable hard-link snapshot; never reads the live checkpoint directory.
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
export OUTPUT_PREFIX="${DFW}/hainanx"
export CODE_DIR="${OUTPUT_PREFIX}/NeMo_SCRIPT_cc"
export CONTAINER="${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh"
export CACHE_DIR="${OUTPUT_PREFIX}/leaderboard_cache"
export H_DIR="${DFW}/users/heh"
export PROJECT=SpeechlmScript2
export EXP_NAME=ev_q4b_offline_ctx70_c128_20261212T030400Z
export EVAL_TAG=ev_q4b_offline_ctx70_c128_20261212T030400Z
export RUN_AVERAGING=0
export FORCE_AVERAGE=0
export USE_LAST=0
unset CKPT STEP
export CHUNK_SIZE=128
export NUM_DELAY_FRAMES=0
export MAX_NEW_TOKENS=256
export PROMPT_CONTROL=1 CAPITALIZATION=1 PUNCTUATION=1 FORCE_WORD_START=1 EMIT_CHUNK_IDS=1
export MODEL_CLASS=nemo.collections.speechlm2.models.script_model.ScriptSTTModel
export SYSTEM_PROMPT="You are doing streaming speech recognition. Given the transcript so far and the representation of the next audio chunk, output the words spoken in that chunk."
# Pin the effective training behavior even if the config dataclass is fixed before this eval starts.
export CFG_OVERRIDES=att_context_exact=false
exec bash "${CODE_DIR}/launch/eval_leaderboard.sh"

