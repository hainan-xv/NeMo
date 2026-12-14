#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 03:55:00
#SBATCH --time-min 02:00:00
#SBATCH -J nemotron_speechprod_asr:ev-q4b-off-c64
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
set -euo pipefail

# Offline exact-context model: delay 0, att_context_exact=true (training used [70,70] exact), single trained chunk size.
# Single checkpoint step 20000 (hard-link snapshot); early arm so no averaging.
# Decode conditions verified against the run's exp_config.yaml: system prompt, pad_extra 0.5,
# prompt_control on, prompt_include_chunk_size=false (read from the checkpoint cfg).
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
export OUTPUT_PREFIX="${DFW}/hainanx"
export CODE_DIR="${OUTPUT_PREFIX}/NeMo_SCRIPT_cc"
export CONTAINER="${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh"
export CACHE_DIR="${OUTPUT_PREFIX}/leaderboard_cache"
export H_DIR="${DFW}/users/heh"
export PROJECT=SpeechlmScript2
export EXP_NAME=ev_q4b_off_c64_s20k_20261213
export EVAL_TAG=ev_q4b_off_c64_s20k_20261213
export RUN_AVERAGING=0
export FORCE_AVERAGE=0
export USE_LAST=0
export CKPT=$(ls /lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr/hainanx/results/SpeechlmScript2/ev_q4b_off_c64_s20k_20261213/ev_q4b_off_c64_s20k_20261213/checkpoints/step=20000-*.ckpt | head -1)
export CHUNK_SIZE=64
export NUM_DELAY_FRAMES=0
export MAX_NEW_TOKENS=128
export PROMPT_CONTROL=1 CAPITALIZATION=1 PUNCTUATION=1 FORCE_WORD_START=1 EMIT_CHUNK_IDS=1
export MODEL_CLASS=nemo.collections.speechlm2.models.script_model.ScriptSTTModel
export SYSTEM_PROMPT="You are doing streaming speech recognition. Given the transcript so far and the representation of the next audio chunk, output the words spoken in that chunk."
export CFG_OVERRIDES=att_context_exact=true
exec bash "${CODE_DIR}/launch/eval_leaderboard.sh"
