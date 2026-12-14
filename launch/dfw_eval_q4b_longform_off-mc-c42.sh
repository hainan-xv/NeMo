#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 03:55:00
#SBATCH --time-min 02:00:00
#SBATCH -J nemotron_speechprod_asr:lf-q4b-off-mc-c42
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
set -euo pipefail

# Offline exact-context model: delay 0, att_context_exact=true (training used [70,70] exact), single trained chunk size.
# Average the 5 snapshotted checkpoints (RUN_AVERAGING=1 over an immutable hard-link snapshot of the
# run's retained checkpoints, steps 12k-20k, taken 2026-12-12 ~20:00 PST). Seven-corpus leaderboard.
# Decode conditions verified against the run's exp_config.yaml: system prompt, pad_extra 0.5,
# prompt_control on, prompt_include_chunk_size=false (read from the checkpoint cfg).
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
export OUTPUT_PREFIX="${DFW}/hainanx"
export CODE_DIR="${OUTPUT_PREFIX}/NeMo_SCRIPT_cc"
export CONTAINER="${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh"
export CACHE_DIR="${OUTPUT_PREFIX}/leaderboard_cache_long"
export H_DIR="${DFW}/users/heh"
export PROJECT=SpeechlmScript2
export EXP_NAME=ev_q4b_off_mc_avg5_20261214T0217Z
export EVAL_TAG=ev_q4b_off_mc_avg5_20261214T0217Z
export RUN_AVERAGING=1
export FORCE_AVERAGE=0
export USE_LAST=0
unset CKPT STEP
export CHUNK_SIZE=42
export NUM_DELAY_FRAMES=0
export MAX_NEW_TOKENS=192
export PROMPT_CONTROL=1 CAPITALIZATION=1 PUNCTUATION=1 FORCE_WORD_START=1 EMIT_CHUNK_IDS=1
export MODEL_CLASS=nemo.collections.speechlm2.models.script_model.ScriptSTTModel
export SYSTEM_PROMPT="You are doing streaming speech recognition. Given the transcript so far and the representation of the next audio chunk, output the words spoken in that chunk."
export CFG_OVERRIDES=att_context_exact=true
export DATASETS="librispeech_longform:m001 librispeech_longform:m002 librispeech_longform:m004 librispeech_longform:m008 librispeech_longform:m016 librispeech_longform:m032 librispeech_longform:m064 librispeech_longform:m128"
exec bash "${CODE_DIR}/launch/eval_leaderboard.sh"
