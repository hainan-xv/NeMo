#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 03:55:00
#SBATCH --time-min 02:00:00
#SBATCH -J nemotron_speechprod_asr:lf-q4b-masks-c42
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
set -euo pipefail

# Masks arm (init from stream_mc_chat 236k; normal/no_history/no_audio 50/25/25), average of 5 ckpts 2k..10k (snapshot ev_q4b_masks_avg5_20261214T2010Z); chunk 42, delay 3. Long-audio LibriSpeech concatenations m001..m032 (64/128 min OOM for every arm).
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
export OUTPUT_PREFIX="${DFW}/hainanx"
export CODE_DIR="${OUTPUT_PREFIX}/NeMo_SCRIPT_cc"
export CONTAINER="${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh"
export CACHE_DIR="${OUTPUT_PREFIX}/leaderboard_cache_long"
export H_DIR="${DFW}/users/heh"
export PROJECT=SpeechlmScript2
export EXP_NAME=ev_q4b_masks_avg5_20261214T2010Z
export EVAL_TAG=ev_q4b_masks_avg5_20261214T2010Z
export RUN_AVERAGING=1
export FORCE_AVERAGE=0
export USE_LAST=0
unset CKPT STEP
export CHUNK_SIZE=42
export NUM_DELAY_FRAMES=3
export MAX_NEW_TOKENS=192
export PROMPT_CONTROL=1 CAPITALIZATION=1 PUNCTUATION=1 FORCE_WORD_START=1 EMIT_CHUNK_IDS=1
export MODEL_CLASS=nemo.collections.speechlm2.models.script_model.ScriptSTTModel
export SYSTEM_PROMPT="You are doing streaming speech recognition. Given the transcript so far and the representation of the next audio chunk, output the words spoken in that chunk."
export DATASETS="librispeech_longform:m001 librispeech_longform:m002 librispeech_longform:m004 librispeech_longform:m008 librispeech_longform:m016 librispeech_longform:m032"
exec bash "${CODE_DIR}/launch/eval_leaderboard.sh"
