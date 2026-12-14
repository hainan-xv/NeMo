#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 03:55:00
#SBATCH --time-min 02:00:00
#SBATCH -J nemotron_speechprod_asr:ev-q4b-stream-c42-avg5fi
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
set -euo pipefail

# Streaming multichunk model (trained chunks 14/28/42, delays 1-4); decode at delay 3, no context override (training had none).
# Average all snapshotted ckpts at or after the step cutoff (stream >=150k, offline >=60k); see snapshot.json.
# run's retained checkpoints, taken 2026-12-12 ~15:00 PST (stream steps 98k,86k,76k,62k,60k)). Seven-corpus leaderboard.
# Decode conditions verified against the run's exp_config.yaml: system prompt, pad_extra 0.5,
# prompt_control on, prompt_include_chunk_size=false (read from the checkpoint cfg).
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
export OUTPUT_PREFIX="${DFW}/hainanx"
export CODE_DIR="${OUTPUT_PREFIX}/NeMo_SCRIPT_cc"
export CONTAINER="${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh"
export CACHE_DIR="${OUTPUT_PREFIX}/leaderboard_cache"
export H_DIR="${DFW}/users/heh"
export PROJECT=SpeechlmScript2
export EXP_NAME=ev_q4b_stream_avg5_20261214T1017Z
export EVAL_TAG=ev_q4b_stream_avg5_20261214T1017Z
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
exec bash "${CODE_DIR}/launch/eval_leaderboard.sh"
