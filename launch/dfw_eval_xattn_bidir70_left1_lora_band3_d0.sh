#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 03:55:00
#SBATCH --time-min 02:00:00
#SBATCH -J nemotron_speechprod_asr:ev-q4b-xattn-left1-band3-d0
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
set -euo pipefail

# Seven-corpus leaderboard eval of the xattn model left1 + LoRA + K=3 band loss, bidir70, delay 0, averaged ckpt, chunk 14, delay 0.
# Decode conditions are the training ones (read from the run's exp_config.yaml): the data.dataset.system_prompt, prompt
# control on with the chunk size NOT named in the instruction, capitalization + punctuation on.
# The checkpoint records its own cfg, including model.xattn and its encoder_window [70, 70], so the encoder context is rebuilt as trained.
# MODEL_CLASS is XAttnSTTModel: the SCRIPT class would silently skip the adapters.
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
export OUTPUT_PREFIX="${DFW}/hainanx"
export CODE_DIR="${OUTPUT_PREFIX}/NeMo_SCRIPT_cc"
export CONTAINER="${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh"
export CACHE_DIR="${OUTPUT_PREFIX}/leaderboard_cache"
export H_DIR="${DFW}/users/heh"
export PROJECT=SpeechlmScript2
export EXP_NAME=qwen4b_c14_xattn_bidir70_left1_lora_band3_d0_dfw
export RUN_AVERAGING=1   # average the non-last ckpts kept by the run (cached)
export FORCE_AVERAGE=0 USE_LAST=0
export FORCE_AVERAGE=0
export CHUNK_SIZE=14
export NUM_DELAY_FRAMES=0   # full-context encoder: never a delay
export MAX_NEW_TOKENS=64
export PROMPT_CONTROL=1 FORCE_WORD_START=1 EMIT_CHUNK_IDS=1
export CAPITALIZATION="${CAPITALIZATION:-1}" PUNCTUATION="${PUNCTUATION:-1}"   # env override: sbatch --export=ALL,PUNCTUATION=0
export MODEL_CLASS=nemo.collections.speechlm2.models.xattn_stt_model.XAttnSTTModel
export SYSTEM_PROMPT="You are doing streaming speech recognition. Given the transcript so far and the representation of the next audio chunk, output the words spoken in that chunk."
exec bash "${CODE_DIR}/launch/eval_leaderboard.sh"
