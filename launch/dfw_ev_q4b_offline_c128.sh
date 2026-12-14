#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 03:55:00
#SBATCH --time-min 02:00:00
#SBATCH -J nemotron_speechprod_asr:ev-q4b-offline-c128
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
# Eval of stream_distil_c14_28_42_b4 at chunk 14, delay 3 (matches how the arm trains).
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
export OUTPUT_PREFIX="${OUTPUT_PREFIX:-${DFW}/hainanx}"
export CODE_DIR="${CODE_DIR:-${OUTPUT_PREFIX}/NeMo_SCRIPT_cc}"
export CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
export CACHE_DIR="${CACHE_DIR:-${OUTPUT_PREFIX}/leaderboard_cache}"
export H_DIR="${H_DIR:-${DFW}/users/heh}"
export PROJECT="${PROJECT:-SpeechlmScript2}"
# Snapshot dir for the Qwen3-4B multichunk streaming arm
# (stream_qwen4b_multichunk, DFW, CHAT/distilled alignment, chunks [14,28,42],
# delay 3). Checkpoints are hard-linked in by the submitting step; this is NOT
# the training dir, so the eval can never disturb the live run.
# Offline arm trained at chunk 128 (10.24s). MAX_NEW_TOKENS raised 64 -> 256:
# a 10s chunk holds ~9x the speech of a 1.12s one, and the default cap would
# truncate every chunk and score the cap instead of the model.
# Snapshot dir; the *-last.ckpt of qwen4b_offline_precomp_c128_dfw is hard-linked in.
export EXP_NAME="ev_q4b_offline_c128"
# NO averaging: at 54k steps this arm is still descending and its 56k
# checkpoint regressed (0.0962 -> 0.1036), so a top-5 average would span
# 42k-56k and drag in a worse model. Averaging an early arm cost 0.76 WER
# once before. The single best checkpoint is hard-linked in instead.
export RUN_AVERAGING=0
# "latest checkpoint": pick the rolling *-last.ckpt rather than best-by-val_wer.
export USE_LAST=1
export MAX_NEW_TOKENS="256"
export EMIT_CHUNK_IDS=1
export PROMPT_CONTROL="${PROMPT_CONTROL:-1}"
export NUM_DELAY_FRAMES="0"
export CAPITALIZATION="${CAPITALIZATION:-1}"
export PUNCTUATION="${PUNCTUATION:-1}"
export FORCE_WORD_START="${FORCE_WORD_START:-1}"
export CHUNK_SIZE="128"
export EVAL_TAG="ev_q4b_offline_c128"
export MODEL_CLASS="${MODEL_CLASS:-nemo.collections.speechlm2.models.script_model.ScriptSTTModel}"
export SYSTEM_PROMPT="${SYSTEM_PROMPT:-You are doing streaming speech recognition. Given the transcript so far and the representation of the next audio chunk, output the words spoken in that chunk.}"
resolve_launch_dir() {
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    [[ -f "${CODE_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${CODE_DIR}/launch"; return; }
    echo "ERROR: cannot locate eval_leaderboard.sh" >&2; exit 1
}
exec bash "$(resolve_launch_dir)/eval_leaderboard.sh"
