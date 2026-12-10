#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:lbavg-cmp_script_fullctx_distil
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 04:00:00
#SBATCH --time-min 02:00:00
#SBATCH --exclusive
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --mail-type=FAIL
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815

# ============================================================================
# STEP-MATCHED WER + EMISSION LATENCY -- distilled-v2 arm @ step 8000 -- STEP-MATCHED to distil (6.59) and ctl (6.74)
#
# EMIT_CHUNK_IDS=1 makes the driver record rec["chunks"] = [[chunk_index,text]],
# which scripts/emission_latency.py turns into the average emission chunk-id per
# word. generate() returns only the concatenated hypothesis, so this CANNOT be
# recovered after the fact -- the run has to be made with the flag on.
#
# Distillation rewrites WHICH chunk a word belongs to, so emission chunk-id is
# the metric that directly reflects what the treatment changed. Both arms decode
# at chunk 14, so avg_chunk is comparable between them (it is NOT comparable
# across chunk sizes -- a 2-frame chunk inflates indices ~7x by construction).
#
# Fresh EXP_NAME, not a rerun of the earlier lbcorr_* probes: the results path is
# <exp>/eval_<ckpt_ts>/<decode_label> and the ckpt mtime is unchanged, so reusing
# the old name would overwrite the WER numbers already collected.
#
# TOP-5 AVERAGED, matching how the 5.83/5.60 board numbers were produced.
# Reads the _lb SNAPSHOT dir, not the live training dir: the arm is still
# running with save_top_k=5 so its checkpoint set rotates, and the harness
# also WRITES <exp>-averaged.ckpt into the directory it reads.
# ============================================================================
set -euo pipefail
mkdir -p slurm_out

DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
export OUTPUT_PREFIX="${OUTPUT_PREFIX:-${DFW}/hainanx}"
export CODE_DIR="${CODE_DIR:-${OUTPUT_PREFIX}/NeMo_SCRIPT_cc}"
export CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
export CACHE_DIR="${CACHE_DIR:-${OUTPUT_PREFIX}/leaderboard_cache}"
export H_DIR="${H_DIR:-${DFW}/users/heh}"
export PROJECT="${PROJECT:-SpeechlmCmp}"

export EXP_NAME="cmp_script_fullctx_distil_lb"
export RUN_AVERAGING=1
export EMIT_CHUNK_IDS=1

export PROMPT_CONTROL="${PROMPT_CONTROL:-1}"
export NUM_DELAY_FRAMES="${NUM_DELAY_FRAMES:-3}"
export CAPITALIZATION="${CAPITALIZATION:-1}"
export PUNCTUATION="${PUNCTUATION:-1}"
export FORCE_WORD_START="${FORCE_WORD_START:-1}"
export EVAL_TAG="${EVAL_TAG:-cmp_script_fullctx_distil_avg5}"
export CHUNK_SIZE="${CHUNK_SIZE:-14}"
# The checkpoint carries full_context, so generate() hands the decoder a chunk
# spanning the whole utterance. A per-chunk token budget would truncate every
# hypothesis; this must be large enough for a complete transcript.
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
export MODEL_CLASS="${MODEL_CLASS:-nemo.collections.speechlm2.models.script_model.ScriptSTTModel}"
export SYSTEM_PROMPT="${SYSTEM_PROMPT:-You are doing streaming speech recognition. Given the transcript so far and the representation of the next audio chunk, output the words spoken in that chunk.}"

if [[ ! -d "${CACHE_DIR}" ]] || [[ -z "$(ls -A "${CACHE_DIR}" 2>/dev/null)" ]]; then
    echo "ERROR: leaderboard cache is empty or missing at ${CACHE_DIR}" >&2; exit 1
fi

echo "==> WER + emission latency: cmp_script_fullctx_distil TOP-5 AVERAGED"
echo "    averaging: TOP-5 from ${EXP_NAME}/checkpoints   chunk: ${CHUNK_SIZE}   emit_chunk_ids: ON"

# sbatch copies $0 into Slurm's spool dir, so resolve siblings via SLURM_SUBMIT_DIR.
resolve_launch_dir() {
    if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
        [[ -f "${SLURM_SUBMIT_DIR}/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}"; return; }
        [[ -f "${SLURM_SUBMIT_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    fi
    local here; here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    [[ -f "${here}/eval_leaderboard.sh" ]] && { echo "${here}"; return; }
    [[ -f "${CODE_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${CODE_DIR}/launch"; return; }
    echo "ERROR: cannot locate eval_leaderboard.sh" >&2; exit 1
}
exec bash "$(resolve_launch_dir)/eval_leaderboard.sh"
