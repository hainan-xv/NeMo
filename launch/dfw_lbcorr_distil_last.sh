#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:lbcorr-distil_last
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
# VAL_WER-vs-LEADERBOARD CORRELATION PROBE -- distilled arm, LATEST ckpt (val_wer 0.1861 @ step 68000)
#
# Does val_wer predict leaderboard WER WITHIN a run? Across arms it does not
# (r=-0.004 over 11 arms), but that comparison is contaminated by vocabulary
# size. These four evals hold vocab, architecture, objective and schedule fixed
# and vary only WHICH checkpoint is scored:
#
#   *_best  the lowest-val_wer checkpoint   (ctl 0.1227 @6k, distil 0.1174 @8k)
#   *_last  the newest -last.ckpt           (ctl 0.1939, distil 0.1861 @68k)
#
# val_wer says best is MUCH better than last. If the leaderboard disagrees, the
# val_wer plateau is an artifact of MCV11 and must not be used to stop a run.
#
# SINGLE checkpoint, NOT a top-5 average: CKPT= makes eval_leaderboard.sh set
# RUN_AVERAGING=0. Averaging would blur the very distinction being measured.
#
# Evaluated from a hard-linked SNAPSHOT in distil_corr/, because both arms are
# still training and rewrite -last.ckpt continuously.
#
# Decode knobs mirror cmp_script_distil.yaml's validation settings exactly
# (val_chunk_size 14, val_num_delay_frames 3, cap/punct true), so the
# leaderboard number describes the same operating point val_wer does.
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

# Distinct EXP_NAME per probe so the four result trees cannot overwrite one
# another -- the dataset-less results path has collided before.
export EXP_NAME="lbcorr_distil_last"
export CKPT="${CKPT:-${OUTPUT_PREFIX}/results/SpeechlmCmp/distil_corr/distil_last.ckpt}"
export RUN_AVERAGING=0

export PROMPT_CONTROL="${PROMPT_CONTROL:-1}"
export NUM_DELAY_FRAMES="${NUM_DELAY_FRAMES:-3}"
export CAPITALIZATION="${CAPITALIZATION:-1}"
export PUNCTUATION="${PUNCTUATION:-1}"
export FORCE_WORD_START="${FORCE_WORD_START:-1}"
export EVAL_TAG="${EVAL_TAG:-lbcorr_distil_last}"
export CHUNK_SIZE="${CHUNK_SIZE:-14}"
export MODEL_CLASS="${MODEL_CLASS:-nemo.collections.speechlm2.models.script_model.ScriptSTTModel}"
export SYSTEM_PROMPT="${SYSTEM_PROMPT:-You are doing streaming speech recognition. Given the transcript so far and the representation of the next audio chunk, output the words spoken in that chunk.}"

if [[ ! -f "${CKPT}" ]]; then
    echo "ERROR: snapshot checkpoint missing: ${CKPT}" >&2
    exit 1
fi
if [[ ! -d "${CACHE_DIR}" ]] || [[ -z "$(ls -A "${CACHE_DIR}" 2>/dev/null)" ]]; then
    echo "ERROR: leaderboard cache is empty or missing at ${CACHE_DIR}" >&2
    exit 1
fi

echo "==> val_wer/leaderboard correlation probe: distil_last"
echo "    ckpt:       ${CKPT}"
echo "    chunk_size: ${CHUNK_SIZE}   averaging: OFF"

# sbatch copies $0 into Slurm's spool dir, so resolve siblings via SLURM_SUBMIT_DIR.
resolve_launch_dir() {
    if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
        [[ -f "${SLURM_SUBMIT_DIR}/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}"; return; }
        [[ -f "${SLURM_SUBMIT_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    fi
    local here; here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    [[ -f "${here}/eval_leaderboard.sh" ]] && { echo "${here}"; return; }
    [[ -f "${CODE_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${CODE_DIR}/launch"; return; }
    echo "ERROR: cannot locate eval_leaderboard.sh" >&2
    exit 1
}
exec bash "$(resolve_launch_dir)/eval_leaderboard.sh"
