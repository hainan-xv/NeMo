#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --time-min 02:00:00
#SBATCH -t 03:55:00
#SBATCH -J nemotron_speechprod_asr:ev7_joint_fullctx_s46k
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
# Dec-7 eval round. Source arm: cmp_script_joint_fullctx_distil @ step 46000, decoded at delay 3.
# Own snapshot dir so checkpoint rotation cannot delete it mid-eval and so the
# results path cannot collide with another decode of the same arm.
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
export OUTPUT_PREFIX="${OUTPUT_PREFIX:-${DFW}/hainanx}"
export CODE_DIR="${CODE_DIR:-${OUTPUT_PREFIX}/NeMo_SCRIPT_cc}"
export CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
export CACHE_DIR="${CACHE_DIR:-${OUTPUT_PREFIX}/leaderboard_cache}"
export H_DIR="${H_DIR:-${DFW}/users/heh}"
export PROJECT="${PROJECT:-SpeechlmCmp}"
export EXP_NAME="ev7_joint_fullctx_s46k"
# No STEP=: eval_leaderboard resolves STEP as "step=N.ckpt", which never matches our
# "step=N-val_wer=X.ckpt" naming. The snapshot dir holds exactly ONE checkpoint,
# so auto-resolution picks it unambiguously.
export RUN_AVERAGING=0
export EMIT_CHUNK_IDS=1
export PROMPT_CONTROL="${PROMPT_CONTROL:-1}"
export NUM_DELAY_FRAMES="3"
export CAPITALIZATION="${CAPITALIZATION:-1}"
export PUNCTUATION="${PUNCTUATION:-1}"
export FORCE_WORD_START="${FORCE_WORD_START:-1}"
export CHUNK_SIZE="${CHUNK_SIZE:-14}"
export CFG_OVERRIDES="full_context=true"
export EVAL_TAG="ev7_joint_fullctx_s46k"
export MODEL_CLASS="${MODEL_CLASS:-nemo.collections.speechlm2.models.script_model.ScriptSTTModel}"
export SYSTEM_PROMPT="${SYSTEM_PROMPT:-You are doing streaming speech recognition. Given the transcript so far and the representation of the next audio chunk, output the words spoken in that chunk.}"
resolve_launch_dir() {
    if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
        [[ -f "${SLURM_SUBMIT_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    fi
    [[ -f "${CODE_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${CODE_DIR}/launch"; return; }
    echo "ERROR: cannot locate eval_leaderboard.sh" >&2; exit 1
}
exec bash "$(resolve_launch_dir)/eval_leaderboard.sh"
