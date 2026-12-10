#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 03:55:00
#SBATCH --time-min 02:00:00
#SBATCH -J nemotron_speechprod_asr:oci_ev12i_streamd0_c42
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# CROSS-GRID REPRODUCIBILITY: same AVERAGED checkpoint as DFW, so the model is
# byte-identical and any WER difference isolates to the eval environment.
# DFW reference: ev12i_streamd3_c42 = 5.25, ev12i_streamd0_c42 = 5.48 (chunk 42).
#
# Two OCI-specific fixes:
#  1. LUSTRE_BIND=/scratch:/scratch -- /lustre is a SYMLINK to /scratch here, so
#     the default /lustre/fsw:/lustre/fsw bind has an unresolvable destination.
#     All paths below are therefore written in /scratch form.
#  2. pretrained_asr override -- the checkpoint was trained on DFW and its cfg
#     names a DFW donor path that does not exist here; without this the loader
#     falls through to HuggingFace and dies with HFValidationError.
export LUSTRE_BIND="/scratch:/scratch,/scratch:/lustre"
export OUTPUT_PREFIX="${OUTPUT_PREFIX:-/scratch/fsw/portfolios/nemotron/users/hainanx}"
export CODE_DIR="${CODE_DIR:-/scratch/fsw/portfolios/nemotron/users/hainanx/NeMo_SCRIPT_cc}"
export CONTAINER="${CONTAINER:-/scratch/fsw/portfolios/nemotron/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
export CACHE_DIR="${CACHE_DIR:-/scratch/fsw/portfolios/llmservice/users/hainanx/leaderboard_cache}"
export H_DIR="${H_DIR:-/scratch/fsw/portfolios/nemotron/users/heh}"
export PROJECT="${PROJECT:-SpeechlmScript2}"
export EXP_NAME="oci_ev12i_streamd0_c42"
export RUN_AVERAGING=0
export EMIT_CHUNK_IDS=1
export PROMPT_CONTROL="${PROMPT_CONTROL:-1}"
export NUM_DELAY_FRAMES="0"
export CAPITALIZATION="${CAPITALIZATION:-1}"
export PUNCTUATION="${PUNCTUATION:-1}"
export FORCE_WORD_START="${FORCE_WORD_START:-1}"
export CHUNK_SIZE="42"
export CFG_OVERRIDES="pretrained_asr=/scratch/fsw/portfolios/nemotron/users/heh/pretrained_models/huggingface/nvidia/nemotron-speech-streaming-en-0.6b/nemotron-speech-streaming-en-0.6b.nemo"
export EVAL_TAG="oci_ev12i_streamd0_c42"
export MODEL_CLASS="${MODEL_CLASS:-nemo.collections.speechlm2.models.script_model.ScriptSTTModel}"
export SYSTEM_PROMPT="${SYSTEM_PROMPT:-You are doing streaming speech recognition. Given the transcript so far and the representation of the next audio chunk, output the words spoken in that chunk.}"
resolve_launch_dir() {
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    [[ -f "${CODE_DIR}/launch/eval_leaderboard.sh" ]] && { echo "${CODE_DIR}/launch"; return; }
    echo "ERROR: cannot locate eval_leaderboard.sh" >&2; exit 1
}
exec bash "$(resolve_launch_dir)/eval_leaderboard.sh"
