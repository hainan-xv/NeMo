#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:apply-vit
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -t 04:00:00
#SBATCH --time-min 00:30:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --output=slurm_out/%x=%j_%a --error=slurm_out/%x=%j_%a
# ============================================================================
# Apply the full-corpus distilled alignments into a COPY of the manifest tree.
#
#   sbatch --array=0-47 launch/dfw_apply_all.sh
#
# CPU ONLY -- this is a keyed join over JSONL, no model and no GPU. Running it
# on the GPU partition would hold 8 idle accelerators per node.
#
# One slice per array index, the same audio-hour-balanced partition the
# distillation used, so a slice owns exactly the shards it distilled. Resumable
# via .done markers; resubmit the array until it reports ALL_DONE.
#
# The shipped manifests are never touched: output lands under
# <out-root>/<original path minus leading slash>.
# ============================================================================
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"
CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
HEH=/lustre/fsw/portfolios/nemotron/users/heh

CFG="${CFG:-${HEH}/data_configs/granary_v2_en_full_d0.5_b0.5_dfw_qwen_aligned.yaml}"
PARTS="${PARTS:-${P}/distill/full_viterbi/parts}"
OUT_ROOT="${OUT_ROOT:-${P}/distill/full_manifests_viterbi}"
MARKS="${MARKS:-${P}/distill/full_apply_marks_viterbi}"
NUM_JOBS="${NUM_JOBS:-48}"
JOB_INDEX="${SLURM_ARRAY_TASK_ID:-${JOB_INDEX:-0}}"
DEADLINE="${DEADLINE:-13200}"

NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${DATA_ROOT}:${DATA_ROOT},${NEMO_USERS}:${NEMO_USERS}"

mkdir -p "${OUT_ROOT}" "${MARKS}"

read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" && cd /code \
&& python /code/scripts/apply_all.py \
     --input-cfg ${CFG} --parts-dir ${PARTS} --out-root ${OUT_ROOT} \
     --marks-dir ${MARKS} --num-jobs ${NUM_JOBS} --job-index ${JOB_INDEX} \
     --deadline-sec ${DEADLINE}
CMDEOF

srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
