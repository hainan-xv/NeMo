#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:distill-vit
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 04:00:00
#SBATCH --time-min 00:30:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j_%a --error=slurm_out/%x=%j_%a
#SBATCH --exclude=pool0-00407,pool0-01815
# ============================================================================
# FULL-CORPUS VITERBI alignments from the FRAME-LEVEL teacher.
#
#   sbatch --array=0-47 launch/dfw_distill_vit_slice.sh
#
# Two changes from the chunk-level pass that produced 5.46:
#
#  1. BEST PATH, not marginal argmax. Independent argmaxes of the per-token
#     marginals do not lie on any single path and came out non-monotonic for
#     0.87% of adjacent word pairs. Chunk quantisation hid nearly all of it
#     (0.0007% survived corpus-wide at chunk 14) but it grows as chunks shrink
#     -- 0.355% at chunk 2 -- exactly the regime multi-chunk training needs.
#
#  2. FRAME-LEVEL teacher. nemotron-speech-streaming is a plain RNNTJoint, so
#     its lattice resolves to 80ms encoder frames rather than 1.12s chunks. The
#     timestamps are therefore chunk-size agnostic: a drop-in replacement for
#     the aligner's, with the dataset's own delay/chunk rules applied on top.
#
# No tolerance blending with the aligner's timestamps: mixing the two timelines
# reintroduced inversions (1.228%) even though the path itself is monotonic, and
# a blended result is not the Viterbi alignment. Verified on AMI: 0 inversions.
#
# Writes to a SEPARATE out-dir, so the chunk-level data behind the 5.46 result
# stays intact and the two can be compared.
# ============================================================================

set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"
CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
HEH=/lustre/fsw/portfolios/nemotron/users/heh

NEMO="${NEMO:-${HEH}/pretrained_models/huggingface/nvidia/nemotron-speech-streaming-en-0.6b/nemotron-speech-streaming-en-0.6b.nemo}"
CFG="${CFG:-${HEH}/data_configs/granary_v2_en_full_d0.5_b0.5_dfw_qwen_aligned.yaml}"
OUTDIR="${OUTDIR:-${P}/distill/full_viterbi}"
NUM_JOBS="${NUM_JOBS:-48}"
JOB_INDEX="${SLURM_ARRAY_TASK_ID:-${JOB_INDEX:-0}}"
CHUNK="${CHUNK:-14}"
DELAY="${DELAY:-3}"
NW="${NW:-8}"
DEADLINE="${DEADLINE:-13200}"

NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${DATA_ROOT}:${DATA_ROOT},${NEMO_USERS}:${NEMO_USERS}"

mkdir -p "${OUTDIR}/logs"

read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" \
&& NW=${NW} \
&& cd /code \
&& for g in \$(seq 0 \$((NW-1))); do \
     CUDA_VISIBLE_DEVICES=\$g python /code/scripts/distill_all.py \
       --nemo ${NEMO} --input-cfg ${CFG} --out-dir ${OUTDIR} \
       --num-jobs ${NUM_JOBS} --job-index ${JOB_INDEX} \
       --teacher frame --frame 0.08 --deadline-sec ${DEADLINE} \
       --device cuda:0 > ${OUTDIR}/logs/slice${JOB_INDEX}_g\$g.log 2>&1 & \
   done; wait; \
   echo "=== slice ${JOB_INDEX} ==="; \
   grep -ahE '^RESULT|^==> slice' ${OUTDIR}/logs/slice${JOB_INDEX}_g*.log | tail -8; \
   if ! grep -qhE '^RESULT' ${OUTDIR}/logs/slice${JOB_INDEX}_g*.log; then \
     echo "ERROR: no worker produced a RESULT -- every worker in this slice died"; \
     grep -ahE 'Error|Traceback|argparse' ${OUTDIR}/logs/slice${JOB_INDEX}_g*.log | tail -5; \
     exit 1; \
   fi
CMDEOF

srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
