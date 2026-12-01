#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:distill-slice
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
# ONE SLICE of the full-corpus distillation, on ONE node.
#
#   sbatch --array=0-47 launch/dfw_distill_slice.sh
#
# WHY MANY SMALL JOBS instead of one big allocation: a single-node job backfills
# almost immediately, whereas an 8-node job waits for 8 nodes to free at once.
# Submitting the whole array lets the scheduler run as many as the cluster can
# spare -- possibly all of them -- and each finishes independently.
#
# Slices are disjoint and balanced by AUDIO HOURS (not unit count: shards differ
# ~8x in size between corpora), so no two jobs ever touch the same unit and no
# cross-job claiming is needed. Within a node the 8 GPUs still claim
# dynamically from their own slice, which absorbs the size variance that a
# static per-GPU split would inherit.
#
# Sized from the measured 3,690 audio-h per node-hour: 346,580 h / 48 slices
# ~= 7,220 audio-h each ~= 2.0 h on one node. The 4h wall leaves 2x headroom.
#
# RESUBMIT THE SAME ARRAY to finish anything that ran out of time -- .done
# markers make each slice resume where it left off, and the partition is
# deterministic so a given index always owns the same units.
# ============================================================================
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"
CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
HEH=/lustre/fsw/portfolios/nemotron/users/heh

NEMO="${NEMO:-${P}/results/SpeechlmCmp/cmp_chat_rnnt1k_lb/averaged/top5-averaged.nemo}"
CFG="${CFG:-${HEH}/data_configs/granary_v2_en_full_d0.5_b0.5_dfw_qwen_aligned.yaml}"
OUTDIR="${OUTDIR:-${P}/distill/full}"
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
       --chunk ${CHUNK} --delay ${DELAY} --deadline-sec ${DEADLINE} \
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
