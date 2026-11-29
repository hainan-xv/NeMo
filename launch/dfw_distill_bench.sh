#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:distill-bench
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 01:00:00
#SBATCH --time-min 00:20:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
# ============================================================================
# Benchmark + VERIFY the batched / numba distillation path.
#
# The original pass ran one utterance per forward and a Python anti-diagonal
# loop, so it was bound by kernel-launch overhead rather than arithmetic: a
# forward-only pass over a small RNN-T cost roughly what training a 1.7B model
# cost. This measures the rewrite and proves it did not change the output.
#
# ONE GPU, deliberately: a per-GPU rate is what scales, and the old run's
# 19.3 utts/s/GPU is the number to beat.
#
# Verification joins on utterance key against the ORIGINAL 1.99M-record
# sidecar, so it is insensitive to iteration order. Timestamps must be
# identical -- the rewrite is meant to be a pure speedup.
# ============================================================================
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"
CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"

NEMO="${NEMO:-${P}/results/SpeechlmCmp/cmp_chat_rnnt1k_lb/averaged/top5-averaged.nemo}"
CFG="${CFG:-${P}/distill/cfg/subset_orig.yaml}"
REF="${REF:-${P}/distill/distilled_alignments.jsonl}"
OUT="${OUT:-${P}/distill/bench_batched.jsonl}"
NUTTS="${NUTTS:-20000}"
BATCH_UTTS="${BATCH_UTTS:-32}"
CHUNK="${CHUNK:-14}"
DELAY="${DELAY:-3}"

NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${DATA_ROOT}:${DATA_ROOT},${NEMO_USERS}:${NEMO_USERS}"

read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" \
&& cd /code \
&& echo "=== BATCHED (batch_utts=${BATCH_UTTS}) ===" \
&& /usr/bin/time -f "WALL_BATCHED %e s" python /code/scripts/distill_alignments.py \
     --nemo ${NEMO} --input-cfg ${CFG} --out ${OUT} \
     --chunk ${CHUNK} --delay ${DELAY} --max-utts ${NUTTS} \
     --batch-utts ${BATCH_UTTS} --device cuda:0 \
&& echo "=== VERIFY vs batch-1 reference ===" \
&& python /code/scripts/verify_batched_distill.py --new ${OUT} --ref ${REF}
CMDEOF

srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
