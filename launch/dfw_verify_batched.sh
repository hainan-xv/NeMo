#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:verify-batched
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -t 00:40:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# ============================================================================
# Characterise how the batched distillation output differs from the batch-1 run.
#
# Pure comparison of two JSONLs already on disk -- no GPU, no model. Reports the
# drift distribution in CHUNK units: a flip of exactly one chunk means an argmax
# changed between two near-tied chunks, which batched matmul reduction order can
# cause. Multi-chunk or ragged drifts would mean the batched path is wrong.
# ============================================================================
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"
CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
NEW="${NEW:-${P}/distill/bench_batched.jsonl}"
REF="${REF:-${P}/distill/distilled_alignments.jsonl}"
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW}"
read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" && cd /code \
&& python /code/scripts/verify_batched_distill.py --new ${NEW} --ref ${REF} --chunk 14 --frame 0.08
CMDEOF
srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
