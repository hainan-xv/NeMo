#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:distill-align
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 04:00:00
#SBATCH --time-min 00:30:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
# ============================================================================
# Distil word->chunk alignments from cmp_chat_rnnt1k's RNN-T posteriors over the
# 2,302-hour controlled subset.
#
# Writes a SIDECAR JSONL, never touching the shared manifests every other arm
# reads. MAX_UTTS>0 makes this a smoke run.
# ============================================================================
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"
CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"

NEMO="${NEMO:-${P}/results/SpeechlmCmp/cmp_chat_rnnt1k_lb/averaged/top5-averaged.nemo}"
CFG="${CFG:-${P}/distill/cfg/subset_orig.yaml}"
OUT="${OUT:-${P}/distill/distilled_alignments.jsonl}"
MAX_UTTS="${MAX_UTTS:-0}"
# chunk 14 and delay are this arm's OWN geometry; using any other would make the
# distilled timestamps a units mismatch rather than a better alignment.
CHUNK="${CHUNK:-14}"
# Must match the SCRIPT arms' forced_alignment.num_delay_frames, or "agreement"
# would be computed under a different convention than training uses.
DELAY="${DELAY:-3}"

# Mounts copied from dfw_cmp_script.sh. The manifests live under
# /lustre/fsw/portfolios/nemotron/USERS/heh, which is NOT under the project tree
# -- without NEMO_USERS the loader reports "No such file" for a manifest that is
# plainly on disk, which is how the first smoke run failed. DATA_ROOT carries the
# audio tars, on the llmservice portfolio.
NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${DATA_ROOT}:${DATA_ROOT},${NEMO_USERS}:${NEMO_USERS}"
# One process per GPU; each writes its own .part and they are concatenated.
NSHARD="${NSHARD:-8}"
read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" \
&& NSHARD=${NSHARD} \
&& cd /code \
&& mkdir -p \$(dirname ${OUT}) \
&& for g in \$(seq 0 \$((NSHARD-1))); do \
     CUDA_VISIBLE_DEVICES=\$g python /code/scripts/distill_alignments.py \
       --nemo ${NEMO} --input-cfg ${CFG} --out ${OUT}.part\$g \
       --chunk ${CHUNK} --delay ${DELAY} --max-utts ${MAX_UTTS} \
       --num-shards \$NSHARD --shard-index \$g --device cuda:0 \
       > /tmp/distill_\$g.log 2>&1 & \
   done; wait; \
   cat ${OUT}.part* > ${OUT}; \
   echo "MERGED \$(wc -l < ${OUT}) records from \$NSHARD shards"; \
   grep -h "^RESULT" /tmp/distill_*.log
CMDEOF

srun --container-image="$CONTAINER" $MOUNTS bash -c "${cmd}"
