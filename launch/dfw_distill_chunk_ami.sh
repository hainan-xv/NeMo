#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:distill-chunk-ami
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
# CHUNK-level (CHAT teacher) distillation on AMI, now via the VITERBI best path.
#
# Paired with dfw_distill_frames_ami.sh so both teachers are verified on the
# same data before regenerating anything. CHAT's chunk-order inversion rate was
# already tiny (0.0007% corpus-wide), so this run should come back essentially
# unchanged -- which is the point: it confirms the Viterbi switch did not break
# the path that produced the 5.46 result.
# ============================================================================
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"; CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
NEMO="${NEMO:-${P}/results/SpeechlmCmp/cmp_chat_rnnt1k_lb/averaged/top5-averaged.nemo}"
CFG="${CFG:-${P}/distill/cfg/ami_only.yaml}"
OUT="${OUT:-${P}/distill/chunk_ami_viterbi.jsonl}"
MAX_UTTS="${MAX_UTTS:-3000}"
NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${DATA_ROOT}:${DATA_ROOT},${NEMO_USERS}:${NEMO_USERS}"
read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" && cd /code \
&& python /code/scripts/distill_alignments.py \
     --nemo ${NEMO} --input-cfg ${CFG} --out ${OUT} \
     --chunk 14 --delay 3 --max-utts ${MAX_UTTS} --device cuda:0
CMDEOF
srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
