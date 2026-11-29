#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:apply-align
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -t 01:00:00
#SBATCH --time-min 00:20:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# ============================================================================
# Merge the distilled alignment sidecar into a COPY of the manifest tree.
#
# Never edits the shared manifests: apply_distilled_alignments.py writes to
# <out-root>/<original path minus leading slash>, so every other arm keeps
# reading the originals. CPU only -- no GPUs requested.
# ============================================================================
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"
CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"

SIDECAR="${SIDECAR:-${P}/distill/distilled_alignments.jsonl}"
CFG="${CFG:-${P}/distill/cfg/subset_orig.yaml}"
OUT_ROOT="${OUT_ROOT:-${P}/distill/manifests}"

# Same mounts as dfw_distill_alignments.sh: the source manifests live under
# nemotron/USERS/heh, outside the project tree.
NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${DATA_ROOT}:${DATA_ROOT},${NEMO_USERS}:${NEMO_USERS}"

read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" \
&& cd /code \
&& python /code/scripts/build_sidecar.py --parts "${SIDECAR}.part*" --out ${SIDECAR} \
&& python /code/scripts/apply_distilled_alignments.py \
     --sidecar ${SIDECAR} \
     --subset-cfg ${CFG} \
     --out-root ${OUT_ROOT}
CMDEOF

srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
