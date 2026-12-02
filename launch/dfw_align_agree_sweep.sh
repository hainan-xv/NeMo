#!/bin/bash
# Do the CHAT (chunk-level) and RNN-T Viterbi (frame-level) alignments actually
# differ at chunk-14 granularity? The two chunk-14 arms trained on them differ on the
# leaderboard; this measures the data rather than the models.
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:align-agree-sweep
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -t 01:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"; CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
HEH=/lustre/fsw/portfolios/nemotron/users/heh
NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${NEMO_USERS}:${NEMO_USERS},${DATA_ROOT}:${DATA_ROOT}"
CFG="${HEH}/data_configs/granary_v2_en_full_d0.5_b0.5_dfw_qwen_aligned.yaml"
read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" && cd /code \
&& python /code/scripts/alignment_agreement_sweep.py --input-cfg ${CFG} \
     --chat-parts ${P}/distill/full/parts --vit-parts ${P}/distill/full_viterbi/parts \
     --max-corpora 12 --shifts 0,1,2
CMDEOF
srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
