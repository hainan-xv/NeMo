#!/bin/bash
# Lay the alignment sidecars out by manifest path, then PROVE the read-time
# swap reproduces the 1.8TB rewritten tree exactly.
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:overlay-build-validate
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
# Part of the corpus lives on the llmservice portfolio; without this mount the
# validator cannot open those tars.
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${NEMO_USERS}:${NEMO_USERS},${DATA_ROOT}:${DATA_ROOT}"
CFG="${HEH}/data_configs/granary_v2_en_full_d0.5_b0.5_dfw_qwen_aligned.yaml"
read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" && cd /code \
&& echo '=== lay out chunk-level sidecar (the one we can check) ===' \
&& python /code/scripts/build_overlay_tree.py --input-cfg ${CFG} \
     --parts-dir ${P}/distill/full/parts --out-root ${P}/distill/overlay_chunk \
&& echo '=== lay out viterbi sidecar (the one the new run will use) ===' \
&& python /code/scripts/build_overlay_tree.py --input-cfg ${CFG} \
     --parts-dir ${P}/distill/full_viterbi/parts --out-root ${P}/distill/overlay_viterbi \
&& echo '=== validate: read-with-swap vs the rewritten tree ===' \
&& python /code/scripts/validate_overlay.py --input-cfg ${CFG} \
     --applied-root ${P}/distill/full_manifests --overlay-root ${P}/distill/overlay_chunk \
     --num-units 12 --max-cuts 4000
CMDEOF
srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
