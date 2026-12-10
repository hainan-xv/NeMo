#!/bin/bash
#SBATCH -A nemotron_speech_asr
#SBATCH -J nemotron_speechprod_asr:oci-smoke-onegpu
#SBATCH -p batch_block1,batch_block3,batch_block4
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 00:40:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --overcommit
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# Smoke-test the one-process-per-GPU layout on a THROWAWAY run tag, so it cannot
# touch the real parakeet manifests. 32 samples per dataset: enough to prove the
# plumbing, cheap enough to not matter.
set -uo pipefail
mkdir -p slurm_out
MY=/lustre/fsw/portfolios/nemotron/users/hainanx
HEH=/lustre/fsw/portfolios/llmservice/users/heh
exec env MAX_EVAL_SAMPLES=32 bash "${SLURM_SUBMIT_DIR:-$MY/NeMo_SCRIPT_cc}/launch/oci_eval_official_backend.sh" \
    SMOKE_onegpu \
    "${HEH}/pretrained_models/nemo_asr/parakeet-tdt-0.6b-v2.nemo" \
    0 0 14
