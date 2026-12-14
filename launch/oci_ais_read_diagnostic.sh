#!/bin/bash
#SBATCH -A nemotron_speech_asr
#SBATCH -J ais-read-diagnostic
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH -t 00:15:00
#SBATCH --output=slurm_out/ais-read-diagnostic-%j.out
#SBATCH --error=slurm_out/ais-read-diagnostic-%j.err

set -euo pipefail

# Standalone diagnostic: no training state, GPUs, or resubmission loop.
DIAG_REPO=/lustre/fsw/portfolios/nemotron/users/hainanx/NeMo_SCRIPT_cc
DIAG_IMAGE=/lustre/fsw/portfolios/llmservice/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh
export AIS_ENDPOINT=http://asr.iad.oci.aistore.nvidia.com:51080
# Export privately rather than putting credentials in the srun command line.
AIS_AUTHN_TOKEN=$(tr -d '\r\n' < "$HOME/.ais_authn_token")
export AIS_AUTHN_TOKEN

srun --container-image="$DIAG_IMAGE" \
    --container-mounts="${DIAG_REPO}:/code" \
    --container-env=AIS_ENDPOINT,AIS_AUTHN_TOKEN \
    python /code/scripts/speech_recognition/benchmark_ais_reads.py \
    s3://ASR_SET_4.0/AMI/en/tars/audio_47.tar \
    s3://ASR_SET_4.0/SPGI/tarred/audio_722.tar \
    s3://ASR_SET_4.0/MLS/en/tars/audio_351.tar
