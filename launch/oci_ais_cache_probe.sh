#!/bin/bash
#SBATCH -A nemotron_speech_asr
#SBATCH -J ais-cache-probe
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH -t 00:25:00
#SBATCH --output=slurm_out/ais-cache-probe-%j.out
#SBATCH --error=slurm_out/ais-cache-probe-%j.err
# READ-ONLY AIStore probe (CPU only): cold vs repeat reads of real training shards and aggregate throughput vs parallel streams.
# One-shot diagnostic -- if OCI's auto.sh ever resubmits it, cancel it. Results: slurm_out/ais-cache-probe-<jobid>.out
set -euo pipefail
DIAG_REPO=/lustre/fsw/portfolios/nemotron/users/hainanx/NeMo_SCRIPT_cc
DIAG_IMAGE=/lustre/fsw/portfolios/llmservice/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh
export AIS_ENDPOINT=http://asr.iad.oci.aistore.nvidia.com:51080
AIS_AUTHN_TOKEN=$(tr -d '\r\n' < "$HOME/.ais_authn_token")
export AIS_AUTHN_TOKEN
srun --container-image="$DIAG_IMAGE" \
    --container-mounts="/scratch:/scratch,${DIAG_REPO}:/code" \
    --container-env=AIS_ENDPOINT,AIS_AUTHN_TOKEN \
    bash -c 'ln -sfn /scratch /lustre; cd /code; PYTHONPATH=/code exec python scripts/speech_recognition/probe_ais_cache.py /lustre/fsw/portfolios/nemotron/users/hainanx/data_configs/granary_v2_en_full_oci_s3.yaml --sample 24 --cold-warm 6 --cap-mib 128 --threads 1 4 16 32'
