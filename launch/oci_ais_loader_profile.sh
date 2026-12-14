#!/bin/bash
#SBATCH -A nemotron_speech_asr
#SBATCH -J ais-loader-profile
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH -t 00:15:00
#SBATCH --output=slurm_out/ais-loader-profile-%j.out
#SBATCH --error=slurm_out/ais-loader-profile-%j.err

set -euo pipefail
DIAG_REPO=/lustre/fsw/portfolios/nemotron/users/hainanx/NeMo_SCRIPT_cc
DIAG_IMAGE=/lustre/fsw/portfolios/llmservice/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh
export AIS_ENDPOINT=http://asr.iad.oci.aistore.nvidia.com:51080
AIS_AUTHN_TOKEN=$(tr -d '\r\n' < "$HOME/.ais_authn_token")
export AIS_AUTHN_TOKEN
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_AIS_GET_BATCH=false
# Both cases use identical seeds, mixing weights, buckets, duration filters,
# worker counts and buffers. Smaller buffers bound this diagnostic's memory;
# they deliberately differ from production and must not be called a full-scale
# training comparison. Run sequentially so the cases do not contend with each other.
for DIAG_BLOCK_MIB in 0 1; do
    export DIAG_BLOCK_MIB
    echo "AIS_LOADER_CASE range_block_mib=${DIAG_BLOCK_MIB} workers=1 buffer=1000"
    srun --container-image="$DIAG_IMAGE" \
        --container-mounts="/scratch:/scratch,${DIAG_REPO}:/code" \
        --container-env=AIS_ENDPOINT,AIS_AUTHN_TOKEN,OMP_NUM_THREADS,OPENBLAS_NUM_THREADS,USE_AIS_GET_BATCH,DIAG_BLOCK_MIB \
        bash -c 'ln -sfn /scratch /lustre; cd /code; export PYTHONPATH=/code; exec python scripts/speech_recognition/profile_ais_dataloader.py /lustre/fsw/portfolios/nemotron/users/hainanx/data_configs/granary_v2_en_full_oci_s3.yaml --workers=1 --buffer-size=1000 --range-block-mib="$DIAG_BLOCK_MIB"'
done
