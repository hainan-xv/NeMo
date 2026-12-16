#!/bin/bash
#SBATCH -A nemotron_speech_asr
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -J nemotron_speech_asr:oci-setup-gemma4
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# One-time setup for Gemma 4 on OCI (copy of dfw_setup_gemma4.sh; compute-node internet access is NOT verified), on cpu_datamover (network) and NOT the login node:
#   1. google/gemma-4-E2B weights  -> $S/pretrained_models/huggingface/google/gemma-4-E2B   (~10 GB)
#   2. transformers 5.x overlay    -> $S/py_overlay/transformers5
# The training container ships transformers 4.57.6, which has no Gemma 4 (needs >= 5.5). The overlay is a plain
# directory that launchers put FIRST on PYTHONPATH; the container image itself is untouched.
set -euo pipefail
S=/lustre/fsw/portfolios/nemotron/users/hainanx
HEH=/lustre/fsw/portfolios/llmservice/users/heh
DEST=$S/pretrained_models/huggingface/google/gemma-4-E2B
OVERLAY=$S/py_overlay/transformers5
TF_VERSION="${TF_VERSION:-5.15.0}"
HUB_VERSION="${HUB_VERSION:-1.27.0}"
mkdir -p "$OVERLAY" "$(dirname "$DEST")"
srun --container-image=${HEH}/containers/nemo-26.02-streaming-speechlm.sqsh \
     --container-mounts=/scratch:/scratch \
     bash -lc "ln -sfn /scratch /lustre 2>/dev/null || true; unset HF_HUB_OFFLINE; set -e
       python -m pip install --no-deps --upgrade --target ${OVERLAY} transformers==${TF_VERSION} huggingface_hub==${HUB_VERSION} safetensors==0.8.0 regex==2026.7.19
       echo '=== overlay import check (overlay FIRST on the path) ==='
       PYTHONPATH=${OVERLAY} python -c \"
import transformers, huggingface_hub, tokenizers, safetensors
print('transformers', transformers.__version__, 'hub', huggingface_hub.__version__, 'tokenizers', tokenizers.__version__)
assert transformers.__file__.startswith('${OVERLAY}'), transformers.__file__
from transformers import Gemma4ForCausalLM, AutoConfig
print('Gemma4ForCausalLM import OK')
\"
       echo '=== downloading weights ==='
       HF_HUB_DISABLE_XET=1 PYTHONPATH=${OVERLAY} python -c \"
from huggingface_hub import snapshot_download
p = snapshot_download('google/gemma-4-E2B', local_dir='${DEST}',
      allow_patterns=['*.json','*.safetensors','*.jinja','*.model','tokenizer*'], max_workers=8)
print('DOWNLOADED ->', p)
\""
echo '=== contents ==='
ls -la $DEST | head -15
du -sh $DEST
