#!/bin/bash
# Print library versions inside the training container (CPU only, ~1 min).
#   sbatch launch/dfw_container_pkg_versions.sh
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:container-versions
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -t 00:15:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
srun --container-image="${CONTAINER}" bash -c 'python - <<PY
import importlib.metadata as m
for p in ("transformers","torch","nemo_automodel","accelerate","peft","flash_attn","tokenizers","sentencepiece"):
    try: print(p, m.version(p))
    except Exception as e: print(p, "NOT INSTALLED")
try:
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as M
    print("gemma4 supported:", "gemma4_text" in M, sorted(k for k in M if "gemma" in k))
except Exception as e: print("mapping check failed", repr(e))
PY'
