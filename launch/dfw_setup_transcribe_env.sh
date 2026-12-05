#!/bin/bash
# One-time setup for NVIDIA-Nemotron-3.5-Transcribe: a venv with vLLM + the
# nemo_speechlm plugin, and the BF16 weights. No container we have ships vLLM
# (nemo-26.02 has transformers 4.57.6 and no vllm at all), so the venv is built
# on Lustre against the container's python and mounted at run time.
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:setup-transcribe
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -t 04:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"; CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
VENV="${P}/envs/transcribe"
MODEL_DIR="${P}/pretrained_models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P}"

read -r -d '' cmd <<CMDEOF || true
set -e
mkdir -p ${P}/envs ${MODEL_DIR}

echo '=== venv ==='
if [ ! -x ${VENV}/bin/python ]; then
  python -m venv --system-site-packages ${VENV}
fi
${VENV}/bin/pip install -q --upgrade pip
# vLLM 0.32.0 is the version the model card pins; the plugin is what teaches it
# the speech-LM input path. openai is the client the eval driver uses.
${VENV}/bin/pip install -q 'vllm==0.32.0' openai huggingface_hub
# The nemo_speechlm vLLM plugin is NOT on PyPI -- it ships with NeMo Speech, and
# THIS repo is NeMo Speech: pyproject.toml declares
#   [project.entry-points."vllm.general_plugins"]
#   nemo_speechlm = "nemo.collections.speechlm2.vllm.salm:register"
# Installing the checkout (no deps, so the container's torch/NeMo stack is left
# alone) is what registers that entry point for vLLM to discover.
${VENV}/bin/pip install -q -e /code --no-deps
echo '--- versions ---'
${VENV}/bin/python -c "
import vllm, openai, torch; print('vllm', vllm.__version__, '| openai', openai.__version__, '| torch', torch.__version__)
from importlib.metadata import entry_points
eps=[e.name for e in entry_points(group='vllm.general_plugins')]
print('vllm plugins visible:', eps)
assert 'nemo_speechlm' in eps, 'PLUGIN NOT REGISTERED'
print('plugin registered OK')
"

echo '=== weights ==='
${VENV}/bin/python -c "
from huggingface_hub import snapshot_download
p = snapshot_download('nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B',
                      local_dir='${MODEL_DIR}', max_workers=8)
print('downloaded to', p)
"
echo '--- downloaded ---'
du -sh ${MODEL_DIR} 2>/dev/null || true
ls -1 ${MODEL_DIR} | head -20
CMDEOF
srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
