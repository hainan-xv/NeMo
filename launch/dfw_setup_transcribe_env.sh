#!/bin/bash
# Environment for NVIDIA-Nemotron-3.5-Transcribe, per the model README:
# "vLLM 0.32.0 and the latest NeMo Speech main branch".
#
# OUR checkout cannot serve this model: its vLLM plugin registers
# NeMoSpeechLMForConditionalGeneration, while the model declares
# Nemotron3_5TranscribeForConditionalGeneration -- our branch predates the
# 2026-10-28 release. Upstream github.com/NVIDIA-NeMo/Speech provides the newer
# plugin. It goes in its OWN venv so nothing touches the training stack.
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
VENV="${P}/envs/transcribe_up"
SRC="${P}/envs/nemo-speech-upstream"
MODEL_DIR="${P}/pretrained_models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P}"

read -r -d '' cmd <<CMDEOF || true
set -e
mkdir -p ${P}/envs

echo '=== upstream NeMo Speech ==='
if [ ! -d ${SRC}/.git ]; then
  git clone --depth 1 https://github.com/NVIDIA-NeMo/Speech.git ${SRC}
else
  cd ${SRC} && git fetch --depth 1 origin main && git reset --hard origin/main
fi
cd ${SRC} && git log -1 --format='upstream HEAD: %h %ad %s' --date=short

echo '=== venv ==='
[ -x ${VENV}/bin/python ] || python -m venv --system-site-packages ${VENV}
${VENV}/bin/pip install -q --upgrade pip
${VENV}/bin/pip install -q 'vllm==0.32.0' openai
# The README's --no-deps assumes a CLEAN uv env. Ours is --system-site-packages,
# where the container's older packages satisfy nothing: upstream needs
# lhotse==2.0.1 for lhotse.shar.lazy_pointer, which the container lacks entirely.
# So resolve upstream's real dependencies, but PIN torch and vllm via a
# constraints file so the resolver cannot swap out the working CUDA stack.
cat > ${P}/envs/constraints.txt <<'CONS'
torch==2.13.0
vllm==0.32.0
CONS
${VENV}/bin/pip install -q -e ${SRC} -c ${P}/envs/constraints.txt
${VENV}/bin/pip install -q --no-deps 'av==19.0.2' 'opencv-python-headless==5.0.0.93'

echo '--- registered vLLM plugins ---'
${VENV}/bin/python -c "
import vllm, openai; print('vllm', vllm.__version__, '| openai', openai.__version__)
from importlib.metadata import entry_points
print('plugins:', [e.name for e in entry_points(group='vllm.general_plugins')])
"
echo '--- can vLLM see the model architecture now? ---'
cd ${MODEL_DIR}
# PYTHONPATH precedes site-packages, so this beats the container's NeMo,
# which shadowed the editable install and has no .vllm submodule at all.
export PYTHONPATH=${SRC}
VLLM_PLUGINS=nemo_speechlm ${VENV}/bin/python -c "
import nemo; print('nemo from:', nemo.__file__)
from vllm.plugins import load_general_plugins; load_general_plugins()
from vllm.model_executor.models.registry import ModelRegistry
archs = ModelRegistry.get_supported_archs()
want = 'Nemotron3_5TranscribeForConditionalGeneration'
print(want, 'SUPPORTED' if want in archs else 'STILL MISSING')
print('nemo-ish archs:', [a for a in archs if 'emotron3' in a or 'NeMoSpeech' in a])
"
CMDEOF
srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
