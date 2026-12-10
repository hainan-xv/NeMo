#!/bin/bash
#SBATCH -A nemotron_speech_asr
#SBATCH -J nemotron_speechprod_asr:oci-probe-ctx
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 00:20:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --overcommit
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# What lookaheads does the nemotron streaming reference actually support? Its
# att_context_size_all is the authoritative list; requesting anything else only
# WARNS and silently degrades, so we must read it rather than assume.
set -uo pipefail
mkdir -p slurm_out
LUSTRE=/lustre/fsw/portfolios/nemotron; MY=${LUSTRE}/users/hainanx
HEH=/lustre/fsw/portfolios/llmservice/users/heh
CONTAINER=${HEH}/containers/nemo-26.02-streaming-speechlm.sqsh
CODE_DIR=${MY}/NeMo_SCRIPT_cc; OASR=${MY}/open_asr_leaderboard
srun --overlap -n1 -N1 --container-image="$CONTAINER" \
  --container-mounts="${LUSTRE}:${LUSTRE},${HEH}:${HEH},${CODE_DIR}:/code,${OASR}:/oasr" \
  bash -c "export PYTHONPATH=/code:/code/scripts:/oasr:${MY}/pylibs:\${PYTHONPATH:-} && python - <<'PYEOF'
import torch
from nemo.collections.asr.models import ASRModel
from nemo.utils import model_utils
for tag, p in [
    ('nemotron', '${HEH}/pretrained_models/huggingface/nvidia/nemotron-speech-streaming-en-0.6b/nemotron-speech-streaming-en-0.6b.nemo'),
    ('parakeet',  '${HEH}/pretrained_models/nemo_asr/parakeet-tdt-0.6b-v2.nemo'),
]:
    cfg = ASRModel.restore_from(restore_path=p, return_config=True)
    cls = model_utils.import_class_by_path(cfg.target)
    m = cls.restore_from(p, map_location='cpu')
    sup = [list(x) for x in getattr(m.encoder, 'att_context_size_all', [])]
    print(f'{tag:10s} att_context_size_all = {sup}')
    print(f'{tag:10s} current              = {list(getattr(m.encoder, \"att_context_size\", []))}')
    # chunk C  <->  right context C-1
    print(f'{tag:10s} implied chunk sizes  = {sorted(set(r+1 for _, r in sup if r >= 0))}')
    del m
PYEOF"
