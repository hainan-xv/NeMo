#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:check-eval
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# ============================================================================
# Confirm the distillation teacher runs with dropout OFF.
#
# distill_alignments.py calls m.eval() after restore_from, but that is a claim
# about the call, not about the modules: a stray submodule left in train mode
# would inject noise into the posteriors, make alignments irreproducible, and
# silently confound any batch-1 vs batched comparison. This asserts on the
# actual module flags. CPU only -- no forward is run.
# ============================================================================
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"
CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
NEMO="${NEMO:-${P}/results/SpeechlmCmp/cmp_chat_rnnt1k_lb/averaged/top5-averaged.nemo}"
NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${NEMO_USERS}:${NEMO_USERS}"
read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" && cd /code && python - <<'PY'
import torch
from nemo.collections.asr.models import ASRModel

m = ASRModel.restore_from("${NEMO}", map_location="cpu")
m.eval()   # exactly what distill_alignments.py does

drop, bn, train_mode = [], [], []
for name, mod in m.named_modules():
    if isinstance(mod, (torch.nn.Dropout, torch.nn.Dropout1d, torch.nn.Dropout2d, torch.nn.AlphaDropout)):
        drop.append((name, mod.training, float(getattr(mod, "p", -1))))
    if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.SyncBatchNorm)):
        bn.append((name, mod.training))
    if mod.training:
        train_mode.append(name)

print("top-level m.training       =", m.training)
print("dropout modules            =", len(drop))
print("dropout still in TRAIN mode=", sum(1 for _, t, _ in drop if t))
print("batchnorm in TRAIN mode    =", sum(1 for _, t in bn if t))
print("ANY module in TRAIN mode   =", len(train_mode))
nonzero_p = sorted({p for _, _, p in drop if p > 0})
print("configured dropout p values=", nonzero_p[:10])
for n, t, p in drop[:5]:
    print(f"   e.g. {n}: training={t} p={p}")
if train_mode:
    print("OFFENDERS:", train_mode[:10])
print("RESULT", "DROPOUT_OFF" if not train_mode else "DROPOUT_ON")
PY
CMDEOF
srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
