#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:verify-vit
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -t 00:40:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# ============================================================================
# Integrity check on the finished Viterbi alignments.
#
# The property the whole rewrite was for: word u+1 must never be emitted before
# word u. The pilot confirmed it on 10 parts; this samples across corpora so the
# claim covers the real distribution, and also reports chunk-order inversions at
# the small chunk sizes multi-chunk training will actually use.
# ============================================================================
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"; CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
HEH=/lustre/fsw/portfolios/nemotron/users/heh
NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${NEMO_USERS}:${NEMO_USERS}"
read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" && cd /code && python - <<'PY'
import json, os, sys, yaml, collections
sys.path.insert(0,'scripts')
from distill_all import expand_units
ic=yaml.safe_load(open('${HEH}/data_configs/granary_v2_en_full_d0.5_b0.5_dfw_qwen_aligned.yaml'))[0]['input_cfg']
units=expand_units(ic)
seen=set(); files=[]
for ci,k,_m,_t in units:            # one shard per corpus
    if ci in seen: continue
    seen.add(ci)
    p='${P}/distill/full_viterbi/parts/c%d_s%d.jsonl'%(ci,k)
    if os.path.isfile(p): files.append((ci,p))
FR=0.08
tot=inv=utt=0
cinv={C:0 for C in (2,7,14,28,42)}
for ci,p in files:
    for line in open(p):
        try: r=json.loads(line)
        except Exception: continue
        utt+=1; pe=None; pc={C:None for C in cinv}
        for w in r['alignments']:
            e=float(w['end_time']); tot+=1
            if pe is not None and e<pe-1e-9: inv+=1
            pe=e
            for C in cinv:
                c=int((e/FR+3)//C)
                if pc[C] is not None and c<pc[C]: cinv[C]+=1
                pc[C]=c
print('parts sampled   : %d (one per corpus)'%len(files))
print('utterances      : %d'%utt)
print('words           : %d'%tot)
print('TIME inversions : %d  (%.6f%%)'%(inv,100*inv/max(tot,1)))
print('chunk-order inversions by chunk size:')
for C in sorted(cinv): print('   chunk %-3d (%.2fs): %d  (%.6f%%)'%(C,C*FR,cinv[C],100*cinv[C]/max(tot,1)))
PY
CMDEOF
srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
