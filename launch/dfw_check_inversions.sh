#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:check-inversions
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# ============================================================================
# How often does the distilled data put word u+1 in an EARLIER chunk than word
# u? That is an impossible alignment, and it comes from taking per-token
# marginal argmaxes independently rather than a monotonic best path.
#
# Quantifies it on the chunk-14 data the 5.46 model actually trained on, across
# corpora -- one AMI shard gave 0.010%, and a single shard is not enough to
# call that representative. CPU only: a JSONL scan.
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
import json, os, sys, yaml
sys.path.insert(0,'scripts')
from distill_all import expand_units
FR, DL = 0.08, 3
ic=yaml.safe_load(open('${HEH}/data_configs/granary_v2_en_full_d0.5_b0.5_dfw_qwen_aligned.yaml'))[0]['input_cfg']
units=expand_units(ic)
seen=set(); per=[]
for CH in (14,):
    tot=bad=0
    for ci,k,_m,_t in units:
        if ci in seen or k!=0: continue
        seen.add(ci)
        p='${P}/distill/full/parts/c%d_s%d.jsonl'%(ci,k)
        if not os.path.isfile(p): continue
        t=b=0
        for line in open(p):
            try: r=json.loads(line)
            except Exception: continue
            pc=None
            for w in r['alignments']:
                c=int((float(w['end_time'])/FR + DL)//CH); t+=1
                if pc is not None and c<pc: b+=1
                pc=c
        tot+=t; bad+=b
        if t>2000: per.append((100*b/max(t,1), ic[ci].get('corpus'), t))
    per.sort(reverse=True)
    print('CHUNK-%d distilled data (what the 5.46 model trained on)'%CH)
    print('  corpora sampled=%d  words=%d'%(len(seen),tot))
    print('  chunk-order inversions: %d  (%.4f%% of words)'%(bad,100*bad/max(tot,1)))
    print('  worst corpora:')
    for pct,c,n in per[:8]: print('     %-16s %.4f%%  (n=%d)'%(c,pct,n))
PY
CMDEOF
srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
