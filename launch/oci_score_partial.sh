#!/bin/bash
#SBATCH -A nemotron_speech_asr
#SBATCH -J nemotron_speechprod_asr:oci-score-partial
#SBATCH -p batch_block1,batch_block3,batch_block4
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 00:30:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --overcommit
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
set -uo pipefail
mkdir -p slurm_out
LUSTRE=/lustre/fsw/portfolios/nemotron; MY=${LUSTRE}/users/hainanx
HEH=/lustre/fsw/portfolios/llmservice/users/heh
CONTAINER=${HEH}/containers/nemo-26.02-streaming-speechlm.sqsh
CODE_DIR=${MY}/NeMo_SCRIPT_cc; OASR=${MY}/open_asr_leaderboard

srun --overlap -n1 -N1 --container-image="$CONTAINER" \
  --container-mounts="${LUSTRE}:${LUSTRE},${HEH}:${HEH},${CODE_DIR}:/code,${OASR}:/oasr" \
  bash -c "export PYTHONPATH=${MY}/pylibs:/oasr:\${PYTHONPATH:-} && python - <<'PYEOF'
import glob, os, re, shutil, sys, tempfile
from collections import defaultdict
sys.path.insert(0, '/oasr')
from normalizer import eval_utils

# Snapshot ONLY merged manifests: the five still-running arms are actively
# writing -shard<i>of<N> files and deleting them at merge time, which would
# otherwise give bogus one-eighth rows or a FileNotFoundError mid-scan.
SRC='/oasr/nemo_asr/results'; SNAP=tempfile.mkdtemp(prefix='score_snap_')
kept=skipped=0
for f in sorted(glob.glob(os.path.join(SRC,'*.jsonl'))):
    if re.search(r'-shard\\d+of\\d+', os.path.basename(f)): skipped+=1; continue
    try: shutil.copy2(f, os.path.join(SNAP, os.path.basename(f))); kept+=1
    except FileNotFoundError: skipped+=1
print(f'scoring {kept} merged manifests ({skipped} in-flight shard files skipped)')

score, results = eval_utils.score_results(SNAP)
shutil.rmtree(SNAP, ignore_errors=True)
per=defaultdict(dict)
for k,v in (results or {}).items():
    m,_,ds=k.partition(' | '); per[m][ds]=v.get('wer')
EX='hf-audio-open-asr-leaderboard_earnings22_test'
SEVEN=[d for d in sorted({d for m in per for d in per[m]}) if d!=EX]
rows=[];part=[]
for m,dd in per.items():
    got=[dd[d] for d in SEVEN if d in dd]
    (rows if len(got)==len(SEVEN) else part).append((sum(got)/len(got) if len(got)==len(SEVEN) else len(got), got, m))
print()
print('  MACRO7 | chunk   ami  giga ls.cl ls.ot  spgi   vox | arm')
for avg,got,m in sorted(rows):
    arm=m.split('__')[0].replace('MODEL_','')[:26]
    print('ROW  %6.3f | %s | %s' % (avg,' '.join('%5.2f'%g for g in got), arm))
for n,got,m in sorted(part):
    print('--- (%d/%d datasets) %s' % (n,len(SEVEN), m.split('__')[0].replace('MODEL_','')[:40]))
PYEOF
" 2>&1 | grep -vE "^srun:|CSV Summary|^\*{4,}|^model,|^$"
