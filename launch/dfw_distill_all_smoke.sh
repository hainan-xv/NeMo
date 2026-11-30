#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:distill-all-smoke
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 01:00:00
#SBATCH --time-min 00:20:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
# ============================================================================
# SMOKE TEST for the resumable full-corpus distillation driver.
#
# Runs a couple of work units per GPU against the REAL full config, to measure
# per-unit wall time and prove the parts that only fail at scale:
#   * __OP_a..b_CL_ expansion resolves to manifests and tars that exist
#   * 8 workers claiming from one pending list never collide (O_EXCL)
#   * a unit's output lands atomically and its .done marker is written
#   * a SECOND run skips finished units -- the resume path
#
# Deliberately a separate launcher from the full run: a smoke run must never be
# one typo away from starting a 61,323-unit job.
# ============================================================================
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"
CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
HEH=/lustre/fsw/portfolios/nemotron/users/heh

NEMO="${NEMO:-${P}/results/SpeechlmCmp/cmp_chat_rnnt1k_lb/averaged/top5-averaged.nemo}"
CFG="${CFG:-${HEH}/data_configs/granary_v2_en_full_d0.5_b0.5_dfw_qwen_aligned.yaml}"
OUTDIR="${OUTDIR:-${P}/distill/full_smoke}"
MAX_UNITS="${MAX_UNITS:-2}"
CHUNK="${CHUNK:-14}"
DELAY="${DELAY:-3}"
NW="${NW:-8}"

NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${DATA_ROOT}:${DATA_ROOT},${NEMO_USERS}:${NEMO_USERS}"

read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" \
&& NW=${NW} \
&& cd /code \
&& mkdir -p ${OUTDIR} \
&& echo "=== PASS 1: fresh ===" \
&& for g in \$(seq 0 \$((NW-1))); do \
     CUDA_VISIBLE_DEVICES=\$g python /code/scripts/distill_all.py \
       --nemo ${NEMO} --input-cfg ${CFG} --out-dir ${OUTDIR} \
       --chunk ${CHUNK} --delay ${DELAY} --max-units ${MAX_UNITS} \
       --device cuda:0 > /tmp/all_\$g.log 2>&1 & \
   done; wait; \
   for g in \$(seq 0 \$((NW-1))); do echo "--- w\$g ---"; grep -aE '^RESULT|unit c|FAILED' /tmp/all_\$g.log | tail -4; done \
&& echo "=== integrity ===" \
&& python -c "
import glob, json, os
d='${OUTDIR}'
parts=sorted(glob.glob(d+'/parts/*.jsonl'))
done=sorted(glob.glob(d+'/marks/*.done'))
tmp=glob.glob(d+'/parts/*.tmp')
print('parts=%d done_marks=%d leftover_tmp=%d' % (len(parts), len(done), len(tmp)))
stems_p={os.path.basename(p)[:-6] for p in parts}
stems_d={os.path.basename(p)[:-5] for p in done}
print('part/mark mismatch:', sorted(stems_p ^ stems_d)[:5])
keys=set(); n=0; bad=0
for p in parts:
    for line in open(p):
        try: k=json.loads(line)['key']
        except Exception: bad+=1; continue
        keys.add(k); n+=1
print('records=%d distinct_keys=%d unparseable=%d' % (n, len(keys), bad))
ok = (stems_p==stems_d) and not tmp and bad==0 and n==len(keys)
print('RESULT', 'SMOKE_OK' if ok else 'SMOKE_BAD')
" \
&& echo "=== PASS 2: resume (must claim NO already-done unit) ===" \
&& CUDA_VISIBLE_DEVICES=0 python /code/scripts/distill_all.py \
     --nemo ${NEMO} --input-cfg ${CFG} --out-dir ${OUTDIR} \
     --chunk ${CHUNK} --delay ${DELAY} --max-units 1 --device cuda:0 2>&1 | grep -aE '^==> units|^RESULT|unit c'
CMDEOF

srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
