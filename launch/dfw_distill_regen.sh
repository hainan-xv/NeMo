#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:distill-regen
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 04:00:00
#SBATCH --time-min 00:30:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
# ============================================================================
# Regenerate the distilled alignments with the BATCHED / numba pipeline, at
# EXACTLY the coverage of the original batch-1 run.
#
# The point is a controlled A/B: train a model on this data and compare it to
# cmp_script_distil, which was trained on the batch-1 output. If coverage also
# changed, a difference in the eval could not be attributed to the code.
#
# Iterates ONE CORPUS AT A TIME (--corpus-index). With several weighted
# sources Lhotse multiplexes them at random with replacement, so a rerun
# visits a DIFFERENT random subset -- the first attempt at this missed 6,836
# of the reference run's keys for exactly that reason. A single source has
# nothing to multiplex, so each corpus is one deterministic pass.
#
# --only-keys pins coverage to the 493,888 utterances the first run happened to
# reach (it covered 42.9% of the subset, an artefact of weighted-mux resampling
# plus the 4h wall). Each key is processed AT MOST ONCE, so the ~4x duplicate
# work of the original is skipped -- that is a pure efficiency gain and does not
# change which utterances are covered.
# ============================================================================
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"
CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"

NEMO="${NEMO:-${P}/results/SpeechlmCmp/cmp_chat_rnnt1k_lb/averaged/top5-averaged.nemo}"
CFG="${CFG:-${P}/distill/cfg/subset_orig.yaml}"
REF="${REF:-${P}/distill/distilled_alignments.jsonl}"
KEYS="${KEYS:-${P}/distill/ref_keys.txt}"
OUT="${OUT:-${P}/distill/distilled_alignments_v2.jsonl}"
CHUNK="${CHUNK:-14}"
DELAY="${DELAY:-3}"
NSHARD="${NSHARD:-8}"

NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${DATA_ROOT}:${DATA_ROOT},${NEMO_USERS}:${NEMO_USERS}"

read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" \
&& NSHARD=${NSHARD} \
&& cd /code \
&& if [ ! -s ${KEYS} ]; then \
     echo "==> extracting reference key set"; \
     python -c "
import json
seen=set()
for line in open('${REF}'):
    try: seen.add(json.loads(line)['key'])
    except Exception: pass
with open('${KEYS}','w') as f:
    for k in sorted(seen): f.write(k+'\\\\n')
print('reference keys:', len(seen))
"; \
   fi \
&& wc -l ${KEYS} \
&& NCORP=\$(python -c "import yaml;print(len(yaml.safe_load(open('${CFG}'))[0]['input_cfg']))") \
&& echo "corpora: \$NCORP" \
&& rm -f ${OUT}.part* \
&& for c in \$(seq 0 \$((NCORP-1))); do \
     echo "=== corpus \$c ==="; \
     for g in \$(seq 0 \$((NSHARD-1))); do \
       CUDA_VISIBLE_DEVICES=\$g python /code/scripts/distill_alignments.py \
         --nemo ${NEMO} --input-cfg ${CFG} --out ${OUT}.part_c\${c}_g\$g \
         --chunk ${CHUNK} --delay ${DELAY} --only-keys ${KEYS} \
         --corpus-index \$c \
         --num-shards ${NSHARD} --shard-index \$g --device cuda:0 \
         > /tmp/regen_\${c}_\$g.log 2>&1 & \
     done; wait; \
     for g in \$(seq 0 \$((NSHARD-1))); do tail -2 /tmp/regen_\${c}_\$g.log | grep -E "^RESULT|Error" || true; done; \
   done \
&& python /code/scripts/build_sidecar.py --parts "${OUT}.part_c*_g*" --out ${OUT} \
&& echo "=== COVERAGE CHECK vs reference ===" \
&& python -c "
import json
def keys(p):
    s=set()
    for line in open(p):
        try: s.add(json.loads(line)['key'])
        except Exception: pass
    return s
a=keys('${OUT}'); b=keys('${REF}')
print('new_keys=%d ref_keys=%d' % (len(a),len(b)))
print('missing_from_new=%d extra_in_new=%d' % (len(b-a), len(a-b)))
print('RESULT COVERAGE_IDENTICAL' if a==b else 'RESULT COVERAGE_DIFFERS')
"
CMDEOF

srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
