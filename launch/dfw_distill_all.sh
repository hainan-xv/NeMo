#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:distill-all
#SBATCH -p batch
#SBATCH -N 8
#SBATCH --gpus-per-node=8
#SBATCH -t 04:00:00
#SBATCH --time-min 01:00:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --mail-type=FAIL
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
# ============================================================================
# FULL-CORPUS distilled alignments: 346,580 hours, 54 corpora, 61,323 units.
#
# RESUBMIT THIS SAME SCRIPT UNTIL IT REPORTS ALL_DONE. A unit is finished when
# its .done marker exists, so a leg that hits the 4h wall loses at most the one
# unit in flight (~11s of work). Nothing needs to be cleaned up between legs.
#
# 64 workers (8 nodes x 8 GPUs) all claim from one pending list via O_EXCL, so
# no unit is ever processed twice no matter how many legs or nodes run.
#
# Measured on the smoke run: ~10.7 s/unit/GPU, ~90 utts/s/GPU
#   => 61,323 units ~= 23 node-hours ~= 2.9 h on 8 nodes.
#
# DEADLINE is set BELOW the wall so the unit in flight can finish and be marked
# done; otherwise the wall kills it mid-write and the leg redoes it.
#
# The teacher runs with dropout and batchnorm in eval mode (verified: 101
# dropout modules, 0 in train mode), so alignments are deterministic.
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
OUTDIR="${OUTDIR:-${P}/distill/full}"
CHUNK="${CHUNK:-14}"
DELAY="${DELAY:-3}"
NW="${NW:-8}"
# 4h wall = 14400s; stop claiming at 3h40m.
DEADLINE="${DEADLINE:-13200}"

NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${DATA_ROOT}:${DATA_ROOT},${NEMO_USERS}:${NEMO_USERS}"

mkdir -p "${OUTDIR}"

read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" \
&& NW=${NW} \
&& cd /code \
&& H=\$(hostname -s) \
&& for g in \$(seq 0 \$((NW-1))); do \
     CUDA_VISIBLE_DEVICES=\$g python /code/scripts/distill_all.py \
       --nemo ${NEMO} --input-cfg ${CFG} --out-dir ${OUTDIR} \
       --chunk ${CHUNK} --delay ${DELAY} --deadline-sec ${DEADLINE} \
       --device cuda:0 > ${OUTDIR}/w_\${H}_\$g.log 2>&1 & \
   done; wait; \
   for g in \$(seq 0 \$((NW-1))); do echo "--- \${H} w\$g ---"; grep -aE '^RESULT' ${OUTDIR}/w_\${H}_\$g.log | tail -3; done
CMDEOF

srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"

# One summary after every worker on every node has exited.
echo "=== LEG SUMMARY ==="
python3 - <<PY
import glob, os
d = "${OUTDIR}"
done = glob.glob(os.path.join(d, "marks", "*.done"))
parts = glob.glob(os.path.join(d, "parts", "*.jsonl"))
tmp = glob.glob(os.path.join(d, "parts", "*.tmp"))
print(f"units_done={len(done)} parts={len(parts)} leftover_tmp={len(tmp)}")
utt = 0
for f in done:
    try:
        utt += int(open(f).read().split()[0])
    except Exception:
        pass
print(f"utterances_distilled={utt}")
print("RESULT", "ALL_DONE" if len(done) >= 61323 else f"MORE_WORK_REMAINS ({61323-len(done)} units left)")
PY
