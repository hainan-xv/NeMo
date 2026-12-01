#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:distill-frames-ami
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
# FRAME-LEVEL distillation smoke test on AMI, using nemotron-speech-streaming
# (a plain RNNTJoint, so its posterior resolves to 80ms ENCODER FRAMES rather
# than 1.12s chunks). Output timestamps are chunk-size agnostic, which is what
# multi-chunk SCRIPT training needs.
#
# AMI only and one GPU: this is a correctness + calibration check, not a
# production pass. --report-offset is the point of it -- if the teacher's
# median lag behind the aligner is a large constant, that is RNN-T emission
# delay rather than aligner error, and it should be understood before
# regenerating 346,580 hours.
# ============================================================================
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"; CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
HEH=/lustre/fsw/portfolios/nemotron/users/heh
NEMO="${NEMO:-${HEH}/pretrained_models/huggingface/nvidia/nemotron-speech-streaming-en-0.6b/nemotron-speech-streaming-en-0.6b.nemo}"
CFG="${CFG:-${P}/distill/cfg/ami_only.yaml}"
OUT="${OUT:-${P}/distill/frames_ami_viterbi.jsonl}"
MAX_UTTS="${MAX_UTTS:-3000}"
TOL="${TOL:-1.0}"
ATT="${ATT:-}"
NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${DATA_ROOT}:${DATA_ROOT},${NEMO_USERS}:${NEMO_USERS}"
read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" && cd /code \
&& python /code/scripts/distill_frames.py \
     --nemo ${NEMO} --input-cfg ${CFG} --out ${OUT} \
     --frame 0.08 --max-utts ${MAX_UTTS} --device cuda:0 --tol-frames ${TOL} \
     --report-offset ${ATT:+--att-context ${ATT}}
CMDEOF
srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
