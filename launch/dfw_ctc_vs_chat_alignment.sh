#!/bin/bash
# How well does the phase-1 CTC head's word timing agree with the CHAT / RNN-T Viterbi / forced-aligner sets?
# 200 random utterances, one GPU, a few minutes.
#   sbatch launch/dfw_ctc_vs_chat_alignment.sh
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:ctc-vs-chat-align
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -t 00:40:00
#SBATCH --ntasks-per-node=1
#SBATCH --mem=64G
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"; CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
HEH=/lustre/fsw/portfolios/nemotron/users/heh
NEMO_USERS=/lustre/fsw/portfolios/nemotron/users
DATA_ROOT=/lustre/fsw/portfolios/llmservice/projects/llmservice_nemo_speechlm
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW},${NEMO_USERS}:${NEMO_USERS},${DATA_ROOT}:${DATA_ROOT}"
CFG="${HEH}/data_configs/granary_v2_en_full_d0.5_b0.5_dfw_qwen_aligned.yaml"
ASR="${DFW}/users/heh/pretrained_models/huggingface/nvidia/nemotron-speech-streaming-en-0.6b/nemotron-speech-streaming-en-0.6b.nemo"
TOK="${P}/tokenizers/chat_1k_spe/tokenizer.model"
CKPT_DIR="${P}/results/SpeechlmScript2/dfw_joint_ctc_phase1_pnc_q06/dfw_joint_ctc_phase1_pnc_q06/checkpoints"
CKPT="${CKPT:-$(ls -t "${CKPT_DIR}"/*-last.ckpt | head -1)}"
N="${N:-200}"
echo "==> checkpoint: ${CKPT}"
OUT="${P}/results/ctc_vs_chat_align"; mkdir -p "$OUT"
read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" && cd /code \
&& python /code/scripts/ctc_vs_chat_alignment.py --ckpt ${CKPT} --asr-nemo ${ASR} --tokenizer ${TOK} \
     --input-cfg ${CFG} --chat-parts ${P}/distill/full/parts --vit-parts ${P}/distill/full_viterbi/parts \
     --n ${N} --dump ${OUT}/words_${SLURM_JOB_ID}.jsonl
CMDEOF
srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
