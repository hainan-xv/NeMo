#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 00:40:00
#SBATCH -J nemotron_speechprod_asr:future-leak-multi
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
set -euo pipefail
# Future-leak test of the multi-chunk XAttn model's MASKED encoder pass (scripts/check_future_leak.py), fp32, one GPU.
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
OUT="${DFW}/hainanx"
CODE="${OUT}/NeMo_SCRIPT_cc"
EXP=qwen4b_xattn_left1_multi_dfw
CKPT="${OUT}/results/SpeechlmScript2/${EXP}/${EXP}/checkpoints/${EXP}-averaged.ckpt"
CONTAINER="${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh"
PRETRAINED_ASR=${DFW}/users/heh/pretrained_models/huggingface/nvidia/nemotron-speech-streaming-en-0.6b/nemotron-speech-streaming-en-0.6b.nemo
mkdir -p "${OUT}/results/SpeechlmScript2/${EXP}/future_leak"
cat > "${OUT}/results/SpeechlmScript2/${EXP}/future_leak/cmd.sh" <<EOC
set -e
cd /code
export PYTHONPATH=/code/.:\${PYTHONPATH}
export HF_HOME=/hfcache/ HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python scripts/check_future_leak.py --ckpt_path "${CKPT}" --model_class nemo.collections.speechlm2.models.xattn_stt_model.XAttnSTTModel \
  --cache_dir "${OUT}/leaderboard_cache" --output_dir /tmp/fl --dtype fp32 --prompt_control --pretrained_asr "${PRETRAINED_ASR}" \
  --datasets librispeech/test.other,gigaspeech_cleaned/test
EOC
srun --container-image="$CONTAINER" --container-mounts="/lustre/fsw:/lustre/fsw,${CODE}:/code,${OUT}/hf_cache:/hfcache/" \
  bash "${OUT}/results/SpeechlmScript2/${EXP}/future_leak/cmd.sh"
