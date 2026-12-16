#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 01:00:00
#SBATCH -J nemotron_speechprod_asr:gemma4e2b-avg5
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# Average the top-5 (lowest val_wer) non-last checkpoints of one Gemma run into a STANDALONE file, so the live checkpoint dir is
# never written and later rotation of the top-5 cannot change an eval already pointed at the file.
#   EXP_NAME=gemma4e2b_script_n4 sbatch --export=ALL -J nemotron_speechprod_asr:gemma4e2b-avg5-script launch/dfw_gemma4e2b_avg5.sh
# Output: results/SpeechlmGemma/<EXP>/averaged_top5/avg5.ckpt (+ inputs.txt listing the exact checkpoints averaged).
# CPU only; ~22 GB per input ckpt, fp32 accumulation, so it needs a whole node's RAM.
set -euo pipefail
mkdir -p slurm_out
: "${EXP_NAME:?set EXP_NAME}"
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
S="${DFW}/hainanx"
PROJECT="${PROJECT:-SpeechlmGemma}"
CK="${S}/results/${PROJECT}/${EXP_NAME}/${EXP_NAME}/checkpoints"
OUT="${S}/results/${PROJECT}/${EXP_NAME}/averaged_top5"
mkdir -p "${OUT}"
# top-5 by val_wer in the filename; never -last / -unfinished / -averaged files
mapfile -t INS < <(ls "${CK}"/step=*-val_wer=*.ckpt | grep -v -- '-last' | grep -v -- '-averaged' \
    | sed -E 's/^(.*val_wer=([0-9.]+)\.ckpt)$/\2 \1/' | sort -n | head -5 | cut -d' ' -f2-)
[[ ${#INS[@]} -eq 5 ]] || { echo "ERROR: expected 5 checkpoints, found ${#INS[@]}" >&2; exit 1; }
printf '%s\n' "${INS[@]}" | tee "${OUT}/inputs.txt"
srun --container-image=${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh \
     --container-mounts=/scratch:/scratch,/scratch:/lustre,${S}/NeMo_SCRIPT_cc:/code \
     bash -lc "set -e; python /code/scripts/average_script_ckpts.py --output ${OUT}/avg5.ckpt.tmp $(printf '%q ' "${INS[@]}") && mv -f ${OUT}/avg5.ckpt.tmp ${OUT}/avg5.ckpt"
ls -la "${OUT}"
