#!/bin/bash
#SBATCH -A nemotron_speech_asr
#SBATCH -J nemotron_speechprod_asr:oci-reaverage
#SBATCH -p batch_block1,batch_block3,batch_block4
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 01:00:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --overcommit
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j

# ============================================================================
# Rebuild the SCRIPT arms' averaged checkpoints from their CURRENT top-k.
#
# The averaged artifacts the official table was built from are a day old, while
# the arms have trained 8x further (multi-lookahead 16k -> 126k steps). Without
# this, re-running the evals would re-score the identical old weights and
# reproduce yesterday's numbers exactly.
#
# INPUTS ARE HARD-LINKED BEFORE AVERAGING. Both arms are STILL TRAINING with
# save_top_k, so a checkpoint can be rotated away between listing and reading --
# and averaging that fails halfway leaves a truncated -averaged.ckpt that loads
# with a confusing error much later. Links cost no disk and pin the exact set.
#
# Convention matches eval_leaderboard.sh: average every retained checkpoint that
# is neither -last nor -averaged (save_top_k already keeps only the best).
# ============================================================================
set -uo pipefail
mkdir -p slurm_out
LUSTRE=/lustre/fsw/portfolios/nemotron; MY=${LUSTRE}/users/hainanx
HEH=/lustre/fsw/portfolios/llmservice/users/heh
CONTAINER=${HEH}/containers/nemo-26.02-streaming-speechlm.sqsh
CODE_DIR=${MY}/NeMo_SCRIPT_cc
R=${MY}/results/SpeechlmOCI

ARMS="${ARMS:-granary2_script_banded1_both granary2_script_banded1_both_multilookahead}"
for ARM in $ARMS; do
    CKDIR=${R}/${ARM}/${ARM}/checkpoints
    PIN=${CKDIR}/.avg_pin_$$
    OUT=${CKDIR}/${ARM}-averaged.ckpt
    echo; echo "############ ${ARM}"
    mapfile -t IN < <(ls -t "${CKDIR}"/*.ckpt 2>/dev/null | grep -v -- '-last\.ckpt$' | grep -v -- '-averaged\.ckpt$')
    if [[ ${#IN[@]} -eq 0 ]]; then echo "  ERROR: no averageable checkpoints"; continue; fi
    rm -rf "$PIN"; mkdir -p "$PIN"
    n=0
    for f in "${IN[@]}"; do
        if ln "$f" "${PIN}/$(basename "$f")" 2>/dev/null; then n=$((n+1)); printf "  pinned %s\n" "$(basename "$f")"; fi
    done
    echo "  pinned ${n}/${#IN[@]} checkpoints"
    [[ $n -eq 0 ]] && { echo "  ERROR: nothing pinned"; rm -rf "$PIN"; continue; }
    srun --overlap -n1 -N1 --container-image="$CONTAINER" \
         --container-mounts="${LUSTRE}:${LUSTRE},${HEH}:${HEH},${CODE_DIR}:/code" \
         bash -c "export PYTHONPATH=/code:/code/scripts:\${PYTHONPATH:-} && \
                  python /code/scripts/average_script_ckpts.py --output '${OUT}.tmp' ${PIN}/*.ckpt" \
      && mv -f "${OUT}.tmp" "${OUT}" \
      && echo "  OK -> $(basename "$OUT") ($(du -h "$OUT" | cut -f1), $(date -r "$OUT" '+%H:%M:%S'))" \
      || echo "  FAILED to average ${ARM}"
    rm -rf "$PIN"
done

echo; echo "############ summary"
ARMS="${ARMS:-granary2_script_banded1_both granary2_script_banded1_both_multilookahead}"
for ARM in $ARMS; do
    f=${R}/${ARM}/${ARM}/checkpoints/${ARM}-averaged.ckpt
    printf "  %-46s %s\n" "$ARM" "$(stat -c %y "$f" 2>/dev/null | cut -d. -f1 || echo MISSING)"
done
