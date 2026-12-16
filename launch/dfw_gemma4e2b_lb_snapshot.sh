#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p cpu_datamover
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -J nemotron_speechprod_asr:dfw-gemma4e2b-lb-snapshot
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# Freeze the Gemma 4 E2B checkpoints for leaderboard eval, into <exp>_lb dirs (the project convention: the live training dir
# rotates its checkpoints and the eval harness WRITES <exp>-averaged.ckpt into the dir it reads, and re-averages whenever a newer
# input appears -- so every chunk size would otherwise see a different average).
#   SCRIPT       : the 5 non-last checkpoints (top-5 by val_wer; the -last copy duplicates the newest and is skipped)
#   interleaved  : step=10000 (best val_acc) and the rolling step=*-last -- a COPY, so a later save cannot overwrite it mid-eval
# cp -p keeps mtimes: the harness compares the averaged file's mtime to its newest input. Idempotent: cp -n never overwrites.
set -euo pipefail
R=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr/hainanx/results/SpeechlmGemma
snap() {  # <exp> <glob...>
    local exp="$1"; shift
    local src="$R/$exp/$exp/checkpoints" dst="$R/${exp}_lb/${exp}_lb/checkpoints"
    mkdir -p "$dst"
    for f in "$@"; do
        [[ -e "$src/$f" ]] || { echo "ERROR: missing $src/$f" >&2; exit 1; }
        if [[ -e "$dst/$f" ]]; then echo "have $f"; else cp -p -n "$src/$f" "$dst/$f.tmp" && mv "$dst/$f.tmp" "$dst/$f" && echo "copied $f"; fi
    done
    ls -la "$dst"
}
snap dfw_gemma4e2b_pure_script_n2 'step=12000-val_wer=0.1104.ckpt' 'step=14000-val_wer=0.1096.ckpt' 'step=16000-val_wer=0.1050.ckpt' \
    'step=18000-val_wer=0.1046.ckpt' 'step=20000-val_wer=0.1040.ckpt'
snap dfw_gemma4e2b_interleaved_n2 'step=10000.ckpt' 'step=20000-last.ckpt'
