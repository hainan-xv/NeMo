#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p cpu_datamover
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -J nemotron_speechprod_asr:dfw-build-ctc-spe-1k
#SBATCH --cpus-per-task=16
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# ============================================================================
# Build the 1k SentencePiece vocabulary for the CTC head (lowercase, no punctuation).
#
#   sbatch launch/dfw_build_ctc_spe_1k.sh
#
# Reuses the existing Granary transcript corpus (cased + punctuated, built by
# dfw_build_spe_vocabs.sh from the training mixture) and normalizes it with
# parts/ctc_head.ctc_normalize -- the same function that builds the CTC training
# targets -- so the vocabulary has seen every character a target can contain.
# CPU only; runs in the training container (sentencepiece + the repo's code).
# ============================================================================
set -uo pipefail
mkdir -p slurm_out

DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
MY=${DFW}/hainanx
HEH=${DFW}/users/heh
CONTAINER="${CONTAINER:-${HEH}/containers/nemo-26.02-streaming-speechlm.sqsh}"
CODE_DIR="${CODE_DIR:-${MY}/NeMo_SCRIPT_cc}"
CORPUS="${CORPUS:-${MY}/tokenizers/granary2_en_spe/corpus.txt}"
VOCAB="${VOCAB:-1024}"
OUT="${MY}/tokenizers/ctc_${VOCAB}_lower"

[[ -s "$CORPUS" ]] || { echo "ERROR: corpus missing: $CORPUS" >&2; exit 1; }
mkdir -p "$OUT"
if [[ -f "$OUT/tokenizer.model" ]]; then
    echo "==> reusing $OUT/tokenizer.model (delete it to rebuild)"; exit 0
fi

srun --container-image="$CONTAINER" \
     --container-mounts=${CODE_DIR}:/code,${DFW}:${DFW} \
     bash -c "cd /code && export PYTHONPATH=/code:\${PYTHONPATH:-} && \
              python scripts/tokenizers/build_ctc_spe.py --corpus ${CORPUS} --out_dir ${OUT} --vocab_size ${VOCAB}"
rc=$?
ls -la "$OUT"
exit $rc
