#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:chat-rnnt-transformer
#SBATCH -p batch
#SBATCH -N 4
#SBATCH --gpus-per-node=8
#SBATCH -t 04:00:00
#SBATCH --time-min 04:00:00
#SBATCH --exclusive
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --mail-type=FAIL
#SBATCH --ntasks-per-node=8
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# pool0-01815 carries an old NVIDIA driver (12020) and fails torch's CUDA init
# outright; it killed job 18686485 in 103s. pool0-00407 is the reference recipe's
# known-bad node.
#SBATCH --exclude=pool0-00407,pool0-01815
#
# ---------------------------------------------------------------------------
# CHAT (plain RNN-T loss) with a TRANSFORMER encoder instead of Conformer.
#
# Encoder: StreamingTransformerEncoder 1280 x 32 x 16 heads = 630.9M params,
# size-matched to the Conformer it replaces (609.6M, 1.03x) so the ARCHITECTURE
# is the variable and not capacity. Measured by instantiating both; a
# same-SHAPED transformer (1024x24) would be only 0.50x, because a Conformer
# layer carries ~2x the parameters at equal width.
#
# Streaming contract is UNCHANGED: att_context_size [70,13] + chunked_limited +
# subsampling_factor 8, so the joint still infers chunk_size = right+1 = 14 and
# cache-aware chunk-14 streaming behaves as before.
#
# FROM SCRATCH -- no pretrained transformer equivalent of
# nemotron-speech-streaming-en-0.6b exists, so this starts well behind the
# Conformer arms that warm-start from that donor. Early numbers will look bad
# for that reason alone.
#
# BATCH, 4 nodes: the real run. Matches dfw_chat_rnnt.sh node-for-node so the
# effective batch is identical and step counts compare directly to it.
# ---------------------------------------------------------------------------

# ============================================================================
# BASELINE 1 of 3 on DFW: STANDARD CHAT.
#
#   sbatch launch/dfw_chat_rnnt.sh          <- no arguments
#
# The plain RNN-T objective: the loss marginalises over EVERY alignment path in
# the lattice, so the aligner's word timings are never used as targets. This is
# the reference the two alignment-based losses have to beat -- if forced or
# banded cannot improve on marginalising, the alignment is not carrying
# information worth the constraint.
#
# loss_type=rnnt makes every forced_alignment.* knob inert; they are left at the
# body's defaults rather than being set to misleading values here.
#
# Fixed chunk_size 14 (1.12 s), like every current CHAT arm. The encoder's
# att_context_size right context is derived from it in the config.
# ============================================================================

export LOSS_TYPE=rnnt
export HISTORY_CHUNKS=0
export LR=1e-4
export WARMUP_STEPS=5000
export MAX_STEPS=500000
export EPOCH_STEPS=2000

# 1,024-piece vocabulary, NOT the Qwen 151,669 one the other arms use.
#
# This is forced, not a preference. The full RNN-T loss marginalises over the
# whole lattice and needs a [B, T, U+1, V+1] joint tensor; at V=151,670 that is
# ~2 GB per sample for the joint output alone. Job 18617613 proved it: the model
# built fine (812M params), passed the sanity check, then sat at step 0/2000 for
# ten minutes without completing ONE step -- no OOM, just intractable. The banded
# loss exists precisely because of this, scoring ~3U+T nodes instead of T*U*V.
#
# CONSEQUENCE FOR THE COMPARISON: this arm differs from dfw_chat_forced.sh in
# BOTH vocabulary and objective, so the gap between them is not attributable to
# either alone. Treat it as a loose reference for what marginalising buys, not as
# a controlled A/B. A clean rnnt-vs-forced pair would need forced re-run at 1k.
#
# The tokenizer is EXTRACTED from the donor .nemo into /results/tokenizer by the
# body, since the 1k SentencePiece ships inside that checkpoint rather than as a
# standalone directory.
export INIT_NEMO=none   # TRAIN FROM SCRATCH. The default is the Conformer donor
                        # (nemotron-speech-streaming-en-0.6b); loading it into a
                        # transformer encoder fails with "Error(s) in loading
                        # state_dict for EncDecCHATBPEModel". dfw_chat_train.sh
                        # treats "none" as: emit no init_from_nemo_model at all.
                        #
                        # Because INIT_NEMO is "none", the donor tarball is NOT
                        # available to extract a tokenizer from -- see the
                        # TOKENIZER_DIR note below, which is what keeps that
                        # extraction branch from ever running.
export CONFIG_NAME=nemotron_chat_transducer_granary2_transformer
# STABLE SHARED tokenizer, NOT /results/tokenizer. This matters because
# INIT_NEMO=none and dfw_chat_train.sh only skips its extraction step when
# ${TOKENIZER_DIR}/tokenizer.model already exists -- otherwise it runs
# tarfile.open('none','r:') and the job dies on the first step. /results is
# per-EXP_NAME, so a fresh run starts with that directory EMPTY and would hit
# exactly that crash; the interactive smoke test only survived because an
# earlier failed attempt had already populated its own copy. This path is
# outside the results tree and under the ${LUSTRE} mount, so it persists across
# runs and the extraction branch is never reached.
#
# Contents are the donor parakeet-tdt-0.6b-v2 1024-piece SPE vocab, md5
# 4665783a8bee3e4a9fd8e6380a3aae26 -- byte-identical to what the Conformer
# baseline uses, so the tokenizer stays controlled.
export TOKENIZER_DIR=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr/hainanx/tokenizers/chat_1k_spe
export EXP_NAME="${EXP_NAME:-chat_rnnt_transformer}"
# Default exclude: at 1k the donor's prediction embedding and joint output DO
# have counterparts (same vocabulary), so only the embedding is left random --
# unlike the Qwen arms where both are 148x larger and cannot be warm-started.

find_launch_dir() {
    if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
        [[ -f "${SLURM_SUBMIT_DIR}/dfw_chat_train.sh" ]] && { echo "${SLURM_SUBMIT_DIR}"; return; }
        [[ -f "${SLURM_SUBMIT_DIR}/launch/dfw_chat_train.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    fi
    local here; here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    [[ -f "${here}/dfw_chat_train.sh" ]] && { echo "${here}"; return; }
    # ABSOLUTE fallback, and it is not belt-and-braces -- it is the only thing that
    # works on a REQUEUE. Slurm hands the requeued job SLURM_SUBMIT_DIR pointing at
    # the scratch ROOT rather than the directory the job was submitted from, and $0
    # is the spool copy, so both of the lookups above miss. Both CHAT arms died this
    # way every 17 minutes for three hours (exit 127) after their first 4h wall,
    # while the self-contained SCRIPT arms requeued fine.
    local repo="${DFW_CODE_DIR:-/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr/hainanx/NeMo_SCRIPT_cc}"
    [[ -f "${repo}/launch/dfw_chat_train.sh" ]] && { echo "${repo}/launch"; return; }
    echo "ERROR: cannot locate dfw_chat_train.sh (SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-<unset>}, repo=${repo})" >&2
    exit 1
}
exec bash "$(find_launch_dir)/dfw_chat_train.sh" "$@"
