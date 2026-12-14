#!/bin/bash
#SBATCH -A nemotron_speech_asr
#SBATCH -J nemotron_speech_asr:oci-chat-rnnt-transformer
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
#
# ---------------------------------------------------------------------------
# OCI TWIN of the DFW arm chat_rnnt_transformer. Launched here because DFW had
# 2 allocatable nodes and a 5349-job backlog, while this account reaches the
# front of the OCI queue (see the account note below).
#
# TRANSFORMER ENCODER: StreamingTransformerEncoder 1280 x 32 x 16 heads =
# 630.9M, size-matched to the 609.6M conformer it replaces (1.03x) so the
# ARCHITECTURE is the variable and not capacity. Streaming contract unchanged:
# att_context_size [70,13] + chunked_limited + subsampling_factor 8, so the
# joint still infers chunk_size = right+1 = 14.
#
# ACCOUNT: nemotron_speech_asr, not nemotron_speechprod_asr. Same QOS list, but
# fairshare 0.893 vs 0.731 because prod carries this user's usage -- worth about
# +16k priority (~13%), which is what moved the qwen4b arm from (Priority) to
# (Resources) on 2026-12-10.
#
# PARTITION: plain "batch". The batch_block1,batch_block3,batch_block4 list in
# the older oci_chat_*.sh launchers NO LONGER EXISTS on this cluster -- sinfo
# reports only batch, batch_long, cpu, cpu_datamover. Those launchers are stale.
#
# HARDWARE DIFFERS FROM DFW: OCI is A100, DFW is H100, so steps will be slower
# here and the two grids' step timings are not comparable. Parameters, data,
# vocabulary and schedule are identical, so val_wer IS comparable.
# ---------------------------------------------------------------------------

OCI=/lustre/fsw/portfolios/nemotron/users/hainanx

export LOSS_TYPE=rnnt
export HISTORY_CHUNKS=0
export LR=1e-4
export WARMUP_STEPS=5000
export MAX_STEPS=500000
export EPOCH_STEPS=2000

# TRAIN FROM SCRATCH -- no donor is loaded. dfw/oci_chat_train.sh treats "none"
# as: emit no init_from_nemo_model at all.
export INIT_NEMO=none

# The 1024-piece parakeet-tdt-0.6b-v2 SentencePiece, copied from the DFW stable
# dir and verified byte-identical (md5 4665783a8bee3e4a9fd8e6380a3aae26). This
# is deliberately NOT ${OCI}/tokenizers/granary2_en_spe/v1024, which is a
# DIFFERENT 1k vocabulary trained on granary2 -- using it would make this arm
# incomparable to its DFW twin.
#
# It must also live outside the per-EXP_NAME /results tree: the train body skips
# its extraction step only when ${TOKENIZER_DIR}/tokenizer.model already exists,
# and with INIT_NEMO=none the fallback runs tarfile.open('none') and dies.
export TOKENIZER_DIR=${OCI}/tokenizers/chat_1k_spe

export CONFIG_NAME=nemotron_chat_transducer_granary2_transformer
export EXP_NAME="${EXP_NAME:-oci_chat_rnnt_transformer}"

# oci_chat_train.sh cannot grep -N from $0 (it is exec'd from this wrapper), so
# the designed size is stated explicitly. Without it the body assumes 4 and a
# 4-node allocation would be fine, but a smaller one must get the _nN suffix.
export DESIGN_NODES=4

find_launch_dir() {
    if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
        [[ -f "${SLURM_SUBMIT_DIR}/oci_chat_train.sh" ]] && { echo "${SLURM_SUBMIT_DIR}"; return; }
        [[ -f "${SLURM_SUBMIT_DIR}/launch/oci_chat_train.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    fi
    local here; here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    [[ -f "${here}/oci_chat_train.sh" ]] && { echo "${here}"; return; }
    # ABSOLUTE fallback, and it is not belt-and-braces -- it is the only thing that
    # works on a REQUEUE. Slurm hands the requeued job SLURM_SUBMIT_DIR pointing at
    # the scratch ROOT rather than the directory the job was submitted from, and $0
    # is the spool copy, so both of the lookups above miss.
    local repo="${OCI_CODE_DIR:-${OCI}/NeMo_SCRIPT_cc}"
    [[ -f "${repo}/launch/oci_chat_train.sh" ]] && { echo "${repo}/launch"; return; }
    echo "ERROR: cannot locate oci_chat_train.sh (SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-<unset>}, repo=${repo})" >&2
    exit 1
}
exec bash "$(find_launch_dir)/oci_chat_train.sh" "$@"
