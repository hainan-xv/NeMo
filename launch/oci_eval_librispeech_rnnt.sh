#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speech_asr:oci-eval-librispeech-rnnt
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 04:00:00
#SBATCH --exclusive
#SBATCH --overcommit
#SBATCH --mem=0
#SBATCH --mail-type=FAIL
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# Average the top-5 of oci_librispeech_fc_large_rnnt, then leaderboard eval (model's own max_symbols).
export RUN_EXP=oci_librispeech_fc_large_rnnt AVG_CONFIG_NAME=fast-conformer_transducer_bpe
export AVG_MODEL_CLASS=nemo.collections.asr.models.EncDecRNNTBPEModel MAX_SYMBOLS_LIST="default"
find_body() {
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/launch/oci_librispeech_avg_eval_body.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    echo /lustre/fsw/portfolios/nemotron/users/hainanx/NeMo_SCRIPT_cc/launch
}
exec bash "$(find_body)/oci_librispeech_avg_eval_body.sh"
