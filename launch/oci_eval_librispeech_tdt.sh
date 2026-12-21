#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speech_asr:oci-eval-librispeech-tdt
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
# Average the top-5 of oci_librispeech_fc_large_tdt, then leaderboard eval (TDT decoding, durations 0-4).
export RUN_EXP=oci_librispeech_fc_large_tdt AVG_CONFIG_NAME=fast-conformer_transducer_bpe
export AVG_MODEL_CLASS=nemo.collections.asr.models.EncDecRNNTBPEModel MAX_SYMBOLS_LIST="default"
# The TDT arm's overrides (same as launch/oci_librispeech_fc_large_tdt.sh), so the rebuilt model matches the checkpoints.
export AVG_OVERRIDES="++model.model_defaults.tdt_durations=[0,1,2,3,4] ++model.model_defaults.num_tdt_durations=5 ++model.joint.num_extra_outputs=5 model.loss.loss_name=tdt ++model.loss.tdt_kwargs.fastemit_lambda=0.001 ++model.loss.tdt_kwargs.clamp=-1.0 ++model.loss.tdt_kwargs.durations=[0,1,2,3,4] ++model.loss.tdt_kwargs.sigma=0.05 ++model.loss.tdt_kwargs.omega=0.1 ++model.decoding.model_type=tdt ++model.decoding.durations=[0,1,2,3,4]"
find_body() {
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/launch/oci_librispeech_avg_eval_body.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    echo /lustre/fsw/portfolios/nemotron/users/hainanx/NeMo_SCRIPT_cc/launch
}
exec bash "$(find_body)/oci_librispeech_avg_eval_body.sh"
