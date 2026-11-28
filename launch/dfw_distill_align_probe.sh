#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:distill-align-probe
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 01:00:00
#SBATCH --time-min 00:30:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
#SBATCH --exclude=pool0-00407,pool0-01815
# ============================================================================
# Does the RNN-T CHAT model's own emission posterior disagree with the forced
# aligner? If it mostly agrees, alignment distillation has nothing to recover
# and the band is the right fix. If it disagrees systematically, that is what
# the band has been papering over.
#
# Uses cmp_chat_rnnt1k SPECIFICALLY: loss_type=rnnt marginalises over every
# alignment, so its posteriors owe nothing to the aligner. The banded/forced
# arms restrict their lattice to a band around the aligner's own output, so
# distilling from them would be circular.
#
# One GPU, a few hundred utterances, pure PyTorch forward-backward -- this is a
# diagnostic, not the distillation pass.
# ============================================================================
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"
CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
H_DIR="${DFW}/users/heh"

NEMO="${NEMO:-${P}/results/SpeechlmCmp/cmp_chat_rnnt1k_lb/averaged/top5-averaged.nemo}"
MANIFEST="${MANIFEST:-${H_DIR}/data/mcv11_en_dev_aligned/mcv11_dev_clean_pcstrip_en_2k_qwen_aligned.json}"
AUDIO_ROOT="${AUDIO_ROOT:-${H_DIR}/data/mcv11_en_dev_aligned}"
N="${N:-200}"
# chunk 14 and delay 3 are what this arm TRAINED with (att_context_size [84,13],
# forced_alignment.num_delay_frames=3); the comparison must use its own
# convention or the disagreement would just be a units mismatch.
CHUNK="${CHUNK:-14}"
DELAY="${DELAY:-3}"

MOUNTS="--container-mounts=${CODE}:/code,${P}:${P},${DFW}:${DFW}"
read -r -d '' cmd <<CMDEOF || true
export PYTHONPATH="/code/.:\${PYTHONPATH}" \
&& cd /code \
&& python /code/scripts/distill_align_probe.py \
    --nemo ${NEMO} \
    --manifest ${MANIFEST} \
    --audio-root ${AUDIO_ROOT} \
    --n ${N} --chunk ${CHUNK} --delay ${DELAY} --device cuda:0
CMDEOF

srun --container-image="$CONTAINER" $MOUNTS bash -c "${cmd}"
