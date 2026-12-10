#!/bin/bash
#SBATCH -A nemotron_speech_asr
#SBATCH -J nemotron_speechprod_asr:oci-offline-check
#SBATCH -p batch_block1,batch_block3,batch_block4
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 00:30:00
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --ntasks-per-node=1
#SBATCH --overcommit
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
set -uo pipefail
mkdir -p slurm_out
LUSTRE=/lustre/fsw/portfolios/nemotron; MY=${LUSTRE}/users/hainanx
HEH=/lustre/fsw/portfolios/llmservice/users/heh
CONTAINER=${HEH}/containers/nemo-26.02-streaming-speechlm.sqsh
CODE_DIR=${MY}/NeMo_SCRIPT_cc; OASR=${MY}/open_asr_leaderboard
HF_TOKEN="$(tr -d '\r\n' < "$HOME/.hf_token")"

srun --overlap -n1 -N1 --container-image="$CONTAINER" \
  --container-mounts="${LUSTRE}:${LUSTRE},${HEH}:${HEH},${CODE_DIR}:/code,${OASR}:/oasr" \
  bash -c "export PYTHONPATH=/code:/code/scripts:/oasr:${MY}/pylibs:\${PYTHONPATH:-} HF_HOME=${MY}/hf_cache HF_TOKEN=${HF_TOKEN} HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 && python - <<'PYEOF'
import sys, traceback
sys.path.insert(0,'/oasr')
from normalizer import data_utils
DS = [
  ('hf-audio/open-asr-leaderboard','ami_cleaned','test'),
  ('hf-audio/open-asr-leaderboard','gigaspeech_cleaned','test'),
  ('hf-audio/open-asr-leaderboard','voxpopuli_cleaned_aa','test'),
  ('hf-audio/open-asr-leaderboard','earnings22','test'),
  ('hf-audio/open-asr-leaderboard','librispeech','test.clean'),
  ('hf-audio/open-asr-leaderboard','librispeech','test.other'),
  ('hf-audio/open-asr-leaderboard','spgispeech','test'),
  ('ArtificialAnalysis/Earnings22-Cleaned-AA-chunked','earnings22_cleaned_aa_chunked','test'),
]
ok=True
print('HF_HUB_OFFLINE=1 -- every load below must resolve from cache with ZERO API calls')
for path,name,split in DS:
    class A:
        dataset_path=path; dataset=name; split=split; max_eval_samples=2; streaming=False
    try:
        d=data_utils.load_data(A())
        r=next(iter(d))
        print(f'  [PASS] {name:36s} {split:11s} text={str(r.get(\"text\",\"\"))[:34]!r}')
    except Exception as e:
        ok=False
        print(f'  [FAIL] {name:36s} {split:11s} {type(e).__name__}: {str(e)[:120]}')
print()
print('OFFLINE RESULT:', 'ALL PASS' if ok else 'FAILURES ABOVE')
sys.exit(0 if ok else 1)
PYEOF"
