#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -p cpu_datamover
# No -q override: on DFW this user holds only the "normal" QOS (OCI uses
# cpu-datamover, which is rejected here). cpu_datamover has AllowQos=ALL.
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -J nemotron_speechprod_asr:dfw-dl-qwen3-4b
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
# Fetch Qwen3-4B. Runs on cpu_datamover, NOT the login node -- this is a
# multi-GB network transfer and the login node is shared.
# huggingface_hub is not installed on the login node, so it runs in the
# training container, which has it.
S=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr/hainanx
HEH=/lustre/fsw/portfolios/nemotron/users/heh
DEST=$S/pretrained_models/huggingface/Qwen/Qwen3-4B
TOK=$(tr -d '\r\n' < $HOME/.hf_token)
srun --container-image=${HEH}/containers/nemo-26.02-streaming-speechlm.sqsh \
     --container-mounts=/scratch:/scratch,/scratch:/lustre \
     bash -lc "export HF_TOKEN='${TOK}'; unset HF_HUB_OFFLINE; \
       python -c \"
from huggingface_hub import snapshot_download
p = snapshot_download('Qwen/Qwen3-4B', local_dir='${DEST}',
      allow_patterns=['*.json','*.safetensors','*.txt','*.model','tokenizer*'],
      max_workers=8)
print('DOWNLOADED ->', p)
\""
echo '=== contents ==='
ls -la $DEST | head -15
du -sh $DEST
