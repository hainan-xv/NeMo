#!/bin/bash
# Leaderboard eval for NVIDIA-Nemotron-3.5-Transcribe-30B-A4B (offline, 30B MoE).
#
# The model is HF safetensors served by vLLM with the nemo_speechlm plugin --
# not a NeMo model class -- so it needs its own driver. Everything else is
# shared with the other evaluators: same staged cache, same shard seed, same
# aggregation and normalizer, so the number drops straight into our table.
#
# OFFLINE: one configuration, whole utterance per request. No chunk size and no
# emission chunk ids, hence no latency metric for this model.
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speechprod_asr:eval-transcribe-30b-longform
#SBATCH -p interactive
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH -t 04:00:00
#SBATCH --output=slurm_out/%x=%j --error=slurm_out/%x=%j
set -euo pipefail
mkdir -p slurm_out
DFW=/lustre/fsw/portfolios/nemotron/projects/nemotron_speechprod_asr
P="${DFW}/hainanx"; CODE="${P}/NeMo_SCRIPT_cc"
CONTAINER="${CONTAINER:-${DFW}/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
# The clean upstream venv: vllm 0.33.0 + NeMo Speech main, which is what
# registers Nemotron3_5TranscribeForConditionalGeneration. The earlier
# ${P}/envs/transcribe used our own checkout, whose plugin predates this
# model and silently registered nothing.
VENV="${P}/envs/transcribe_up"
SRC="${P}/envs/nemo-speech-upstream"
MODEL_DIR="${P}/pretrained_models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
CACHE_DIR="${P}/leaderboard_cache_long"
STAMP=$(date -u +%Y%m%d_%H%M)
OUT="${P}/results/Transcribe30B/eval_longform_${STAMP}/offline"
# Long-audio robustness: librispeech utterances concatenated to 1..128 min (m001..m128), one request each.
# (unused) ALL seven corpora decoded with the VERBATIM prompt (the benchmark uses it for six of
# them; SPGISpeech normally gets an "omit fillers and repetitions" override). One style everywhere,
# comparable to our single-style models. 8 parallel client shards against one server.
VERB="Audio transcription. Language: as spoken. Wording: verbatim, including fillers and repetitions. Formatting: punctuation and capitalization. Output: transcript only."
DS="librispeech_longform:m001,librispeech_longform:m002,librispeech_longform:m004,librispeech_longform:m008,librispeech_longform:m016,librispeech_longform:m032"
MOUNTS="--container-mounts=${CODE}:/code,${P}:${P}"

read -r -d '' cmd <<CMDEOF || true
set -e
export VLLM_PLUGINS=nemo_speechlm
export VLLM_MAX_AUDIO_DECODE_DURATION_S=14400
export VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=1024
export VLLM_MAX_AUDIO_DECODE_BYTES=2147483648
# Deliberately NOT /code: our checkout would shadow upstream NeMo and its
# plugin, which is exactly what made the architecture look unsupported.
export PYTHONPATH=${SRC}
mkdir -p ${OUT}

echo '=== starting vLLM server ==='
# --max-num-seqs 512: this is a hybrid Mamba-Transformer MoE, and every decode
# sequence needs one Mamba cache block. vLLM's default 1024 exceeds the 784
# blocks that fit at this gpu-memory-utilization, which aborts CUDA graph
# capture during startup rather than degrading gracefully.
# config.json points at the LLM with a RELATIVE path ("pretrained_llm":
# "llm_backbone"), and the plugin resolves it via AutoConfig.from_pretrained
# on that bare string -- which only works from inside the model directory.
# Serving from elsewhere fails with 'llm_backbone is not a local folder'.
cd ${MODEL_DIR}
${VENV}/bin/vllm serve ${MODEL_DIR} \
  --served-model-name transcribe30b \
  --dtype bfloat16 --gpu-memory-utilization 0.94 --max-model-len 65536 \
  --max-num-seqs 512 --max-num-batched-tokens 25600 --limit-mm-per-prompt '{"audio":1}' \
  > ${OUT}/vllm_server.log 2>&1 &
SERVER_PID=\$!

# Wait for readiness rather than sleeping a guess. Fail loudly if the server
# dies during load -- otherwise the eval just sees connection refused forever.
for i in \$(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then echo "server ready after \${i}0s"; break; fi
  if ! kill -0 \$SERVER_PID 2>/dev/null; then
    echo '!! vLLM server died during startup; last 40 lines:'; tail -40 ${OUT}/vllm_server.log; exit 1
  fi
  sleep 10
done
curl -sf http://127.0.0.1:8000/v1/models >/dev/null || { echo '!! server never became ready'; tail -40 ${OUT}/vllm_server.log; exit 1; }

echo '=== decoding ==='
# One client, shortest recording first (select_shard sorts by duration), flushed per recording, so a
# failure on the 64/128-minute files still leaves every shorter length scored.
${VENV}/bin/python ${CODE}/scripts/transcribe_leaderboard_eval.py \\
  --cache_dir ${CACHE_DIR} --output_dir ${OUT} --datasets ${DS} \\
  --num_shards 1 --shard_index 0 --prompt '${VERB}' --max_new_tokens 40000 \\
  --model transcribe30b --base_url http://127.0.0.1:8000/v1 > ${OUT}/client_0.log 2>&1 || { echo '!! client failed'; tail -20 ${OUT}/client_0.log; }

echo '=== scoring ==='
${VENV}/bin/python ${CODE}/scripts/transcribe_leaderboard_eval.py \
  --cache_dir ${CACHE_DIR} --output_dir ${OUT} --datasets ${DS} --num_shards 1 --aggregate 2>&1 | tee ${OUT}/aggregate.log

kill \$SERVER_PID 2>/dev/null || true
echo "results -> ${OUT}"
CMDEOF
srun --container-image="${CONTAINER}" ${MOUNTS} bash -c "${cmd}"
