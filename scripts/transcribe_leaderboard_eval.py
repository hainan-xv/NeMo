#!/usr/bin/env python3
"""Leaderboard eval for NVIDIA-Nemotron-3.5-Transcribe via a vLLM OpenAI endpoint.

This model is an OFFLINE 30B hybrid-MoE speech LLM in HF format, served by vLLM
with the ``nemo_speechlm`` plugin -- it cannot be driven by the NeMo model
classes the other evaluators use. Everything except the decode step is shared
with them (``leaderboard_common``): the same staged cache, the same sharding
seed so a given utterance lands in the same shard for every system, the same
aggregation and normalizer. Only the decode differs.

Being offline, there is one configuration: the whole utterance is transcribed in
one request. No chunk size, no emission chunk ids, so no latency metric.
"""
import argparse
import base64
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from leaderboard_common import aggregate_results, build_global_items, select_shard

# The exact user-message instructions NVIDIA used for the published ASR numbers
# (model README, "Exact ASR Benchmark Prompts"). The system message is omitted
# for these. SPGISpeech has its own override -- its references omit fillers, so
# the verbatim prompt would score every filler as an insertion.
VERBATIM_PROMPT = (
    "Audio transcription. Language: as spoken. Wording: verbatim, including fillers "
    "and repetitions. Formatting: punctuation and capitalization. Output: transcript only."
)
SPGI_PROMPT = (
    "Audio transcription. Language: as spoken. Wording: omit fillers and accidental "
    "repetitions; keep the remaining spoken wording unchanged. Formatting: punctuation "
    "and capitalization. Output: transcript only."
)
PROMPT_BY_DATASET = {"spgispeech": SPGI_PROMPT}


def prompt_for(key: str) -> str:
    """``key`` is "<dataset>/<split>"."""
    return PROMPT_BY_DATASET.get(key.split("/", 1)[0], VERBATIM_PROMPT)


def transcribe_one(client, model, path, prompt, max_new_tokens, retries=3):
    with open(path, "rb") as f:
        audio = base64.b64encode(f.read()).decode()
    last = None
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{audio}"}},
                        ],
                    }
                ],
                temperature=0,
                top_p=1.0,
                seed=0,
                max_tokens=max_new_tokens,
                # Transcription is a direct speech-to-text task: the published
                # numbers use greedy decoding with reasoning OFF.
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as e:  # transient server/OOM hiccups
            last = e
            time.sleep(2 * (attempt + 1))
    print(f"    !! giving up on {os.path.basename(path)}: {type(last).__name__} {last}", flush=True)
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--datasets", default="")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_eval_samples", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--shard_seed", type=int, default=1234)
    ap.add_argument("--aggregate", action="store_true")
    # aggregate_results() reads this; the other drivers declare it too.
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B")
    ap.add_argument("--prompt", default="", help="override; default is the per-dataset benchmark prompt")
    ap.add_argument("--max_new_tokens", type=int, default=16384)
    a = ap.parse_args()

    if not a.datasets:
        from leaderboard_common import DEFAULT_DATASETS

        a.datasets = ",".join(DEFAULT_DATASETS)

    if a.aggregate:
        sys.exit(aggregate_results(a))

    from openai import OpenAI

    client = OpenAI(base_url=a.base_url, api_key="EMPTY")

    items = build_global_items(a)
    shard = select_shard(items, a.num_shards, a.shard_index, a.shard_seed)
    print(f"==> shard {a.shard_index}/{a.num_shards}: {len(shard)} utterances", flush=True)

    os.makedirs(a.output_dir, exist_ok=True)
    out = os.path.join(a.output_dir, f"shard{a.shard_index}_of{a.num_shards}.generations.jsonl")
    t0 = time.time()
    with open(out, "w") as f:
        for i, it in enumerate(shard):
            hyp = transcribe_one(client, a.model, it["path"], a.prompt or prompt_for(it["key"]), a.max_new_tokens)
            f.write(json.dumps({"key": it["key"], "reference": it["ref"], "hypothesis": hyp}) + "\n")
            # Flush as we go. Buffered, a crash or timeout loses every utterance
            # decoded so far, and nothing can be inspected mid-run -- a 2-hour
            # decode showed a 0-byte file after 12k utterances.
            f.flush()
            if (i + 1) % 50 == 0:
                el = time.time() - t0
                rate = (i + 1) / max(el, 1e-9)
                print(
                    f"    {i+1}/{len(shard)}  {rate:.2f} utt/s  eta {(len(shard)-i-1)/max(rate,1e-9)/60:.1f} min",
                    flush=True,
                )
    print(f"==> wrote {out} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
