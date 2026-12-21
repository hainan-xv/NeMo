#!/bin/bash
# ---------------------------------------------------------------------------
# Shared body for the LibriSpeech single-loss evals. Never launched directly -- each model has its own wrapper
# (oci_eval_librispeech_<model>.sh) that sets the variables below and execs this.
#
#   1. average the TOP-K checkpoints (by val_wer) of RUN_EXP into one .nemo (same rules as launch/eval_chat.sh:
#      outliers > MAX_WER_RATIO x best dropped, -last/-unfinished excluded, files hard-linked first so a live run's
#      save_top_k rotation cannot delete one mid-average)
#   2. leaderboard eval (launch/eval_nemotron.sh) of that average: full-context encoder, offline, chunk 16 (only CHAT
#      uses it), 0.5 s trailing pad -- once per entry of MAX_SYMBOLS_LIST ("default" = the model's own cap)
#   3. print a per-dataset table across the decodes
#
# Required: RUN_EXP  AVG_CONFIG_NAME  AVG_MODEL_CLASS      Optional: AVG_OVERRIDES  MAX_SYMBOLS_LIST  TOPK
# ---------------------------------------------------------------------------
set -uo pipefail
: "${RUN_EXP:?}"; : "${AVG_CONFIG_NAME:?}"; : "${AVG_MODEL_CLASS:?}"
TOPK="${TOPK:-5}"
MAX_WER_RATIO="${MAX_WER_RATIO:-2.0}"
MAX_SYMBOLS_LIST="${MAX_SYMBOLS_LIST:-default}"
AVG_OVERRIDES="${AVG_OVERRIDES:-}"
LUSTRE=/lustre/fsw/portfolios/nemotron
MYDIR=${LUSTRE}/users/hainanx
OUTPUT_PREFIX="${OUTPUT_PREFIX:-${MYDIR}}"
PROJECT="${PROJECT:-LibriSpeechFCRNNT}"
CODE_DIR="${CODE_DIR:-${MYDIR}/NeMo_SCRIPT_cc}"
CONTAINER="${CONTAINER:-/lustre/fsw/portfolios/llmservice/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
TOKENIZER_DIR="${TOKENIZER_DIR:-${MYDIR}/tokenizers/librispeech_spe_bpe_1024}"
VAL_MANIFEST="${VAL_MANIFEST:-${MYDIR}/data/librispeech_val/val_dev_clean_other.json}"

RUN_DIR="${OUTPUT_PREFIX}/results/${PROJECT}/${RUN_EXP}"
CKPT_DIR="${RUN_DIR}/${RUN_EXP}/checkpoints"
AVG_DIR="${RUN_DIR}/averaged"
AVG_NEMO="${AVG_DIR}/top${TOPK}-averaged.nemo"
mkdir -p "$AVG_DIR" slurm_out
[[ -d "$CKPT_DIR" ]] || { echo "ERROR: no checkpoints at ${CKPT_DIR}" >&2; exit 1; }
[[ -s "${TOKENIZER_DIR}/tokenizer.model" ]] || { echo "ERROR: no tokenizer at ${TOKENIZER_DIR}" >&2; exit 1; }
MOUNTS="--container-mounts=/lustre/fsw:/lustre/fsw,${CODE_DIR}:/code,${OUTPUT_PREFIX}:${OUTPUT_PREFIX}"

mapfile -t SCORED < <(ls "${CKPT_DIR}"/*.ckpt 2>/dev/null | grep -v -- '-last' | grep -v -- 'unfinished' \
    | sed -E 's/.*val_wer=([0-9.]+).*/\1 &/' | sort -g -k1,1)
[[ ${#SCORED[@]} -gt 0 ]] || { echo "ERROR: no scored checkpoints in ${CKPT_DIR}" >&2; exit 1; }
BEST_WER="${SCORED[0]%% *}"
declare -a KEPT=()
for row in "${SCORED[@]}"; do
    wer="${row%% *}"; path="${row#* }"
    if [[ "$MAX_WER_RATIO" != "0" ]] && awk -v w="$wer" -v b="$BEST_WER" -v r="$MAX_WER_RATIO" 'BEGIN{exit !(b>0 && w>b*r)}'; then
        echo "==> excluding outlier ${path##*/} (val_wer ${wer} vs best ${BEST_WER})"
    else
        [[ -f "$path" ]] && KEPT+=("$path")
    fi
done
BEST=("${KEPT[@]:0:$TOPK}")
[[ ${#BEST[@]} -gt 0 ]] || { echo "ERROR: no usable checkpoint" >&2; exit 1; }
echo "==> averaging ${#BEST[@]} checkpoint(s) of ${RUN_EXP}:"; printf '      %s\n' "${BEST[@]##*/}"

STAGE="${RUN_DIR}/.avg_stage_$$"; mkdir -p "$STAGE"; trap 'rm -rf "$STAGE"' EXIT
STAGED=()
for c in "${BEST[@]}"; do
    d="${STAGE}/${c##*/}"
    ln "$c" "$d" 2>/dev/null || cp "$c" "$d" || { echo "ERROR: cannot pin ${c}" >&2; exit 1; }
    STAGED+=("$d")
done
CKPT_CSV="$(IFS=,; echo "${STAGED[*]}")"

rm -f "$AVG_NEMO"   # the run is still training: an older average would be silently stale
srun --ntasks=1 --nodes=1 --container-image="$CONTAINER" $MOUNTS bash -c "
    cd /code && export PYTHONPATH=/code:\$PYTHONPATH HYDRA_FULL_ERROR=1 &&
    python scripts/checkpoint_averaging/average_model_checkpoints.py \
        --config-path=/code/examples/asr/conf/fastconformer --config-name=${AVG_CONFIG_NAME} \
        name=${AVG_DIR}/top${TOPK} \
        +model_class=${AVG_MODEL_CLASS} \
        +checkpoint_paths=\\\"[${CKPT_CSV}]\\\" \
        model.tokenizer.dir=${TOKENIZER_DIR} model.tokenizer.type=bpe \
        ${AVG_OVERRIDES} \
        ++model.validation_ds.use_lhotse=true model.validation_ds.manifest_filepath=${VAL_MANIFEST} \
        model.validation_ds.batch_size=16 \
        ~model.train_ds ~trainer.strategy \
        trainer.devices=1 trainer.accelerator=cpu trainer.precision=32 \
        trainer.num_nodes=1 trainer.logger=false trainer.enable_checkpointing=false"
[[ -f "$AVG_NEMO" ]] || { echo "ERROR: averaging produced no ${AVG_NEMO}" >&2; exit 1; }
echo "==> averaged model: ${AVG_NEMO}"

find_launch_dir() {
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/launch/eval_nemotron.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    echo "${CODE_DIR}/launch"
}
LAUNCH_DIR="$(find_launch_dir)"
declare -a LABELS=() AGGS=()
for ms in ${MAX_SYMBOLS_LIST}; do
    echo; echo "=================== leaderboard eval: ${RUN_EXP}, max_symbols=${ms} ==================="
    if [[ "$ms" == "default" ]]; then MSV=""; else MSV="$ms"; fi
    MODEL_PATH="$AVG_NEMO" EXP_NAME="${RUN_EXP}" PROJECT="${PROJECT}" OUTPUT_PREFIX="${OUTPUT_PREFIX}" \
    CODE_DIR="${CODE_DIR}" CONTAINER="${CONTAINER}" FULL_CONTEXT=1 CHUNK_SIZE=16 MODE=offline PAD_EXTRA_SECONDS=0.5 \
    MAX_SYMBOLS="${MSV}" REPORT_WANDB=0 EVAL_TAG="top${TOPK}_ms${ms}" \
        bash "${LAUNCH_DIR}/eval_nemotron.sh" || echo "WARNING: eval at max_symbols=${ms} returned non-zero" >&2
    # Same order eval_nemotron.sh builds the label in: ..._offline[_ms<N>]_fullctx_pad<P>
    sub="chunk16_offline"; [[ -n "$MSV" ]] && sub="${sub}_ms${MSV}"; sub="${sub}_fullctx_pad0.5"
    LABELS+=("ms=${ms}")
    AGGS+=("$(ls -t "${OUTPUT_PREFIX}/results/${PROJECT}/${RUN_EXP}"/eval_*/"${sub}"/aggregate.log 2>/dev/null | head -1)")
done

echo; echo "=================== ${RUN_EXP}: results ==================="
python3 - "${AVG_DIR}/eval_summary_top${TOPK}.txt" "${LABELS[@]}" -- "${AGGS[@]}" <<'PY'
import sys
out = sys.argv[1]; rest = sys.argv[2:]; i = rest.index("--")
labels, files = rest[:i], rest[i + 1:]
res = []
for f in files:
    d = {}
    if f:
        for line in open(f):
            p = line.rstrip("\n").split("\t")
            if p[0] == "RESULT" and len(p) >= 3 and p[1] != "Average":
                d[p[1]] = float(p[2])
    res.append(d)
names = sorted(set().union(*[set(d) for d in res]))
lines = ["%-28s " % "dataset" + " ".join("%10s" % l for l in labels)]
for n in names:
    lines.append("%-28s " % n + " ".join("%10s" % ("%.2f" % d[n] if n in d else "-") for d in res))
def mean(d, keep=lambda n: True):
    v = [d[n] for n in names if n in d and keep(n)]
    return sum(v) / len(v) if v else float("nan")
lines.append("-" * (29 + 11 * len(labels)))
lines.append("%-28s " % "macro (all sets)" + " ".join("%10.2f" % mean(d) for d in res))
lines.append("%-28s " % "LibriSpeech clean+other" + " ".join("%10.2f" % mean(d, lambda n: n.startswith("librispeech")) for d in res))
txt = "\n".join(lines); print(txt); open(out, "w").write(txt + "\n")
PY
echo "==> summary saved to ${AVG_DIR}/eval_summary_top${TOPK}.txt"
