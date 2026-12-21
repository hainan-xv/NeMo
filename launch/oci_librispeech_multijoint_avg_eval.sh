#!/bin/bash
#SBATCH -A nemotron_speechprod_asr
#SBATCH -J nemotron_speech_asr:oci-librispeech-multijoint-avg-eval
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

# ---------------------------------------------------------------------------
# MULTI-JOINT (RNN-T + CHAT16 + TDT) :: average the best checkpoints, then score EACH HEAD on the leaderboard.
#
#   sbatch launch/oci_librispeech_multijoint_avg_eval.sh
#
# 1. Average the top-K checkpoints (by val_wer) of the multi-joint run into ONE multi-joint .nemo.
#    Selection mirrors launch/eval_chat.sh: outliers (> MAX_WER_RATIO x best) dropped, -last/-unfinished excluded,
#    chosen files hard-linked first so a live run's save_top_k rotation cannot delete one mid-average.
# 2. Split that .nemo into three ordinary single-head models (scripts/split_multijoint_heads.py): same encoder and
#    prediction network, one joint each -- so any WER difference between them is the HEAD alone.
# 3. Run the standard leaderboard eval (launch/eval_nemotron.sh) on each: full-context encoder, offline, chunk 16 (only
#    the CHAT head uses it), 0.5 s trailing pad -- the same decode settings for all three.
# 4. Print and save a side-by-side comparison (per dataset, 7-set macro, LibriSpeech-only mean).
#
# Not on W&B on purpose (REPORT_WANDB=0): the corporate key defaults to the `nvidia` entity.
# ---------------------------------------------------------------------------
set -uo pipefail

TOPK="${TOPK:-5}"
MAX_WER_RATIO="${MAX_WER_RATIO:-2.0}"
LUSTRE=/lustre/fsw/portfolios/nemotron
MYDIR=${LUSTRE}/users/hainanx
OUTPUT_PREFIX="${OUTPUT_PREFIX:-${MYDIR}}"
PROJECT="${PROJECT:-LibriSpeechFCRNNT}"
RUN_EXP="${RUN_EXP:-oci_librispeech_fc_large_multijoint_encinit}"
CODE_DIR="${CODE_DIR:-${MYDIR}/NeMo_SCRIPT_cc}"
CONTAINER="${CONTAINER:-/lustre/fsw/portfolios/llmservice/users/heh/containers/nemo-26.02-streaming-speechlm.sqsh}"
TOKENIZER_DIR="${TOKENIZER_DIR:-${MYDIR}/tokenizers/librispeech_spe_bpe_1024}"
VAL_MANIFEST="${VAL_MANIFEST:-${MYDIR}/data/librispeech_val/val_dev_clean_other.json}"
CONFIG_NAME=librispeech_multijoint_large

RUN_DIR="${OUTPUT_PREFIX}/results/${PROJECT}/${RUN_EXP}"
CKPT_DIR="${RUN_DIR}/${RUN_EXP}/checkpoints"
AVG_DIR="${RUN_DIR}/averaged"
AVG_NEMO="${AVG_DIR}/top${TOPK}-averaged.nemo"
HEADS_DIR="${AVG_DIR}/heads_top${TOPK}"
mkdir -p "$AVG_DIR" slurm_out

[[ -d "$CKPT_DIR" ]] || { echo "ERROR: no checkpoints at ${CKPT_DIR}" >&2; exit 1; }
[[ -s "${TOKENIZER_DIR}/tokenizer.model" ]] || { echo "ERROR: no tokenizer at ${TOKENIZER_DIR}" >&2; exit 1; }

MOUNTS="--container-mounts=/lustre/fsw:/lustre/fsw,${CODE_DIR}:/code,${OUTPUT_PREFIX}:${OUTPUT_PREFIX}"

# ------------------------------- 1. average ---------------------------------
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

# Always rebuild: the run is still training, so an older average would be silently stale.
rm -f "$AVG_NEMO"
srun --ntasks=1 --nodes=1 --container-image="$CONTAINER" $MOUNTS bash -c "
    cd /code && export PYTHONPATH=/code:\$PYTHONPATH HYDRA_FULL_ERROR=1 &&
    python scripts/checkpoint_averaging/average_model_checkpoints.py \
        --config-path=/code/examples/asr/conf/fastconformer --config-name=${CONFIG_NAME} \
        name=${AVG_DIR}/top${TOPK} \
        +model_class=nemo.collections.asr.models.multijoint_bpe_models.EncDecMultiJointBPEModel \
        +checkpoint_paths=\\\"[${CKPT_CSV}]\\\" \
        model.tokenizer.dir=${TOKENIZER_DIR} model.tokenizer.type=bpe \
        ++model.validation_ds.use_lhotse=true model.validation_ds.manifest_filepath=${VAL_MANIFEST} \
        model.validation_ds.batch_size=16 \
        ~model.train_ds ~trainer.strategy \
        trainer.devices=1 trainer.accelerator=cpu trainer.precision=32 \
        trainer.num_nodes=1 trainer.logger=false trainer.enable_checkpointing=false"
[[ -f "$AVG_NEMO" ]] || { echo "ERROR: averaging produced no ${AVG_NEMO}" >&2; exit 1; }
echo "==> averaged multi-joint model: ${AVG_NEMO}"

# -------------------------------- 2. split ----------------------------------
rm -rf "$HEADS_DIR"
srun --ntasks=1 --nodes=1 --container-image="$CONTAINER" $MOUNTS bash -c "
    cd /code && export PYTHONPATH=/code:\$PYTHONPATH &&
    python scripts/split_multijoint_heads.py --model ${AVG_NEMO} --out_dir ${HEADS_DIR} --tokenizer_dir ${TOKENIZER_DIR}"
for h in rnnt chat tdt; do [[ -f "${HEADS_DIR}/${h}.nemo" ]] || { echo "ERROR: split produced no ${h}.nemo" >&2; exit 1; }; done

# --------------------------- 3. leaderboard per head -------------------------
find_launch_dir() {
    [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/launch/eval_nemotron.sh" ]] && { echo "${SLURM_SUBMIT_DIR}/launch"; return; }
    echo "${CODE_DIR}/launch"
}
LAUNCH_DIR="$(find_launch_dir)"
declare -A AGG
for h in rnnt chat tdt; do
    echo; echo "=================== leaderboard eval: ${h} head ==================="
    EXP="${RUN_EXP}_top${TOPK}_${h}"
    MODEL_PATH="${HEADS_DIR}/${h}.nemo" EXP_NAME="${EXP}" PROJECT="${PROJECT}" OUTPUT_PREFIX="${OUTPUT_PREFIX}" \
    CODE_DIR="${CODE_DIR}" CONTAINER="${CONTAINER}" FULL_CONTEXT=1 CHUNK_SIZE=16 MODE=offline \
    PAD_EXTRA_SECONDS=0.5 REPORT_WANDB=0 EVAL_TAG="top${TOPK}_${h}" \
        bash "${LAUNCH_DIR}/eval_nemotron.sh" || echo "WARNING: eval for head ${h} returned non-zero" >&2
    AGG[$h]="$(ls -t "${OUTPUT_PREFIX}/results/${PROJECT}/${EXP}"/eval_*/*/aggregate.log 2>/dev/null | head -1)"
done

# ------------------------------ 4. compare ----------------------------------
echo; echo "=================== head comparison ==================="
python3 - "${AVG_DIR}/head_comparison_top${TOPK}.txt" "${AGG[rnnt]:-}" "${AGG[chat]:-}" "${AGG[tdt]:-}" <<'PY'
import sys
out, files = sys.argv[1], dict(zip(("rnnt", "chat", "tdt"), sys.argv[2:5]))
res = {}
for h, f in files.items():
    d = {}
    if f:
        for line in open(f):
            p = line.rstrip("\n").split("\t")
            if p[0] == "RESULT" and len(p) >= 3:
                d[p[1]] = float(p[2])
    res[h] = d
names = sorted(set().union(*[set(d) for d in res.values()]))
lines = ["%-28s %8s %8s %8s" % ("dataset", "rnnt", "chat", "tdt")]
for n in names:
    lines.append("%-28s " % n + " ".join("%8s" % ("%.2f" % res[h][n] if n in res[h] else "-") for h in ("rnnt", "chat", "tdt")))
def mean(h, keep=None):
    v = [res[h][n] for n in names if n in res[h] and (keep is None or keep(n))]
    return sum(v) / len(v) if len(v) and (keep or len(v) == len(names)) else float("nan")
lines.append("-" * 55)
lines.append("%-28s " % "macro (all sets)" + " ".join("%8.2f" % mean(h) for h in ("rnnt", "chat", "tdt")))
lines.append("%-28s " % "LibriSpeech clean+other" + " ".join("%8.2f" % mean(h, lambda n: n.startswith("librispeech")) for h in ("rnnt", "chat", "tdt")))
ok = {h: mean(h) for h in res if res[h] and len(res[h]) == len(names)}
if ok:
    best = min(ok, key=ok.get)
    lines.append("best head by macro WER: %s (%.2f)" % (best, ok[best]))
else:
    lines.append("best head: undetermined (a head is missing results)")
txt = "\n".join(lines)
print(txt)
open(out, "w").write(txt + "\n")
PY
echo "==> comparison saved to ${AVG_DIR}/head_comparison_top${TOPK}.txt"
