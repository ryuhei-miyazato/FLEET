#!/bin/bash

# PopQA / TriviaQA: generate, extract internal representations, label with the
# OpenAI API judge, then derive the two label views (dataset metric / judge).
#
#   export OPENAI_API_KEY=sk-...
#   DATASET=popqa MODEL_TAG=qwen25_7b MODEL_ID=Qwen/Qwen2.5-7B-Instruct \
#     nohup bash scripts/export_qa.sh > logs/popqa_qwen.log 2>&1 &
#
# Phases can be switched off: RUN_GENERATION=0, RUN_EVALUATION=0, RUN_VIEWS=0.
# No vLLM is involved: the judge is the OpenAI API.

set -eu -o pipefail
mkdir -p logs
RUN_ID="$(date '+%Y%m%d_%H%M%S')"

DATASET="${DATASET:?set DATASET=popqa or DATASET=triviaqa}"
case "${DATASET}" in popqa|triviaqa) ;; *)
    echo "[ERROR] DATASET must be popqa or triviaqa, got ${DATASET}"; exit 1;; esac

MODEL_TAG="${MODEL_TAG:?set MODEL_TAG}"
MODEL_ID="${MODEL_ID:?set MODEL_ID}"
OUT_ROOT="${OUT_ROOT:-${DATA_ROOT:-./data}/${DATASET}}"
RUN_TAG="${RUN_TAG:-run1}"
BASE_DIR="${OUT_ROOT}/${RUN_TAG}/${MODEL_TAG}"

RUN_GENERATION="${RUN_GENERATION:-1}"
RUN_EVALUATION="${RUN_EVALUATION:-1}"
RUN_VIEWS="${RUN_VIEWS:-1}"

# Same proportions and sizes as PreciseWikiQA (4,000 / 1,000 / 5,000), so the
# three datasets are compared on comparable footing. The fractions must be the
# same for every split: they define the hash partition that keeps the splits
# disjoint, and a split run with different fractions would overlap the others.
SPLIT_FRACTIONS="${SPLIT_FRACTIONS:-0.4,0.1,0.5}"
N_TRAIN="${N_TRAIN:-4000}"
N_VALID="${N_VALID:-1000}"
N_TEST="${N_TEST:-5000}"

GEN_GPUS="${GEN_GPUS:-0,1,2,3}"
# Batch size 1, as for the PreciseWikiQA extraction: the offline features and
# any later parity check are only comparable at the same batch size.
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"

JUDGE_MODEL="${JUDGE_MODEL:-gpt-4o-mini}"
NUM_WORKERS="${NUM_WORKERS:-16}"
# TriviaQA's own metric is exact match over aliases, which assumes a short
# extracted answer. The models here answer in sentences, and exact match then
# accepts none of them (0% on the smoke run against 62-83% by containment), so
# TriviaQA is labelled by alias containment -- PopQA's rule -- by default.
# OFFICIAL_RULE=exact_match restores the paper's metric.
if [[ -z "${OFFICIAL_RULE:-}" && "${DATASET}" == "triviaqa" ]]; then
    OFFICIAL_RULE="contains"
fi
OFFICIAL_RULE="${OFFICIAL_RULE:-}"
# Empty lets make_label_views decide: the judge's refusals when a judge ran,
# otherwise none, as in the original papers' accuracy.
OFFICIAL_REFUSALS="${OFFICIAL_REFUSALS:-}"

PYMOD="src.eval_hallulens_precisewikiqa"
PYTHON=".venv/bin/python"
LIB="scripts/lib_export_common.sh"
[[ -f "${LIB}" ]] && . "${LIB}" && setup_hf_auth && setup_hf_cache

EXPECTED_SCRIPT_VERSION="2026-09-09-datasets-v2"
ACTUAL="$("${PYTHON}" -m "${PYMOD}" --version 2>&1 || true)"
if [[ "${ACTUAL}" != *"${EXPECTED_SCRIPT_VERSION}"* ]]; then
    echo "[ERROR] ${PYMOD} is ${ACTUAL}, expected ${EXPECTED_SCRIPT_VERSION}"; exit 1
fi
if [[ "${RUN_EVALUATION}" == "1" && -z "${OPENAI_API_KEY:-}" ]]; then
    echo "[ERROR] OPENAI_API_KEY is not set; the judge needs it."; exit 1
fi

echo "============================================================"
echo "dataset : ${DATASET}   model: ${MODEL_ID}"
echo "out     : ${BASE_DIR}"
echo "sizes   : train ${N_TRAIN} / valid ${N_VALID} / test ${N_TEST} (fractions ${SPLIT_FRACTIONS})"
if [[ "${RUN_EVALUATION}" == "1" ]]; then
    echo "judge   : ${JUDGE_MODEL} via the OpenAI API"
else
    echo "labels  : dataset metric only (${OFFICIAL_RULE:-dataset default}), no judge"
fi
echo "============================================================"

declare -A NSPLIT=([train]="${N_TRAIN}" [validation]="${N_VALID}" [test]="${N_TEST}")

for split in train validation test; do
    out="${BASE_DIR}/${split}"
    mkdir -p "${out}"

    # ---------------- generation + extraction (sharded over GPUs)
    if [[ "${RUN_GENERATION}" == "1" ]]; then
        IFS=',' read -r -a gpus <<< "${GEN_GPUS}"
        echo; echo "[${split}] generation + extraction on GPUs ${GEN_GPUS}"
        pids=()
        for i in "${!gpus[@]}"; do
            CUDA_VISIBLE_DEVICES="${gpus[$i]}" "${PYTHON}" -m "${PYMOD}" \
                --dataset "${DATASET}" --split "${split}" \
                --split-fractions "${SPLIT_FRACTIONS}" \
                --subsample "${NSPLIT[$split]}" \
                --model-name "${MODEL_ID}" --output-dir "${out}" \
                --batch-size "${BATCH_SIZE}" --max-new-tokens "${MAX_NEW_TOKENS}" \
                --num-shards "${#gpus[@]}" --shard-id "${i}" \
                --skip-eval --resume --no-progress \
                > "logs/${RUN_ID}_${DATASET}_${MODEL_TAG}_${split}_shard${i}.log" 2>&1 &
            pids+=("$!")
        done
        fail=0
        for p in "${pids[@]}"; do wait "${p}" || fail=1; done
        if [[ "${fail}" != "0" ]]; then
            echo "[ERROR] a shard failed; see logs/${RUN_ID}_${DATASET}_${MODEL_TAG}_${split}_shard*.log"
            exit 1
        fi
        "${PYTHON}" -m "${PYMOD}" --output-dir "${out}" --merge-shards --skip-eval \
            > "logs/${RUN_ID}_${DATASET}_${MODEL_TAG}_${split}_merge.log" 2>&1
        echo "[${split}] $(wc -l < "${out}/generation.jsonl") generations"
    fi

    # ---------------- judge (OpenAI API)
    if [[ "${RUN_EVALUATION}" == "1" ]]; then
        echo "[${split}] judging with ${JUDGE_MODEL}"
        # label-method both: the judge's verdict and the dataset rule are both
        # recorded; the views below decide which one a detector trains on.
        # No --eval-base-url and no --eval-api-key: the OpenAI client then goes
        # to the OpenAI API and reads OPENAI_API_KEY from the environment. The
        # key is never put on the command line, where ps would show it.
        "${PYTHON}" -m "${PYMOD}" --output-dir "${out}" --eval-only \
            --dataset "${DATASET}" \
            --eval-model "${JUDGE_MODEL}" \
            --num-workers "${NUM_WORKERS}" --label-method both \
            > "logs/${RUN_ID}_${DATASET}_${MODEL_TAG}_${split}_judge.log" 2>&1
        echo "[${split}] judged"
    fi
done

# ---------------- label views: <split>.official and <split>.judge
if [[ "${RUN_VIEWS}" == "1" ]]; then
    echo
    view_args=(--base "${BASE_DIR}" --dataset "${DATASET}")
    [[ -n "${OFFICIAL_REFUSALS}" ]] && view_args+=(--official-refusals "${OFFICIAL_REFUSALS}")
    [[ -n "${OFFICIAL_RULE}" ]] && view_args+=(--official-rule "${OFFICIAL_RULE}")
    "${PYTHON}" -m src.make_label_views "${view_args[@]}"
fi

echo
if [[ "${RUN_EVALUATION}" == "1" ]]; then
    echo "done: ${BASE_DIR}/{train,validation,test}.{official,judge}"
else
    echo "done: ${BASE_DIR}/{train,validation,test}.official (no judge was run)"
fi
