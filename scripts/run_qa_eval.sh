#!/bin/bash

# PopQA / TriviaQA with refusals excluded: relabel, retrain the detector, score
# it, run the published detectors and the uncertainty baselines on the same
# rows, and build the comparison table.
#
#   export CUDA_VISIBLE_DEVICES=0,1,2,3
#   nohup bash scripts/run_qa_eval.sh > logs/qa_eval.log 2>&1 &
#
# Every phase can be switched off (STEP_VIEWS=0, STEP_FIT=0, ...), and each one
# skips work already on disk, so a rerun after a failure resumes where it
# stopped. Uses GPU ${GPU} for the steps that need one; no API, no vLLM.

set -u -o pipefail
mkdir -p logs results figs

R="${R:-${DATA_ROOT:-./data}}"
DATASETS="${DATASETS:-popqa triviaqa}"
MODELS="${MODELS:-llama31_8b qwen25_7b mistral_7b}"
VIEW="${VIEW:-official_norefusal}"
VARIANT="${VARIANT:-v3_norefusal}"
GPU="${GPU:-1}"
PY=".venv/bin/python"

STEP_VIEWS="${STEP_VIEWS:-1}"
STEP_FIT="${STEP_FIT:-1}"
STEP_SCORE="${STEP_SCORE:-1}"
STEP_PUBLISHED="${STEP_PUBLISHED:-1}"
STEP_UNCERTAINTY="${STEP_UNCERTAINTY:-1}"
STEP_TABLE="${STEP_TABLE:-1}"

model_id() {
    case "$1" in
        llama31_8b) echo meta-llama/Meta-Llama-3.1-8B-Instruct ;;
        qwen25_7b)  echo Qwen/Qwen2.5-7B-Instruct ;;
        mistral_7b) echo mistralai/Mistral-7B-Instruct-v0.3 ;;
        *) echo "unknown model $1" >&2; return 1 ;;
    esac
}

echo "view=${VIEW} variant=${VARIANT} datasets=[${DATASETS}] models=[${MODELS}]"

for DS in ${DATASETS}; do
    echo; echo "################ ${DS}"
    for m in ${MODELS}; do
        B="${R}/${DS}/run1/${m}"
        mid="$(model_id "$m")" || exit 1

        # 1. labels: containment, refusals detected from wording and removed
        if [[ "${STEP_VIEWS}" == "1" ]]; then
            echo "== ${DS} ${m}: label view ${VIEW}"
            "${PY}" -m src.make_label_views --base "${B}" --dataset "${DS}" \
                --official-rule contains --official-refusals heuristic \
                --view-suffix "_${VIEW#official_}" --show 3 \
                | grep -E "^\[|removed|kept|     -"
        fi

        # 2. retrain the detector on those labels
        if [[ "${STEP_FIT}" == "1" && ! -f "${B}/detectors/ensemble_${VARIANT}.pt" ]]; then
            echo "== ${DS} ${m}: fit"
            OUT_ROOT="${R}/${DS}" MODELS="${m}" \
            FIT_GPU="${GPU}" PCA_DIM=128 VARIANT="${VARIANT}" LABEL_VIEW="${VIEW}" \
            RUN_STREAM=0 RUN_EVALUATION=0 \
                bash scripts/run_all_models.sh > "logs/${DS}_${m}_${VARIANT}_fit.log" 2>&1 \
                || { echo "   fit failed; see logs/${DS}_${m}_${VARIANT}_fit.log"; continue; }
        fi

        # 3. score ours on the held-out split
        if [[ "${STEP_SCORE}" == "1" ]]; then
            "${PY}" -m src.score_offline --base "${B}" --split "test.${VIEW}" \
                --detector "${B}/detectors/ensemble_${VARIANT}.pt" --label main \
                --detector "${B}/detectors/ablation_${VARIANT}.pt" --label ablation \
                --quiet --out "results/${DS}_${VARIANT}_${m}.csv" \
                | grep -E "labelled| mean " | head -3
        fi

        # 4. SAPLMA / MIND / MHAD on exactly the same rows
        if [[ "${STEP_PUBLISHED}" == "1" ]]; then
            EX="${B}/split_${VIEW}"
            if [[ ! -f "${EX}/Y_test.npy" ]]; then
                "${PY}" -m src.export_npy_splits --base "${B}" --view "${VIEW}" \
                    --out "${EX}" > "logs/${DS}_${m}_${VIEW}_export.log" 2>&1
            fi
            CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -m src.run_published_baselines \
                --base "${B}" --tag "${m}" --export-dir "${EX}" \
                --models-dir "${B}/baselines_${VIEW}" \
                > "logs/${DS}_${m}_${VIEW}_published.log" 2>&1
            grep -E "AUROC" "logs/${DS}_${m}_${VIEW}_published.log" | sed 's/^/   /'
        fi

        # 5. uncertainty baselines from the stored generations
        if [[ "${STEP_UNCERTAINTY}" == "1" && ! -f "${B}/test.${VIEW}/baselines.csv" ]]; then
            CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -m src.baselines score \
                --model "${mid}" --run-dir "${B}/test.${VIEW}" \
                --out "${B}/test.${VIEW}/baselines.csv" --p-true \
                > "logs/${DS}_${m}_${VIEW}_uncertainty.log" 2>&1 \
                || echo "   uncertainty baselines failed; see its log"
        fi
    done

    # 6. one table per dataset
    if [[ "${STEP_TABLE}" == "1" ]]; then
        echo; echo "== ${DS}: comparison"
        "${PY}" -m src.make_comparison --base "${R}/${DS}/run1" \
            --models "$(echo ${MODELS} | tr ' ' ,)" \
            --variants "PCA-128=ensemble_${VARIANT}.pt" --primary PCA-128 \
            --split "test.${VIEW}" --baselines-dir "baselines_${VIEW}" \
            --out "results/${DS}_${VARIANT}_comparison"
    fi
done
