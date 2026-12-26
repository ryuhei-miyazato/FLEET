#!/bin/bash

# Run every model through the streaming pipeline: fit the detector, generate
# with detection on the test split, label it with the 70B judge, aggregate.
#
#   nohup bash scripts/run_all_models.sh > logs/all_$(date +%Y%m%d_%H%M%S).log 2>&1 &
#
# Subsets and overrides:
#   MODELS="qwen25_7b mistral_7b" bash scripts/run_all_models.sh
#   RUN_EVALUATION=0 bash scripts/run_all_models.sh      # generate only
#   DRY_RUN=1 bash scripts/run_all_models.sh             # print, do not execute
#
# The models run one after another rather than in parallel: each phase already
# claims several GPUs (generation shards across GEN_GPUS, then the 70B judge
# across EVAL_GPUS), so overlapping two models would put two large models on the
# same devices.

set -u -o pipefail

mkdir -p logs
RUN_ID="$(date '+%Y%m%d_%H%M%S')"

# tag:hf_id, in the order they will run.
ALL_MODELS=(
    "llama31_8b:meta-llama/Meta-Llama-3.1-8B-Instruct"
    "qwen25_7b:Qwen/Qwen2.5-7B-Instruct"
    "mistral_7b:mistralai/Mistral-7B-Instruct-v0.3"
    "gemma3_12b:google/gemma-3-12b-it"
)

MODELS="${MODELS:-}"
DRY_RUN="${DRY_RUN:-0}"
OUT_ROOT="${OUT_ROOT:-${DATA_ROOT:-./data}/hallulens}"
# Passed down explicitly, so a dataset or label view chosen here is the one
# the per-model script uses.
export OUT_ROOT
export LABEL_VIEW="${LABEL_VIEW:-}"
RUN_TAG="${RUN_TAG:-run1}"

# Passed through to export_hallulens_stream.sh; listed here so one edit changes
# every model and the runs stay comparable.
export FIT_GPU="${FIT_GPU:-3}"
export GEN_GPUS="${GEN_GPUS:-1,2,3}"
export EVAL_GPUS="${EVAL_GPUS:-0,1,2,3}"
export SITES="${SITES:-hs,attn_block,ffn,attn_head}"
export ATTN_HEAD_MODE="${ATTN_HEAD_MODE:-per-head}"
export STACK_ON="${STACK_ON:-valid}"
# Outputs are suffixed with this, so a second configuration does not overwrite
# the first. Set it whenever a run is meant to be compared against an earlier
# one rather than to replace it.
export VARIANT="${VARIANT:-}"
export SEARCH_KS="${SEARCH_KS:-1,2,4,8,16,32,48,64,96}"
export META="${META:-auto}"
export BATCH_SIZE="${BATCH_SIZE:-4}"
export RUN_FIT="${RUN_FIT:-1}"
export RUN_STREAM="${RUN_STREAM:-1}"
export RUN_EVALUATION="${RUN_EVALUATION:-1}"

selected=()
if [[ -n "${MODELS}" ]]; then
    for want in ${MODELS}; do
        for entry in "${ALL_MODELS[@]}"; do
            [[ "${entry%%:*}" == "${want}" ]] && selected+=("${entry}")
        done
    done
    if [[ ${#selected[@]} -eq 0 ]]; then
        echo "[ERROR] MODELS='${MODELS}' matched nothing. Known tags:"
        printf '  %s\n' "${ALL_MODELS[@]%%:*}"
        exit 1
    fi
else
    selected=("${ALL_MODELS[@]}")
fi

echo "============================================================"
echo "run id     : ${RUN_ID}"
echo "models     : $(printf '%s ' "${selected[@]%%:*}")"
echo "sites      : ${SITES} (${ATTN_HEAD_MODE})"
echo "stack_on   : ${STACK_ON}   search ks: ${SEARCH_KS}"
echo "variant    : ${VARIANT:-<none, writes to the default paths>}"
echo "phases     : fit=${RUN_FIT} stream=${RUN_STREAM} eval=${RUN_EVALUATION}"
echo "gpus       : fit=${FIT_GPU} gen=${GEN_GPUS} eval=${EVAL_GPUS}"
echo "============================================================"

# A stale test_stream would be picked up by --resume and silently mixed with the
# new traces, which is unrecoverable after the fact because the two are
# indistinguishable once merged.
for entry in "${selected[@]}"; do
    tag="${entry%%:*}"
    d="${OUT_ROOT}/${RUN_TAG}/${tag}/test_stream${VARIANT:+_$VARIANT}"
    if [[ -d "${d}" && "${RUN_STREAM}" == "1" ]]; then
        echo "[WARN] ${d} already exists."
        if [[ "${DRY_RUN}" == "1" ]]; then
            echo "       would move it to ${d}_pre${RUN_ID}"
        else
            mv "${d}" "${d}_pre${RUN_ID}"
            echo "       moved to ${d}_pre${RUN_ID}"
        fi
    fi
done

status=()
for entry in "${selected[@]}"; do
    tag="${entry%%:*}"
    mid="${entry#*:}"
    log="logs/${RUN_ID}_${tag}.log"

    echo
    echo "############################################################"
    echo "## ${tag}  (${mid})"
    echo "## started $(date '+%F %T')  -> ${log}"
    echo "############################################################"

    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "MODEL_TAG=${tag} MODEL_ID=${mid} bash scripts/export_hallulens_stream.sh > ${log}"
        status+=("${tag}:dry")
        continue
    fi

    start=$SECONDS
    MODEL_TAG="${tag}" MODEL_ID="${mid}" \
        bash scripts/export_hallulens_stream.sh > "${log}" 2>&1
    rc=$?
    mins=$(( (SECONDS - start) / 60 ))

    if [[ ${rc} -eq 0 ]]; then
        echo "## ${tag} DONE in ${mins}m"
        status+=("${tag}:ok:${mins}m")
    else
        # Keep going: the models are independent, and stopping here would waste
        # the hours the remaining ones would have run overnight.
        echo "## ${tag} FAILED (exit ${rc}) after ${mins}m -- see ${log}"
        echo "## continuing with the next model"
        status+=("${tag}:FAILED(${rc})")
    fi
done

echo
echo "============================================================"
echo "summary"
for s in "${status[@]}"; do echo "  ${s}"; done
echo "============================================================"
echo
echo "next: confirm the two paths agree before trusting any AUROC"
for entry in "${selected[@]}"; do
    tag="${entry%%:*}"; mid="${entry#*:}"
    echo "  python -m src.diagnose_parity --model ${mid} \\"
    echo "      --run-dir ${OUT_ROOT}/${RUN_TAG}/${tag}/test \\"
    echo "      --detector ${OUT_ROOT}/${RUN_TAG}/${tag}/detectors/ensemble${VARIANT:+_$VARIANT}.pt \\"
    echo "      --n 8 --dtype float32"
done
