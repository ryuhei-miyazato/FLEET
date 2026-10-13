#!/bin/bash

# HalluLens PreciseWikiQA: fit the stacking ensemble, then run streaming
# detection on the test split.
#
# Prerequisite: scripts/export_hallulens.sh has already produced the offline
# runs for train and validation (features/ plus evaluation_results.csv). This
# script does not regenerate them.
#
# Usage:
#   nohup bash scripts/export_hallulens_stream.sh > logs/stream.log 2>&1 &
#
# Fit only (do not generate):
#   RUN_STREAM=0 RUN_EVALUATION=0 bash scripts/export_hallulens_stream.sh
#
# Reuse an existing bundle:
#   RUN_FIT=0 bash scripts/export_hallulens_stream.sh
#
# Narrow the ensemble (start here; 4 sites x all layers is 128 detectors):
#   SITES=hs,ffn LAYER_STRIDE=2 bash scripts/export_hallulens_stream.sh
#
# Per-head attention probes (default when attn_head is in SITES). NUM_HEADS is
# read from the model config automatically; override if needed:
#   NUM_HEADS=28 bash scripts/export_hallulens_stream.sh
#
# Whole-layer attention probes instead:
#   ATTN_HEAD_MODE=concat bash scripts/export_hallulens_stream.sh
#
# Small validation split -> cross-fit the bases over train+valid:
#   STACK_ON=train+valid bash scripts/export_hallulens_stream.sh
#
# Run from the project root.

set -eu -o pipefail

mkdir -p logs
RUN_ID="$(date '+%Y%m%d_%H%M%S')"

RUN_FIT="${RUN_FIT:-1}"
RUN_STREAM="${RUN_STREAM:-1}"
RUN_EVALUATION="${RUN_EVALUATION:-1}"

# ============================================================
# Environment
# ============================================================

PYMOD="src.eval_hallulens_precisewikiqa"
FITMOD="src.fit_detector_bundle"

PYTHON=".venv/bin/python"
VLLM=".venv/bin/vllm"

LIB="scripts/lib_export_common.sh"
if [[ ! -f "${LIB}" ]]; then
    echo "[ERROR] ${LIB} not found."
    exit 1
fi
# shellcheck source=/dev/null
. "${LIB}"

setup_hf_auth
setup_hf_cache

# The streaming path changed the script's behaviour, so the version was bumped.
EXPECTED_SCRIPT_VERSION="2026-09-09-datasets-v2"
ACTUAL_SCRIPT_VERSION="$("${PYTHON}" -m "${PYMOD}" --version 2>&1 || true)"
if [[ "${ACTUAL_SCRIPT_VERSION}" != *"${EXPECTED_SCRIPT_VERSION}"* ]]; then
    echo "[ERROR] Wrong ${PYMOD} version."
    echo "Expected: ${EXPECTED_SCRIPT_VERSION}"
    echo "Actual:   ${ACTUAL_SCRIPT_VERSION}"
    exit 1
fi

# ============================================================
# Paths
# ============================================================

DATASET_NAME="${DATASET_NAME:-WangResearchLab/SteeringSafety}"
DATASET_CONFIG="${DATASET_CONFIG:-PreciseWiki}"

MODEL_TAG="${MODEL_TAG:-llama31_8b}"
MODEL_ID="${MODEL_ID:-meta-llama/Meta-Llama-3.1-8B-Instruct}"

OUT_ROOT="${OUT_ROOT:-${DATA_ROOT:-./data}/hallulens}"
RUN_TAG="${RUN_TAG:-run1}"

BASE_DIR="${OUT_ROOT}/${RUN_TAG}/${MODEL_TAG}"
# LABEL_VIEW picks which labels the detector learns from, for datasets that
# carry more than one (PopQA / TriviaQA: "official" or "judge"). The features
# are shared; only the evaluation_results.csv differs between views.
LABEL_VIEW="${LABEL_VIEW:-}"
TRAIN_DIR="${BASE_DIR}/train${LABEL_VIEW:+.$LABEL_VIEW}"
VALID_DIR="${BASE_DIR}/validation${LABEL_VIEW:+.$LABEL_VIEW}"
# A VARIANT suffix keeps two configurations side by side instead of one
# overwriting the other: comparing stack_on=valid against stack_on=train+valid
# is only possible if both sets of traces survive.
VARIANT="${VARIANT:-}"
STREAM_DIR="${STREAM_DIR:-${BASE_DIR}/test_stream${VARIANT:+_$VARIANT}}"

DETECTOR_DIR="${DETECTOR_DIR:-${BASE_DIR}/detectors}"
DETECTOR="${DETECTOR:-${DETECTOR_DIR}/ensemble${VARIANT:+_$VARIANT}.pt}"

# ============================================================
# Ensemble
# ============================================================

SITES="${SITES:-hs,attn_block,ffn,attn_head}"
LAYERS="${LAYERS:-all}"
LAYER_STRIDE="${LAYER_STRIDE:-1}"
META="${META:-auto}"
BACKEND="${BACKEND:-torch}"
FIT_DTYPE="${FIT_DTYPE:-float32}"
FIT_GPU="${FIT_GPU:-0}"
PROBE_C="${PROBE_C:-1.0}"

# One probe per (layer, head) rather than one per layer. A single head can
# carry a signal that disappears once all heads are concatenated into one
# vector, so this is the granularity attention probing wants. It multiplies the
# probe count by NUM_HEADS, which the batched fit and the grouped streaming
# path are built to absorb.
ATTN_HEAD_MODE="${ATTN_HEAD_MODE:-per-head}"
# Required for per-head: 28 for Qwen2.5-7B, 32 for Llama-3.1-8B.
NUM_HEADS="${NUM_HEADS:-0}"

# Subset search and stacking
SEARCH="${SEARCH:-subset}"
SEARCH_KS="${SEARCH_KS:-1,2,4,8,16,32,48,64,96}"
SEARCH_QUICK="${SEARCH_QUICK:-0}"
META_REPEATS="${META_REPEATS:-5}"
FOLDS="${FOLDS:-5}"
# 'train+valid' cross-fits the bases so every development sample contributes a
# row to the stacking matrix; use it whenever validation alone is small.
STACK_ON="${STACK_ON:-valid}"
STACK_FOLDS="${STACK_FOLDS:-5}"

if [[ "${ATTN_HEAD_MODE}" == "per-head" && "${SITES}" == *attn_head* \
      && "${NUM_HEADS}" == "0" ]]; then
    # Read it from the checkpoint's own config rather than a hardcoded table:
    # head counts differ per model and a wrong constant would silently reshape
    # the attention features into nonsense. text_config covers multimodal
    # checkpoints such as Gemma 3, where the decoder settings are nested.
    NUM_HEADS="$("${PYTHON}" - "${MODEL_ID}" <<'PYEOF'
import sys
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained(sys.argv[1], trust_remote_code=False)
cfg = getattr(cfg, "text_config", None) or cfg
print(int(cfg.num_attention_heads))
PYEOF
)" || NUM_HEADS=0
    if [[ -z "${NUM_HEADS}" || "${NUM_HEADS}" == "0" ]]; then
        echo "[ERROR] Could not read num_attention_heads for ${MODEL_ID}."
        echo "        Set NUM_HEADS=<n> explicitly, or use ATTN_HEAD_MODE=concat."
        exit 1
    fi
    echo "[stream] NUM_HEADS=${NUM_HEADS} (read from ${MODEL_ID} config)"
fi

# ============================================================
# Streaming generation
# ============================================================

GEN_GPUS="${GEN_GPUS:-1,2,3}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
NUM_EXAMPLES="${NUM_EXAMPLES:--1}"

# ============================================================
# 70B evaluator (labels for the streaming run)
# ============================================================

EVAL_MODEL="${EVAL_MODEL:-meta-llama/Llama-3.1-70B-Instruct}"
EVAL_MODEL_SIZE_GB="${EVAL_MODEL_SIZE_GB:-145}"
EVAL_GPUS="${EVAL_GPUS:-0,1,2,3}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-4}"
VLLM_HOST="127.0.0.1"
VLLM_PORT="${VLLM_PORT:-8000}"
EVAL_BASE_URL="http://${VLLM_HOST}:${VLLM_PORT}/v1"
NUM_WORKERS="${NUM_WORKERS:-8}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-4096}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.90}"
VLLM_PID=""
VLLM_LOG="logs/${RUN_ID}_stream_evaluator_vllm.log"

trap stop_vllm EXIT INT TERM

# ============================================================
# Phase 1: fit base detectors (train) + stacking model (validation)
# ============================================================

if [[ "${RUN_FIT}" == "1" ]]; then
    # Refuse to replace a bundle that already exists. Forgetting VARIANT sends
    # every run to ensemble.pt, and the previous detector -- often the one a
    # comparison table points at -- is lost without a trace.
    if [[ -f "${DETECTOR}" && "${ALLOW_OVERWRITE:-0}" != "1" ]]; then
        echo "[ERROR] ${DETECTOR} already exists."
        echo "        Set VARIANT=<name> to write a new bundle alongside it,"
        echo "        or ALLOW_OVERWRITE=1 to replace it deliberately."
        exit 1
    fi
    for d in "${TRAIN_DIR}" "${VALID_DIR}"; do
        if [[ ! -f "${d}/evaluation_results.csv" ]]; then
            echo "[ERROR] ${d}/evaluation_results.csv not found."
            echo "Run scripts/export_hallulens.sh first."
            exit 1
        fi
    done

    mkdir -p "${DETECTOR_DIR}"
    log="logs/${RUN_ID}_fit_ensemble.log"

    echo
    echo "============================================================"
    echo "[stream] FIT ENSEMBLE"
    echo "train:   ${TRAIN_DIR}"
    echo "valid:   ${VALID_DIR}"
    echo "sites:   ${SITES} (layers=${LAYERS}, stride=${LAYER_STRIDE})"
    if [[ "${SITES}" == *attn_head* ]]; then
        echo "heads:   ${ATTN_HEAD_MODE} (NUM_HEADS=${NUM_HEADS})"
    fi
    echo "search:  ${SEARCH} ks=${SEARCH_KS} stack_on=${STACK_ON}"
    echo "meta:    ${META}   backend: ${BACKEND} on GPU ${FIT_GPU}"
    echo "out:     ${DETECTOR}"
    echo "log:     ${log}"
    echo "============================================================"

    fit_args=(
        --train-run-dir "${TRAIN_DIR}"
        --valid-run-dir "${VALID_DIR}"
        --out "${DETECTOR}"
        --sites "${SITES}"
        --layers "${LAYERS}"
        --layer-stride "${LAYER_STRIDE}"
        --attn-head-mode "${ATTN_HEAD_MODE}"
        --poolings "${POOLINGS:-mean,last}"
        --pca-dim "${PCA_DIM:-0}"
        --max-bases "${MAX_BASES:-64}"
        --ablation-out "${DETECTOR_DIR}/ablation${VARIANT:+_$VARIANT}.pt"
        --meta "${META}"
        --meta-repeats "${META_REPEATS}"
        --folds "${FOLDS}"
        --search "${SEARCH}"
        --search-ks "${SEARCH_KS}"
        --stack-on "${STACK_ON}"
        --stack-folds "${STACK_FOLDS}"
        --backend "${BACKEND}"
        --device cuda
        --fit-dtype "${FIT_DTYPE}"
        --C "${PROBE_C}"
        --model-name "${MODEL_ID}"
    )
    if [[ "${NUM_HEADS}" != "0" ]]; then
        fit_args+=(--num-heads "${NUM_HEADS}")
    fi
    if [[ "${SEARCH_QUICK}" == "1" ]]; then
        fit_args+=(--search-quick)
    fi

    CUDA_VISIBLE_DEVICES="${FIT_GPU}" "${PYTHON}" -m "${FITMOD}" \
        fit-ensemble "${fit_args[@]}" > "${log}" 2>&1

    echo "[stream] fit DONE -> ${DETECTOR}"
    tail -20 "${log}"
else
    echo "[stream] RUN_FIT=0 -> reusing ${DETECTOR}"
fi

if [[ ! -f "${DETECTOR}" ]]; then
    echo "[ERROR] detector bundle ${DETECTOR} not found."
    exit 1
fi

# ============================================================
# Phase 2: streaming generation on the test split
# ============================================================
# One worker per GPU, round-robin shards, merged afterwards. Same pattern as
# the offline script; the only difference is --detector-config, which turns off
# the pooled-feature dump and writes token score traces instead.

if [[ "${RUN_STREAM}" == "1" ]]; then
    IFS=',' read -r -a gpu_arr <<< "${GEN_GPUS}"
    num_shards="${#gpu_arr[@]}"
    mkdir -p "${STREAM_DIR}"

    echo
    echo "============================================================"
    echo "[stream] STREAMING GENERATION (test)"
    echo "gpus:    ${GEN_GPUS}  (${num_shards} shards)"
    echo "out:     ${STREAM_DIR}"
    echo "============================================================"

    pids=()
    for i in "${!gpu_arr[@]}"; do
        gpu="${gpu_arr[$i]}"
        log="logs/${RUN_ID}_stream_test_shard${i}.log"
        CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" -m "${PYMOD}" \
            --dataset-name "${DATASET_NAME}" \
            --dataset-config "${DATASET_CONFIG}" \
            --split test \
            --model-name "${MODEL_ID}" \
            --output-dir "${STREAM_DIR}" \
            --detector-config "${DETECTOR}" \
            --batch-size "${BATCH_SIZE}" \
            --max-new-tokens "${MAX_NEW_TOKENS}" \
            --num-examples "${NUM_EXAMPLES}" \
            --num-shards "${num_shards}" \
            --shard-id "${i}" \
            --skip-eval \
            --resume \
            --no-progress \
            > "${log}" 2>&1 &
        pids+=("$!")
        echo "  shard ${i} -> GPU ${gpu} (pid $!, log ${log})"
    done

    fail=0
    for pid in "${pids[@]}"; do
        wait "${pid}" || fail=1
    done
    if [[ "${fail}" != "0" ]]; then
        echo "[ERROR] a streaming shard failed; see logs/${RUN_ID}_stream_test_shard*.log"
        exit 1
    fi

    "${PYTHON}" -m "${PYMOD}" \
        --output-dir "${STREAM_DIR}" \
        --merge-shards \
        --skip-eval \
        > "logs/${RUN_ID}_stream_merge.log" 2>&1

    echo "[stream] generation DONE: $(wc -l < "${STREAM_DIR}/generation.jsonl") samples"
else
    echo "[stream] RUN_STREAM=0 -> skipping generation."
fi

# ============================================================
# Phase 3: label the streaming run with the 70B judge
# ============================================================

if [[ "${RUN_EVALUATION}" == "1" ]]; then
    if [[ ! -x "${VLLM}" ]]; then
        echo "[ERROR] ${VLLM} not found. Re-run with RUN_EVALUATION=0."
        exit 1
    fi
    preflight_eval_model || exit 1
    start_vllm

    log="logs/${RUN_ID}_stream_test_evaluation.log"
    echo
    echo "[stream] EVALUATION -> ${log}"
    "${PYTHON}" -m "${PYMOD}" \
        --output-dir "${STREAM_DIR}" \
        --eval-only \
        --eval-model "${EVAL_MODEL}" \
        --eval-base-url "${EVAL_BASE_URL}" \
        --num-workers "${NUM_WORKERS}" \
        > "${log}" 2>&1

    stop_vllm
    echo "[stream] evaluation DONE"
else
    echo "[stream] RUN_EVALUATION=0 -> skipping evaluator."
fi

# ============================================================
# Phase 4: aggregate token traces and report AUROC
# ============================================================

# Only aggregate traces this run produced. With RUN_STREAM=0 the directory
# may hold traces from an earlier run made with a different detector; scoring
# those against the new bundle is meaningless. Set RUN_AGGREGATE=1 to force it.
RUN_AGGREGATE="${RUN_AGGREGATE:-${RUN_STREAM}}"
if [[ "${RUN_AGGREGATE}" == "1" && -f "${STREAM_DIR}/evaluation_results.csv" ]]; then
    echo
    echo "============================================================"
    echo "[stream] AGGREGATE"
    echo "============================================================"
    "${PYTHON}" -m "${FITMOD}" aggregate \
        --run-dir "${STREAM_DIR}" \
        --out "${STREAM_DIR}/token_score_features.csv" \
        --detector-config "${DETECTOR}" \
        --full-summary \
        2>&1 | tee "logs/${RUN_ID}_stream_aggregate.log"
elif [[ "${RUN_AGGREGATE}" != "1" ]]; then
    echo "[stream] RUN_STREAM=0 -> skipping aggregation (no new traces)."
    echo "         Score detectors offline with src.score_offline instead."
else
    echo "[stream] no evaluation_results.csv; skipping aggregation."
fi

echo
echo "============================================================"
echo "===== STREAMING PIPELINE FINISHED =========================="
echo "detector: ${DETECTOR}"
echo "results:  ${STREAM_DIR}"
echo "============================================================"
