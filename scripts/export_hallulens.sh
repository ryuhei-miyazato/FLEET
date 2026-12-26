#!/bin/bash

# HalluLens PreciseWikiQA: parallel generation + feature extraction, then
# 70B evaluation.
#
# Usage:
#   nohup bash scripts/export_hallulens.sh > logs/export_hallulens.log 2>&1 &
#
# Evaluation only (features/generations already saved):
#   RUN_GENERATION=0 nohup bash scripts/export_hallulens.sh \
#       > logs/export_hallulens_eval.log 2>&1 &
#
# Generation only (do not start the evaluator):
#   RUN_EVALUATION=0 nohup bash scripts/export_hallulens.sh \
#       > logs/export_hallulens_gen.log 2>&1 &
#
# Change the generation GPUs or CPU budget:
#   GEN_GPUS=1,2,3 TOTAL_CPUS=48 bash scripts/export_hallulens.sh
#
# Parallelism
# -----------
# Generation runs one process per GPU in GEN_GPUS. Each takes a round-robin
# shard of the split and writes its own generation.shardXXofYY.jsonl; the files
# are merged into generation.jsonl once all shards finish. Feature pickles share
# one features/ directory, which is safe because sample_id is unique.
#
# Shards resume independently, so a killed worker only redoes its own missing
# samples. Evaluation stays single-process against the merged file, because the
# 70B judge is the bottleneck there and is driven by NUM_WORKERS threads.
#
# Run from the project root.

set -eu -o pipefail

mkdir -p logs
RUN_ID="$(date '+%Y%m%d_%H%M%S')"
BENCH_TAG="HalluLens"

RUN_GENERATION="${RUN_GENERATION:-1}"
RUN_EVALUATION="${RUN_EVALUATION:-1}"

echo "RUN_GENERATION=${RUN_GENERATION}"
echo "RUN_EVALUATION=${RUN_EVALUATION}"

# ============================================================
# Environment
# ============================================================

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3

PYMOD="src.eval_hallulens_precisewikiqa"

PYTHON=".venv/bin/python"
VLLM=".venv/bin/vllm"

LIB="scripts/lib_export_common.sh"
if [[ ! -f "${LIB}" ]]; then
    echo "[ERROR] ${LIB} not found. Copy lib_export_common.sh into scripts/."
    exit 1
fi
# shellcheck source=/dev/null
. "${LIB}"

setup_hf_auth
setup_hf_cache

if [[ ! -x "${PYTHON}" ]]; then
    echo "[ERROR] ${PYTHON} not found or not executable."
    exit 1
fi

if [[ "${RUN_EVALUATION}" == "1" && ! -x "${VLLM}" ]]; then
    echo "[ERROR] ${VLLM} not found or not executable."
    echo "Install vLLM into .venv first, or run with RUN_EVALUATION=0."
    exit 1
fi

echo "python: ${PYTHON}"
echo "project: $(pwd)"

EXPECTED_SCRIPT_VERSION="2026-09-09-datasets-v2"
ACTUAL_SCRIPT_VERSION="$("${PYTHON}" -m "${PYMOD}" --version 2>&1 || true)"

if [[ "${ACTUAL_SCRIPT_VERSION}" != *"${EXPECTED_SCRIPT_VERSION}"* ]]; then
    echo "[ERROR] Wrong ${PYMOD} version."
    echo "Expected: ${EXPECTED_SCRIPT_VERSION}"
    echo "Actual:   ${ACTUAL_SCRIPT_VERSION}"
    echo "Copy eval_hallulens_precisewikiqa.py to src/eval_hallulens_precisewikiqa.py"
    exit 1
fi

# ============================================================
# Dataset
# ============================================================

DATASET_NAME="${DATASET_NAME:-WangResearchLab/SteeringSafety}"
DATASET_CONFIG="${DATASET_CONFIG:-PreciseWiki}"
SPLITS=("train" "validation" "test")

BENCH_DATASET_ARGS=(
    --dataset-name "${DATASET_NAME}"
    --dataset-config "${DATASET_CONFIG}"
)

# ============================================================
# Target model and generation resources
# ============================================================

MODEL_TAG="${MODEL_TAG:-llama31_8b}"
MODEL_ID="${MODEL_ID:-meta-llama/Meta-Llama-3.1-8B-Instruct}"

# One generation worker per GPU listed here.
GEN_GPUS="${GEN_GPUS:-1,2,3}"
TOTAL_CPUS="${TOTAL_CPUS:-$(nproc 2>/dev/null || echo 48)}"

# Raising BATCH_SIZE speeds things up but the feature-extraction forward pass
# holds activations for the whole batch; 2-4 is usually safe on 48GB for 8B.
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
NUM_EXAMPLES="${NUM_EXAMPLES:--1}"

# Generation is deterministic (do_sample=False), so one run is enough unless the
# generation setup itself changes.
N_RUNS="${N_RUNS:-1}"

# ============================================================
# Output
# ============================================================

OUT_ROOT="${OUT_ROOT:-/mnt/nas/mythril/miyazato/ensemhaldet/internal/hallulens}"

# ============================================================
# 70B evaluator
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
VLLM_LOG="logs/${RUN_ID}_hallulens_evaluator_vllm.log"

# ============================================================
# Evaluation
# ============================================================

run_evaluation () {
    local split="$1"
    local run_tag="$2"

    local out_dir="${OUT_ROOT}/${run_tag}/${MODEL_TAG}/${split}"
    local log="logs/${RUN_ID}_hallulens_${run_tag}_${MODEL_TAG}_${split}_evaluation.log"

    if [[ ! -f "${out_dir}/generation.jsonl" ]]; then
        echo "[WARN] no generation.jsonl in ${out_dir}; skipping evaluation."
        return 0
    fi

    echo
    echo "============================================================"
    echo "[HalluLens] EVALUATION"
    echo "run:       ${run_tag}"
    echo "split:     ${split}"
    echo "evaluator: ${EVAL_MODEL}"
    echo "workers:   ${NUM_WORKERS}"
    echo "out:       ${out_dir}"
    echo "log:       ${log}"
    echo "============================================================"

    "${PYTHON}" -m "${PYMOD}" \
        --output-dir "${out_dir}" \
        --eval-only \
        --eval-model "${EVAL_MODEL}" \
        --eval-base-url "${EVAL_BASE_URL}" \
        --num-workers "${NUM_WORKERS}" \
        > "${log}" 2>&1

    echo "[HalluLens] evaluation DONE: ${run_tag}/${split}"
}


trap stop_vllm EXIT INT TERM

# ============================================================
# Phase 0: fail before the generation phase, not after it
# ============================================================

if [[ "${RUN_EVALUATION}" == "1" ]]; then
    if ! preflight_eval_model; then
        exit 1
    fi
fi

# ============================================================
# Phase 1: parallel generation for every split
# ============================================================

if [[ "${RUN_GENERATION}" == "1" ]]; then
    for ((r=1; r<=N_RUNS; r++)); do
        run_tag="run${r}"
        echo
        echo "############################################################"
        echo "########## ${run_tag} : GENERATION #########################"
        echo "############################################################"
        for split in "${SPLITS[@]}"; do
            run_generation_parallel "${split}" "${run_tag}"
        done
    done
else
    echo
    echo "[HalluLens] RUN_GENERATION=0 -> skipping generation phase."
    echo "[HalluLens] Using previously saved generations and features."
fi

# ============================================================
# Phase 2 + 3: start the evaluator, then evaluate every split
# ============================================================

if [[ "${RUN_EVALUATION}" == "1" ]]; then
    start_vllm

    for ((r=1; r<=N_RUNS; r++)); do
        run_tag="run${r}"
        echo
        echo "############################################################"
        echo "########## ${run_tag} : EVALUATION #########################"
        echo "############################################################"
        for split in "${SPLITS[@]}"; do
            run_evaluation "${split}" "${run_tag}"
        done
    done

    stop_vllm
else
    echo
    echo "[HalluLens] RUN_EVALUATION=0 -> skipping evaluator phase."
fi

echo
echo "============================================================"
echo "===== ALL HALLULENS EXPERIMENTS FINISHED ==================="
echo "============================================================"