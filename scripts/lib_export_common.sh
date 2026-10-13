#!/bin/bash
# Shared helpers for the HalluLens / HaluEval-2.0 runners.
#
# Source this after defining, at minimum:
#   PYTHON PYMOD OUT_ROOT MODEL_TAG MODEL_ID
#   GEN_GPUS BATCH_SIZE MAX_NEW_TOKENS NUM_EXAMPLES
#   RUN_ID BENCH_TAG
#   BENCH_DATASET_ARGS   (bash array of benchmark-specific dataset flags)
#
# Provides:
#   setup_hf_auth
#   setup_hf_cache
#   cpu_threads_per_worker
#   run_generation_parallel <split> <run_tag>
#   preflight_eval_model / start_vllm / stop_vllm / wait_for_vllm
#
# Parallel generation model
# -------------------------
# One process per GPU in GEN_GPUS, each taking a round-robin shard of the split
# and writing its own generation.shardXXofYY.jsonl. Feature pickles all land in
# the same features/ directory, which is safe because sample_id is unique per
# sample. After the workers finish, --merge-shards folds the shard files into
# generation.jsonl. Shards resume independently: a crashed or killed worker only
# has to redo its own missing samples.

# ============================================================
# Hugging Face auth and cache
# ============================================================

setup_hf_auth () {
    # .env is read by python-dotenv INSIDE the Python process only, so vLLM
    # never sees HF_TOKEN. Resolve it here, BEFORE any cache handling: the login
    # token lives at $HF_HOME/token, so HF_HOME must not be relocated.
    if [[ -f .env ]]; then
        set -a
        # shellcheck disable=SC1091
        . ./.env
        set +a
        echo "loaded .env"
    fi

    if [[ -z "${HF_TOKEN:-}" && -n "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
        export HF_TOKEN="${HUGGING_FACE_HUB_TOKEN}"
    fi

    if [[ -z "${HF_TOKEN:-}" ]]; then
        local token_file
        token_file="${HF_TOKEN_PATH:-${HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}/token}"
        if [[ -r "${token_file}" ]]; then
            HF_TOKEN="$(tr -d '[:space:]' < "${token_file}")"
            export HF_TOKEN
            echo "HF_TOKEN: loaded from ${token_file}"
        fi
    fi

    if [[ -n "${HF_TOKEN:-}" ]]; then
        export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
        echo "HF_TOKEN: set (${#HF_TOKEN} chars)"
    else
        echo "HF_TOKEN: NOT SET"
        echo "  Run 'huggingface-cli login', or put HF_TOKEN=hf_xxx in .env."
    fi
}


setup_hf_cache () {
    # Model weights go to the shared hub cache; $HOME has only a few GB free.
    SHARED_HF_HUB_CACHE="${SHARED_HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
    PRIVATE_HF_CACHE="${PRIVATE_HF_CACHE:-${HOME}/.cache/huggingface_hallulens}"

    # Keep shared-cache writes group-writable for whoever downloads here next.
    umask 0002

    export HF_HUB_CACHE="${SHARED_HF_HUB_CACHE}"
    export HF_DATASETS_CACHE="${PRIVATE_HF_CACHE}/datasets"
    mkdir -p "${HF_DATASETS_CACHE}"

    # xet stages chunks under $HF_HOME/xet by default, i.e. on the home
    # filesystem, filling $HOME even when HF_HUB_CACHE points at the NAS.
    export HF_XET_CACHE="${HF_XET_CACHE:-${SHARED_HF_HUB_CACHE%/hub}/xet_${USER:-$(id -un)}}"
    mkdir -p "${HF_XET_CACHE}" 2>/dev/null || {
        echo "[WARN] cannot create ${HF_XET_CACHE}; falling back to private cache."
        export HF_XET_CACHE="${PRIVATE_HF_CACHE}/xet"
        mkdir -p "${HF_XET_CACHE}"
    }

    EVAL_HF_HUB_CACHE="${EVAL_HF_HUB_CACHE:-${HF_HUB_CACHE}}"

    echo "HF_HOME=${HF_HOME:-<default>}"
    echo "HF_HUB_CACHE=${HF_HUB_CACHE}"
    echo "HF_XET_CACHE=${HF_XET_CACHE}"
    echo "EVAL_HF_HUB_CACHE=${EVAL_HF_HUB_CACHE}"
}


# ============================================================
# CPU budgeting
# ============================================================

cpu_threads_per_worker () {
    # Divide the box between the generation workers. Torch otherwise grabs every
    # core in every process, and the resulting oversubscription is slower than
    # single-threaded.
    local n_workers="$1"
    local total="${TOTAL_CPUS:-$(nproc 2>/dev/null || echo 8)}"
    local per=$(( total / n_workers ))
    (( per < 1 )) && per=1
    echo "${per}"
}


# ============================================================
# Parallel generation
# ============================================================

run_generation_parallel () {
    local split="$1"
    local run_tag="$2"

    local out_dir="${OUT_ROOT}/${run_tag}/${MODEL_TAG}/${split}"
    mkdir -p "${out_dir}"

    # shellcheck disable=SC2206
    local gpus=(${GEN_GPUS//,/ })
    local n_shards="${#gpus[@]}"
    local threads
    threads="$(cpu_threads_per_worker "${n_shards}")"

    echo
    echo "============================================================"
    echo "[${BENCH_TAG}] GENERATION (parallel, resume)"
    echo "run:     ${run_tag}"
    echo "split:   ${split}"
    echo "model:   ${MODEL_ID}"
    echo "GPUs:    ${GEN_GPUS}  (${n_shards} shards)"
    echo "threads: ${threads} per worker of ${TOTAL_CPUS:-$(nproc)} CPUs"
    echo "out:     ${out_dir}"
    echo "============================================================"

    local -a pids=()
    local -a logs=()
    local shard_id=0

    for gpu in "${gpus[@]}"; do
        local log="logs/${RUN_ID}_${BENCH_TAG}_${run_tag}_${MODEL_TAG}_${split}_gen_shard${shard_id}.log"
        logs+=("${log}")

        echo "[${BENCH_TAG}] shard ${shard_id}/${n_shards} -> GPU ${gpu} -> ${log}"

        CUDA_VISIBLE_DEVICES="${gpu}" \
        OMP_NUM_THREADS="${threads}" \
        MKL_NUM_THREADS="${threads}" \
        OPENBLAS_NUM_THREADS="${threads}" \
        NUMEXPR_NUM_THREADS="${threads}" \
        TOKENIZERS_PARALLELISM=true \
        "${PYTHON}" -m "${PYMOD}" \
            "${BENCH_DATASET_ARGS[@]}" \
            --split "${split}" \
            --output-dir "${out_dir}" \
            --model-name "${MODEL_ID}" \
            --batch-size "${BATCH_SIZE}" \
            --max-new-tokens "${MAX_NEW_TOKENS}" \
            --num-examples "${NUM_EXAMPLES}" \
            --num-shards "${n_shards}" \
            --shard-id "${shard_id}" \
            --dtype bfloat16 \
            --device-map auto \
            --resume \
            --skip-eval \
            --no-progress \
            > "${log}" 2>&1 &

        pids+=($!)
        shard_id=$((shard_id + 1))
    done

    # Wait for every worker, but remember whether any failed instead of letting
    # `set -e` kill the script mid-flight and orphan the siblings.
    local failed=0
    local i=0
    for pid in "${pids[@]}"; do
        if wait "${pid}"; then
            echo "[${BENCH_TAG}] shard ${i} OK"
        else
            echo "[ERROR] shard ${i} failed; last 30 lines of ${logs[$i]}:"
            tail -n 30 "${logs[$i]}" 2>/dev/null || echo "(log unavailable)"
            failed=1
        fi
        i=$((i + 1))
    done

    if (( failed )); then
        echo "[ERROR] generation incomplete for ${run_tag}/${split}."
        echo "        Shard outputs are kept; re-run to resume the missing samples."
        return 1
    fi

    # Fold the per-shard files into the canonical generation.jsonl.
    "${PYTHON}" -m "${PYMOD}" \
        "${BENCH_DATASET_ARGS[@]}" \
        --output-dir "${out_dir}" \
        --merge-shards

    echo "[${BENCH_TAG}] generation DONE: ${run_tag}/${split}"
    return 0
}


# ============================================================
# vLLM assist/judge model
# ============================================================

avail_gb () {
    df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc '0-9'
}


preflight_eval_cache () {
    local repo_dir="${EVAL_HF_HUB_CACHE}/models--${EVAL_MODEL//\//--}"

    echo "[preflight] evaluator cache: ${EVAL_HF_HUB_CACHE}"

    if [[ -d "${repo_dir}/snapshots" ]]; then
        echo "[preflight] weights already cached ($(du -sh "${repo_dir}" 2>/dev/null | cut -f1))."
        return 0
    fi

    echo "[preflight] weights NOT cached; a download of ~${EVAL_MODEL_SIZE_GB}GB is required."

    if [[ ! -w "${EVAL_HF_HUB_CACHE}" ]]; then
        echo "[ERROR] ${EVAL_HF_HUB_CACHE} is not writable and the weights are absent."
        echo "  - Ask for write access to the shared hub, or"
        echo "  - set SHARED_HF_HUB_CACHE to a writable directory with space, or"
        echo "  - set EVAL_MODEL to an existing local snapshot directory."
        return 1
    fi

    local free
    free="$(avail_gb "${EVAL_HF_HUB_CACHE}")"
    echo "[preflight] free space: ${free:-?} GB"
    if [[ -n "${free}" ]] && (( free < EVAL_MODEL_SIZE_GB )); then
        echo "[ERROR] Not enough space for ${EVAL_MODEL} (~${EVAL_MODEL_SIZE_GB}GB)."
        return 1
    fi

    local xet_free
    xet_free="$(avail_gb "${HF_XET_CACHE}")"
    echo "[preflight] xet staging free: ${xet_free:-?} GB at ${HF_XET_CACHE}"
    if [[ -n "${xet_free}" ]] && (( xet_free < 30 )); then
        echo "[WARN] xet staging area is tight; downloads may fail with ENOSPC."
    fi

    return 0
}


preflight_eval_model () {
    echo
    echo "============================================================"
    echo "[preflight] evaluator checks"
    echo "model: ${EVAL_MODEL}"
    echo "============================================================"

    if [[ -d "${EVAL_MODEL}" ]]; then
        echo "[preflight] local directory, skipping Hub and cache checks."
        return 0
    fi

    if ! preflight_eval_cache; then
        return 1
    fi

    if HF_HUB_CACHE="${EVAL_HF_HUB_CACHE}" "${PYTHON}" - "${EVAL_MODEL}" <<'PY'
import sys

from huggingface_hub import HfApi, hf_hub_download

repo = sys.argv[1]

try:
    print(f"[preflight] authenticated as: {HfApi().whoami()['name']}")
except Exception as e:
    print(f"[preflight] not authenticated: {type(e).__name__}: {e}")

try:
    hf_hub_download(repo, "config.json")
except Exception as e:
    print(f"[preflight] FAILED for {repo}: {type(e).__name__}: {e}")
    sys.exit(1)
print(f"[preflight] OK: {repo}")
PY
    then
        return 0
    fi

    echo
    echo "[ERROR] Cannot access ${EVAL_MODEL}."
    echo "  - If 'not authenticated' above: run 'huggingface-cli login',"
    echo "    or put HF_TOKEN=hf_xxx in .env."
    echo "  - If authenticated but still 401/403: request access at"
    echo "    https://huggingface.co/${EVAL_MODEL}"
    echo "  - Or set EVAL_MODEL to a local snapshot directory."
    return 1
}


dump_vllm_log () {
    echo "----- last 60 lines of ${VLLM_LOG} -----"
    tail -n 60 "${VLLM_LOG}" 2>/dev/null || echo "(log unavailable)"
    echo "----- end of vLLM log -----"
}


wait_for_vllm () {
    local attempt=1
    local max_attempts="${VLLM_WAIT_ATTEMPTS:-1440}"   # 2h: a cold NAS pull is slow

    echo "[vLLM] waiting for evaluator server..."

    while (( attempt <= max_attempts )); do
        if curl -fsS "http://${VLLM_HOST}:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
            echo "[vLLM] server is ready."
            return 0
        fi

        if [[ -n "${VLLM_PID}" ]] && ! kill -0 "${VLLM_PID}" 2>/dev/null; then
            echo "[ERROR] vLLM process exited before becoming ready."
            dump_vllm_log
            return 1
        fi

        sleep 5
        attempt=$((attempt + 1))
    done

    echo "[ERROR] vLLM server did not become ready within $((max_attempts * 5))s."
    dump_vllm_log
    return 1
}


start_vllm () {
    echo
    echo "============================================================"
    echo "[vLLM] START EVALUATOR"
    echo "model: ${EVAL_MODEL}"
    echo "GPUs:  ${EVAL_GPUS}"
    echo "TP:    ${TENSOR_PARALLEL_SIZE}"
    echo "len:   ${VLLM_MAX_MODEL_LEN}"
    echo "token: ${HF_TOKEN:+set}${HF_TOKEN:-MISSING}"
    echo "log:   ${VLLM_LOG}"
    echo "============================================================"

    # Pass the environment explicitly rather than relying on export order.
    local -a vllm_env=(
        "CUDA_VISIBLE_DEVICES=${EVAL_GPUS}"
        "HF_HUB_CACHE=${EVAL_HF_HUB_CACHE}"
        "HF_XET_CACHE=${HF_XET_CACHE}"
    )
    if [[ -n "${HF_TOKEN:-}" ]]; then
        vllm_env+=("HF_TOKEN=${HF_TOKEN}" "HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}")
    fi

    env "${vllm_env[@]}" \
    "${VLLM}" serve "${EVAL_MODEL}" \
        --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
        --dtype bfloat16 \
        --host "${VLLM_HOST}" \
        --port "${VLLM_PORT}" \
        --max-model-len "${VLLM_MAX_MODEL_LEN}" \
        --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
        > "${VLLM_LOG}" 2>&1 &

    VLLM_PID=$!
    echo "[vLLM] PID=${VLLM_PID}"

    wait_for_vllm
}


stop_vllm () {
    if [[ -n "${VLLM_PID:-}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
        echo "[vLLM] stopping PID ${VLLM_PID}"
        kill "${VLLM_PID}" 2>/dev/null || true
        wait "${VLLM_PID}" 2>/dev/null || true
    fi
    VLLM_PID=""
}
