#!/bin/bash
# Detectors without PCA, for the with/without-PCA table:
#   1. train the no-PCA bundle where it does not exist yet (GPU ${GPU})
#   2. score it on the test split (main rows: single / mean / vote / stack)
# The PCA-128 side is already trained and scored. Steps already done are
# skipped, so a rerun resumes where it stopped.
set -u
R=${DATA_ROOT:-./data}
GPU="${GPU:-1}"
MODELS="llama31_8b qwen25_7b mistral_7b"
mkdir -p results logs

fit() {   # dataset_root  variant  label_view
  local ROOT=$1 VAR=$2 VIEW=$3 need=""
  for m in $MODELS; do
    [[ -f $ROOT/run1/$m/detectors/ensemble_$VAR.pt ]] || need="$need $m"
  done
  if [[ -z "$need" ]]; then echo "[fit] $VAR already trained under $ROOT"; return; fi
  echo "[fit] $VAR for$need ($ROOT, view=${VIEW:-none}, GPU $GPU)"
  OUT_ROOT=$ROOT MODELS="${need# }" FIT_GPU=$GPU PCA_DIM=0 VARIANT=$VAR \
  LABEL_VIEW=$VIEW RUN_STREAM=0 RUN_EVALUATION=0 \
    bash scripts/run_all_models.sh > logs/fit_${VAR}_$(basename $ROOT).log 2>&1 \
    || echo "[FAILED] fit $VAR $ROOT; see logs/fit_${VAR}_$(basename $ROOT).log"
}

score() {  # model_dir  bundle  test_split  out_csv
  local B=$1 BUN=$2 TEST=$3 OUT=$4
  [[ -f $OUT ]] && return
  [[ -f $B/detectors/$BUN ]] || { echo "[skip] no bundle $B/detectors/$BUN"; return; }
  echo "[score] $B/detectors/$BUN -> $OUT"
  python -m src.score_offline --base $B --split $TEST \
    --detector $B/detectors/$BUN --label main --quiet --out $OUT \
    || echo "[FAILED] score $B"
}

# PreciseWikiQA: the no-PCA bundle normally exists already (ensemble_v3nopca.pt)
fit $R/hallulens v3nopca ""
for m in $MODELS; do
  score $R/hallulens/run1/$m ensemble_v3nopca.pt test results/v3nopca_detectors_$m.csv
done

# PopQA / TriviaQA: train on the refusal-free labels, like the PCA-128 side
for DS in popqa triviaqa; do
  fit $R/$DS v3nopca_norefusal official_norefusal
  for m in $MODELS; do
    score $R/$DS/run1/$m ensemble_v3nopca_norefusal.pt test.official_norefusal \
          results/${DS}_v3nopca_norefusal_$m.csv
  done
done
echo; echo "done:"; ls -l results/*nopca*.csv 2>/dev/null
