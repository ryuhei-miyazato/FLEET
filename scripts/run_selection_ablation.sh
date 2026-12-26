#!/bin/bash
# Selection / ensembling ablation for every model and dataset (CPU only):
#   FLEET vs concat+linear vs concat+MLP on the same selected representations,
#   and FLEET vs random ensembles of the same size.
#   nohup bash scripts/run_selection_ablation.sh > logs/selection_ablation.log 2>&1 &
set -u
R=${DATA_ROOT:-./data}
REPEATS=${REPEATS:-20}
OUT=results/selection
mkdir -p $OUT logs
# dataset -> run dir, split suffix, bundle variant
SPECS=("hallulens|PreciseWikiQA||v3"
       "popqa|PopQA|.official_norefusal|v3_norefusal"
       "triviaqa|TriviaQA|.official_norefusal|v3_norefusal")
for spec in "${SPECS[@]}"; do
  IFS='|' read -r ds name sfx var <<< "$spec"
  for m in llama31_8b qwen25_7b mistral_7b; do
    B=$R/$ds/run1/$m
    f=$OUT/${ds}_$m.json
    [[ -f $f ]] && { echo "[skip] $f"; continue; }
    for need in $B/detectors/ensemble_$var.pt $B/detectors/ablation_$var.pt; do
      [[ -f $need ]] || { echo "[missing] $need"; continue 2; }
    done
    echo "=== $name / $m  $(date '+%F %T')"
    python -m src.selection_ablation run --base $B \
      --train-split train$sfx --valid-split validation$sfx --test-split test$sfx \
      --detector $B/detectors/ensemble_$var.pt --ablation $B/detectors/ablation_$var.pt \
      --repeats $REPEATS --out $f || echo "[FAILED] $name / $m"
  done
done
python -m src.selection_ablation table --dir $OUT --out figs/analysis
