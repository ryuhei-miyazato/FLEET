#!/bin/bash
# Cross-dataset versions of the analyses, once run_sites.sh has finished:
#   1. ablation across datasets, from the *_sites.pt bundles: single vs
#      ensemble, with and without selection, by combiner, and per
#      representation (single vs selected ensemble)      -> results/cross/
#   2. our detector without PCA across datasets, to set against the PCA-128
#      cross results already in results/cross/          -> results/cross_nopca/
# CPU only. Waits for the per-representation bundles before starting.
set -u
R=${DATA_ROOT:-./data}
mkdir -p results logs

echo "$(date '+%F %T') waiting for run_sites.sh / augment_ablation to finish"
while pgrep -f -- 'run_sites\.sh|augment_ablation' > /dev/null; do sleep 120; done

missing=0
for m in llama31_8b qwen25_7b mistral_7b; do
  for f in $R/hallulens/run1/$m/detectors/ablation_v3_sites.pt \
           $R/popqa/run1/$m/detectors/ablation_v3_norefusal_sites.pt \
           $R/triviaqa/run1/$m/detectors/ablation_v3_norefusal_sites.pt; do
    [[ -f $f ]] || { echo "[missing] $f"; missing=1; }
  done
done
[[ $missing == 0 ]] || echo "WARNING: some *_sites.pt bundles are missing; those cells will be skipped"

echo "$(date '+%F %T') 1/2 cross-dataset ablation"
python -m src.cross_eval --ablation-only \
  --dataset "PreciseWikiQA|$R/hallulens/run1|test|ensemble_v3.pt|baselines|split|ablation_v3_sites.pt" \
  --dataset "PopQA|$R/popqa/run1|test.official_norefusal|ensemble_v3_norefusal.pt|baselines_official_norefusal|split_official_norefusal|ablation_v3_norefusal_sites.pt" \
  --dataset "TriviaQA|$R/triviaqa/run1|test.official_norefusal|ensemble_v3_norefusal.pt|baselines_official_norefusal|split_official_norefusal|ablation_v3_norefusal_sites.pt" \
  --out results/cross > logs/cross_ablation_sites.log 2>&1 \
  || echo "[FAILED] cross ablation; see logs/cross_ablation_sites.log"

echo "$(date '+%F %T') 2/2 cross-dataset, no PCA"
python -m src.cross_eval --skip-published \
  --dataset "PreciseWikiQA|$R/hallulens/run1|test|ensemble_v3nopca.pt|baselines|split" \
  --dataset "PopQA|$R/popqa/run1|test.official_norefusal|ensemble_v3nopca_norefusal.pt|baselines_official_norefusal|split_official_norefusal" \
  --dataset "TriviaQA|$R/triviaqa/run1|test.official_norefusal|ensemble_v3nopca_norefusal.pt|baselines_official_norefusal|split_official_norefusal" \
  --out results/cross_nopca > logs/cross_nopca.log 2>&1 \
  || echo "[FAILED] cross no-PCA; see logs/cross_nopca.log"

echo "$(date '+%F %T') done"
ls -l results/cross/cross_ablation_*.csv results/cross_nopca/cross_long.csv 2>/dev/null
