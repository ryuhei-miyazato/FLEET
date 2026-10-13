#!/bin/bash
# Per-representation single and ensemble for all nine conditions:
#   1. augment_ablation: add `site=X | single` and `site=X | selected` to the
#      ablation bundle (no probe is retrained; CPU only)
#   2. score_offline: score the extended bundle on the test split
# Steps already done are skipped, so a rerun resumes where it stopped.
set -u
R=${DATA_ROOT:-./data}
mkdir -p results logs

run() {   # dataset_dir  ablation_bundle  dev_split  test_split  out_csv
  local B=$1 ABL=$2 DEV=$3 TEST=$4 OUT=$5
  local SITES=${ABL%.pt}_sites.pt
  if [[ ! -f $B/detectors/$ABL ]]; then
    echo "[skip] no ablation bundle: $B/detectors/$ABL"; return
  fi
  if [[ ! -f $B/detectors/$SITES ]]; then
    echo "[augment] $B/detectors/$ABL"
    python -m src.augment_ablation --base $B --bundle $ABL --split $DEV \
      || { echo "[FAILED] augment $B"; return; }
  fi
  if [[ ! -f $OUT ]]; then
    echo "[score] $B -> $OUT"
    python -m src.score_offline --base $B --split $TEST \
      --detector $B/detectors/$SITES --label ablation --quiet --out $OUT \
      || echo "[FAILED] score $B"
  fi
}

for m in llama31_8b qwen25_7b mistral_7b; do
  run $R/hallulens/run1/$m ablation_v3.pt validation test \
      results/v3_detectors_sites_$m.csv
  for DS in popqa triviaqa; do
    run $R/$DS/run1/$m ablation_v3_norefusal.pt validation.official_norefusal \
        test.official_norefusal results/${DS}_v3_norefusal_sites_$m.csv
  done
done
echo; echo "done:"; ls -l results/*_sites_*.csv 2>/dev/null
