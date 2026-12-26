#!/bin/bash
# Measured streaming/offline equivalence of FLEET for every model and dataset.
#   GPU=0 N=1000 bash scripts/run_parity.sh
set -u
R=${DATA_ROOT:-./data}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
N=${N:-1000}
declare -A HF=([llama31_8b]=meta-llama/Llama-3.1-8B-Instruct
               [qwen25_7b]=Qwen/Qwen2.5-7B-Instruct
               [mistral_7b]=mistralai/Mistral-7B-Instruct-v0.3)
SPECS=("hallulens|test|v3" "popqa|test.official_norefusal|v3_norefusal"
       "triviaqa|test.official_norefusal|v3_norefusal")
mkdir -p results/parity
for spec in "${SPECS[@]}"; do
  IFS='|' read -r ds split var <<< "$spec"
  for m in ${MODELS:-llama31_8b qwen25_7b mistral_7b}; do
    B=$R/$ds/run1/$m; f=results/parity/${ds}_$m.json
    [[ -f $f ]] && { echo "[skip] $f"; continue; }
    echo "=== $ds / $m  $(date '+%F %T')"
    python -m src.stream_parity --model ${HF[$m]} --base $B --split $split \
      --detector $B/detectors/ensemble_$var.pt --n $N --out $f || echo "[FAILED] $ds / $m"
  done
done
python3 - <<'PY'
import json, glob
print(f"{'condition':<24}{'identical':>10}{'max|dP| same':>14}{'max|dP| 2pass':>15}{'AUROC stream':>14}{'offline-1':>11}{'offline-2':>11}")
for f in sorted(glob.glob("results/parity/*.json")):
    r = json.load(open(f))
    au = lambda k: f"{r[k]:.4f}" if r.get(k) is not None else "--"
    print(f"{f.split('/')[-1][:-5]:<24}{r['identical_text']:>10.1%}{r['prob_maxabs_offline_same']:>14.1e}"
          f"{r['prob_maxabs_offline_2pass']:>15.1e}{au('auroc_stream'):>14}{au('auroc_offline_same'):>11}{au('auroc_offline_2pass'):>11}")
PY
