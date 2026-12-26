#!/bin/bash
# Early detection: AUROC when each method judges from a prefix of the answer.
#   GPU=0 bash scripts/run_early.sh                          # PreciseWikiQA, all models
#   GPU=0 MODELS=qwen25_7b bash scripts/run_early.sh         # one model
#   GPU=0 MODELS=qwen25_7b LIMIT=64 bash scripts/run_early.sh  # smoke test
# A model whose results file exists is skipped (delete the file to redo it).
# The figure and the AUROC table are always rebuilt from every model's results
# file that exists, so running one model does not drop the others.
set -u
R=${DATA_ROOT:-./data}
export CUDA_VISIBLE_DEVICES=${GPU:-0}
ALL="llama31_8b qwen25_7b mistral_7b"
MODELS=${MODELS:-$ALL}
declare -A HF=([llama31_8b]=meta-llama/Meta-Llama-3.1-8B-Instruct
               [qwen25_7b]=Qwen/Qwen2.5-7B-Instruct
               [mistral_7b]=mistralai/Mistral-7B-Instruct-v0.3)
declare -A NICE=([llama31_8b]="Llama-3.1-8B" [qwen25_7b]="Qwen2.5-7B" [mistral_7b]="Mistral-7B")
# MHAD's representation, as chosen on validation in the accuracy comparison
declare -A MHAD_REP=([llama31_8b]=attn_block [qwen25_7b]=attn_block [mistral_7b]=hs)
mkdir -p results logs

for m in $MODELS; do
  B=$R/hallulens/run1/$m
  BL=$B/baselines
  rep=${MHAD_REP[$m]}
  MH=$BL/$m/trained_on/hallulens/$rep/mhad.pt
  OUT=results/early_hallulens_$m.csv
  if [[ -f $OUT && -z ${LIMIT:-} ]]; then echo "[skip] $OUT exists"; continue; fi
  echo "=== $m  $(date '+%F %T')  (MHAD: $rep)"
  [[ -f $MH ]] || echo "  [warn] no MHAD bundle at $MH; MHAD will be skipped"
  python -u -m src.early_detection score --base $B --split test --model ${HF[$m]} \
    --detector $B/detectors/ensemble_v3.pt \
    --baselines-dir $BL --baseline-src src --mhad-bundle $MH \
    ${LIMIT:+--limit $LIMIT} --out $OUT || { echo "[FAILED] $m"; continue; }
done

# figure and AUROC table from every model with results
PLOT=()
for m in $ALL; do
  OUT=results/early_hallulens_$m.csv
  [[ -f $OUT ]] && PLOT+=(--scores "${NICE[$m]}|$OUT|$R/hallulens/run1/$m/test")
done
[[ ${#PLOT[@]} -gt 0 ]] && python -m src.early_detection plot "${PLOT[@]}" --out figs/early
