#!/bin/bash
# Cost sweep, every method on the same decode loop, for one model:
#   ours three ways   offline (every token's vector kept), pooled (aggregated
#                     on the fly), streaming (scalars)
#   SAPLMA/MIND/MHAD  their own trained classifiers and prediction code, on
#                     every token's vector kept and pooled after decoding
#
#   MODEL=llama31_8b GPU=0 bash scripts/run_collect_sweep.sh
#   MODEL=mistral_7b GPU=1 bash scripts/run_collect_sweep.sh
#   MODEL=qwen25_7b  GPU=2 bash scripts/run_collect_sweep.sh
# Same protocol for every model: N prompts from the PreciseWikiQA test split,
# exactly TOK new tokens each, batch sizes BS, REP timed repetitions.
set -eu
R=${DATA_ROOT:-./data}
MODEL=${MODEL:-qwen25_7b}
declare -A HF=([llama31_8b]=meta-llama/Meta-Llama-3.1-8B-Instruct
               [qwen25_7b]=Qwen/Qwen2.5-7B-Instruct
               [mistral_7b]=mistralai/Mistral-7B-Instruct-v0.3)
[[ -n "${HF[$MODEL]:-}" ]] || { echo "[ERROR] unknown MODEL=$MODEL"; exit 1; }
export CUDA_VISIBLE_DEVICES=${GPU:-${CUDA_VISIBLE_DEVICES:-0}}
B=$R/hallulens/run1/$MODEL
DET=$B/detectors/ensemble_v3.pt
BL=$B/baselines
# MHAD: the representation used in the accuracy comparison (chosen on validation)
MHAD_REP=${MHAD_REP:-attn_block}
MH=$BL/$MODEL/trained_on/hallulens/$MHAD_REP/mhad.pt
for f in "$DET" "$MH" "$B/test/evaluation_results.csv" src/saplma.py src/mind.py src/mhad.py; do
  [[ -f "$f" ]] || { echo "[ERROR] missing: $f"; exit 1; }
done
N="${N:-256}"; BS="${BS:-1,2,4,8,16,32,64}"; REP="${REP:-3}"; TOK="${TOK:-256}"
OUT="${OUT:-logs/v3_sweep_${MODEL}_collect.json}"
echo "model=$MODEL (${HF[$MODEL]}) gpu=$CUDA_VISIBLE_DEVICES mhad=$MHAD_REP"
echo "n=$N bs=$BS repeats=$REP tokens=$TOK -> $OUT"
python -m src.bench_sweep \
  --model "${HF[$MODEL]}" --detector "$DET" --run-dir "$B/test" \
  --n "$N" --batch-sizes "$BS" --repeats "$REP" \
  --max-new-tokens "$TOK" --min-new-tokens "$TOK" \
  --skip-offline --offline-mode collect \
  --baselines saplma,mind,mhad --baselines-dir "$BL" --mhad-bundle "$MH" \
  --baseline-src src --out "$OUT"
