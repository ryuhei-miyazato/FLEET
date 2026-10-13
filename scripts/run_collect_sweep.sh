#!/bin/bash
# Cost sweep, every method on the same decode loop:
#   ours three ways   offline (every token's vector kept), pooled (aggregated
#                     on the fly), streaming (scalars)
#   SAPLMA/MIND/MHAD  their own trained classifiers and prediction code, on
#                     every token's vector kept and pooled after decoding
set -eu
R=${DATA_ROOT:-./data}
B=$R/hallulens/run1/qwen25_7b
DET=$B/detectors/ensemble_v3.pt
BL=$B/baselines
MH=$BL/qwen25_7b/trained_on/hallulens/attn_block/mhad.pt
for f in "$DET" "$MH" "$B/test/evaluation_results.csv" src/saplma.py src/mind.py src/mhad.py; do
  [[ -f "$f" ]] || { echo "[ERROR] missing: $f"; exit 1; }
done

N="${N:-128}"; BS="${BS:-1,2,4,8,16,32,64}"; REP="${REP:-5}"; TOK="${TOK:-256}"
OUT="${OUT:-logs/v3_sweep_qwen_collect.json}"
echo "n=$N bs=$BS repeats=$REP tokens=$TOK -> $OUT"
python -m src.bench_sweep \
  --model Qwen/Qwen2.5-7B-Instruct --detector "$DET" --run-dir "$B/test" \
  --n "$N" --batch-sizes "$BS" --repeats "$REP" \
  --max-new-tokens "$TOK" --min-new-tokens "$TOK" \
  --skip-offline --offline-mode collect \
  --baselines saplma,mind,mhad --baselines-dir "$BL" --mhad-bundle "$MH" \
  --baseline-src src --out "$OUT"