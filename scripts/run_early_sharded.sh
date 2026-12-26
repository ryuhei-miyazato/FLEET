#!/bin/bash
# Early detection for one model, split over several GPUs: each GPU scores every
# n-th test answer, the parts are merged into one results file, and the figure
# and AUROC table are rebuilt from every model's results.
#   MODEL=qwen25_7b GPUS="0 1 2 3" nohup bash scripts/run_early_sharded.sh > logs/early_qwen.log 2>&1 &
set -u
R=${DATA_ROOT:-./data}
MODEL=${MODEL:?set MODEL}
GPUS=(${GPUS:-0 1 2 3})
declare -A HF=([llama31_8b]=meta-llama/Meta-Llama-3.1-8B-Instruct
               [qwen25_7b]=Qwen/Qwen2.5-7B-Instruct
               [mistral_7b]=mistralai/Mistral-7B-Instruct-v0.3)
declare -A NICE=([llama31_8b]="Llama-3.1-8B" [qwen25_7b]="Qwen2.5-7B" [mistral_7b]="Mistral-7B")
declare -A MHAD_REP=([llama31_8b]=attn_block [qwen25_7b]=attn_block [mistral_7b]=hs)
B=$R/hallulens/run1/$MODEL
MH=$B/baselines/$MODEL/trained_on/hallulens/${MHAD_REP[$MODEL]}/mhad.pt
OUT=results/early_hallulens_$MODEL.csv
N=${#GPUS[@]}
mkdir -p results/early_shards logs
echo "$MODEL on GPUs ${GPUS[*]} ($N shards), MHAD ${MHAD_REP[$MODEL]}  $(date '+%F %T')"

pids=()
for i in "${!GPUS[@]}"; do
  part=results/early_shards/${MODEL}_$i.csv
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} python -u -m src.early_detection score \
    --base $B --split test --model ${HF[$MODEL]} --detector $B/detectors/ensemble_v3.pt \
    --baselines-dir $B/baselines --baseline-src src --mhad-bundle $MH \
    --num-shards $N --shard-index $i --out $part > logs/early_${MODEL}_shard$i.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
if [[ $fail == 1 ]]; then echo "[FAILED] a shard failed; see logs/early_${MODEL}_shard*.log"; exit 1; fi

python3 - "$MODEL" "$N" "$OUT" <<'PY'
import sys, pandas as pd
m, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
parts = [pd.read_csv(f"results/early_shards/{m}_{i}.csv", dtype={"sample_id": str}) for i in range(n)]
df = pd.concat(parts, ignore_index=True)
df.to_csv(out, index=False)
print(f"merged {n} shards: {df.sample_id.nunique()} answers -> {out}")
PY

PLOT=()
for m in llama31_8b qwen25_7b mistral_7b; do
  f=results/early_hallulens_$m.csv
  [[ -f $f ]] && PLOT+=(--scores "${NICE[$m]}|$f|$R/hallulens/run1/$m/test")
done
python -m src.early_detection plot "${PLOT[@]}" --out figs/early
echo "done  $(date '+%F %T')"
