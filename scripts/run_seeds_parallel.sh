#!/bin/bash
# Repeated runs in parallel: PER_GPU workers on each GPU take (seed, dataset,
# model) jobs from a shared queue; the comparisons and the summary follow.
#   SPLIT_MODE=public GPUS="0 1 2 3" PER_GPU=1 SEEDS="40 41 42 43 44" nohup bash scripts/run_seeds_parallel.sh > logs/seeds.log 2>&1 &
# Finished jobs are skipped on a re-run.
set -u
GPUS=${GPUS:-"0 1 2 3"}
PER_GPU=${PER_GPU:-1}
SEEDS=${SEEDS:-"1 2 3 4 5"}
DATASETS=${DATASETS:-"hallulens popqa triviaqa"}
MODELS=${MODELS:-"llama31_8b qwen25_7b mistral_7b"}
# models in the comparison tables: every model with results for the dataset,
# so a run that adds one model does not overwrite the others' tables
CMP_MODELS=${CMP_MODELS:-"llama31_8b qwen25_7b mistral_7b qwen25_32b"}
NCPU=${NCPU:-$(nproc)}
PY=${PY:-python}
export SPLIT_MODE=${SPLIT_MODE:-resplit}          # public: keep the published split
SEEDDIR=$([[ $SPLIT_MODE == public ]] && echo seeds_public || echo seeds)
mkdir -p logs/$SEEDDIR results/$SEEDDIR

# --- the queue: one line per job; a worker takes the next line under a lock
Q=logs/$SEEDDIR/queue.txt; N=logs/$SEEDDIR/next.txt; LOCK=logs/$SEEDDIR/queue.lock
: > $Q
for k in $SEEDS; do for ds in $DATASETS; do for m in $MODELS; do echo "$k $ds $m" >> $Q; done; done; done
echo 1 > $N
gpus=($GPUS); W=$(( ${#gpus[@]} * PER_GPU ))
THREADS=$(( NCPU / W )); (( THREADS < 1 )) && THREADS=1
echo "$(wc -l < $Q) jobs, $W workers on GPUs ${GPUS} (x$PER_GPU), $THREADS CPU threads each"

worker() {
  local gpu=$1 id=$2 line job
  export CUDA_VISIBLE_DEVICES=$gpu
  export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS \
         NUMEXPR_NUM_THREADS=$THREADS
  while true; do
    job=$( (flock 9
            line=$(cat $N)
            if (( line > $(wc -l < $Q) )); then echo ""; else
              sed -n "${line}p" $Q; echo $((line + 1)) > $N; fi) 9> $LOCK )
    [[ -z $job ]] && break
    bash scripts/run_seed_job.sh $job
  done
  echo "[worker $id on GPU $gpu] no jobs left"
}
id=0
for g in "${gpus[@]}"; do
  for ((j = 0; j < PER_GPU; j++)); do
    worker $g $id > logs/$SEEDDIR/worker_$id.log 2>&1 &
    id=$((id + 1))
  done
done
wait
grep -h "FAILED" logs/$SEEDDIR/worker_*.log && echo "(some jobs failed; see above)"

# --- comparisons, one per (seed, dataset), on the CPU in parallel
declare -A SFX=([hallulens]="" [popqa]=".official_norefusal" [triviaqa]=".official_norefusal")
declare -A VAR=([hallulens]="v3" [popqa]="v3_norefusal" [triviaqa]="v3_norefusal")
declare -A BDIR=([hallulens]="baselines" [popqa]="baselines_official_norefusal" [triviaqa]="baselines_official_norefusal")
R=${DATA_ROOT:-./data}
for k in $SEEDS; do for ds in $DATASETS; do
  have=$(for m in $CMP_MODELS; do [[ -d $R/$ds/$SEEDDIR/seed$k/$m ]] && printf "%s," $m; done)
  echo "$PY -m src.make_comparison --base $R/$ds/$SEEDDIR/seed$k --models ${have%,} \
    --variants PCA-128=ensemble_${VAR[$ds]}.pt --primary PCA-128 --split test${SFX[$ds]} \
    --baselines-dir ${BDIR[$ds]} --out results/$SEEDDIR/$ds/seed$k > logs/$SEEDDIR/cmp_seed${k}_$ds.log 2>&1 \
    || echo '[FAILED] comparison seed$k / $ds'"
done; done | OMP_NUM_THREADS=4 xargs -P 8 -I{} bash -c "{}"

$PY -m src.seed_runs aggregate --glob "results/$SEEDDIR/*/seed*_auroc.csv" --out figs/analysis --name $SEEDDIR
