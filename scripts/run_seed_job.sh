#!/bin/bash
# One repeated run: (seed, dataset, model). Called by run_seeds_parallel.sh.
#   bash scripts/run_seed_job.sh <seed> <dataset> <model>
# Uses the GPU in CUDA_VISIBLE_DEVICES and the thread limits set by the caller.
set -u
k=$1; ds=$2; m=$3
R=${DATA_ROOT:-./data}
PY=${PY:-python}
RUN_BASELINES=${RUN_BASELINES:-1}
EXPORT_ROOT=${EXPORT_ROOT:-}            # local scratch for the arrays (default: next to the run)
declare -A HF=([llama31_8b]=meta-llama/Meta-Llama-3.1-8B-Instruct
               [qwen25_7b]=Qwen/Qwen2.5-7B-Instruct
               [mistral_7b]=mistralai/Mistral-7B-Instruct-v0.3
               [qwen25_32b]=Qwen/Qwen2.5-32B-Instruct)
declare -A NH=([llama31_8b]=32 [qwen25_7b]=28 [mistral_7b]=32 [qwen25_32b]=40)   # attention heads
declare -A SFX=([hallulens]="" [popqa]=".official_norefusal" [triviaqa]=".official_norefusal")
declare -A VAR=([hallulens]="v3" [popqa]="v3_norefusal" [triviaqa]="v3_norefusal")
declare -A BDIR=([hallulens]="baselines" [popqa]="baselines_official_norefusal" [triviaqa]="baselines_official_norefusal")
sfx=${SFX[$ds]}; var=${VAR[$ds]}; bdir=${BDIR[$ds]}
B=$R/$ds/run1/$m
SPLIT_MODE=${SPLIT_MODE:-resplit}       # resplit: new train/valid; public: original split
SEEDDIR=$([[ $SPLIT_MODE == public ]] && echo seeds_public || echo seeds)
KEEP=$([[ $SPLIT_MODE == public ]] && echo --keep-split)
SB=$R/$ds/$SEEDDIR/seed$k/$m
det=$SB/detectors/ensemble_$var.pt
tag="$SEEDDIR/seed$k/$ds/$m"
L=logs/$SEEDDIR/seed${k}_${ds}_${m}
mkdir -p logs/$SEEDDIR
echo "[start] $tag on GPU $CUDA_VISIBLE_DEVICES  $(date '+%F %T')"

if [[ ! -f $det ]]; then
  if [[ ! -f $SB/.split_done ]]; then
    $PY -u -m src.seed_runs split --src $B --dst $SB --suffix "$sfx" --seed $k $KEEP > $L.split.log 2>&1 \
      || { echo "[FAILED] split $tag ($L.split.log)"; exit 1; }
  fi
  mkdir -p $SB/detectors
  $PY -u -m src.fit_detector_bundle fit-ensemble \
    --train-run-dir $SB/train$sfx --valid-run-dir $SB/validation$sfx --out $det \
    --sites hs,attn_block,ffn,attn_head --layers all --layer-stride 1 \
    --attn-head-mode per-head --num-heads ${NH[$m]} --poolings mean,last --pca-dim 128 --max-bases 64 \
    --ablation-out $SB/detectors/ablation_$var.pt --meta auto --meta-repeats 5 --folds 5 \
    --search subset --search-ks 1,2,4,8,16,32,48,64,96 --stack-on valid --stack-folds 5 \
    --backend torch --device cuda --fit-dtype float32 --C 1.0 \
    --model-name ${HF[$m]} --seed $k > $L.fit.log 2>&1 \
    || { echo "[FAILED] fit $tag ($L.fit.log)"; exit 1; }
fi

if [[ $RUN_BASELINES == 1 && ! -f $SB/baselines/saplma_test.csv ]]; then   # where they are written
  NPY=${EXPORT_ROOT:+$EXPORT_ROOT/seed${k}_${ds}_${m}}; NPY=${NPY:-$SB/npy}
  view=${sfx#.}
  $PY -u -m src.export_npy_splits --base $SB --out $NPY --splits train,validation,test \
    --dtype float16 ${view:+--view $view} > $L.export.log 2>&1 \
    || { echo "[FAILED] export $tag ($L.export.log)"; rm -rf $NPY; exit 1; }
  $PY -u -m src.run_published_baselines --base $SB --export-dir $NPY --tag $m \
    --seed $k --retrain > $L.baselines.log 2>&1 || echo "[FAILED] baselines $tag ($L.baselines.log)"
  # make_comparison reads published scores from <model>/<baselines dir>;
  # run_published_baselines writes them to <model>/baselines
  [[ $bdir != baselines && ! -e $SB/$bdir ]] && ln -s baselines $SB/$bdir
  rm -rf $NPY                                        # tens of GB per run
fi
echo "[done]  $tag  $(date '+%F %T')"
