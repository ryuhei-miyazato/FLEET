# Reproducing the experiments

This page walks through the full pipeline in the order the experiments depend on each
other. [paper_mapping.md](paper_mapping.md) lists which step produces each figure and table.

## Before you start

```bash
source .venv/bin/activate
export DATA_ROOT=/path/to/data      # large files: generations, representations, labels, detectors
export HF_HOME=/path/to/hf_cache    # model weights
mkdir -p logs results figs
```

Run every command from the repository root.

| Where | What is written there |
|---|---|
| `$DATA_ROOT/<dataset>/run1/<model>/` | generations, internal representations, labels and trained detectors |
| `results/` | AUROC tables and other small result files |
| `figs/` | figures and LaTeX tables |
| `logs/` | logs and runtime measurements |

| Model tag | Hugging Face model |
|---|---|
| `llama31_8b` | `meta-llama/Meta-Llama-3.1-8B-Instruct` |
| `qwen25_7b` | `Qwen/Qwen2.5-7B-Instruct` |
| `mistral_7b` | `mistralai/Mistral-7B-Instruct-v0.3` |
| `qwen25_32b` | `Qwen/Qwen2.5-32B-Instruct` |

Datasets: `hallulens` (PreciseWikiQA), `popqa`, `triviaqa`.

Most scripts skip work that is already on disk, so after a failure you can rerun the same
command and it resumes where it stopped. Every script describes its options in the comment
at the top of the file.

---

## Step 1. Generate answers and extract internal representations

The LLM answers every question. While it does, the internal representations of all layers
(layer output, attention block, FFN, attention heads; token mean and last token) are saved,
and each answer is labelled.

**PreciseWikiQA** (training and validation splits). Answers are labelled by
Llama-3.1-70B-Instruct served with vLLM.

```bash
bash scripts/export_hallulens.sh
```

The test split is generated in Step 2, with the detector running during generation.

**PopQA / TriviaQA** (all splits). Answers are labelled by whether they contain a gold answer;
no LLM judge is needed. Run once per dataset and model:

```bash
DATASET=popqa MODEL_TAG=qwen25_7b MODEL_ID=Qwen/Qwen2.5-7B-Instruct RUN_EVALUATION=0 \
  bash scripts/export_qa.sh
```

## Step 2. Train FLEET and evaluate it on the test split

FLEET trains a probe on every representation, selects probes and a combiner on the
validation split, and fits the stacking. It then generates the test answers with the
detector running at every token.

```bash
PCA_DIM=128 VARIANT=v3 bash scripts/run_all_models.sh   # PreciseWikiQA, all models
bash scripts/run_qa_eval.sh                             # PopQA and TriviaQA, refusals excluded
```

The detector is saved as `$DATA_ROOT/<dataset>/run1/<model>/detectors/ensemble_<variant>.pt`
(`v3` for PreciseWikiQA, `v3_norefusal` for PopQA and TriviaQA).
`run_qa_eval.sh` also runs Step 3 and writes the comparison table for its datasets.

## Step 3. Baselines

SAPLMA, MIND and MHAD are trained on the same splits and labels; the uncertainty-based
detectors (perplexity, entropy, P(True), ...) are computed from the stored generations.
For PreciseWikiQA, per model:

```bash
B=$DATA_ROOT/hallulens/run1/qwen25_7b
python -m src.export_npy_splits --base $B --out $B/split
python -m src.run_published_baselines --base $B --tag qwen25_7b --export-dir $B/split
python -m src.baselines score --model Qwen/Qwen2.5-7B-Instruct --run-dir $B/test \
  --out $B/test/baselines.csv --p-true
```

Then build the comparison table over all models:

```bash
python -m src.make_comparison --base $DATA_ROOT/hallulens/run1 \
  --variants "PCA-128=ensemble_v3.pt" --primary PCA-128 --out results/v3_comparison
```

## Step 4. Main results: five training seeds

FLEET and the trained baselines are retrained with five seeds on the published split, and
the mean and standard deviation are reported. This reuses the representations from Step 1.

```bash
SPLIT_MODE=public SEEDS="40 41 42 43 44" GPUS="0 1 2 3" \
  bash scripts/run_seeds_parallel.sh
```

Output: `results/seeds_public/<dataset>/seed<k>_auroc.csv`, and the summary table in
`figs/analysis/`. To rebuild the summary alone:

```bash
python -m src.seed_runs aggregate --glob "results/seeds_public/*/seed*_auroc.csv" \
  --out figs/analysis --name seeds_public
```

### Qwen2.5-32B

Run Steps 1 and 2 for PreciseWikiQA with `qwen25_32b`; the model is split over several GPUs.
Then run the seeds for this model only. Each entry in `GPUS` is the set of GPUs one job uses:

```bash
SPLIT_MODE=public SEEDS="40 41 42 43 44" MODELS=qwen25_32b DATASETS=hallulens \
  GPUS="0,1 2,3" bash scripts/run_seeds_parallel.sh
```

## Step 5. Early detection

Each method judges the answer from its first part (a fraction of the tokens). One model at a
time, split over several GPUs:

```bash
MODEL=qwen25_7b GPUS="0 1 2 3" bash scripts/run_early_sharded.sh
```

Output: `results/early_hallulens_<model>.csv` and the figure in `figs/early/`, rebuilt from
every model whose results exist.

## Step 6. Ablations

These reuse the detectors from Step 2 and need no new generation.

```bash
bash scripts/run_sites.sh               # single probe vs. ensemble within each representation
bash scripts/run_pca.sh                 # detectors without PCA
bash scripts/run_selection_ablation.sh  # concatenation and random ensembles (CPU only)
```

Output: `results/*_sites_*.csv`, `results/*nopca*.csv`, `results/selection/`, and the
selection table in `figs/analysis/`.

## Step 7. Cross-dataset transfer

Detectors trained on one dataset are applied to the others without retraining.
Run after `run_sites.sh`:

```bash
bash scripts/run_cross_analysis.sh
```

Output: `results/cross/` and `results/cross_nopca/`.

## Step 8. Runtime and memory

Every method runs on the same decoding loop, with batch sizes from 1 to 64:

```bash
MODEL=qwen25_7b GPU=0 N=128 REP=5 bash scripts/run_collect_sweep.sh
MODEL=llama31_8b GPU=0 bash scripts/run_collect_sweep.sh
```

Output: `logs/v3_sweep_<model>_collect.json`. Use an otherwise idle GPU for timing.

## Step 9. Streaming vs. offline equivalence

Checks that the score computed during generation matches the score computed afterwards on
the finished answer:

```bash
GPU=0 N=1000 bash scripts/run_parity.sh
```

Output: `results/parity/<dataset>_<model>.json` and a printed summary.

## Step 10. Figures and tables

Open `notebooks/paper_figures.ipynb` and run all cells. It reads `results/` and `logs/` and
writes every figure and table to `figs/paper/`. The scripts in
[paper_mapping.md](paper_mapping.md) build the remaining ones.
