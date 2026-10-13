# Detecting Hallucinations on the Fly with Ensembles of Linear Probes

Code for the paper (anonymous submission). FLEET trains linear probes on many
internal representations of an LLM, selects and stacks a subset on validation
data, and applies the selected probes at every generated token, keeping only one
scalar per probe. Because the probes and the stacking are linear, the streamed
score equals that of offline detection exactly.

## Setup
```bash
pip install -r requirements.txt
export DATA_ROOT=/path/to/data        # generations, features, labels, detectors
export HF_HOME=/path/to/hf_cache      # model weights
```
Experiments used NVIDIA RTX 6000 Ada Generation. Models: Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct,
Mistral-7B-Instruct-v0.3 (from the Hugging Face Hub).

## Data
- **PreciseWikiQA**: the version released by SteeringSafety
  (https://github.com/wang-research-lab/SteeringSafety), loaded from the Hugging Face Hub.
- **PopQA** and **TriviaQA** (`rc.nocontext`): loaded from the Hugging Face Hub and re-split
  by `src/datasets_qa.py` (4,000 / 1,000 / 5,000).

## Pipeline
| Step | Command |
|---|---|
| 1. Generate answers, extract internal representations, label (PreciseWikiQA) | `bash scripts/export_hallulens_stream.sh` |
| 1'. The same for PopQA / TriviaQA | `DATASET=popqa bash scripts/export_qa.sh` |
| 2. Train FLEET (probes, selection, stacking) | `PCA_DIM=128 VARIANT=v3 bash scripts/run_all_models.sh` |
| 3. Score on the test split | `python -m src.score_offline ...` |
| 4. Published and uncertainty baselines | `python -m src.run_published_baselines`, `python -m src.baselines score` |
| 5. Comparison tables | `python -m src.make_comparison ...` |
| 6. Ablations / cross-dataset | `bash scripts/run_sites.sh`, `bash scripts/run_pca.sh`, `bash scripts/run_cross_analysis.sh` |
| 7. Computational cost | `bash scripts/run_collect_sweep.sh` |


## Paper artefacts and the code that produces them
| Paper | Script |
|---|---|
| Main accuracy table | `src/make_comparison.py`, `src/plot_accuracy.py` |
| Ensemble ablation | `src/paper_tables.py ensemble` |
| Single vs ensemble per representation | `src/augment_ablation.py`, `src/paper_tables.py sites` |
| Selected representations | `src/paper_tables.py composition` |
| With vs without PCA | `src/paper_tables.py pca` |
| Cross-dataset | `src/cross_eval.py`, `src/paper_tables.py crossid` / `cross` |
| Accuracy vs cost, memory, detector size | `src/bench_sweep.py`, `src/plot_tradeoff.py`, `src/plot_figures.py` |

## Baselines
MHAD has no public implementation; `src/mhad.py` is our re-implementation.
SAPLMA and MIND use code adapted from their official implementations (`src/saplma.py`, `src/mind.py`).
