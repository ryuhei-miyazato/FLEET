# Paper figures and tables

Which step of [reproducing.md](reproducing.md) and which code produce each figure and table
in the paper.

## Main text

| Paper | Step | Code |
|---|---|---|
| Table 1: AUROC over five training seeds | 4 | `scripts/run_seeds_parallel.sh`, `src/seed_runs.py aggregate` |
| Figure 3: early detection | 5 | `scripts/run_early_sharded.sh`, `src/early_detection.py` |
| Figure 4: effect of selection and ensembling | 2, 10 | `src/paper_tables.py ensemble` |
| Figure 5: single probe vs. ensemble per representation | 6, 10 | `src/augment_ablation.py`, `src/paper_tables.py sites` |
| Figure 6: selected probes | 2, 10 | `src/paper_tables.py composition` |
| Figure 7: accuracy vs. detection time | 8, 10 | `src/bench_sweep.py`, `src/plot_tradeoff.py` |
| Figure 8: peak GPU memory and detector size | 8, 10 | `src/bench_sweep.py`, `src/detector_sizes.py`, `src/plot_figures.py` |
| Table 2: cross-dataset transfer (Qwen2.5-7B) | 7, 10 | `src/cross_eval.py`, `src/paper_tables.py crossid` |
| Streaming = offline (Section 3) | 9 | `scripts/run_parity.sh`, `src/stream_parity.py` |

## Appendix

| Paper | Step | Code |
|---|---|---|
| Tables 5, 6: with vs. without PCA | 6, 10 | `src/paper_tables.py pca` |
| Table 7: configuration chosen by the selection | 2 | `src/selected_configs.py` |
| Table 8: FLEET vs. concatenation and random ensembles | 6 | `src/selection_ablation.py` |
| Figure 9: effect of ensembling, every setting | 2, 10 | `src/paper_tables.py ensemble` |
| Figure 10: single probe vs. ensemble per representation, every setting | 6, 10 | `src/paper_tables.py sites` |
| Table 9: cross-dataset transfer, every model and dataset | 7, 10 | `src/paper_tables.py cross` |
| Table 10: single probe vs. ensemble across datasets | 7, 10 | `src/cross_eval.py`, `src/paper_tables.py cross` |
| Table 11: Qwen2.5-7B vs. Qwen2.5-32B | 4 | `src/seed_runs.py aggregate` |
| Table 12: runtime cost on Llama-3.1-8B | 8 | `src/cost_table_models.py` |
| Table 13: one-time setup cost | 4 | `src/setup_cost.py` (from the training logs) |
