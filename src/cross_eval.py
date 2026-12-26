#!/usr/bin/env python3
"""Cross-dataset evaluation: detectors trained on one dataset, tested on each.

    python -m src.cross_eval \
      --dataset "PreciseWikiQA|$R/hallulens/run1|test|ensemble_v3.pt|baselines|split" \
      --dataset "PopQA|$R/popqa/run1|test.official_norefusal|ensemble_v3_norefusal.pt|baselines_official_norefusal|split_official_norefusal" \
      --dataset "TriviaQA|$R/triviaqa/run1|test.official_norefusal|ensemble_v3_norefusal.pt|baselines_official_norefusal|split_official_norefusal" \
      --out results/cross

Each --dataset is
  name | root (holding <model>/) | test split | our bundle | published-baselines dir | export dir

Nothing is retrained. Every detector here is a function of a model's internal
states, and the three datasets were run through the same model, so a detector
fitted on dataset A applies directly to dataset B's stored features:

  ours      A's bundle scored on B's test features (score_offline.base_scores)
  SAPLMA    A's saved model applied to B's exported arrays
  MIND      likewise
  MHAD      likewise, with the representation chosen on A's validation split

Every (method, A, B) cell is scored on the same rows of B -- the intersection of
the samples each method could score -- so a cell differs from its neighbours
only in the detector, never in the data.

One confound belongs in any write-up: the datasets are labelled differently
(PreciseWikiQA by an LLM judge, PopQA and TriviaQA by alias containment), so an
off-diagonal drop mixes domain shift with a shift in what "hallucination"
means. It applies to every method alike, which is why the comparison between
methods within a cell stays fair.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from . import run_published_baselines as rpb
    from .score_offline import base_scores
    from .streaming_detector import DetectorBundle
except ImportError:
    import run_published_baselines as rpb
    from score_offline import base_scores
    from streaming_detector import DetectorBundle

MODELS = ["llama31_8b", "qwen25_7b", "mistral_7b"]
SHORT = {"llama31_8b": "Llama", "qwen25_7b": "Qwen", "mistral_7b": "Mistral"}
OURS = {"mean": "ours (mean)", "stack": "ours (stack)", "single": "ours (single probe)"}
PUBLISHED = ["saplma", "mind", "mhad"]
NICE = {"saplma": "SAPLMA", "mind": "MIND", "mhad": "MHAD"}


@dataclass
class DS:
    name: str
    root: Path
    test: str
    bundle: str
    baselines: str
    export: str
    ablation: str = ""

    def model_dir(self, m: str) -> Path:
        return self.root / m


def parse(spec: str) -> DS:
    p = spec.split("|")
    if len(p) not in (6, 7):
        raise SystemExit(f"--dataset needs 6 or 7 '|'-separated fields, got {len(p)}: {spec}")
    return DS(p[0], Path(p[1]), p[2], p[3], p[4], p[5], p[6] if len(p) == 7 else "")


def labels(ds: DS, m: str) -> pd.Series:
    d = pd.read_csv(ds.model_dir(m) / ds.test / "evaluation_results.csv")
    d = d[["sample_id", "detector_label"]].dropna()
    return d.set_index(d["sample_id"].astype(str))["detector_label"].astype(int)


def auroc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(np.asarray(y).tolist())) > 1 else float("nan")


def ours_scores(train: DS, test: DS, m: str, ids: list[str]) -> dict[str, pd.Series]:
    path = train.model_dir(m) / "detectors" / train.bundle
    if not path.exists():
        return {}
    bundle = DetectorBundle.load(path)
    Z, kept = base_scores(test.model_dir(m) / test.test, bundle, ids, verbose=False)
    if not kept:
        return {}
    out = {}
    for name, s in bundle.apply_variants(Z).items():
        if name in OURS:
            out[OURS[name]] = pd.Series(np.asarray(s, float), index=kept)
    return out


def mhad_choice(bl_dir: Path) -> Path | None:
    """The MHAD representation that was best on the *training* dataset's validation."""
    import torch
    best, best_auc = None, -1.0
    for p in sorted(bl_dir.glob("**/mhad.pt")):
        try:
            pay = torch.load(p, map_location="cpu", weights_only=False)
            auc = (pay.get("metrics", {}).get("valid", {}) or {}).get("auc")
        except Exception:
            continue
        if auc is not None and auc > best_auc:
            best, best_auc = p, float(auc)
    return best


def published_scores(train: DS, test: DS, m: str, src: Path, device: str,
                     cache: dict) -> dict[str, pd.Series]:
    ex = test.model_dir(m) / test.export
    ids_file = ex / "ids_test.json"
    if not ids_file.exists():
        return {}
    ids = json.loads(ids_file.read_text())
    bl = train.model_dir(m) / train.baselines
    out = {}
    for name in PUBLISHED:
        if name == "mhad":
            bundle = mhad_choice(bl)
        else:
            found = rpb.find_bundles(bl, name)
            bundle = found[0] if found else None
        if bundle is None:
            continue
        mod = cache.get(name)
        if mod is None:
            mod = cache[name] = rpb.load_module(src / f"{name}.py")
        try:
            s = rpb.PREDICTORS[name](mod, ex, bundle, device)
        except Exception as exc:
            print(f"    {NICE[name]} {train.name}->{test.name} failed: {type(exc).__name__}: {exc}")
            continue
        if len(s) == len(ids):
            out[NICE[name]] = pd.Series(np.asarray(s, float), index=ids)
    return out


ABL_ORDER = ["ours (selected, mean)", "all | selected", "all | single", "single",
             "all | mean", "all | stack", "all | vote",
             "pooling=mean | single", "pooling=mean | selected",
             "pooling=last | single", "pooling=last | selected",
             "pooling=mean | mean", "pooling=last | mean",
             "pooling=mean | stack", "pooling=last | stack"]
for _s in ("hs", "attn_block", "ffn", "attn_head"):
    ABL_ORDER += [f"site={_s} | single", f"site={_s} | selected",
                  f"site={_s} | mean", f"site={_s} | stack", f"site={_s} | vote"]


def run_ablation(dss, models, out: Path) -> None:
    """Every fixed-group ensemble, trained on one dataset and tested on each.

    The ablation bundle holds all detectors and one combiner per group, so a
    single pass over the test features scores every group at once. The
    selected ensemble is scored alongside, from the main bundle, on the same
    rows -- the comparison that matters most here is whether selecting a
    subset on the source dataset helps or hurts once the dataset changes.
    """
    rows = []
    for m in models:
        for test in dss:
            y = labels(test, m)
            ids = y.index.tolist()
            for train in dss:
                if not train.ablation:
                    continue
                path = train.model_dir(m) / "detectors" / train.ablation
                if not path.exists():
                    print(f"  [ablation] missing {path}")
                    continue
                bundle = DetectorBundle.load(path)
                Z, kept = base_scores(test.model_dir(m) / test.test, bundle, ids, verbose=False)
                if not kept:
                    continue
                scores = {k: pd.Series(np.asarray(v, float), index=kept)
                          for k, v in bundle.apply_variants(Z).items()}
                main = ours_scores(train, test, m, ids).get("ours (mean)")
                if main is not None:
                    scores["ours (selected, mean)"] = main
                common = sorted(set(kept).intersection(*[set(v.index) for v in scores.values()]))
                yc = y.loc[common].to_numpy()
                for k, v in scores.items():
                    rows.append({"model": m, "config": k, "train": train.name,
                                 "test": test.name, "n": len(common),
                                 "auroc": auroc(yc, v.loc[common].to_numpy()),
                                 "in_domain": train.name == test.name})
                cell = {r["config"]: r["auroc"] for r in rows[-len(scores):]}
                best_k = max((k for k in cell if k != "ours (selected, mean)"), key=cell.get)
                sel = cell.get("ours (selected, mean)", float("nan"))
                print(f"  [ablation] {SHORT[m]:<7} {train.name:>13} -> {test.name:<13} "
                      f"n={len(common):<5} selected={sel:.3f}  best group={best_k} {cell[best_k]:.3f}")
    if not rows:
        print("no ablation bundles given (7th --dataset field)")
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / "cross_ablation_long.csv", index=False)

    # In-domain vs transfer, per configuration and model
    summ = (df.assign(kind=np.where(df["in_domain"], "in-domain", "transfer"))
              .groupby(["config", "kind", "model"])["auroc"].mean()
              .unstack(["kind", "model"]))
    order = [c for c in ABL_ORDER if c in summ.index] + \
            [c for c in summ.index if c not in ABL_ORDER]
    summ = summ.reindex(order)
    summ.to_csv(out / "cross_ablation_summary.csv")
    pd.set_option("display.width", 200)
    print("\nablation: mean AUROC in-domain vs transferred")
    print(summ.to_string(float_format=lambda v: f"{v:.3f}"))

    # LaTeX: rows = configuration, columns = (in-domain | transfer) x model
    kinds = ["in-domain", "transfer"]
    cols = [(k, m) for k in kinds for m in models if (k, m) in summ.columns]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "& " + " & ".join(f"\\multicolumn{{{len(models)}}}{{c}}{{{k}}}" for k in kinds) + " \\\\",
             "Configuration & " + " & ".join(SHORT[m] for _, m in cols) + " \\\\", "\\midrule"]
    best = summ[cols].max().round(3)
    for c in order:
        cells = []
        for col in cols:
            v = summ.loc[c, col]
            s_ = "--" if v != v else f"{v:.3f}"
            cells.append(f"\\textbf{{{s_}}}" if v == v and round(v, 3) == best[col] else s_)
        lines.append(f"{c.replace('|', '/')} & " + " & ".join(cells) + " \\\\")
        nxt = order[order.index(c) + 1] if order.index(c) + 1 < len(order) else None
        if nxt and nxt.split(" | ")[0].split("=")[0] != c.split(" | ")[0].split("=")[0] \
                or (nxt and c.startswith("site=") and nxt.split(" | ")[0] != c.split(" | ")[0]):
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "cross_ablation.tex").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", required=True)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--src", default="src", help="Where saplma.py / mind.py / mhad.py live")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-published", action="store_true")
    ap.add_argument("--ablation", action="store_true",
                    help="Also run every fixed-group ensemble across datasets "
                         "(needs the 7th --dataset field: the ablation bundle)")
    ap.add_argument("--ablation-only", action="store_true",
                    help="Skip the main comparison; run only the ablation")
    ap.add_argument("--out", default="results/cross")
    a = ap.parse_args()

    dss = [parse(s) for s in a.dataset]
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache: dict = {}
    rows = []

    if a.ablation or a.ablation_only:
        run_ablation(dss, models, out)
        if a.ablation_only:
            return

    for m in models:
        for test in dss:
            y = labels(test, m)
            ids = y.index.tolist()
            for train in dss:
                tag = f"{SHORT[m]:<7} {train.name:>13} -> {test.name:<13}"
                scores = ours_scores(train, test, m, ids)
                if not a.skip_published:
                    scores.update(published_scores(train, test, m, Path(a.src),
                                                   a.device, cache))
                if not scores:
                    print(f"{tag} nothing to score")
                    continue
                # One common set of rows per cell, so methods differ only in
                # the detector.
                common = set(ids)
                for s in scores.values():
                    common &= set(s.index)
                common = sorted(common)
                yc = y.loc[common].to_numpy()
                cell = []
                for meth, s in scores.items():
                    v = auroc(yc, s.loc[common].to_numpy())
                    rows.append({"model": m, "method": meth, "train": train.name,
                                 "test": test.name, "n": len(common), "auroc": v,
                                 "in_domain": train.name == test.name})
                    cell.append(f"{meth.replace('ours ', '')}={v:.3f}")
                print(f"{tag} n={len(common):<5} " + "  ".join(cell))

    df = pd.DataFrame(rows)
    df.to_csv(out / "cross_long.csv", index=False)

    # Transfer gap: off-diagonal minus the test set's own in-domain score.
    diag = df[df["in_domain"]].set_index(["model", "method", "test"])["auroc"]
    df["gap"] = df.apply(lambda r: r["auroc"] - diag.get((r["model"], r["method"], r["test"]),
                                                          np.nan), axis=1)
    off = df[~df["in_domain"]]
    summ = (off.groupby(["method", "model"])
              .agg(cross_auroc=("auroc", "mean"), gap=("gap", "mean"))
              .unstack("model"))
    print("\nmean over the off-diagonal cells (train != test)")
    print(summ.to_string(float_format=lambda v: f"{v:+.3f}" if v < 0.5 else f"{v:.3f}"))
    summ.to_csv(out / "cross_summary.csv")

    write_tex(df, dss, models, out / "cross_matrix.tex")
    plot(df, dss, models, out / "fig_cross")
    print(f"\nwrote {out}/cross_long.csv, cross_summary.csv, cross_matrix.tex, fig_cross.png")


def write_tex(df, dss, models, path: Path) -> None:
    """Rows: method x train dataset. Columns: test dataset x model."""
    names = [d.name for d in dss]
    methods = [m for m in ["ours (mean)", "ours (stack)", "ours (single probe)",
                           "MHAD", "SAPLMA", "MIND"] if m in set(df["method"])]
    cols = [(t, m) for t in names for m in models]
    head1 = " & ".join(f"\\multicolumn{{{len(models)}}}{{c}}{{test: {t}}}" for t in names)
    head2 = " & ".join(SHORT[m] for _, m in cols)
    lines = ["\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
             f"& & {head1} \\\\", f"Method & Train & {head2} \\\\"]
    for meth in methods:
        lines.append("\\midrule")
        for i, tr in enumerate(names):
            cells = []
            for t, m in cols:
                r = df[(df.method == meth) & (df.train == tr) & (df.test == t) & (df.model == m)]
                v = r["auroc"].iloc[0] if len(r) else np.nan
                s = "--" if v != v else f"{v:.3f}"
                # In-domain cells are shaded so the eye reads the rest as transfer.
                cells.append(f"\\cellcolor{{gray!15}}{s}" if tr == t else s)
            lines.append(f"{meth if i == 0 else ''} & {tr} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines))


def plot(df, dss, models, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [d.name for d in dss]
    # The single probe sits next to the ensemble it is the ablation of: the
    # question it answers is whether averaging transfers better than betting
    # on one detector chosen on the training dataset.
    methods = [m for m in ["ours (mean)", "ours (single probe)", "MHAD", "SAPLMA", "MIND"]
               if m in set(df["method"])]
    if not methods:
        return
    vals = df[df.method.isin(methods)]["auroc"]
    vmin, vmax = np.floor(vals.min() * 20) / 20, np.ceil(vals.max() * 20) / 20
    fig, axes = plt.subplots(len(methods), len(models),
                             figsize=(3.4 * len(models), 3.0 * len(methods)), squeeze=False)
    for i, meth in enumerate(methods):
        for j, m in enumerate(models):
            ax = axes[i, j]
            mat = np.full((len(names), len(names)), np.nan)
            for a_, tr in enumerate(names):
                for b_, te in enumerate(names):
                    r = df[(df.method == meth) & (df.model == m) & (df.train == tr) & (df.test == te)]
                    if len(r):
                        mat[a_, b_] = r["auroc"].iloc[0]
            im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap="viridis")
            for a_ in range(len(names)):
                for b_ in range(len(names)):
                    v = mat[a_, b_]
                    if v == v:
                        ax.text(b_, a_, f"{v:.3f}", ha="center", va="center", fontsize=8,
                                color="white" if v < (vmin + vmax) / 2 else "black",
                                fontweight="bold" if a_ == b_ else "normal")
            ax.set_xticks(range(len(names)))
            ax.set_yticks(range(len(names)))
            ax.set_xticklabels([n.replace("WikiQA", "Wiki") for n in names], fontsize=7)
            # Row labels only on the left column; elsewhere they collide with
            # the neighbouring heatmap's numbers.
            ax.set_yticklabels([n.replace("WikiQA", "Wiki") for n in names] if j == 0
                               else [], fontsize=7)
            if i == 0:
                ax.set_title(SHORT[m], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{meth}\ntrain", fontsize=9)
            if i == len(methods) - 1:
                ax.set_xlabel("test", fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.6, label="AUROC")
    fig.suptitle("Cross-dataset transfer (diagonal: in-domain)", fontsize=12)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
