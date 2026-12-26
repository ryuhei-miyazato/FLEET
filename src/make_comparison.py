#!/usr/bin/env python3
"""Assemble one accuracy table across methods and models.

    python -m src.make_comparison --base <…/run1> \
        --models llama31_8b,qwen25_7b,mistral_7b \
        --out results/comparison

Pulls together what the separate runs produced: the published baselines' saved
test predictions, the uncertainty scores computed from the stored generations,
and the detector bundles scored offline. Everything is evaluated on the same
rows — the labelled, non-refusal samples of each model's test split — so the
numbers are comparable across a row.

Two conventions the table encodes rather than leaves to a caption:

**The single-probe reference is chosen on development data.** Taking the best
detector on the test split is an upper bound on selection, not a method, so it
appears separately and marked.

**MHAD is reported per representation.** It trains one model for hs, one for
attn_block and one for ffn, and which wins changes with the model; collapsing
them to their maximum would be selecting on test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# method -> (family, generation passes per question). The pass count is the
# cost axis: everything here needs the answer, and nothing here needs more
# than one, which is the point the efficiency section makes.
FAMILY = {
    "ours (mean)": ("ours", 1.0),
    "ours (stack)": ("ours", 1.0),
    "ours (single probe)": ("ours", 1.0),
    "MHAD (hs)": ("internal", 1.0),
    "MHAD (attn_block)": ("internal", 1.0),
    "MHAD (ffn)": ("internal", 1.0),
    "MHAD": ("internal", 1.0),
    "SAPLMA": ("internal", 1.0),
    "MIND": ("internal", 1.0),
    "SEP": ("internal", 1.0),                    # 10 samples per question for training only
    "Factuality probe": ("internal", 1.0),       # plus one pass over the answer alone
    "Token probe (Obeso et al.)": ("internal", 1.0),
}
UNCERTAINTY = {
    "neg_mean_logprob": "mean log-prob",
    "neg_min_logprob": "min log-prob",
    "mean_entropy": "mean entropy",
    "max_entropy": "max entropy",
    "neg_mean_maxprob": "mean max-prob",
    "perplexity": "perplexity",
    "p_false": "P(True)",
    "length": "answer length",
}


def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

    fpr, tpr, _ = roc_curve(y, s)
    idx = int(np.searchsorted(tpr, 0.95))
    return {"auroc": float(roc_auc_score(y, s)),
            "auprc": float(average_precision_score(y, s)),
            "fpr95": float(fpr[min(idx, len(fpr) - 1)])}


def best_mhad_representation(model_dir: Path) -> str | None:
    """Which MHAD representation had the highest validation AUROC.

    Read from the saved ``mhad.pt`` payloads, which carry the metrics the
    training run computed; nothing here touches the test split.
    """
    import torch

    scores = {}
    for path in sorted(model_dir.glob("**/mhad.pt")):
        rep = path.parent.name
        if rep not in ("hs", "attn_block", "ffn"):
            continue
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            auc = (payload.get("metrics", {}).get("valid", {}) or {}).get("auc")
        except Exception:
            continue
        if auc is not None:
            scores[rep] = float(auc)
    if not scores:
        return None
    best = max(scores, key=scores.get)
    print("  [MHAD] validation AUROC "
          + ", ".join(f"{k} {v:.4f}" for k, v in sorted(scores.items()))
          + f"  -> selecting {best}")
    return best


SPLIT_NAME = "test"
BASELINES_NAME = "baselines"


def collect_model(base: Path, tag: str, variants: dict[str, str],
                  verbose: bool = True) -> pd.DataFrame:
    split = base / tag / SPLIT_NAME
    labels = pd.read_csv(split / "evaluation_results.csv")[
        ["sample_id", "detector_label"]].dropna()
    labels["sample_id"] = labels["sample_id"].astype(str)
    labels["detector_label"] = labels["detector_label"].astype(int)
    df = labels.copy()

    # Uncertainty baselines, if they were scored.
    b = split / "baselines.csv"
    if b.exists():
        ub = pd.read_csv(b)
        ub["sample_id"] = ub["sample_id"].astype(str)
        df = df.merge(ub, on="sample_id", how="left")

    # Published detectors, one file each.
    bl_dir = base / tag / BASELINES_NAME
    published = {"SAPLMA": "saplma_test.csv", "MIND": "mind_test.csv",
                 "MHAD (hs)": "mhad_hs_test.csv",
                 "MHAD (attn_block)": "mhad_attn_block_test.csv",
                 "MHAD (ffn)": "mhad_ffn_test.csv",
                 # probe baselines from the related work (extra_baselines.py)
                 "SEP": "sep_test.csv",
                 "Factuality probe": "factprobe_test.csv",
                 "Token probe (Obeso et al.)": "tokenprobe_test.csv"}
    # MHAD fits one model per representation and which one wins changes with
    # the model, so the representation has to be picked the way anyone
    # deploying it would: on validation. Reporting all three and reading off
    # the largest would be selecting on the test set.
    mhad_rep = best_mhad_representation(bl_dir)
    for name, fname in published.items():
        p = bl_dir / fname
        if not p.exists():
            continue
        e = pd.read_csv(p)
        col = next((c for c in ("score", "prob", "y_prob", "proba") if c in e.columns), None)
        if col is None:
            continue
        e = e[["sample_id", col]].rename(columns={col: name})
        e["sample_id"] = e["sample_id"].astype(str)
        df = df.merge(e, on="sample_id", how="left")

    rows = []
    y = df["detector_label"].to_numpy()

    def add(method: str, col: str, extra: str = "") -> None:
        if col not in df.columns:
            return
        m = df[col].notna().to_numpy()
        if m.sum() < 50 or len(set(y[m].tolist())) < 2:
            return
        fam, passes = FAMILY.get(method, ("uncertainty", 1.0))
        rows.append({"model": tag, "method": method, "family": fam,
                     "passes": passes, "detail": extra, "n": int(m.sum()),
                     **metrics(y[m], df.loc[m, col].to_numpy())})

    for col, nice in UNCERTAINTY.items():
        add(nice, col)
    for name in published:
        if name.startswith("MHAD (") and mhad_rep is not None:
            continue          # the chosen one is added below, under one label
        add(name, name)
    if mhad_rep is not None:
        add("MHAD", f"MHAD ({mhad_rep})", extra=f"{mhad_rep}, chosen on validation")
    # The per-representation numbers stay available for the ablation, marked so
    # they cannot be mistaken for three separate methods.
    for rep in ("hs", "attn_block", "ffn"):
        col = f"MHAD ({rep})"
        if col in df.columns and rep != mhad_rep:
            m = df[col].notna().to_numpy()
            if m.sum() >= 50 and len(set(y[m].tolist())) > 1:
                rows.append({"model": tag, "method": f"MHAD [{rep}]",
                             "family": "ablation", "passes": 1.0,
                             "detail": "not selected on validation",
                             "n": int(m.sum()),
                             **metrics(y[m], df.loc[m, col].to_numpy())})

    # The proposed detector, scored offline from the stored features.
    try:
        from .score_offline import base_scores
        from .streaming_detector import DetectorBundle
    except ImportError:
        from score_offline import base_scores
        from streaming_detector import DetectorBundle

    ids = df["sample_id"].tolist()
    for label, bundle_path in variants.items():
        p = base / tag / "detectors" / bundle_path
        if not p.exists():
            if verbose:
                print(f"  [{tag}] {p.name} not found; skipped")
            continue
        bundle = DetectorBundle.load(p)
        Z, kept = base_scores(split, bundle, ids, verbose=False)
        if not kept:
            continue
        pos = {s: i for i, s in enumerate(ids)}
        idx = [pos[s] for s in kept]
        yk = y[idx]
        combiners = bundle.apply_variants(Z)
        winner_kind = None
        if not combiners and bundle.meta is not None:
            # An older bundle carries only the search's winner. The search may
            # pick a different combiner per model, but it is one method -- "use
            # whatever the search chose" -- so it gets one name, and what was
            # chosen goes in the detail column rather than splitting the row.
            winner_kind = (bundle.meta.meta or {}).get("kind", "exported")
            combiners = {"search winner": bundle.apply_meta(Z)}
        for cname, scores in combiners.items():
            info = (bundle.meta_variants[cname].meta
                    if cname in bundle.meta_variants else {}) or {}
            if winner_kind:
                info = {"kind": winner_kind}
            nice = {"mean": "mean", "stack": "stack",
                    "single": "single probe"}.get(cname, cname)
            # The configuration is part of the method's name. Leaving it out
            # made two different detectors share one label, and the pivot
            # below silently averaged them into a number neither produced.
            method = f"ours [{label}] ({nice})"
            rows.append({"model": tag, "method": method, "family": "ours",
                         "passes": 1.0,
                         "detail": f"{label}, {len(bundle.probes)} probes"
                                   + (f", {info['probe']}" if info.get("probe") else "")
                                   + (f", {info['kind']}" if winner_kind else ""),
                         "n": len(kept), **metrics(yk, scores)})
        # Upper bound, kept out of the main comparison.
        rows.append({"model": tag, "method": "oracle single probe",
                     "family": "upper bound", "passes": 1.0,
                     "detail": f"{label}, chosen on test",
                     "n": len(kept),
                     "auroc": max(metrics(yk, Z[:, j])["auroc"]
                                  for j in range(Z.shape[1])),
                     "auprc": float("nan"), "fpr95": float("nan")})

    out = pd.DataFrame(rows)
    if verbose:
        n_min = min(int(y.sum()), int((1 - y).sum()))
        print(f"  [{tag}] {len(df)} labelled, hallucination rate {y.mean():.1%}, "
              f"95% CI +/-{1.96 * np.sqrt(0.25 / n_min):.3f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="…/hallulens/run1")
    ap.add_argument("--models", default="llama31_8b,qwen25_7b,mistral_7b")
    ap.add_argument("--variants", default="no PCA=ensemble.pt,PCA-128=ensemble_pca128v2.pt",
                    help="label=bundle filename, comma separated")
    ap.add_argument("--out", default="results/comparison")
    ap.add_argument("--split", default="test",
                    help="Test split directory, e.g. test.official_norefusal")
    ap.add_argument("--baselines-dir", default="baselines",
                    help="Directory under each model holding the published "
                         "detectors' predictions, e.g. baselines_official_norefusal")
    ap.add_argument("--primary", default="PCA-128",
                    help="Which --variants label is the headline configuration; "
                         "the others are listed as ablations")
    args = ap.parse_args()

    global SPLIT_NAME, BASELINES_NAME
    SPLIT_NAME, BASELINES_NAME = args.split, args.baselines_dir
    base = Path(args.base)
    variants = dict(v.split("=", 1) for v in args.variants.split(","))
    tags = [m.strip() for m in args.models.split(",")]

    frames = []
    for tag in tags:
        print(f"=== {tag}")
        frames.append(collect_model(base, tag, variants))
    df = pd.concat(frames, ignore_index=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)

    # Wide view, grouped by family. The proposed detector is split into its
    # headline configuration and the ablation of that configuration, so the
    # table reads as: what exists, what we propose, what the choices buy.
    df = df.copy()
    primary = args.primary
    is_ours = df["family"] == "ours"
    df.loc[is_ours & ~df["method"].str.contains(f"[{primary}]", regex=False),
           "family"] = "ours (ablation)"
    # Within the headline configuration the label need not repeat it.
    df.loc[df["family"] == "ours", "method"] = (
        df.loc[df["family"] == "ours", "method"]
        .str.replace(f"ours [{primary}] ", "ours ", regex=False))

    family_order = ["uncertainty", "internal", "ours", "ours (ablation)"]
    family_title = {"uncertainty": "Uncertainty-based",
                    "internal": "Internal-state detectors",
                    "ours": "Ours",
                    "ours (ablation)": "Ours, ablations"}
    # Inside each family: ours in the order a reader builds it up (one probe,
    # then averaging, then learned weights); everything else by mean AUROC.
    ours_rank = {"single probe": 0, "mean": 1, "vote": 2, "stack": 3,
                 "search winner": 4}

    main_df = df[~df["family"].isin(("upper bound", "ablation"))]
    dup = main_df.duplicated(subset=["method", "model"], keep=False)
    if dup.any():
        raise SystemExit(
            "two rows share a method name for the same model:\n"
            + main_df.loc[dup, ["model", "method", "detail"]].to_string())

    def sort_key(method: str, fam: str, mean_auc: float):
        if fam.startswith("ours"):
            inner = next((r for k, r in ours_rank.items() if f"({k})" in method), 9)
            return (inner, method)
        return (-mean_auc, method)

    rows, groups = [], []
    for fam in family_order:
        sub = main_df[main_df["family"] == fam]
        if sub.empty:
            continue
        means = sub.groupby("method")["auroc"].mean()
        ordered = sorted(means.index, key=lambda m: sort_key(m, fam, means[m]))
        groups.append((fam, ordered))
        rows.extend(ordered)
    wide = (main_df.pivot_table(index="method", columns="model", values="auroc",
                                aggfunc="first").reindex(rows)[tags])
    wide["mean"] = wide[tags].mean(axis=1)

    pd.set_option("display.width", 160)
    print("\nAUROC")
    width = max(len(m) for m in rows) + 2
    print(f"{'':<{width}}" + "".join(f"{t:>13}" for t in tags) + f"{'mean':>10}")
    for fam, ordered in groups:
        print(f"-- {family_title[fam]} " + "-" * max(0, width + 13 * len(tags) + 7 - len(family_title[fam])))
        for m in ordered:
            r = wide.loc[m]
            print(f"{m:<{width}}" + "".join(
                f"{r[t]:>13.4f}" if r[t] == r[t] else f"{'--':>13}" for t in tags)
                + f"{r['mean']:>10.4f}")
    wide.insert(0, "family", [next(f for f, o in groups if m in o) for m in rows])
    wide.to_csv(out.with_name(out.name + "_auroc.csv"))

    abl = df[df["family"] == "ablation"]
    if len(abl):
        print("\nMHAD representations not selected on validation")
        print(abl.pivot_table(index="method", columns="model", values="auroc")
              .to_string(float_format=lambda v: f"{v:.4f}"))

    print("\nupper bounds (not methods)")
    ub = df[df["family"] == "upper bound"].pivot_table(
        index="detail", columns="model", values="auroc")
    print(ub.to_string(float_format=lambda v: f"{v:.4f}"))

    # LaTeX: one block per family separated by rules. Bold marks the best
    # entry per column among methods that are candidates for a claim -- the
    # ablations are there to explain ours, not to compete with it.
    headline = wide[wide["family"] != "ours (ablation)"]
    best = headline[tags + ["mean"]].max()
    cols = tags + ["mean"]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Method & " + " & ".join(
                 {"llama31_8b": "Llama-3.1-8B", "qwen25_7b": "Qwen2.5-7B",
                  "mistral_7b": "Mistral-7B"}.get(t, t.replace("_", "-"))
                 for t in tags) + " & Mean \\\\"]
    for fam, ordered in groups:
        lines.append("\\midrule")
        lines.append(f"\\multicolumn{{{len(cols) + 1}}}{{l}}"
                     f"{{\\textit{{{family_title[fam]}}}}} \\\\")
        for m in ordered:
            r = wide.loc[m]
            cells = []
            for t in cols:
                v = r[t]
                if v != v:
                    cells.append("--")
                # Compared at the printed precision: two entries that both
                # read 0.822 must both be bold, or the table claims a
                # difference it does not show.
                elif fam != "ours (ablation)" and round(v, 3) == round(best[t], 3):
                    cells.append(f"\\textbf{{{v:.3f}}}")
                else:
                    cells.append(f"{v:.3f}")
            label = m.replace("[", "(").replace("]", ")")
            lines.append(f"\\quad {label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out.with_name(out.name + ".tex").write_text("\n".join(lines))
    print(f"\nWrote {out.with_suffix('.csv')}, {out.name}_auroc.csv, {out.name}.tex")


if __name__ == "__main__":
    main()
