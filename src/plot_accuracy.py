#!/usr/bin/env python3
"""Accuracy tables and figures across several datasets.

    python -m src.plot_accuracy \
      --dataset "PreciseWikiQA|results/v3_comparison_auroc.csv|results/v3_detectors_{model}.csv|$R/hallulens/run1/{model}/test" \
      --dataset "PopQA|results/popqa_v3_norefusal_comparison_auroc.csv|results/popqa_v3_norefusal_{model}.csv|$R/popqa/run1/{model}/test.official_norefusal" \
      --dataset "TriviaQA|results/triviaqa_v3_norefusal_comparison_auroc.csv|results/triviaqa_v3_norefusal_{model}.csv|$R/triviaqa/run1/{model}/test.official_norefusal" \
      --out figs/accuracy

Each --dataset is  name | comparison CSV | per-model detector CSV | test split
(the last two with a {model} placeholder; the test split is used only to
compute the confidence intervals from the labels).

Produces
  table_main.tex        methods x (dataset, model), grouped by family
  table_ablation.tex    fixed-group ensembles x (dataset, model)
  fig_accuracy_main     one panel per dataset: ours, the published detectors,
                        and two uncertainty scores, with 95% CIs
  fig_accuracy_ablation one row per dataset: (a) selection vs all,
                        (b) pooling, (c) site

Conventions: the single-detector reference is chosen on development data;
`perplexity` is dropped (monotone in mean log-prob, identical AUROC); answer
length is kept only as a marked reference; bold marks the best entry per column
among the methods, not the ablations; uncertainty scores are reported in their
defined direction, never flipped on the test set.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- paper style: method name and font scale, shared by all figure scripts
import os as _os
METHOD = _os.environ.get("METHOD_NAME", "FLEET")
FS = float(_os.environ.get("FIG_FONT_SCALE", "1.35"))
plt.rcParams.update({
    "font.size": 10 * FS, "axes.titlesize": 10.5 * FS, "axes.labelsize": 10 * FS,
    "xtick.labelsize": 9 * FS, "ytick.labelsize": 9 * FS, "legend.fontsize": 8.5 * FS,
    "legend.title_fontsize": 8.5 * FS, "figure.titlesize": 11 * FS,
})


def display_name(m: str) -> str:
    """How a method row is labelled in figures and tables."""
    return {"ours (stack)": METHOD, "ours (mean)": f"{METHOD} (mean)",
            "ours (vote)": f"{METHOD} (vote)",
            "ours (single probe)": "single probe"}.get(m, m)
import numpy as np
import pandas as pd

MODELS = ["llama31_8b", "qwen25_7b", "mistral_7b"]
PRETTY = {"llama31_8b": "Llama-3.1-8B", "qwen25_7b": "Qwen2.5-7B",
          "mistral_7b": "Mistral-7B"}
SHORT = {"llama31_8b": "Llama", "qwen25_7b": "Qwen", "mistral_7b": "Mistral"}
MODEL_COLOR = {"llama31_8b": "#4c72b0", "qwen25_7b": "#dd8452",
               "mistral_7b": "#55a868"}
DROP = {"perplexity"}
REFERENCE = {"answer length"}
FAMILIES = ["uncertainty", "internal", "ours"]
FAMILY_TITLE = {"uncertainty": "Uncertainty-based",
                "internal": "Internal-state detectors", "ours": "Ours"}
FIG_METHODS = ["ours (stack)", "MHAD", "SAPLMA", "MIND", "max entropy", "P(True)"]


@dataclass
class Dataset:
    name: str
    wide: pd.DataFrame                 # method x model AUROC, with family
    ablation: dict[str, pd.DataFrame]  # model -> ablation rows
    ci: dict[str, float]               # model -> 95% half-width


def load_dataset(spec: str, fallback_nmin: dict | None = None) -> Dataset:
    name, comp, det, labels = (spec.split("|") + ["", "", ""])[:4]
    wide = pd.read_csv(comp, index_col=0)
    wide = wide[~wide.index.isin(DROP)]
    wide = wide.rename(index=lambda i: i.replace("ours [PCA-128] ", "ours "))
    # Rows of other configurations (e.g. without PCA) are not methods; they
    # belong in the per-dataset table, not in this comparison.
    wide = wide[wide["family"].isin(FAMILIES)]
    abl = {}
    for m in MODELS:
        p = Path(det.format(model=m)) if det else None
        if p and p.exists():
            d = pd.read_csv(p)
            abl[m] = d[d["detector"] == "ablation"].reset_index(drop=True)
    ci = {}
    for m in MODELS:
        n_min = None
        if labels:
            p = Path(labels.format(model=m)) / "evaluation_results.csv"
            if p.exists():
                y = pd.read_csv(p)["detector_label"].dropna().astype(int)
                n_min = int(min(y.sum(), len(y) - y.sum()))
        if n_min is None and fallback_nmin:
            n_min = fallback_nmin.get((name, m))
        if n_min:
            ci[m] = 1.96 * np.sqrt(0.25 / n_min)
    return Dataset(name, wide, abl, ci)


# ------------------------------------------------------------------ tables
def table_main(dss: list[Dataset], out: Path) -> None:
    cols = [(d.name, m) for d in dss for m in MODELS if m in d.wide.columns]
    merged = pd.concat({d.name: d.wide[[m for m in MODELS if m in d.wide.columns]]
                        for d in dss}, axis=1)
    fam = pd.concat([d.wide["family"] for d in dss]).groupby(level=0).first()
    claim = merged[~merged.index.isin(REFERENCE)]
    best = claim.max().round(3)

    n = len(cols)
    head1 = " & ".join(f"\\multicolumn{{3}}{{c}}{{{d.name}}}" for d in dss)
    rules = " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(dss)))
    head2 = " & ".join(SHORT[m] for _, m in cols)
    lines = ["\\begin{tabular}{l" + "c" * n + "}", "\\toprule",
             f"& {head1} \\\\", rules, f"Method & {head2} \\\\"]
    for f in FAMILIES:
        rows = [i for i in merged.index if fam.get(i) == f]
        if not rows:
            continue
        # Uncertainty and internal by mean over every column; ours in the order
        # a reader builds it up.
        if f == "ours":
            rank = {"single probe": 0, "mean": 1, "vote": 2, "stack": 3}
            rows.sort(key=lambda r: next((v for k, v in rank.items() if f"({k})" in r), 9))
        else:
            rows.sort(key=lambda r: -np.nanmean(merged.loc[r].to_numpy(dtype=float)))
        lines += ["\\midrule",
                  f"\\multicolumn{{{n + 1}}}{{l}}{{\\textit{{{FAMILY_TITLE[f]}}}}} \\\\"]
        for r in rows:
            cells = []
            for c in cols:
                v = merged.loc[r, c]
                if v != v:
                    cells.append("--")
                elif r not in REFERENCE and round(v, 3) == best[c]:
                    cells.append(f"\\textbf{{{v:.3f}}}")
                else:
                    cells.append(f"{v:.3f}")
            label = display_name(r) + ("$^\\dagger$" if r in REFERENCE else "")
            lines.append(f"\\quad {label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out.write_text("\n".join(lines))
    merged.to_csv(out.with_suffix(".csv"))


def table_ablation(dss: list[Dataset], out: Path) -> None:
    rows = []
    for d in dss:
        for m, a in d.ablation.items():
            for _, r in a.iterrows():
                if r["combiner"] == "oracle_single":
                    continue
                g, _, c = str(r["combiner"]).partition(" | ")
                rows.append({"group": g, "combiner": c or "--",
                             "dataset": d.name, "model": m, "auroc": r["auroc"]})
    if not rows:
        return
    t = pd.DataFrame(rows).pivot_table(index=["group", "combiner"],
                                       columns=["dataset", "model"],
                                       values="auroc", aggfunc="first")
    order_ds = [d.name for d in dss]
    t = t[[(dn, m) for dn in order_ds for m in MODELS if (dn, m) in t.columns]]
    groups = t.index.get_level_values(0).unique()
    order = (["all"] + sorted(g for g in groups if g.startswith("pooling"))
             + sorted(g for g in groups if g.startswith("site")) + ["single"])
    # Combiners in the same order as the main table: average, vote, stack.
    comb_rank = {"single": -2, "selected": -1, "mean": 0, "vote": 1, "stack": 2}
    t = t.reindex([i for g in order
                   for i in sorted((j for j in t.index if j[0] == g),
                                   key=lambda j: comb_rank.get(j[1], 9))])

    present = [dn for dn in order_ds if any(c[0] == dn for c in t.columns)]
    n = t.shape[1]
    head1 = " & ".join(
        f"\\multicolumn{{{sum(c[0] == dn for c in t.columns)}}}{{c}}{{{dn}}}"
        for dn in present)
    head2 = " & ".join(SHORT[m] for _, m in t.columns)
    lines = ["\\begin{tabular}{ll" + "c" * n + "}", "\\toprule",
             f"& & {head1} \\\\", f"Detectors & Combiner & {head2} \\\\", "\\midrule"]
    prev = None
    for (g, c), row in t.iterrows():
        if prev is not None and g.split("=")[0] != prev.split("=")[0]:
            lines.append("\\midrule")
        cells = ["--" if v != v else f"{v:.3f}" for v in row.to_numpy()]
        lines.append(f"{g if g != prev else ''} & {c} & " + " & ".join(cells) + " \\\\")
        prev = g
    lines += ["\\bottomrule", "\\end{tabular}"]
    out.write_text("\n".join(lines))
    t.to_csv(out.with_suffix(".csv"))


# ------------------------------------------------------------------ figures
def panel_main(ax, d: Dataset, xlim) -> None:
    show = [m for m in FIG_METHODS if m in d.wide.index]
    models = [m for m in MODELS if m in d.wide.columns]
    y = np.arange(len(show))[::-1]
    h = 0.8 / len(models)
    for i, m in enumerate(models):
        ax.barh(y - (i - (len(models) - 1) / 2) * h, d.wide.loc[show, m].to_numpy(),
                height=h, color=MODEL_COLOR[m], label=PRETTY[m],
                xerr=d.ci.get(m), error_kw={"elinewidth": 0.7, "capsize": 1.5,
                                            "ecolor": "#555"})
    for k, name in enumerate(show):
        if name.startswith("ours"):
            ax.axhspan(y[k] - 0.45, y[k] + 0.45, color="#4c72b0", alpha=0.07, lw=0)
    ax.set_yticks(y)
    ax.set_yticklabels([display_name(m) for m in show])
    ax.set_xlim(*xlim)
    ax.set_xlabel("AUROC")
    ax.set_title(d.name)
    ax.grid(axis="x", alpha=0.3)


def fig_main(dss: list[Dataset], out: Path, dpi: int) -> None:
    vals = np.concatenate([d.wide.loc[[m for m in FIG_METHODS if m in d.wide.index],
                                      [c for c in MODELS if c in d.wide.columns]]
                           .to_numpy(dtype=float).ravel() for d in dss])
    ci = max((v for d in dss for v in d.ci.values()), default=0)
    xlim = (max(0.4, np.nanmin(vals) - 0.04), np.nanmax(vals) + ci + 0.01)
    fig, axes = plt.subplots(1, len(dss), figsize=(5.2 * len(dss), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, dss):
        panel_main(ax, d, xlim)
    # One legend for the figure, above the panels, so it never sits on bars.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels),
               fontsize=9 * FS, frameon=False, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("Hallucination detection accuracy (error bars: 95% CI)", fontsize=12 * FS)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=dpi)
    plt.close(fig)


def bars(ax, labels, series, title, hatch=None):
    models = list(series)
    x = np.arange(len(labels))
    w = 0.8 / max(1, len(models))
    for i, m in enumerate(models):
        b = ax.bar(x + (i - (len(models) - 1) / 2) * w, series[m], width=w,
                   color=MODEL_COLOR[m], label=PRETTY[m])
        if hatch:
            for j, bar in enumerate(b):
                if hatch[j]:
                    bar.set_hatch("///")
                    bar.set_facecolor("white")
                    bar.set_edgecolor(MODEL_COLOR[m])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8 * FS)
    ax.set_title(title, fontsize=10 * FS)
    ax.grid(axis="y", alpha=0.3)


def fig_ablation(dss: list[Dataset], out: Path, dpi: int) -> None:
    dss = [d for d in dss if d.ablation]
    if not dss:
        return
    # No error bars: these panels compare configurations on the same test
    # rows, where a difference is far less uncertain than either value.
    fig, axes = plt.subplots(len(dss), 3, figsize=(16, 3.6 * len(dss)),
                             gridspec_kw={"width_ratios": [1.5, 0.8, 1.2]},
                             squeeze=False)
    allv = []
    for row, d in enumerate(dss):
        models = [m for m in MODELS if m in d.ablation]

        def get(m, key):
            a = d.ablation[m]
            r = a[a["combiner"] == key]
            return float(r["auroc"].iloc[0]) if len(r) else np.nan

        s_a = {m: [d.wide.loc["ours (mean)", m], get(m, "all | mean"),
                   get(m, "all | stack"), get(m, "single"), get(m, "oracle_single")]
               for m in models}
        s_b = {m: [get(m, "pooling=mean | stack"), get(m, "pooling=last | stack")]
               for m in models}
        sites = ["hs", "attn_block", "ffn", "attn_head"]
        # Per site: the selected ensemble when the bundle has it (bar) and the
        # site's best single detector (dot); fall back to stacking otherwise.
        has_sel = any(get(m, f"site={s} | selected") == get(m, f"site={s} | selected")
                      for m in models for s in sites)
        ens_key = "selected" if has_sel else "stack"
        s_c = {m: [get(m, f"site={s} | {ens_key}") for s in sites] for m in models}
        s_c_single = {m: [get(m, f"site={s} | single") for s in sites] for m in models}
        for s in (s_a, s_b, s_c):
            allv += [v for vs in s.values() for v in vs]
        bars(axes[row, 0], ["ours\n(selected)", "all\n(mean)", "all\n(stack)",
                            "single\n(valid)", "single\n(test)"], s_a,
             f"{d.name}: (a) selection vs all", hatch=[0, 0, 0, 0, 1])
        bars(axes[row, 1], ["mean", "last"], s_b, f"{d.name}: (b) pooling")
        bars(axes[row, 2], sites, s_c,
             f"{d.name}: (c) site (bar: {'selected ensemble' if ens_key == 'selected' else 'stack'}, dot: best single)")
        w_ = 0.8 / max(1, len(models))
        for i_, m in enumerate(models):
            xs = np.arange(len(sites)) + (i_ - (len(models) - 1) / 2) * w_
            ys = np.asarray(s_c_single[m], float)
            ok = ys == ys
            if ok.any():
                axes[row, 2].scatter(xs[ok], ys[ok], s=18, color="black", zorder=5,
                                     label="best single" if (row == 0 and i_ == 0) else None)
                allv.extend(ys[ok].tolist())
        axes[row, 0].set_ylabel("AUROC")
    lo = np.floor((np.nanmin(allv) - 0.01) * 50) / 50
    hi = np.ceil((np.nanmax(allv) + 0.005) * 50) / 50
    for ax in axes.ravel():
        ax.set_ylim(lo, hi)
    axes[0, 0].legend(fontsize=8 * FS, loc="upper right")
    fig.text(0.01, 0.005, "hatched: chosen on the test set, an upper bound; "
             "(b) and (c) combine all detectors of the group by stacking",
             fontsize=8 * FS, color="gray")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=dpi)
    plt.close(fig)


def summary(dss: list[Dataset]) -> None:
    print("\nours (mean) minus each method, per dataset and model")
    for ref in ("MHAD", "SAPLMA", "MIND", "ours (single probe)"):
        diffs = []
        for d in dss:
            for m in MODELS:
                if ref in d.wide.index and m in d.wide.columns:
                    diffs.append(d.wide.loc["ours (mean)", m] - d.wide.loc[ref, m])
        if diffs:
            diffs = np.array(diffs)
            print(f"  vs {ref:<20} " + " ".join(f"{x:+.3f}" for x in diffs)
                  + f"   ({int((diffs >= 0).sum())}/{len(diffs)} >= 0)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", required=True,
                    help="name|comparison.csv|detectors_{model}.csv|test_split_{model}")
    ap.add_argument("--out", default="figs/accuracy")
    ap.add_argument("--dpi", type=int, default=220)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    dss = [load_dataset(s) for s in a.dataset]
    table_main(dss, out / "table_main.tex")
    table_ablation(dss, out / "table_ablation.tex")
    fig_main(dss, out / "fig_accuracy_main", a.dpi)
    fig_ablation(dss, out / "fig_accuracy_ablation", a.dpi)
    summary(dss)
    for d in dss:
        print(f"{d.name}: CI " + ", ".join(f"{SHORT[m]} ±{v:.3f}" for m, v in d.ci.items()))
    print(f"wrote tables and figures to {out}/")


if __name__ == "__main__":
    main()
