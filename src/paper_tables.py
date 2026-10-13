#!/usr/bin/env python3
"""Tables and a figure for the paper's analysis section.

  ensemble     single vs ensemble, with and without selection, by combiner
               python -m src.paper_tables ensemble \
                 --dataset "PreciseWikiQA|results/v3_detectors_{model}.csv" \
                 --dataset "PopQA|results/popqa_v3_norefusal_{model}.csv" \
                 --dataset "TriviaQA|results/triviaqa_v3_norefusal_{model}.csv" \
                 --main "PreciseWikiQA,qwen25_7b" --out figs/analysis

  composition  which representations the selected ensemble uses, per condition
               python -m src.paper_tables composition \
                 --dataset "PreciseWikiQA|$R/hallulens/run1/{model}/detectors/ensemble_v3.pt" \
                 --dataset "PopQA|$R/popqa/run1/{model}/detectors/ensemble_v3_norefusal.pt" \
                 --dataset "TriviaQA|$R/triviaqa/run1/{model}/detectors/ensemble_v3_norefusal.pt" \
                 --out figs/analysis

  pca          with vs without PCA, per combiner
               python -m src.paper_tables pca \
                 --dataset "PreciseWikiQA|results/v3_detectors_{model}.csv|results/v3nopca_detectors_{model}.csv" \
                 ... --out figs/analysis

The detector CSVs are score_offline outputs holding the main bundle (label
"main": single / mean / vote / stack over the selected subset) and the
ablation bundle (label "ablation": all | mean / vote / stack, oracle_single).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- paper style: method name and font scale, shared by all figure scripts
#   METHOD_NAME=FLEET  FIG_FONT_SCALE=1.35  python -m src.<script> ...
import os as _os
METHOD = _os.environ.get("METHOD_NAME", "FLEET")
FS = float(_os.environ.get("FIG_FONT_SCALE", "1.35"))
plt.rcParams.update({
    "font.size": 10 * FS, "axes.titlesize": 10.5 * FS, "axes.labelsize": 10 * FS,
    "xtick.labelsize": 9 * FS, "ytick.labelsize": 9 * FS, "legend.fontsize": 8.5 * FS,
    "legend.title_fontsize": 8.5 * FS, "figure.titlesize": 11 * FS,
})
import numpy as np
import pandas as pd

MODELS = ["llama31_8b", "qwen25_7b", "mistral_7b"]
SHORT = {"llama31_8b": "Llama", "qwen25_7b": "Qwen", "mistral_7b": "Mistral"}
PRETTY = {"llama31_8b": "Llama-3.1-8B", "qwen25_7b": "Qwen2.5-7B", "mistral_7b": "Mistral-7B"}
N_LAYERS = {"llama31_8b": 32, "qwen25_7b": 28, "mistral_7b": 32}
SITES = ["hs", "attn_block", "ffn", "attn_head"]
SITE_NICE = {"hs": "layer output", "attn_block": "attention block",
             "ffn": "FFN", "attn_head": "attention head"}
SITE_COLOR = {"hs": "#4C72B0", "attn_block": "#DD8452", "ffn": "#55A868", "attn_head": "#8172B3"}

# (group, label, detector, combiner); the upper bound is reported, not ranked
ENSEMBLE_ROWS = [
    ("Single detector", "best on valid", "main", "single"),
    ("Single detector", "best on test (upper bound)", "ablation", "oracle_single"),
    ("All detectors (no selection)", "mean", "ablation", "all | mean"),
    ("All detectors (no selection)", "vote", "ablation", "all | vote"),
    ("All detectors (no selection)", "stack", "ablation", "all | stack"),
    (f"Selected detectors ({METHOD})", "mean", "main", "mean"),
    (f"Selected detectors ({METHOD})", "vote", "main", "vote"),
    (f"Selected detectors ({METHOD})", "stack", "main", "stack"),
]
UPPER = "best on test (upper bound)"


def parse(specs: list[str]) -> list[list[str]]:
    return [s.split("|") for s in specs]


_WARNED: set[str] = set()


def read_csv(pattern: str, model: str, need_main: bool = True) -> pd.DataFrame | None:
    """Read one score_offline CSV; say so when it is missing instead of
    silently filling the table with dashes."""
    p = Path(pattern.format(model=model))
    if not p.exists():
        if str(p) not in _WARNED:
            print(f"  [missing] {p}")
            _WARNED.add(str(p))
        return None
    df = pd.read_csv(p)
    if need_main and "main" not in set(df.get("detector", [])):
        print(f"  [no 'main' rows] {p}  (score it with --label main)")
    return df


def lookup(df: pd.DataFrame | None, det: str, comb: str, col: str = "auroc") -> float:
    if df is None:
        return np.nan
    r = df[(df["detector"] == det) & (df["combiner"] == comb)]
    return float(r[col].iloc[0]) if len(r) else np.nan



# ---- figures for the main text are drawn at the size they are printed at
#   (ACL: one column 3.35 in, full text width 6.9 in), so \includegraphics with
#   width=\linewidth does not shrink them and the text keeps its point size.
from contextlib import contextmanager
COLUMN_W, TEXT_W = 3.35, 6.9
TRUE_FS = float(_os.environ.get("FIG_TRUE_SCALE", "0.85"))   # 10 pt x this


@contextmanager
def true_size(fs: float | None = None):
    """Draw with absolute font sizes: base 10 pt scaled by `fs`."""
    global FS
    fs = TRUE_FS if fs is None else fs
    saved = FS
    FS = fs
    rc = {"font.size": 10 * fs, "axes.titlesize": 10 * fs, "axes.labelsize": 10 * fs,
          "xtick.labelsize": 9 * fs, "ytick.labelsize": 9 * fs,
          "legend.fontsize": 8.5 * fs, "legend.title_fontsize": 8.5 * fs,
          "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
          "grid.linewidth": 0.4, "lines.linewidth": 1.0}
    try:
        with plt.rc_context(rc):
            yield
    finally:
        FS = saved

# ============================================================== ensemble
GROUPS = ["Single detector", "All detectors (no selection)", f"Selected detectors ({METHOD})"]
COMBS = [("mean", "#9DB4D6"), ("vote", "#C9C9C9"), ("stack", "#4C72B0")]


def ensemble_panel(ax, cells, name, model, legend=True, upper_label=True,
                   compact=False) -> bool:
    """Single, all-detector ensembles and selected ensembles for one condition.

    The y range is set per panel: AUROC levels differ by dataset by more than
    the differences the panel is about, so a shared range would flatten them.
    Returns False when the condition has no data.
    """
    single = cells.get(("Single detector", "best on valid", name, model, "auroc"), np.nan)
    upper = cells.get(("Single detector", UPPER, name, model, "auroc"), np.nan)
    vals = [v for k, v in cells.items() if k[2] == name and k[3] == model
            and k[4] == "auroc" and v == v]
    if not vals:
        return False
    x = np.arange(len(GROUPS))
    w = 0.26
    ax.bar(x[0], single, width=w * 1.2, color="#8C8C8C", label="single (valid-selected)")
    if upper == upper:
        ax.hlines(upper, x[0] - 0.4, x[2] + 0.4, colors="gray", linestyles=":", lw=1)
        if upper_label:
            ax.text(x[2] + 0.42, upper, "single, test-selected\n(upper bound)",
                    fontsize=7 * FS, color="gray", va="center")
    for jj, (comb, col) in enumerate(COMBS):
        for gi, g in enumerate(GROUPS[1:], start=1):
            v = cells.get((g, comb, name, model, "auroc"), np.nan)
            if v == v:
                ax.bar(x[gi] + (jj - 1) * w, v, width=w, color=col,
                       label=comb if gi == 2 else None)
    ax.set_ylim(np.floor((min(vals) - 0.02) * 50) / 50, np.ceil((max(vals) + 0.01) * 50) / 50)
    ax.set_xticks(x)
    if compact:
        ax.set_xticklabels(["single", "all", "selected"], fontsize=8 * FS)
        ax.tick_params(axis="y", labelsize=12)
    else:
        ax.set_xticklabels(["single", "all detectors\n(no selection)", f"selected\n({METHOD})"])
        ax.set_ylabel("AUROC")
    if legend:
        ax.legend(fontsize=7 * FS, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    return True


def cmd_ensemble(a) -> None:
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cells = {}
    for name, pat in parse(a.dataset):
        for m in MODELS:
            df = read_csv(pat, m)
            for g, lab, det, comb in ENSEMBLE_ROWS:
                for col in ("auroc", "auprc"):
                    cells[(g, lab, name, m, col)] = lookup(df, det, comb, col)
    names = [s[0] for s in parse(a.dataset)]

    # ---- main text: one dataset, one model
    mname, mmodel = [x.strip() for x in a.main.split(",")]
    au = [cells[(g, l, mname, mmodel, "auroc")] for g, l, _, _ in ENSEMBLE_ROWS]
    pr = [cells[(g, l, mname, mmodel, "auprc")] for g, l, _, _ in ENSEMBLE_ROWS]
    ranked = [v for (g, l, *_), v in zip(ENSEMBLE_ROWS, au) if l != UPPER and v == v]
    best = round(max(ranked), 3) if ranked else None
    base = cells[("Single detector", "best on valid", mname, mmodel, "auroc")]
    lines = ["\\begin{tabular}{llccc}", "\\toprule",
             "Detectors & Combiner & AUROC & AUPRC & $\\Delta$ vs single \\\\", "\\midrule"]
    prev = None
    for (g, lab, *_), v, p in zip(ENSEMBLE_ROWS, au, pr):
        if prev is not None and g != prev:
            lines.append("\\midrule")
        fmt = lambda x: "--" if x != x else f"{x:.3f}"
        av = fmt(v)
        if lab != UPPER and v == v and best is not None and round(v, 3) == best:
            av = f"\\textbf{{{av}}}"
        if lab == UPPER:
            av, lab_s = f"\\textcolor{{gray}}{{{av}}}", f"\\textcolor{{gray}}{{{lab}}}"
        else:
            lab_s = lab
        d = "--" if (lab == UPPER or v != v or base != base or lab == "best on valid") \
            else f"{v - base:+.3f}"
        lines.append(f"{g if g != prev else ''} & {lab_s} & {av} & {fmt(p)} & {d} \\\\")
        prev = g
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_ensemble_main.tex").write_text("\n".join(lines))

    # ---- appendix: every dataset and model
    cols = [(n, m) for n in names for m in MODELS]
    head1 = " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for n in names)
    head2 = " & ".join(SHORT[m] for _, m in cols)
    lines = ["\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
             f"& & {head1} \\\\",
             " ".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(names))),
             f"Detectors & Combiner & {head2} \\\\", "\\midrule"]
    colbest = {}
    for c in cols:
        vs = [cells[(g, l, c[0], c[1], "auroc")] for g, l, *_ in ENSEMBLE_ROWS if l != UPPER]
        vs = [v for v in vs if v == v]
        colbest[c] = round(max(vs), 3) if vs else None
    prev = None
    for g, lab, *_ in ENSEMBLE_ROWS:
        if prev is not None and g != prev:
            lines.append("\\midrule")
        row = []
        for c in cols:
            v = cells[(g, lab, c[0], c[1], "auroc")]
            s = "--" if v != v else f"{v:.3f}"
            if lab == UPPER and v == v:
                s = f"\\textcolor{{gray}}{{{s}}}"
            elif v == v and colbest[c] is not None and round(v, 3) == colbest[c]:
                s = f"\\textbf{{{s}}}"
            row.append(s)
        lab_s = f"\\textcolor{{gray}}{{{lab}}}" if lab == UPPER else lab
        lines.append(f"{g if g != prev else ''} & {lab_s} & " + " & ".join(row) + " \\\\")
        prev = g
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_ensemble_appendix.tex").write_text("\n".join(lines))

    # ---- figure for the main condition, and the 3 x 3 grid for the appendix
    with true_size():
        fig, ax = plt.subplots(figsize=(COLUMN_W, 2.0))
        ensemble_panel(ax, cells, mname, mmodel, legend=False, upper_label=False)
        ax.set_xticklabels(["single", "all\n(no selection)", f"selected\n({METHOD})"])
        # Values on the bars, vertical so that they fit the narrow bars at one
        # column width; the axis is extended upward to make room for them.
        tops = []
        for bar in ax.patches:
            h_ = bar.get_height()
            if h_ != h_:
                continue
            tops.append(h_)
            ax.annotate(f"{h_:.3f}", (bar.get_x() + bar.get_width() / 2, h_),
                        xytext=(0, 2), textcoords="offset points", rotation=0,
                        ha="center", va="bottom", fontsize=7 * FS, zorder=4,
                        bbox=dict(facecolor="none", edgecolor="none", pad=0.4, alpha=0.9))
        lo_, hi_ = ax.get_ylim()
        ax.set_ylim(lo_, max(hi_, max(tops) + 0.30 * (max(tops) - lo_)))
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in
                   ("#8C8C8C", "#9DB4D6", "#C9C9C9", "#4C72B0")]
        handles.append(plt.Line2D([0], [0], color="gray", ls=":", lw=1))
        upper_v = cells.get(("Single detector", UPPER, mname, mmodel, "auroc"), np.nan)
        upper_lab = ("single (test, upper bound)" if upper_v != upper_v
                     else f"single (test, upper bound): {upper_v:.3f}")
        fig.legend(handles, ["single (valid)", "mean", "vote", "stack", upper_lab],
                   loc="lower center", bbox_to_anchor=(0.55, 1.0), ncol=3,
                   frameon=False, columnspacing=0.9, handlelength=1.4,
                   handletextpad=0.4)
        fig.tight_layout(pad=0.2)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"fig_ensemble_main.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(len(names), len(MODELS), figsize=(4.2 * len(MODELS), 2.9 * len(names)),
                             squeeze=False)
    for i, n in enumerate(names):
        for j, m in enumerate(MODELS):
            ax = axes[i, j]
            if not ensemble_panel(ax, cells, n, m, legend=False, upper_label=False,
                                  compact=True):
                ax.set_axis_off()
                continue
            if i == 0:
                ax.set_title(PRETTY[m], fontsize=11 * FS)
            if j == 0:
                ax.set_ylabel(f"{n}\nAUROC", fontsize=10 * FS)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in
               ("#8C8C8C", "#9DB4D6", "#C9C9C9", "#4C72B0")]
    handles.append(plt.Line2D([0], [0], color="gray", ls=":", lw=1))
    fig.legend(handles, ["single (valid-selected)", "mean", "vote", "stack",
                         "single, test-selected (upper bound)"],
               loc="upper center", ncol=5, fontsize=9 * FS, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_ensemble_appendix.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- console summary: the three claims, across all nine conditions
    print(f"main: {mname} / {PRETTY[mmodel]}   appendix: {len(cols)} conditions\n")
    def diffs(a_, b_):
        return [cells[(*a_, n, m, "auroc")] - cells[(*b_, n, m, "auroc")] for n, m in cols]
    sel = f"Selected detectors ({METHOD})"; allg = "All detectors (no selection)"
    for title, d in (
        ("ensemble (selected, stack) - single (valid)", diffs((sel, "stack"), ("Single detector", "best on valid"))),
        ("selected stack - all stack", diffs((sel, "stack"), (allg, "stack"))),
        ("selected mean  - all mean ", diffs((sel, "mean"), (allg, "mean"))),
        ("selected: stack - mean   ", diffs((sel, "stack"), (sel, "mean"))),
        ("selected: stack - vote   ", diffs((sel, "stack"), (sel, "vote"))),
        ("all:      stack - mean   ", diffs((allg, "stack"), (allg, "mean")))):
        d = np.array([v for v in d if v == v])
        if len(d):
            print(f"  {title}: {' '.join(f'{v:+.3f}' for v in d)}   "
                  f"({int((d > 0).sum())}/{len(d)} > 0, mean {d.mean():+.4f})")
    print(f"\nwrote {out}/table_ensemble_main.tex, table_ensemble_appendix.tex, "
          f"fig_ensemble_main.png, fig_ensemble_appendix.png")


# ============================================================ composition
def load_bundle(path: Path):
    try:
        from .streaming_detector import DetectorBundle
    except ImportError:
        from streaming_detector import DetectorBundle
    return DetectorBundle.load(path)


def cmd_composition(a) -> None:
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, pat in parse(a.dataset):
        for m in MODELS:
            p = Path(pat.format(model=m))
            if not p.exists():
                print(f"  missing {p}")
                continue
            b = load_bundle(p)
            stack = (getattr(b, "meta_variants", {}) or {}).get(a.combiner)
            w = (np.abs(np.asarray(stack.weight, float).reshape(-1))
                 if stack is not None and stack.weight is not None else np.ones(len(b.probes)))
            for i, pr in enumerate(b.probes):
                rows.append({"dataset": name, "model": m, "site": pr.site,
                             "pooling": getattr(pr, "pooling", "mean"),
                             "layer": int(pr.layers[0]),
                             "depth": int(pr.layers[0]) / max(1, N_LAYERS.get(m, 32) - 1),
                             "weight": float(w[i]) if i < len(w) else np.nan})
    if not rows:
        raise SystemExit("no bundles found")
    df = pd.DataFrame(rows)
    df.to_csv(out / "ensemble_composition.csv", index=False)

    with true_size():
        conds = [(n, m) for n in dict.fromkeys(df["dataset"]) for m in MODELS
                 if ((df["dataset"] == n) & (df["model"] == m)).any()]
        # Two-level row labels: the model on each row, the dataset once per
        # block of rows. A combined "dataset / model" label per row took a
        # third of the figure's width.
        labels = [SHORT[m] for n, m in conds]
        y = np.arange(len(conds))[::-1]
        fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 0.26 * len(conds) + 1.0), sharey=True,
                                 gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})

        # (a) how many detectors of each representation, split by pooling
        for yi, (n, m) in zip(y, conds):
            sub = df[(df.dataset == n) & (df.model == m)]
            left = 0
            for s in SITES:
                for pl, hatch in (("mean", None), ("last", "////")):
                    k = int(((sub.site == s) & (sub.pooling == pl)).sum())
                    if k:
                        axes[0].barh(yi, k, left=left, color=SITE_COLOR[s], hatch=hatch,
                                     edgecolor="white", linewidth=0.5)
                        left += k
            axes[0].text(left + 0.3, yi, str(len(sub)), va="center", fontsize=8 * FS)
        # Room to the right of the longest bar for its count, so the number
        # never runs past the panel edge into the next panel.
        longest = max(int(((df.dataset == n) & (df.model == m)).sum()) for n, m in conds)
        axes[0].set_xlim(0, longest * 1.22 + 1)
        pass  # x label left to the paper's caption
        axes[0].set_title("(a) Selected probes", fontsize=10 * FS)

        # (b) share of the stacking weight per representation
        for yi, (n, m) in zip(y, conds):
            sub = df[(df.dataset == n) & (df.model == m)]
            tot = sub.weight.sum()
            left = 0.0
            for s in SITES:
                v = sub[sub.site == s].weight.sum() / tot if tot > 0 else 0
                if v > 0:
                    axes[1].barh(yi, v, left=left, color=SITE_COLOR[s], edgecolor="white", linewidth=0.6)
                    if v > 0.12:          # only where the number fits
                        axes[1].text(left + v / 2, yi, f"{v:.0%}", ha="center", va="center",
                                     fontsize=7 * FS, color="white")
                    left += v
        axes[1].set_xlim(0, 1)
        pass  # x label left to the paper's caption
        axes[1].set_title(f"(b) Share of {a.combiner} weight", fontsize=10 * FS)

        # (c) where in depth, sized by weight
        rng = np.random.default_rng(0)
        for yi, (n, m) in zip(y, conds):
            sub = df[(df.dataset == n) & (df.model == m)]
            wmax = sub.weight.max() if sub.weight.max() > 0 else 1
            for _, r in sub.iterrows():
                axes[2].scatter(r.depth, yi + rng.uniform(-0.18, 0.18),
                                s=4 + 30 * r.weight / wmax, color=SITE_COLOR[r.site],
                                marker="o" if r.pooling == "mean" else "^",
                                alpha=0.75, edgecolors="none")
        axes[2].set_xlim(-0.03, 1.03)
        pass  # x label left to the paper's caption
        axes[2].set_title("(c) Layer depth", fontsize=10 * FS)

        for ax in axes:
            ax.grid(axis="x", alpha=0.3)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(labels)
        # dataset name, written vertically beside its rows, and a rule between
        # datasets across all three panels
        datasets_in_order = list(dict.fromkeys(n for n, _ in conds))
        for di, dn in enumerate(datasets_in_order):
            ys = [yy for yy, (n, _) in zip(y, conds) if n == dn]
            top, bot = max(ys) + 0.45, min(ys) - 0.45
            axes[0].annotate(                     # bracket, short of the rule
                "", xy=(-0.30, bot + 0.12), xytext=(-0.30, top - 0.12),
                xycoords=("axes fraction", "data"), textcoords=("axes fraction", "data"),
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.7),
                annotation_clip=False)
            axes[0].annotate(
                dn.replace("PreciseWikiQA", "PreciseWiki\nQA") if len(ys) < 3 else dn,
                xy=(-0.36, (top + bot) / 2), xycoords=("axes fraction", "data"),
                rotation=90, ha="center", va="center", fontsize=8.5 * FS,
                annotation_clip=False)
            if di > 0:
                for ax_ in axes:
                    ax_.axhline(top + 0.05, color="#999999", lw=0.6, zorder=0)
        handles = [plt.Rectangle((0, 0), 1, 1, color=SITE_COLOR[s]) for s in SITES]
        fig.legend(handles, [SITE_NICE[s] for s in SITES], loc="upper center",
                   ncol=4, fontsize=8 * FS, frameon=False, bbox_to_anchor=(0.5, 1.0))
        # Narrow gaps between the panels: they share the y axis, so only the
        # first needs room for labels, and the width goes to the plots instead.
        fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.25)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"fig_ensemble_composition.{ext}", dpi=220, bbox_inches="tight")
        plt.close(fig)

    summ = (df.groupby(["dataset", "model"])
              .agg(n=("site", "size"),
                   sites=("site", lambda s: ",".join(x for x in SITES if x in set(s))),
                   last=("pooling", lambda s: int((s == "last").sum())),
                   depth_min=("depth", "min"), depth_max=("depth", "max")))
    print(summ.to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"\nwrote {out}/fig_ensemble_composition.png and ensemble_composition.csv")


# =================================================================== pca
def cmd_pca(a) -> None:
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    specs = parse(a.dataset)
    names = [s[0] for s in specs]
    combs = [("single", "single (valid)"), ("mean", "mean"), ("vote", "vote"), ("stack", "stack")]
    cols = [(n, m) for n in names for m in MODELS]
    val = {}
    for name, with_pat, without_pat in specs:
        for m in MODELS:
            dw, dn = read_csv(with_pat, m), read_csv(without_pat, m)
            for c, _ in combs:
                val[(c, "with", name, m)] = lookup(dw, "main", c)
                val[(c, "without", name, m)] = lookup(dn, "main", c)

    head1 = " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for n in names)
    head2 = " & ".join(SHORT[m] for _, m in cols)
    lines = ["\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
             f"& & {head1} \\\\",
             " ".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(names))),
             f"Combiner & PCA & {head2} \\\\"]
    for c, cname in combs:
        lines.append("\\midrule")
        for k, lab in (("without", "--"), ("with", "128")):
            row = []
            for col in cols:
                v, o = val[(c, k, *col)], val[(c, "with" if k == "without" else "without", *col)]
                s = "--" if v != v else f"{v:.3f}"
                if v == v and o == o and round(v, 3) > round(o, 3):
                    s = f"\\textbf{{{s}}}"
                row.append(s)
            lines.append(f"{cname if k == 'without' else ''} & {lab} & " + " & ".join(row) + " \\\\")
        d = [val[(c, "with", *col)] - val[(c, "without", *col)] for col in cols]
        lines.append(f" & $\\Delta$ & " + " & ".join(
            "--" if v != v else f"{v:+.3f}" for v in d) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_pca.tex").write_text("\n".join(lines))

    print("PCA-128 minus no PCA (AUROC), per combiner:")
    for c, cname in combs:
        d = np.array([val[(c, "with", *col)] - val[(c, "without", *col)] for col in cols])
        ok = d[d == d]
        if len(ok):
            print(f"  {cname:<13} {' '.join('  -- ' if v != v else f'{v:+.3f}' for v in d)}   "
                  f"({int((ok > 0).sum())}/{len(ok)} improved, mean {ok.mean():+.4f})")
    print(f"\nwrote {out}/table_pca.tex")


# ================================================================= sites
SITE_ORDER = SITES + ["all"]
SITE_LABEL = {**SITE_NICE, "all": "all sites"}


def cmd_sites(a) -> None:
    """Per representation: its best single detector vs an ensemble of it.

    Reads the rows `site=<s> | single` and `site=<s> | <ensemble>` written by
    score_offline for a bundle extended with augment_ablation; `all | ...` is
    the same comparison over every representation, i.e. the main method.
    """
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    specs = parse(a.dataset)
    names = [s_[0] for s_ in specs]
    cols = [(n, m) for n in names for m in MODELS]
    val = {}
    for name, pat in specs:
        for m in MODELS:
            df = read_csv(pat, m, need_main=False)
            for st in SITE_ORDER:
                g = "all" if st == "all" else f"site={st}"
                val[(st, "single", name, m)] = lookup(df, "ablation", f"{g} | single")
                val[(st, "ens", name, m)] = lookup(df, "ablation", f"{g} | {a.ensemble}")
    if not any(v == v for v in val.values()):
        raise SystemExit("no per-representation rows found. Build and score the "
                         "*_sites.pt bundles first (scripts/run_sites.sh).")
    ens_nice = {"selected": "ensemble (selected)", "stack": "ensemble (all, stack)",
                "mean": "ensemble (all, mean)"}[a.ensemble]

    # ---- table: site x {single, ensemble, delta}, columns dataset x model
    head1 = " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for n in names)
    head2 = " & ".join(SHORT[m] for _, m in cols)
    lines = ["\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
             f"& & {head1} \\\\",
             " ".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(names))),
             f"Representation & & {head2} \\\\"]
    for st in SITE_ORDER:
        lines.append("\\midrule")
        for k, lab in (("single", "single"), ("ens", "ensemble")):
            row = []
            for c in cols:
                v, o = val[(st, k, *c)], val[(st, "ens" if k == "single" else "single", *c)]
                s_ = "--" if v != v else f"{v:.3f}"
                if v == v and o == o and round(v, 3) > round(o, 3):
                    s_ = f"\\textbf{{{s_}}}"
                row.append(s_)
            lines.append(f"{SITE_LABEL[st] if k == 'single' else ''} & {lab} & "
                         + " & ".join(row) + " \\\\")
        d = [val[(st, "ens", *c)] - val[(st, "single", *c)] for c in cols]
        lines.append(" & $\\Delta$ & " + " & ".join("--" if v != v else f"{v:+.3f}" for v in d)
                     + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_sites.tex").write_text("\n".join(lines))

    # ---- figure: one condition for the main text, 3 x 3 for the appendix
    def panel(ax, n, m, compact):
        x = np.arange(len(SITE_ORDER))
        w = 0.36
        sv = [val[(st, "single", n, m)] for st in SITE_ORDER]
        ev = [val[(st, "ens", n, m)] for st in SITE_ORDER]
        if not any(v == v for v in sv + ev):
            return False
        cols_ = [SITE_COLOR.get(st, "#333333") for st in SITE_ORDER]
        ax.bar(x - w / 2, sv, width=w, color=[c for c in cols_], alpha=0.35,
               edgecolor=cols_, linewidth=0.8, label="single")
        ax.bar(x + w / 2, ev, width=w, color=cols_, label=ens_nice)
        okv = [v for v in sv + ev if v == v]
        ax.set_ylim(np.floor((min(okv) - 0.02) * 50) / 50, np.ceil((max(okv) + 0.01) * 50) / 50)
        ax.set_xticks(x)
        lab = (["hs", "attn", "ffn", "head", "all"] if compact
               else [SITE_LABEL[st].replace(" ", "\n", 1) for st in SITE_ORDER])
        ax.set_xticklabels(lab, fontsize=8 * FS if compact else 9)
        ax.axvline(len(SITES) - 0.5, color="black", lw=0.6, alpha=0.4)
        ax.grid(axis="y", alpha=0.3)
        if compact:
            ax.tick_params(axis="y", labelsize=12)
        return True

    mname, mmodel = [x.strip() for x in a.main.split(",")]
    h = [plt.Rectangle((0, 0), 1, 1, color="#777777", alpha=0.35),
         plt.Rectangle((0, 0), 1, 1, color="#777777")]
    with true_size():
        fig, ax = plt.subplots(figsize=(COLUMN_W, 2.25))
        panel(ax, mname, mmodel, compact=True)
        ax.set_xticklabels(["hs", "attn\nblock", "ffn", "attn\nhead", "all"],
                           fontsize=9 * FS)
        ax.tick_params(axis="y", labelsize=9 * FS)
        ax.set_ylabel("AUROC")
        fig.legend(h, ["single (best)", ens_nice], loc="lower center",
                   bbox_to_anchor=(0.55, 1.0), ncol=2, frameon=False,
                   columnspacing=1.0, handlelength=1.4, handletextpad=0.4)
        fig.tight_layout(pad=0.2)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"fig_sites_main.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(len(names), len(MODELS),
                             figsize=(4.2 * len(MODELS), 2.9 * len(names)), squeeze=False)
    for i, n in enumerate(names):
        for j, m in enumerate(MODELS):
            if not panel(axes[i, j], n, m, compact=True):
                axes[i, j].set_axis_off(); continue
            if i == 0:
                axes[i, j].set_title(PRETTY[m], fontsize=11 * FS)
            if j == 0:
                axes[i, j].set_ylabel(f"{n}\nAUROC", fontsize=10 * FS)
    fig.legend(h, ["single (best in the representation)", ens_nice], loc="upper center",
               ncol=2, fontsize=9 * FS, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_sites_appendix.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"ensemble minus single, per representation ({ens_nice}):")
    for st in SITE_ORDER:
        d = np.array([val[(st, "ens", *c)] - val[(st, "single", *c)] for c in cols])
        ok = d[d == d]
        if len(ok):
            print(f"  {SITE_LABEL[st]:<16} {' '.join('  -- ' if v != v else f'{v:+.3f}' for v in d)}"
                  f"   ({int((ok > 0).sum())}/{len(ok)} > 0, mean {ok.mean():+.4f})")
    print(f"\nwrote {out}/table_sites.tex, fig_sites_main.png, fig_sites_appendix.png")


# ================================================================= cross
def cmd_cross(a) -> None:
    """The analyses again, on transfer: detectors trained on one dataset and
    tested on another, averaged over the six off-diagonal (train, test) pairs.

    Inputs are cross_eval outputs: cross_long.csv (ours main variants) and
    cross_ablation_long.csv (ablation and per-representation groups) under
    --cross, and cross_long.csv for the no-PCA detectors under --cross-nopca.
    """
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cdir = Path(a.cross)
    main_ = pd.read_csv(cdir / "cross_long.csv") if (cdir / "cross_long.csv").exists() else None
    abl = (pd.read_csv(cdir / "cross_ablation_long.csv")
           if (cdir / "cross_ablation_long.csv").exists() else None)
    nop = (pd.read_csv(Path(a.cross_nopca) / "cross_long.csv")
           if a.cross_nopca and (Path(a.cross_nopca) / "cross_long.csv").exists() else None)
    for name, df in (("cross_long.csv", main_), ("cross_ablation_long.csv", abl),
                     ("no-PCA cross_long.csv", nop)):
        if df is None:
            print(f"  [missing] {name}")

    def transfer(df, col, key):
        """Per model: mean AUROC over off-diagonal cells, and the cells."""
        if df is None:
            return {}
        d = df[(df[col] == key) & (~df["in_domain"].astype(bool))]
        return {m: g.set_index(["train", "test"])["auroc"] for m, g in d.groupby("model")}

    models = [m for m in MODELS]

    def row_vals(cells):
        return [cells[m].mean() if m in cells else np.nan for m in models]

    def tex(rows, path, title_cols="Transfer AUROC (mean over train $\\neq$ test)"):
        lines = ["\\begin{tabular}{ll" + "c" * len(models) + "}", "\\toprule",
                 f"& & \\multicolumn{{{len(models)}}}{{c}}{{{title_cols}}} \\\\",
                 f"\\cmidrule(lr){{3-{2 + len(models)}}}",
                 "& & " + " & ".join(SHORT[m] for m in models) + " \\\\"]
        prev = None
        for g, lab, vals in rows:
            if g != prev:
                lines.append("\\midrule")
            cells = ["--" if v != v else (f"{v:+.3f}" if lab == "$\\Delta$" else f"{v:.3f}")
                     for v in vals]
            lines.append(f"{g if g != prev else ''} & {lab} & " + " & ".join(cells) + " \\\\")
            prev = g
        lines += ["\\bottomrule", "\\end{tabular}"]
        path.write_text("\n".join(lines))

    def wins(x, y):
        """Cells where x beats y, over all models and off-diagonal pairs."""
        n = k = 0
        for m in models:
            if m in x and m in y:
                j = x[m].index.intersection(y[m].index)
                k += int((x[m].loc[j] > y[m].loc[j]).sum()); n += len(j)
        return k, n

    # ---- A. ensemble vs single, selection, combiner -- on transfer
    single = transfer(main_, "method", "ours (single probe)")
    sel_mean = transfer(main_, "method", "ours (mean)")
    sel_stack = transfer(main_, "method", "ours (stack)")
    all_ = {c: transfer(abl, "config", f"all | {c}") for c in ("mean", "vote", "stack")}
    rows = [("Single detector", "best on valid", row_vals(single))]
    rows += [("All detectors (no selection)", c, row_vals(all_[c])) for c in ("mean", "vote", "stack")]
    rows += [(f"Selected ({METHOD})", "mean", row_vals(sel_mean)),
             (f"Selected ({METHOD})", "stack", row_vals(sel_stack))]
    tex(rows, out / "table_cross_ensemble.tex")
    print("A. transfer: ensemble vs single, selection, combiner")
    for g, lab, v in rows:
        print(f"   {g[:28]:<28} {lab:<12} " + " ".join("  -- " if x != x else f"{x:.3f}" for x in v))
    for t, x, y in (("selected stack > single", sel_stack, single),
                    ("selected stack > all stack", sel_stack, all_["stack"]),
                    ("selected mean  > all mean", sel_mean, all_["mean"]),
                    ("selected stack > selected mean", sel_stack, sel_mean)):
        k, n = wins(x, y)
        if n:
            print(f"   {t:<32} {k}/{n} cells")

    # ---- B. per representation: single vs selected ensemble -- on transfer
    rows = []
    print("\nB. transfer: per representation, single vs selected ensemble")
    for st in SITES + ["all"]:
        g = "all" if st == "all" else f"site={st}"
        s1 = transfer(abl, "config", f"{g} | single")
        s2 = transfer(abl, "config", f"{g} | selected")
        v1, v2 = row_vals(s1), row_vals(s2)
        rows += [(SITE_LABEL[st], "single", v1), (SITE_LABEL[st], "ensemble", v2),
                 (SITE_LABEL[st], "$\\Delta$", [b - c for b, c in zip(v2, v1)])]
        k, n = wins(s2, s1)
        print(f"   {SITE_LABEL[st]:<16} single " + " ".join("  -- " if x != x else f"{x:.3f}" for x in v1)
              + "   ensemble " + " ".join("  -- " if x != x else f"{x:.3f}" for x in v2)
              + (f"   ensemble wins {k}/{n}" if n else ""))
    tex(rows, out / "table_cross_sites.tex")

    # ---- C. PCA -- on transfer
    rows = []
    print("\nC. transfer: with vs without PCA")
    for meth, lab in (("ours (single probe)", "single (valid)"), ("ours (mean)", "mean"),
                      ("ours (stack)", "stack")):
        w, wo = transfer(main_, "method", meth), transfer(nop, "method", meth)
        vw, vo = row_vals(w), row_vals(wo)
        rows += [(lab, "--", vo), (lab, "128", vw), (lab, "$\\Delta$", [b - c for b, c in zip(vw, vo)])]
        k, n = wins(w, wo)
        print(f"   {lab:<13} no PCA " + " ".join("  -- " if x != x else f"{x:.3f}" for x in vo)
              + "   PCA " + " ".join("  -- " if x != x else f"{x:.3f}" for x in vw)
              + (f"   PCA wins {k}/{n}" if n else ""))
    tex(rows, out / "table_cross_pca.tex")
    print(f"\nwrote {out}/table_cross_ensemble.tex, table_cross_sites.tex, table_cross_pca.tex")


# ============================================================ cross id/ood
IDOOD_METHODS = [("SAPLMA", "SAPLMA"), ("MIND", "MIND"), ("MHAD", "MHAD"),
                 ("ours (single probe)", "Single (valid)"), ("ours (stack)", METHOD)]


def cmd_crossid(a) -> None:
    """In-distribution vs out-of-distribution AUROC, and the gap between them.

    direction=train (default): a detector trained on dataset D; ID is its score
    on D, OOD the mean of its scores on the other datasets. direction=test:
    the test set is D; ID is the detector trained on D, OOD the mean over the
    detectors trained elsewhere.
    """
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(Path(a.cross) / "cross_long.csv")
    methods = [(k, v) for k, v in IDOOD_METHODS if k in set(df["method"])]
    if a.ours_row != "ours (stack)":
        methods = [(a.ours_row if k == "ours (stack)" else k, v) for k, v in methods]
    datasets = list(dict.fromkeys(df["train"]))

    def idood(meth, model, ds):
        d = df[(df.method == meth) & (df.model == model)]
        idv = d[(d.train == ds) & (d.test == ds)]["auroc"]
        if a.direction == "train":
            oo = d[(d.train == ds) & (d.test != ds)]["auroc"]
        else:
            oo = d[(d.test == ds) & (d.train != ds)]["auroc"]
        i = float(idv.iloc[0]) if len(idv) else np.nan
        o = float(oo.mean()) if len(oo) else np.nan
        return i, o, (o - i) if i == i and o == o else np.nan

    def fmt(v, kind, best):
        if v != v:
            return "--"
        s_ = f"{v:+.3f}" if kind == "gap" else f"{v:.3f}"
        return f"\\textbf{{{s_}}}" if best is not None and round(v, 3) == round(best, 3) else s_

    dir_note = ("trained on the dataset; OOD = mean over the other test sets"
                if a.direction == "train" else
                "tested on the dataset; OOD = mean over detectors trained elsewhere")

    # ---- main text: one model, one dataset
    mds, mm = [x.strip() for x in a.main.split(",")]
    vals = {lab: idood(k, mm, mds) for k, lab in methods}
    best = {j: max(v[j] for v in vals.values() if v[j] == v[j]) for j in range(3)}
    lines = ["\\begin{tabular}{lccc}", "\\toprule",
             "Method & ID & OOD & $\\Delta$ (OOD $-$ ID) \\\\", "\\midrule"]
    for k, lab in methods:
        i, o, g = vals[lab]
        if lab == METHOD:
            lines.append("\\midrule")
        lines.append(f"{lab} & {fmt(i, 'auc', best[0])} & {fmt(o, 'auc', best[1])} & "
                     f"{fmt(g, 'gap', best[2])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_cross_main.tex").write_text("\n".join(lines))
    print(f"main: {mds} / {PRETTY[mm]}  ({dir_note})")
    print(f"  {'method':<14}{'ID':>8}{'OOD':>8}{'gap':>9}")
    for k, lab in methods:
        i, o, g = vals[lab]
        print(f"  {lab:<14}{i:>8.3f}{o:>8.3f}{g:>+9.3f}")

    # ---- appendix: every model and dataset in one table
    head1 = " & ".join(f"\\multicolumn{{3}}{{c}}{{{d}}}" for d in datasets)
    head2 = " & ".join(["ID & OOD & $\\Delta$"] * len(datasets))
    lines = ["\\begin{tabular}{ll" + "ccc" * len(datasets) + "}", "\\toprule",
             f"& & {head1} \\\\",
             " ".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(datasets))),
             f"Model & Method & {head2} \\\\"]
    gaps = {lab: [] for _, lab in methods}
    for mdl in MODELS:
        block = {lab: [idood(k, mdl, d) for d in datasets] for k, lab in methods}
        colbest = {}
        for di in range(len(datasets)):
            for j in range(3):
                vs = [block[lab][di][j] for lab in block if block[lab][di][j] == block[lab][di][j]]
                colbest[(di, j)] = max(vs) if vs else None
        lines.append("\\midrule")
        for n, (k, lab) in enumerate(methods):
            cells = []
            for di in range(len(datasets)):
                i, o, g = block[lab][di]
                cells += [fmt(i, "auc", colbest[(di, 0)]), fmt(o, "auc", colbest[(di, 1)]),
                          fmt(g, "gap", colbest[(di, 2)])]
                if g == g:
                    gaps[lab].append(g)
            lines.append(f"{PRETTY[mdl] if n == 0 else ''} & {lab} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_cross_appendix.tex").write_text("\n".join(lines))

    print(f"\nmean gap (OOD - ID) over all {len(MODELS) * len(datasets)} model-dataset pairs:")
    for _, lab in methods:
        g = np.array(gaps[lab])
        if len(g):
            print(f"  {lab:<14}{g.mean():>+8.4f}   (range {g.min():+.3f} .. {g.max():+.3f})")
    print(f"\nwrote {out}/table_cross_main.tex and table_cross_appendix.tex")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("ensemble"); e.add_argument("--dataset", action="append", required=True)
    e.add_argument("--main", required=True, help="dataset,model for the main-text table")
    e.add_argument("--out", default="figs/analysis")
    c = sub.add_parser("composition"); c.add_argument("--dataset", action="append", required=True)
    c.add_argument("--combiner", default="stack")
    c.add_argument("--out", default="figs/analysis")
    p = sub.add_parser("pca"); p.add_argument("--dataset", action="append", required=True)
    p.add_argument("--out", default="figs/analysis")
    st = sub.add_parser("sites"); st.add_argument("--dataset", action="append", required=True)
    st.add_argument("--main", required=True)
    st.add_argument("--ensemble", default="selected", choices=["selected", "stack", "mean"],
                    help="selected: the main search within the representation "
                         "(default); stack / mean: all of its detectors, no selection")
    st.add_argument("--out", default="figs/analysis")
    cr = sub.add_parser("cross")
    cr.add_argument("--cross", default="results/cross")
    cr.add_argument("--cross-nopca", default="results/cross_nopca")
    cr.add_argument("--out", default="figs/analysis")
    ci = sub.add_parser("crossid")
    ci.add_argument("--cross", default="results/cross")
    ci.add_argument("--main", default="PreciseWikiQA,qwen25_7b")
    ci.add_argument("--direction", default="train", choices=["train", "test"],
                    help="train: fix the training set (default); test: fix the test set")
    ci.add_argument("--ours-row", default="ours (stack)")
    ci.add_argument("--out", default="figs/analysis")
    a = ap.parse_args()
    {"ensemble": cmd_ensemble, "composition": cmd_composition, "pca": cmd_pca,
     "sites": cmd_sites, "cross": cmd_cross, "crossid": cmd_crossid}[a.cmd](a)


if __name__ == "__main__":
    main()