#!/usr/bin/env python3
"""Accuracy against cost: one point per method, for the main text.

    python -m src.plot_tradeoff --sweep logs/v3_sweep_qwen_collect.json \
      --sizes results/v3_sizes_qwen.json \
      --accuracy "PreciseWikiQA|results/v3_comparison_auroc.csv" \
      --accuracy "PopQA|results/popqa_v3_norefusal_comparison_auroc.csv" \
      --accuracy "TriviaQA|results/triviaqa_v3_norefusal_comparison_auroc.csv" \
      --out figs/tradeoff

x  cost, averaged over every batch size in the sweep:
     (a) time overhead against the same decode loop without detection (%)
     (b) peak GPU memory above that loop (GiB)
y  each method's main AUROC, averaged over every dataset and model in the
   comparison tables (the cost itself is measured on one model)
(c)  detector size, from the saved bundle, on a log scale

The per-batch-size curves this summarises belong in the appendix
(plot_figures.py, results_cost.png).
"""

from __future__ import annotations

import argparse
import json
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

COND = {"streaming": f"{METHOD} (ours)", "saplma": "SAPLMA", "mind": "MIND", "mhad": "MHAD"}
COLOR = {"streaming": "#4C72B0", "saplma": "#8172B3", "mind": "#937860", "mhad": "#DA8BC3"}
SIZE_KEY = {"streaming": "ours", "saplma": "saplma", "mind": "mind", "mhad": "mhad"}


def load_points(paths):
    pts = {}
    for p in paths:
        for q in json.loads(Path(p).read_text())["points"]:
            pts[(q["condition"], q["batch_size"])] = q
    return list(pts.values())


def costs(points, cond, bss=None):
    base = {p["batch_size"]: p for p in points if p["condition"] == "loop_nodetect" and p["ok"]}
    if not base:
        raise SystemExit("this sweep has no loop_nodetect baseline; run it with "
                         "--offline-mode collect")
    ov, mem = [], []
    for p in points:
        if p["condition"] != cond or not p["ok"] or p["batch_size"] not in base:
            continue
        if bss and p["batch_size"] not in bss:
            continue
        b = base[p["batch_size"]]
        ov.append((np.mean(p["seconds"]) / np.mean(b["seconds"]) - 1) * 100)
        mem.append(p["peak_gib"] - b["peak_gib"])
    return np.array(ov), np.array(mem)


def accuracy(specs, ours_row):
    rows = {"streaming": ours_row, "saplma": "SAPLMA", "mind": "MIND", "mhad": "MHAD"}
    vals = {k: [] for k in rows}
    for spec in specs:
        _, path = spec.split("|")
        t = pd.read_csv(path, index_col=0)
        t = t.rename(index=lambda i: i.replace("ours [PCA-128] ", "ours "))
        models = [c for c in t.columns if c not in ("family", "mean")]
        for k, r in rows.items():
            if r in t.index:
                vals[k] += [float(v) for v in t.loc[r, models].to_numpy() if v == v]
    return {k: (np.mean(v) if v else np.nan, len(v)) for k, v in vals.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", nargs="+", required=True)
    ap.add_argument("--sizes", required=True, help="detector_sizes JSON")
    ap.add_argument("--accuracy", action="append", required=True,
                    help="name|make_comparison *_auroc.csv")
    ap.add_argument("--ours-row", default="ours (stack)",
                    help="Row of the comparison tables used for the proposed method")
    ap.add_argument("--batch-sizes", default=None,
                    help="Average over these batch sizes only (default: all measured)")
    ap.add_argument("--out", default="figs/tradeoff")
    a = ap.parse_args()

    points = load_points(a.sweep)
    sizes = json.loads(Path(a.sizes).read_text())
    acc = accuracy(a.accuracy, a.ours_row)
    bss = [int(b) for b in a.batch_sizes.split(",")] if a.batch_sizes else None

    data = {}
    for c in COND:
        ov, mem = costs(points, c, bss)
        if len(ov) and acc[c][0] == acc[c][0]:
            data[c] = dict(ov=ov, mem=mem, auc=acc[c][0], n=acc[c][1],
                           size=sizes.get(SIZE_KEY[c], {}).get("bytes", np.nan))
    if not data:
        raise SystemExit("nothing to plot: check the sweep and the accuracy tables")

    def human(n):
        for u in ("B", "KiB", "MiB", "GiB"):
            if n < 1024:
                return f"{n:.0f} {u}"
            n /= 1024
        return f"{n:.0f} TiB"

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # ---- Figure 1: accuracy against time, one panel
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for c, d in data.items():
        x = d["ov"].mean()
        ax.scatter(x, d["auc"], s=110, color=COLOR[c], edgecolor="black",
                   linewidth=0.9 if c == "streaming" else 0.4, zorder=5, label=COND[c])
        off = (7, -13) if c == "mind" else (7, 6)
        ax.annotate(COND[c], (x, d["auc"]), xytext=off, textcoords="offset points",
                    fontsize=9 * FS, fontweight="bold" if c == "streaming" else "normal")
    ax.axvline(0, color="black", lw=0.6, alpha=0.5)
    xs = [d["ov"].mean() for d in data.values()]
    span = max(xs) - min(min(xs), 0)
    ax.set_xlim(min(min(xs), 0) - 0.08 * span, max(xs) + 0.35 * span)
    ys = [d["auc"] for d in data.values()]
    pad = (max(ys) - min(ys)) * 0.15 + 1e-3
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_xlabel("time overhead (%, lower is better)\nmean over batch sizes")
    ax.set_ylabel("AUROC (higher is better)\nmean over datasets and models")
    ax.set_title("Accuracy vs detection time", fontsize=10 * FS)
    ax.grid(alpha=0.3)
    # Upper right is empty in this layout: the methods sit at the top left,
    # the middle, and along the bottom.
    ax.legend(loc="upper right", fontsize=8 * FS, framealpha=0.9, borderpad=0.6,
              handletextpad=0.4, markerscale=0.8)
    # "Better" points to the upper left. It is drawn in the emptiest part of the
    # axes -- the middle of the right half -- so it never covers a method.
    ax.annotate("", xy=(0.2, 0.6), xytext=(0.45, 0.3), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.6,
                                mutation_scale=16))
    ax.text(0.275, 0.4, "better", transform=ax.transAxes, fontsize=10 * FS,
            color="#555555", ha="center", va="top", fontstyle="italic")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_tradeoff.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: peak memory over batch sizes (lines) | detector size (bars)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8),
                                   gridspec_kw={"width_ratios": [1.35, 1.0]})
    base = sorted((p for p in points if p["condition"] == "loop_nodetect" and p["ok"]),
                  key=lambda p: p["batch_size"])
    ax1.plot([p["batch_size"] for p in base], [p["peak_gib"] for p in base], "-o",
             color="#888888", ms=4, label="generation only")
    marker = {"streaming": "^", "saplma": "v", "mind": "P", "mhad": "X"}
    for c in COND:
        rows = sorted((p for p in points if p["condition"] == c and p["ok"]
                       and (not bss or p["batch_size"] in bss)),
                      key=lambda p: p["batch_size"])
        if rows:
            ax1.plot([p["batch_size"] for p in rows], [p["peak_gib"] for p in rows],
                     marker=marker[c], color=COLOR[c], ms=5, label=COND[c],
                     lw=2.0 if c == "streaming" else 1.4, zorder=4 if c == "streaming" else 3)
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("batch size")
    ax1.set_ylabel("peak GPU memory (GiB)")
    ax1.set_title("(a) Peak memory", fontsize=10 * FS)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8 * FS)

    have = [c for c in COND if c in data and data[c]["size"] == data[c]["size"]]
    vals = [data[c]["size"] for c in have]
    bars_ = ax2.bar(range(len(have)), vals, color=[COLOR[c] for c in have], width=0.6)
    ax2.set_yscale("log")
    for r, v in zip(bars_, vals):
        ax2.annotate(human(v), (r.get_x() + r.get_width() / 2, v), xytext=(0, 3),
                     textcoords="offset points", ha="center", fontsize=8 * FS)
    ax2.set_xticks(range(len(have)))
    ax2.set_xticklabels([COND[c].replace(" (ours)", "\n(ours)") for c in have], fontsize=8 * FS)
    ax2.set_ylabel("bytes (log scale)")
    ax2.set_ylim(min(vals) / 3, max(vals) * 4)
    ax2.set_title("(b) Detector size", fontsize=10 * FS)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_memory_size.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"{'method':<20}{'AUROC':>8}{'overhead %':>12}{'extra GiB':>11}{'detector':>12}")
    for c, d in data.items():
        print(f"{COND[c]:<20}{d['auc']:>8.4f}{d['ov'].mean():>12.2f}{d['mem'].mean():>11.2f}"
              f"{human(d['size']) if d['size'] == d['size'] else '--':>12}")
    print(f"\nwrote {out}/fig_tradeoff.png and {out}/fig_memory_size.png")


if __name__ == "__main__":
    main()
