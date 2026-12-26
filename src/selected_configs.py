#!/usr/bin/env python3
"""The configuration FLEET adopted in every setting and seed, from the fit logs.

Reads the line each fit writes at the end of the search, e.g.
  "selected: per_site_best + mean -> 4 detectors, OOF AUROC 0.7982 +/- 0.0048"

    python -m src.selected_configs --logs "logs/seeds_public/seed*_*.fit.log" --out figs/analysis
"""

from __future__ import annotations

import argparse
import glob
import re
from collections import Counter
from pathlib import Path

import pandas as pd

SEL = re.compile(r"selected:\s*(\S+)\s*\+\s*(\S+)\s*->\s*(\d+)\s*detectors,\s*OOF AUROC\s*([\d.]+)"
                 r"(?:\s*\+/-\s*([\d.]+))?")
FAMILY = [("per_site_best", "best per type"), ("greedy", "greedy"), ("corr", "top-k, decorrelated"),
          ("top", "top-k"), ("all", "all")]
PRETTY_DS = {"hallulens": "PreciseWikiQA", "popqa": "PopQA", "triviaqa": "TriviaQA"}
PRETTY_M = {"llama31_8b": "Llama-3.1-8B", "qwen25_7b": "Qwen2.5-7B",
            "mistral_7b": "Mistral-7B", "qwen25_32b": "Qwen2.5-32B"}


def family(strategy: str) -> str:
    return next((nice for pre, nice in FAMILY if strategy.startswith(pre)), strategy)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs/seeds_public/seed*_*.fit.log")
    ap.add_argument("--out", default="figs/analysis")
    ap.add_argument("--exclude-models", default="",
                    help="comma-separated model tags to leave out, e.g. qwen25_32b")
    a = ap.parse_args()
    excluded = {m for m in a.exclude_models.split(",") if m}

    rows = []
    for f in sorted(glob.glob(a.logs)):
        name = Path(f).name.replace(".fit.log", "")
        seed, rest = name.split("_", 1)
        ds, model = rest.split("_", 1)
        if model in excluded:
            continue
        hit = None
        for line in Path(f).read_text(errors="replace").splitlines():
            m = SEL.search(line)
            if m:
                hit = m                                   # the last one is the adopted one
        if hit is None:
            print(f"  [skip] no 'selected:' line in {f}")
            continue
        rows.append({"dataset": ds, "model": model, "seed": seed.replace("seed", ""),
                     "strategy": hit.group(1), "family": family(hit.group(1)),
                     "combiner": hit.group(2), "k": int(hit.group(3)),
                     "cv_auroc": float(hit.group(4)),
                     "cv_sd": float(hit.group(5)) if hit.group(5) else float("nan")})
    if not rows:
        raise SystemExit(f"no fit logs with a selection in {a.logs}")
    df = pd.DataFrame(rows).sort_values(["dataset", "model", "seed"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "selected_configs.csv", index=False)

    # per setting: what was adopted in each seed
    lines = ["\\begin{tabular}{llccc}", "\\toprule",
             "Dataset & Model & Strategy (seeds) & $|S|$ & Combiner during selection \\\\",
             "\\midrule"]
    prev = None
    for (ds, m), g in df.groupby(["dataset", "model"], sort=False):
        strat = ", ".join(f"{s} ({n})" for s, n in Counter(g.strategy).most_common())
        ks = f"{g.k.min()}" if g.k.min() == g.k.max() else f"{g.k.min()}--{g.k.max()}"
        comb = ", ".join(f"{c} ({n})" for c, n in Counter(g.combiner).most_common())
        dsn = PRETTY_DS.get(ds, ds)
        lines.append(f"{dsn if dsn != prev else ''} & {PRETTY_M.get(m, m)} & "
                     f"{strat.replace('_', chr(92) + '_')} & {ks} & {comb.replace('_', chr(92) + '_')} \\\\")
        prev = dsn
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_selected_configs.tex").write_text("\n".join(lines))

    print(df.to_string(index=False))
    fam = Counter(df.family)
    n = len(df)
    print(f"\n{n} runs; adopted strategy families: "
          + ", ".join(f"{k} {v} ({v / n:.0%})" for k, v in fam.most_common()))
    print(f"number of probes: {df.k.min()} to {df.k.max()} (median {int(df.k.median())})")
    print(f"wrote {out}/table_selected_configs.tex and selected_configs.csv")


if __name__ == "__main__":
    main()
