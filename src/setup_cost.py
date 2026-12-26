#!/usr/bin/env python3
"""One-time setup cost of FLEET per model and dataset, from the fit logs.

Each line of a fit log starts with "[HH:MM:SS +M:SS]" (or "+H:MM:SS"), the time
since the fit started. The fit trains every probe first and then runs the
selection, so the time is split at the "ensemble search:" line:

  probes     from the start to the first search line
  selection  from there to the end (search, stacking, saving the bundle)

    python -m src.setup_cost --logs "logs/seeds_public/seed*_*.fit.log" \
        --bundles "$DATA_ROOT/{ds}/seeds_public/{seed}/{model}/detectors/ensemble_*.pt" \
        --out figs/analysis
"""

from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

STAMP = re.compile(r"^\[\d{2}:\d{2}:\d{2} \+(?:(\d+):)?(\d+):(\d{2})\]")
# the line that opens the subset search, e.g.
#   "ensemble search: 29 subset strategies x 9 meta-models = 261 candidates, ..."
# (the settings line near the top also says "search=subset", so match the phrase)
SEARCH = re.compile(r"ensemble search:")
PRETTY_DS = {"hallulens": "PreciseWikiQA", "popqa": "PopQA", "triviaqa": "TriviaQA"}
PRETTY_M = {"llama31_8b": "Llama-3.1-8B", "qwen25_7b": "Qwen2.5-7B",
            "mistral_7b": "Mistral-7B", "qwen25_32b": "Qwen2.5-32B"}


def seconds(m) -> int:
    h, mi, s = m.group(1), m.group(2), m.group(3)
    return (int(h) * 3600 if h else 0) + int(mi) * 60 + int(s)


def parse(path: Path):
    """Total seconds, and seconds spent before the selection starts."""
    total, split = None, None
    for line in path.read_text(errors="replace").splitlines():
        m = STAMP.match(line)
        if not m:
            continue
        t = seconds(m)
        total = t
        if split is None and SEARCH.search(line[m.end():]):
            split = t
    if total is None:
        return None
    return total, (split if split is not None else total)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs/seeds_public/seed*_*.fit.log")
    ap.add_argument("--out", default="figs/analysis")
    a = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(a.logs)):
        name = Path(f).name.replace(".fit.log", "")          # seed40_hallulens_qwen25_7b
        seed, rest = name.split("_", 1)
        ds, model = rest.split("_", 1)
        r = parse(Path(f))
        if r is None:
            print(f"  [skip] no timestamps in {f}")
            continue
        total, before = r
        rows.append({"dataset": ds, "model": model, "seed": seed,
                     "probes_min": before / 60, "selection_min": (total - before) / 60,
                     "total_min": total / 60})
    if not rows:
        raise SystemExit(f"no fit logs match {a.logs}")
    df = pd.DataFrame(rows)
    g = df.groupby(["dataset", "model"])
    summ = g[["probes_min", "selection_min", "total_min"]].mean().join(
        g.total_min.std().rename("total_sd")).join(g.size().rename("runs")).reset_index()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / "setup_cost.csv", index=False)
    lines = ["\\begin{tabular}{llrrr}", "\\toprule",
             "Dataset & Model & Probe training & Selection & Total \\\\",
             "& & (min) & (min) & (min) \\\\", "\\midrule"]
    prev = None
    for _, r in summ.sort_values(["dataset", "model"]).iterrows():
        ds = PRETTY_DS.get(r.dataset, r.dataset)
        lines.append(f"{ds if ds != prev else ''} & {PRETTY_M.get(r.model, r.model)} & "
                     f"{r.probes_min:.1f} & {r.selection_min:.1f} & "
                     f"{r.total_min:.1f}\\,$\\pm$\\,{0 if np.isnan(r.total_sd) else r.total_sd:.1f} \\\\")
        prev = ds
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_setup_cost.tex").write_text("\n".join(lines))
    with pd.option_context("display.float_format", "{:.1f}".format):
        print(summ.to_string(index=False))
    print(f"\ntotal per model and dataset: {summ.total_min.min():.1f} to {summ.total_min.max():.1f} min"
          f"\nwrote {out}/table_setup_cost.tex and setup_cost.csv")


if __name__ == "__main__":
    main()
