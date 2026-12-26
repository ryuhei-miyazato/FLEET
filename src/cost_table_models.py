#!/usr/bin/env python3
"""Latency and memory of every method, per model and batch size.

    python -m src.cost_table_models \
        --sweep "Llama-3.1-8B|logs/v3_sweep_llama31_8b_collect.json" \
        --sweep "Qwen2.5-7B|logs/v3_sweep_qwen25_7b_collect.json" \
        --sweep "Mistral-7B|logs/v3_sweep_mistral_7b_collect.json" \
        --batch-sizes 1,8,64 --out figs/analysis

Every number is measured against the same decode loop without detection on
the same model and batch size (condition `loop_nodetect`):
  latency      ms per generated token per sequence, mean over repetitions
  overhead     time with detection / time without, minus 1 (%)
  memory       peak GPU memory (GiB); "+" is the excess over generation alone
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = [("loop_nodetect", "Generation only"), ("streaming", "FLEET (streaming)"),
           ("mhad", "MHAD"), ("saplma", "SAPLMA"), ("mind", "MIND")]


def load(path):
    d = json.loads(Path(path).read_text())
    return {(p["condition"], p["batch_size"]): p for p in d["points"] if p.get("ok", True)}, d.get("config", {})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="append", required=True, help="name|sweep.json")
    ap.add_argument("--batch-sizes", default="1,8,64")
    ap.add_argument("--out", default="figs/analysis")
    a = ap.parse_args()
    bss = [int(b) for b in a.batch_sizes.split(",")]

    rows = []
    for spec in a.sweep:
        name, path = spec.split("|")
        pts, cfg = load(path)
        tok = cfg.get("max_new_tokens") or cfg.get("tokens") or 256
        for bs in bss:
            base = pts.get(("loop_nodetect", bs))
            if base is None:
                continue
            t0 = np.mean(base["seconds"])
            for cond, nice in METHODS:
                p = pts.get((cond, bs))
                if p is None:
                    continue
                t = np.mean(p["seconds"])
                n = p.get("n_samples", 256)
                rows.append({"model": name, "bs": bs, "method": nice,
                             "ms_per_token": t / (n / bs) / tok * 1000 if n else np.nan,
                             "overhead_pct": (t / t0 - 1) * 100,
                             "peak_gib": p["peak_gib"],
                             "extra_gib": p["peak_gib"] - base["peak_gib"]})
    df = pd.DataFrame(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "cost_models.csv", index=False)

    models = list(dict.fromkeys(df.model))
    # LaTeX: rows = method x batch size; per model: overhead (%) and extra memory (GiB)
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{m}}}" for m in models)
    lines = ["\\begin{tabular}{ll" + "rr" * len(models) + "}", "\\toprule",
             f"& & {head} \\\\",
             " ".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(models))),
             "Method & Batch & " + " & ".join(["Time (\\%)", "Mem.\\ (GiB)"] * len(models)) + " \\\\",
             "\\midrule"]
    for _, nice in METHODS[1:]:
        for i, bs in enumerate(bss):
            cells = []
            for m in models:
                r = df[(df.model == m) & (df.bs == bs) & (df.method == nice)]
                cells += (["--", "--"] if r.empty else
                          [f"{r.overhead_pct.iloc[0]:+.1f}", f"{r.extra_gib.iloc[0]:+.2f}"])
            lines.append(f"{nice if i == 0 else ''} & {bs} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (out / "table_cost_models.tex").write_text("\n".join(lines))

    # generation alone, for reference: latency and memory per model and batch size
    ref = df[df.method == "Generation only"].pivot(index="bs", columns="model",
                                                   values=["ms_per_token", "peak_gib"])
    print("generation alone (no detection):")
    print(ref.round(2).to_string())
    print("\noverhead (%) / extra memory (GiB):")
    for m in models:
        piv = df[(df.model == m) & (df.method != "Generation only")].pivot(
            index="method", columns="bs", values=["overhead_pct", "extra_gib"])
        print(f"\n{m}\n{piv.round(2).to_string()}")
    print(f"\nwrote {out}/table_cost_models.tex and cost_models.csv")


if __name__ == "__main__":
    main()
