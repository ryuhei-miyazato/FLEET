#!/usr/bin/env python3
"""Repeated runs with different data splits and training seeds.

  split      a run directory for one seed: the training and validation answers
             are pooled and re-divided at random (same sizes as the original);
             the test split is kept as it is. Nothing is copied but the rows of
             evaluation_results.csv: each split's features/ is a directory of
             links to the original feature files.
  aggregate  mean and standard deviation of the AUROC over the seeds, from the
             make_comparison tables of every seed.

    python -m src.seed_runs split --src $R/hallulens/run1/qwen25_7b \
        --dst $R/hallulens/seeds/seed1/qwen25_7b --seed 1
    python -m src.seed_runs aggregate --glob "results/seeds/*/seed*_auroc.csv" --out figs/analysis
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["llama31_8b", "qwen25_7b", "mistral_7b", "qwen25_32b"]
SHORT = {"llama31_8b": "Llama", "qwen25_7b": "Qwen", "mistral_7b": "Mistral",
         "qwen25_32b": "Qwen-32B"}
PRETTY_DS = {"hallulens": "PreciseWikiQA", "popqa": "PopQA", "triviaqa": "TriviaQA"}


FEATURE_RE = None


def sample_of(name: str):
    """<sample_id>_<site>_<pooling>.pkl -> sample_id (ids may contain "_")."""
    import re
    global FEATURE_RE
    if FEATURE_RE is None:
        FEATURE_RE = re.compile(r"^(.*)_(hs|attn_block|ffn|attn_head)_(mean|last|first)\.pkl$")
    m = FEATURE_RE.match(name)
    return m.group(1) if m else None


def link_features(src_dirs: list[Path], dst: Path, ids: set[str]) -> int:
    """dst/features/<file> -> the original file, for the samples in `ids`."""
    fd = dst / "features"
    fd.mkdir(parents=True, exist_ok=True)
    n = 0
    for sd in src_dirs:
        f = sd / "features"
        if not f.exists():
            continue
        for p in f.iterdir():
            if sample_of(p.name) in ids:
                target = fd / p.name
                if not target.exists():
                    os.symlink(p.resolve(), target)
                    n += 1
    return n


def cmd_split(a) -> None:
    src, dst = Path(a.src), Path(a.dst)
    (dst / ".split_done").unlink(missing_ok=True)
    sfx = a.suffix
    tr, va, te = (src / f"{s}{sfx}" for s in ("train", "validation", "test"))
    rows = {s: pd.read_csv(d / "evaluation_results.csv", dtype={"sample_id": str})
            for s, d in (("train", tr), ("validation", va), ("test", te))}
    if a.keep_split:                 # the published split; only training seeds vary
        new = dict(rows)
    else:                            # training and validation re-divided at random
        pool = pd.concat([rows["train"], rows["validation"]], ignore_index=True)
        n_valid = len(rows["validation"])
        perm = np.random.default_rng(a.seed).permutation(len(pool))
        new = {"train": pool.iloc[perm[n_valid:]], "validation": pool.iloc[perm[:n_valid]],
               "test": rows["test"]}
    for s, df in new.items():
        out = dst / f"{s}{sfx}"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        df.to_csv(out / "evaluation_results.csv", index=False)
        srcs = [te] if s == "test" else [tr, va]
        # other per-split files the pipeline may read (generation.jsonl etc.)
        for extra in ("generation.jsonl", "labels.csv"):
            parts = [d / extra for d in srcs if (d / extra).exists()]
            if extra == "generation.jsonl" and parts:
                keep = set(df.sample_id)
                import json
                with open(out / extra, "w") as f:
                    for p in parts:
                        for line in open(p):
                            if str(json.loads(line).get("sample_id")) in keep:
                                f.write(line)
        n = link_features(srcs, out, set(df.sample_id))
        lab = df.detector_label.dropna()
        print(f"  {s:<11} {len(df):>5} answers ({len(lab)} labelled, "
              f"{lab.mean():.1%} hallucinated), {n} feature links")
    # Uncertainty-baseline scores do not depend on the seed: make_comparison
    # reads them from <test split>/baselines.csv.
    for f in te.glob("baselines*.csv"):
        shutil.copy2(f, dst / f"test{sfx}" / f.name)
    (dst / ".split_done").write_text(f"seed {a.seed}\n")    # complete: skip on re-runs


def cmd_aggregate(a) -> None:
    import glob
    frames = []
    for f in sorted(glob.glob(a.glob)):
        p = Path(f)
        ds = p.parent.name
        seed = p.name.split("_")[0]
        t = pd.read_csv(f, index_col=0)
        t = t[[c for c in t.columns if c in MODELS]]
        t = t.stack().rename("auroc").reset_index()
        t.columns = ["method", "model", "auroc"]
        frames.append(t.assign(dataset=ds, seed=seed))
    if not frames:
        raise SystemExit(f"no tables match {a.glob}")
    df = pd.concat(frames)
    g = df.groupby(["dataset", "model", "method"]).auroc
    summ = pd.DataFrame({"mean": g.mean(), "sd": g.std(ddof=1), "n": g.size()}).reset_index()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / f"{a.name}_summary.csv", index=False)

    methods = [m for m in a.methods.split(",") if m in set(summ.method)]
    dss = [d for d in ("hallulens", "popqa", "triviaqa") if d in set(summ.dataset)]
    # columns: per dataset, the models that have results for it
    cols = [(d, m) for d in dss for m in MODELS
            if ((summ.dataset == d) & (summ.model == m)).any()]
    per_ds = {d: sum(1 for c in cols if c[0] == d) for d in dss}
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{{per_ds[d]}}}{{c}}{{{PRETTY_DS[d]}}}" for d in dss) + " \\\\"]
    start, rules = 2, []
    for d in dss:
        rules.append(f"\\cmidrule(lr){{{start}-{start + per_ds[d] - 1}}}")
        start += per_ds[d]
    lines += [" ".join(rules),
              "Method & " + " & ".join(SHORT[m] for _, m in cols) + " \\\\", "\\midrule"]
    key = summ.set_index(["dataset", "model", "method"])
    best = {c: max((key.loc[(c[0], c[1], m), "mean"] for m in methods
                    if (c[0], c[1], m) in key.index), default=None) for c in cols}
    for m in methods:
        cells = []
        for c in cols:
            if (c[0], c[1], m) not in key.index:
                cells.append("--"); continue
            r = key.loc[(c[0], c[1], m)]
            v = f"{r['mean']:.3f}\\,$\\pm$\\,{r['sd']:.3f}"
            cells.append(f"\\textbf{{{v}}}" if round(r["mean"], 3) == round(best[c], 3) else v)
        lines.append(f"{a.rename.get(m, m) if isinstance(a.rename, dict) else m} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / f"table_{a.name}.tex").write_text("\n".join(lines))
    print(summ[summ.method.isin(methods)].pivot_table(index="method", columns=["dataset", "model"],
          values="mean").round(3).to_string())
    print(f"\nseeds per cell: {int(summ.n.min())}-{int(summ.n.max())}")
    print(f"wrote {out}/table_{a.name}.tex and {a.name}_summary.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--src", required=True, help="original run dir of one model")
    s.add_argument("--dst", required=True)
    s.add_argument("--suffix", default="", help="label view, e.g. .official_norefusal")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--keep-split", action="store_true",
                   help="keep the original training/validation split (vary training seeds only)")
    g = sub.add_parser("aggregate")
    g.add_argument("--glob", required=True, help="make_comparison *_auroc.csv of every seed")
    g.add_argument("--methods", default="ours (stack),MHAD,SAPLMA,MIND,max entropy,P(True)")
    g.add_argument("--out", default="figs/analysis")
    g.add_argument("--name", default="seeds", help="output names: table_<name>.tex, <name>_summary.csv")
    a = ap.parse_args()
    if a.cmd == "aggregate":
        a.rename = {"ours (stack)": os.environ.get("METHOD_NAME", "FLEET")}
    {"split": cmd_split, "aggregate": cmd_aggregate}[a.cmd](a)


if __name__ == "__main__":
    main()
