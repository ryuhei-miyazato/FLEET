#!/usr/bin/env python3
"""Pack the per-sample feature pickles into the .npy splits SAPLMA/MIND/MHAD read.

    python -m src.export_npy_splits --base <run1/model_tag> --out <.../split>

Those three baselines expect one array per (feature, split) under a single
directory:

    X_hs_last_train.npy   [N, layers, hidden]
    X_hs_mean_valid.npy
    X_attn_block_first_test.npy
    Y_train.npy           [N]
    ...

while this pipeline writes one pickle per sample per feature. Converting rather
than rewriting the baselines keeps them as their authors published them, which
matters when they are the comparison being reported.

Two things the conversion has to get right:

**Alignment.** Rows must line up across features and with the labels, so the
sample order is fixed once per split from the label file and every feature is
read in that order. A feature missing for one sample drops that sample from all
of them, not just from one.

**Refusals.** Samples with no label cannot be scored and are dropped here, so
the arrays contain exactly the rows the baselines will train and test on — the
same rows the streaming detector is evaluated on.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

# tag in this pipeline -> tag the baselines ask for
TAG_MAP = {
    "hs_mean": "X_hs_mean",
    "hs_first": "X_hs_first",
    "hs_last": "X_hs_last",
    "attn_block_first": "X_attn_block_first",
    "attn_block_last": "X_attn_block_last",
    "attn_block_mean": "X_attn_block_mean",
    "ffn_mean": "X_ffn_mean",
    "ffn_first": "X_ffn_first",
    "ffn_last": "X_ffn_last",
    "attn_head_mean": "X_attn_head_mean",
}

# What each baseline actually reads, so a partial export can be checked.
REQUIRED = {
    "saplma": ["X_hs_last", "Y"],
    "mind": ["X_hs_last", "X_hs_mean", "Y"],
    # MHAD trains one model per representation and reads a first/last pair for
    # each, so a partial export leaves it dying halfway through.
    "mhad": ["X_hs_first", "X_hs_last",
             "X_attn_block_first", "X_attn_block_last",
             "X_ffn_first", "X_ffn_last", "Y"],
}


def load_labels(split_dir: Path) -> pd.DataFrame:
    path = split_dir / "evaluation_results.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the judge first")
    df = pd.read_csv(path)[["sample_id", "detector_label"]].dropna()
    df["sample_id"] = df["sample_id"].astype(str)
    df["detector_label"] = df["detector_label"].astype(int)
    return df.reset_index(drop=True)


def stack_feature(features: Path, ids: list[str], tag: str
                  ) -> tuple[np.ndarray, list[int]]:
    rows, keep = [], []
    for i, sid in enumerate(ids):
        p = features / f"{sid}_{tag}.pkl"
        if not p.exists():
            continue
        with p.open("rb") as f:
            arr = np.asarray(pickle.load(f))
        # float16 storage overflows for some models; promote rather than
        # propagate inf into a baseline's training data.
        a32 = arr.astype(np.float32)
        if not np.isfinite(a32).all():
            raise RuntimeError(
                f"{p} contains non-finite values. These features were stored in "
                "float16 and overflowed; re-extract this model."
            )
        rows.append(a32)
        keep.append(i)
    if not rows:
        raise RuntimeError(f"no {tag} pickles under {features}")
    return np.stack(rows), keep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True,
                    help="…/run1/<model_tag>, containing train/ validation/ test/")
    ap.add_argument("--out", required=True, help="Directory to write the .npy files")
    ap.add_argument("--tags", default="hs_mean,hs_first,hs_last,"
                                      "attn_block_first,attn_block_last,"
                                      "ffn_first,ffn_last")
    ap.add_argument("--splits", default="train,validation,test")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--view", default="",
                    help="Label view to read, e.g. official_norefusal reads "
                         "train.official_norefusal/ etc. Features are the same "
                         "for every view; only the labels and the kept rows differ.")
    ap.add_argument("--subsample", type=int, default=0,
                    help="Cap rows per split (deterministic: first N in id order)")
    args = ap.parse_args()

    base = Path(args.base)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    # The baselines name the third split "test"; ours is "validation" but they
    # call it "valid".
    split_names = {"train": "train", "validation": "valid", "test": "test"}

    manifest: dict[str, object] = {"base": str(base), "tags": tags, "splits": {}}
    for split in [s.strip() for s in args.splits.split(",")]:
        split_dir = base / (f"{split}.{args.view}" if args.view else split)
        labels = load_labels(split_dir)
        ids = labels["sample_id"].tolist()
        y = labels["detector_label"].to_numpy()
        if args.subsample and len(ids) > args.subsample:
            ids, y = ids[: args.subsample], y[: args.subsample]

        # One pass per feature, then intersect: a sample kept for one feature
        # but missing for another would silently shift every later row.
        arrays, keeps = {}, []
        for tag in tags:
            arr, keep = stack_feature(split_dir / "features", ids, tag)
            arrays[tag] = (arr, keep)
            keeps.append(set(keep))
        common = sorted(set.intersection(*keeps)) if keeps else []
        if len(common) < len(ids):
            print(f"  {split}: {len(ids) - len(common)} samples lack at least "
                  f"one feature and are dropped from all of them")

        suffix = split_names.get(split, split)
        for tag in tags:
            arr, keep = arrays[tag]
            pos = {k: r for r, k in enumerate(keep)}
            sel = [pos[c] for c in common]
            packed = arr[sel].astype(args.dtype)
            np.save(out / f"{TAG_MAP[tag]}_{suffix}.npy", packed)
        np.save(out / f"Y_{suffix}.npy", y[common])
        (out / f"ids_{suffix}.json").write_text(
            json.dumps([ids[c] for c in common]))

        shape = arrays[tags[0]][0].shape
        print(f"{split:<11} -> {suffix:<6} {len(common)} rows, "
              f"{shape[1:]} per feature, "
              f"hallucination rate {y[common].mean():.1%}")
        manifest["splits"][suffix] = {
            "rows": len(common), "positives": int(y[common].sum())}

    written = {p.name for p in out.glob("*.npy")}
    for name, need in REQUIRED.items():
        missing = [t for t in need
                   if not any(w.startswith(t + "_") for w in written)]
        print(f"{name:<7}: {'ready' if not missing else 'missing ' + str(missing)}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {len(written)} arrays to {out}")


if __name__ == "__main__":
    main()
