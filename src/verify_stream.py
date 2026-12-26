#!/usr/bin/env python3
"""Check a streaming run against the offline run for the same split.

    python -m src.verify_stream <base_dir> --detector <bundle.pt>

Two things are checked, both of which need the offline run to still be present:

1. **Parity.** Score the offline pooled features with the same probes and
   compare against the token-averaged scores the streaming run produced. For
   linear probes these are the same quantity, so a large gap means something is
   wrong with the token alignment — this is the toy-model parity test repeated
   on the real model, which is the version worth putting in a paper.

2. **AUROC.** The streaming run has no labels of its own until the judge is run,
   but the offline run for the same split does, and `sample_id` matches. That is
   enough to score the detector now.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .streaming_detector import DetectorBundle
except ImportError:
    from streaming_detector import DetectorBundle


def load_stream(stream_dir: Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in (stream_dir / "generation.jsonl").open()]
    df = pd.DataFrame(rows)
    if "sample_id" not in df.columns:
        raise RuntimeError("generation.jsonl has no sample_id column")
    return df


def offline_scores(offline_dir: Path, bundle: DetectorBundle,
                   sample_ids: list[str]) -> pd.DataFrame:
    """Apply every probe to the offline mean-pooled features.

    Grouped by site so each pickle is read once per sample rather than once per
    probe: with per-head probes there are hundreds of probes but still only four
    files, and the naive order would mean millions of reads over a full split.
    """
    import time

    feat = offline_dir / "features"
    by_site: dict[tuple, list] = {}
    for probe in bundle.probes:
        by_site.setdefault((probe.site, getattr(probe, "pooling", "mean")),
                           []).append(probe)

    out: dict[str, list[float]] = {p.name: [] for p in bundle.probes}
    kept: list[str] = []
    t0 = time.perf_counter()
    for i, sid in enumerate(sample_ids, 1):
        arrays = {}
        ok = True
        for site, pooling in by_site:
            path = feat / f"{sid}_{site}_{pooling}.pkl"
            if not path.exists():
                ok = False
                break
            with path.open("rb") as f:
                arrays[(site, pooling)] = np.asarray(pickle.load(f), dtype=np.float32)
        if not ok:
            continue
        kept.append(sid)
        for key, probes in by_site.items():
            arr = arrays[key]
            site = key[0]
            for probe in probes:
                layer = arr[probe.layers[0]]
                if probe.heads is not None:
                    # Per-head probe: [H, hd] -> the one head it was fitted on.
                    if layer.ndim < 2:
                        raise ValueError(
                            f"{probe.name} is a per-head probe but the stored "
                            f"{site} feature has shape {arr.shape}; expected "
                            "[layers, heads, head_dim].")
                    x = np.asarray(layer[probe.heads[0]]).reshape(-1)
                else:
                    x = layer.reshape(-1)
                if x.shape[0] != probe.feat_dim:
                    raise ValueError(
                        f"{probe.name}: offline feature width {x.shape[0]} does "
                        f"not match the probe's {probe.feat_dim}. The bundle and "
                        f"these features may come from different runs."
                    )
                x = (x - probe.mean) / probe.scale
                out[probe.name].append(float(x @ probe.weight[0] + probe.bias[0]))
        if i % 500 == 0:
            rate = i / (time.perf_counter() - t0)
            print(f"  scored {i}/{len(sample_ids)} ({rate:.0f}/s)", flush=True)

    df = pd.DataFrame(out)
    df.insert(0, "sample_id", kept)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base_dir", help=".../run1/<model_tag>")
    ap.add_argument("--detector", required=True)
    ap.add_argument("--stream-split", default="test_stream")
    ap.add_argument("--offline-split", default="test")
    args = ap.parse_args()

    base = Path(args.base_dir)
    stream_dir = base / args.stream_split
    offline_dir = base / args.offline_split
    bundle = DetectorBundle.load(args.detector)
    names = bundle.score_names

    stream = load_stream(stream_dir)
    print(f"streaming rows: {len(stream)}")
    missing = [n for n in names if f"base_{n}" not in stream.columns]
    if missing:
        raise RuntimeError(f"generation.jsonl lacks base_ columns for {missing[:3]}...")

    # --- 0. did the two runs produce the same text? ------------------------
    # Parity is only meaningful if both paths scored the same answer. The two
    # runs generate independently, and greedy decoding is not bit-identical
    # across batch sizes: padding changes the reduction order, bf16 rounds
    # differently, and a single flipped argmax sends the rest of the answer
    # somewhere else. That shows up as a large "mismatch" which has nothing to
    # do with token alignment, so it is ruled out first.
    same_text = None
    same_ids: set = set()
    off_gen_path = offline_dir / "generation.jsonl"
    if off_gen_path.exists() and "generation" in stream.columns:
        off_rows = [json.loads(l) for l in off_gen_path.open()]
        off_gen = pd.DataFrame(off_rows)[["sample_id", "generation"]]
        off_gen["sample_id"] = off_gen["sample_id"].astype(str)
        stream["sample_id"] = stream["sample_id"].astype(str)
        gen_m = stream[["sample_id", "generation"]].merge(
            off_gen, on="sample_id", suffixes=("_stream", "_offline"))
        txt_s = gen_m["generation_stream"].astype(str).str.strip()
        txt_o = gen_m["generation_offline"].astype(str).str.strip()
        same_text = float((txt_s == txt_o).mean())
        prefix = float((txt_s.str[:40] == txt_o.str[:40]).mean())
        same_ids = set(gen_m.loc[txt_s == txt_o, "sample_id"])
        print(f"\nGENERATION AGREEMENT ({len(gen_m)} samples)")
        print(f"  identical text     : {same_text:.1%}")
        print(f"  identical first 40 : {prefix:.1%}")
        if same_text < 0.99:
            print("  -> the two runs did not produce the same answers, so the "
                  "parity check below compares scores of different text.")
            print("     Re-run one side with the other's batch size "
                  "(BATCH_SIZE) to make them comparable.")
            for _, r in gen_m[txt_s != txt_o].head(2).iterrows():
                print(f"     [{r['sample_id']}]")
                print(f"       stream : {str(r['generation_stream'])[:110]}")
                print(f"       offline: {str(r['generation_offline'])[:110]}")

    # --- 1. parity ----------------------------------------------------------
    off = offline_scores(offline_dir, bundle, stream["sample_id"].astype(str).tolist())
    print(f"offline features found for {len(off)} of them")
    if len(off):
        m2 = stream.merge(off, on="sample_id", suffixes=("", "_off"))
        m = m2
        diffs = []
        for n in names:
            d = np.abs(m[f"base_{n}"].to_numpy() - m[n].to_numpy())
            diffs.append(d)
        D = np.stack(diffs)
        scale = np.abs(m[[f"base_{n}" for n in names]].to_numpy()).mean()
        print(f"\nPARITY  (streamed token-mean vs offline pooled, {len(m)} samples)")
        print(f"  max |diff| : {D.max():.3e}")
        print(f"  mean |diff|: {D.mean():.3e}   (typical |score| = {scale:.3f})")
        worst = names[int(np.argmax(D.max(axis=1)))]
        print(f"  worst probe: {worst}")
        if D.max() > 0.05 * max(scale, 1e-6):
            if same_text is not None and same_text < 0.99:
                print("  -> MISMATCH, but the two runs answered differently "
                      "(see above), so this says nothing about the streaming "
                      "path. Regenerate with matching settings first.")
            else:
                print("  -> MISMATCH on identical text. Token alignment or the "
                      "answer mask differs between the two paths; do not trust "
                      "the streaming scores yet.")
        else:
            print("  -> consistent")

        # Restricting to the rows where both runs produced the same answer
        # separates "the generations differ" from "the scoring differs".
        if same_text is not None and same_text < 0.99:
            sub = m2[m2["sample_id"].isin(same_ids)] if same_ids else None
            if sub is not None and len(sub) > 20:
                Ds = np.stack([np.abs(sub[f"base_{n}"].to_numpy() - sub[n].to_numpy())
                               for n in names])
                print(f"  on the {len(sub)} samples with identical text: "
                      f"max |diff| {Ds.max():.3e}, mean {Ds.mean():.3e}")
                print("  -> " + ("consistent there; the gap above is caused by "
                                 "the differing generations"
                                 if Ds.max() <= 0.05 * max(scale, 1e-6)
                                 else "still mismatched; this is a real bug"))

    # --- 2. AUROC -----------------------------------------------------------
    lab_path = offline_dir / "evaluation_results.csv"
    if not lab_path.exists():
        print(f"\nNo labels at {lab_path}; skipping AUROC.")
        return
    from sklearn.metrics import roc_auc_score

    lab = pd.read_csv(lab_path)[["sample_id", "detector_label"]].dropna()
    lab["sample_id"] = lab["sample_id"].astype(str)
    stream["sample_id"] = stream["sample_id"].astype(str)
    m = stream.merge(lab, on="sample_id")
    y = m["detector_label"].astype(int).to_numpy()
    print(f"\nAUROC on {len(m)} labelled samples "
          f"(positives {int(y.sum())}, negatives {int((1 - y).sum())})")
    if len(set(y)) < 2:
        print("  only one class present; nothing to score.")
        return
    # A rough CI, because a few hundred samples is not enough to read
    # differences of a couple of points as real.
    half = 1.96 * np.sqrt(0.25 / min(y.sum(), (1 - y).sum()))
    for n in names:
        print(f"  base {n:<16}: {roc_auc_score(y, m[f'base_{n}']):.4f}")
    Z = m[[f"base_{n}" for n in names]].to_numpy()
    print(f"  mean of bases    : {roc_auc_score(y, Z.mean(axis=1)):.4f}")
    if "final_score" in m.columns:
        print(f"  STACKED          : {roc_auc_score(y, m['final_score']):.4f}")
    print(f"  (+/- ~{half:.3f} at 95% for this sample size)")


if __name__ == "__main__":
    main()
