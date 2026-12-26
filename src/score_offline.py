#!/usr/bin/env python3
"""Score a detector bundle against an already-labelled run, without generating.

    python -m src.score_offline --base <run1/model_tag> \
        --detector <bundle.pt> [--detector <other.pt> ...] \
        --out results/detectors_<tag>.csv

Comparing detectors does not require new text. The labels attached to a split
belong to the answers that were generated for it, so any detector can be applied
to those same stored activations and scored against those same labels. Producing
a fresh generation for every configuration instead means a fresh judging pass
for every configuration, which is the expensive part and the part that needs a
70B model to be up.

That this is equivalent to the streaming path is not an assumption: for a linear
probe the mean over per-token scores equals the score of the mean-pooled
feature, and `diagnose_parity` measured the two agreeing to 2e-06 on the real
models. Streaming therefore has to be run once, to demonstrate parity and to
measure cost; every accuracy comparison after that can be read off the pooled
features.

All three combiners stored in a bundle are reported, plus the oracle single
detector, which is marked as an upper bound because it is chosen on the same
data it is scored on.
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .streaming_detector import DetectorBundle
except ImportError:
    from streaming_detector import DetectorBundle


def load_labels(split_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(split_dir / "evaluation_results.csv")
    if "detector_label" not in df.columns:
        raise SystemExit(f"{split_dir}/evaluation_results.csv has no detector_label")
    df = df[["sample_id", "detector_label"]].dropna()
    df["sample_id"] = df["sample_id"].astype(str)
    df["detector_label"] = df["detector_label"].astype(int)
    return df.reset_index(drop=True)


def base_scores(split_dir: Path, bundle: DetectorBundle,
                sample_ids: list[str], verbose: bool = True) -> tuple[np.ndarray, list[str]]:
    """Apply every probe to the stored mean-pooled features.

    Grouped by site so each pickle is opened once per sample rather than once
    per probe; with per-head bundles that is the difference between four reads
    and several hundred.
    """
    feat = split_dir / "features"
    # Keyed by (site, pooling): a "last" probe must read the last-token
    # pickle, not the mean-pooled one, even for the same site.
    by_site: dict[tuple, list] = {}
    for p in bundle.probes:
        by_site.setdefault((p.site, getattr(p, "pooling", "mean")), []).append(p)

    cols = {p.name: [] for p in bundle.probes}
    kept: list[str] = []
    t0 = time.perf_counter()
    for i, sid in enumerate(sample_ids, 1):
        arrays, ok = {}, True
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
                    x = np.asarray(layer[probe.heads[0]]).reshape(-1)
                else:
                    x = layer.reshape(-1)
                if x.shape[0] != probe.feat_dim:
                    raise SystemExit(
                        f"{probe.name}: stored feature width {x.shape[0]} does "
                        f"not match the probe's {probe.feat_dim}; the bundle and "
                        "these features come from different runs")
                x = (x - probe.mean) / probe.scale
                cols[probe.name].append(float(x @ probe.weight[0] + probe.bias[0]))
        if verbose and i % 1000 == 0:
            print(f"  {i}/{len(sample_ids)} ({i / (time.perf_counter() - t0):.0f}/s)",
                  flush=True)
    Z = np.stack([cols[p.name] for p in bundle.probes], axis=1) if kept else np.zeros((0, 0))
    return Z, kept


def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

    fpr, tpr, _ = roc_curve(y, s)
    idx = int(np.searchsorted(tpr, 0.95))
    return {"auroc": float(roc_auc_score(y, s)),
            "auprc": float(average_precision_score(y, s)),
            "fpr_at_95tpr": float(fpr[min(idx, len(fpr) - 1)])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="…/run1/<model_tag>")
    ap.add_argument("--split", default="test")
    ap.add_argument("--detector", action="append", required=True,
                    help="Bundle to score; repeat to compare several")
    ap.add_argument("--label", action="append", default=None,
                    help="Display name per --detector, in the same order")
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    split_dir = Path(args.base) / args.split
    labels = load_labels(split_dir)
    ids = labels["sample_id"].tolist()
    y_all = labels["detector_label"].to_numpy()
    print(f"{len(ids)} labelled samples in {split_dir} "
          f"(hallucination rate {y_all.mean():.1%})")

    names = args.label or [Path(d).stem for d in args.detector]
    if len(names) != len(args.detector):
        raise SystemExit("--label must be given once per --detector")

    rows = []
    for path, label in zip(args.detector, names):
        bundle = DetectorBundle.load(path)
        print(f"\n=== {label}: {len(bundle.probes)} probes, "
              f"combiners {sorted(bundle.meta_variants) or ['(none)']}")
        Z, kept = base_scores(split_dir, bundle, ids, verbose=not args.quiet)
        if not kept:
            print("  no features found for this split; skipped")
            continue
        pos = {s: i for i, s in enumerate(ids)}
        y = y_all[[pos[s] for s in kept]]
        if len(set(y.tolist())) < 2:
            print("  only one class present; skipped")
            continue

        scored = {}
        if bundle.meta_variants:
            scored.update(bundle.apply_variants(Z))
        elif bundle.meta is not None:
            scored["exported"] = bundle.apply_meta(Z)
        if not scored:
            scored["mean"] = ((Z - Z.mean(0)) / (Z.std(0) + 1e-9)).mean(1)

        for cname, s in scored.items():
            info = (bundle.meta_variants.get(cname).meta
                    if cname in bundle.meta_variants else {}) or {}
            if "group" in info:
                # Ablation ensembles: say which detectors and how many.
                detail = (f"{info['group']}, {info.get('size', '?')} detectors"
                          + (f", {info['probe']}" if info.get("probe") else ""))
            else:
                detail = info.get("probe") or info.get("kind", "")
            rows.append({"detector": label, "combiner": cname, "detail": detail,
                         "n": len(kept), "n_probes": len(bundle.probes),
                         **metrics(y, s)})
        # Marked, not hidden: the best detector picked on this split is an
        # upper bound on what selection could achieve, not an achievable score.
        oracle = max(metrics(y, Z[:, j])["auroc"] for j in range(Z.shape[1]))
        rows.append({"detector": label, "combiner": "oracle_single",
                     "detail": "chosen on this split -- upper bound",
                     "n": len(kept), "n_probes": len(bundle.probes),
                     "auroc": oracle, "auprc": float("nan"),
                     "fpr_at_95tpr": float("nan")})

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print("\n" + df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"\nWrote {args.out}")

    n_min = min(int(y_all.sum()), int((1 - y_all).sum()))
    print(f"\n95% CI on AUROC at this size: +/-{1.96 * np.sqrt(0.25 / n_min):.3f} "
          f"(minority class {n_min})")


if __name__ == "__main__":
    main()
