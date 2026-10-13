#!/usr/bin/env python3
"""Measure how large each trained detector is, from its saved bundle.

    python -m src.detector_sizes --base <run1/model_tag> --out sizes_<tag>.json

Counted from the files each method actually wrote, not from its paper's
description, so what is reported is what has to be shipped. Every array in a
bundle counts — weights, biases, and also standardisation statistics and
selected-neuron indices — because all of it has to be loaded at inference.
Training metrics stored alongside are excluded.

The proposed detector is counted per probe (weight, bias, and the mean/scale
used to standardise its input) plus its combiner. With PCA the projection is
folded into the weight, so the exported probe is exactly as large as it would
be without it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SKIP_KEYS = {"metrics", "history", "config", "args", "train_metrics",
             "valid_metrics", "eval", "results"}


def count_arrays(obj, path: str = "") -> tuple[int, int]:
    """Total (elements, bytes) over every array-like leaf, skipping metrics."""
    try:
        import torch
        tensor_type = torch.Tensor
    except ImportError:
        tensor_type = ()

    if isinstance(obj, dict):
        n = b = 0
        for k, v in obj.items():
            if str(k) in SKIP_KEYS:
                continue
            dn, db = count_arrays(v, f"{path}.{k}")
            n, b = n + dn, b + db
        return n, b
    if isinstance(obj, (list, tuple)):
        n = b = 0
        for i, v in enumerate(obj):
            dn, db = count_arrays(v, f"{path}[{i}]")
            n, b = n + dn, b + db
        return n, b
    if tensor_type and isinstance(obj, tensor_type):
        return obj.numel(), obj.numel() * obj.element_size()
    if isinstance(obj, np.ndarray) and obj.dtype.kind in "fiub":
        return obj.size, obj.nbytes
    # A module saved whole rather than as a state_dict.
    if hasattr(obj, "state_dict") and callable(obj.state_dict):
        return count_arrays(obj.state_dict(), path)
    return 0, 0


def load(path: Path):
    if path.suffix == ".joblib":
        import joblib
        return joblib.load(path)
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def ours_size(bundle_path: Path) -> dict:
    try:
        from .streaming_detector import DetectorBundle
    except ImportError:
        from streaming_detector import DetectorBundle
    b = DetectorBundle.load(bundle_path)
    n = 0
    for p in b.probes:
        for arr in (p.weight, p.bias, p.mean, p.scale):
            if arr is not None:
                n += int(np.asarray(arr).size)
    for meta in [b.meta] + list(b.meta_variants.values()):
        if meta is None:
            continue
        for arr in (meta.weight, meta.bias, meta.mean, meta.scale):
            if arr is not None:
                n += int(np.asarray(arr).size)
    return {"elements": n, "bytes": n * 4, "probes": len(b.probes),
            "file": str(bundle_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="…/run1/<model_tag>")
    ap.add_argument("--detector", default="ensemble_pca128v2.pt",
                    help="The proposed detector's bundle, under detectors/")
    ap.add_argument("--mhad-rep", default=None,
                    help="MHAD representation to count (default: every one found)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = Path(args.base)
    out: dict[str, dict] = {}

    ours = base / "detectors" / args.detector
    if ours.exists():
        out["ours"] = ours_size(ours)

    found = {
        "saplma": sorted(base.glob("baselines/**/saplma_best_layer_bundle.joblib")),
        "mind": sorted(base.glob("baselines/**/mind_bundle.joblib")),
        "mhad": sorted(base.glob("baselines/**/mhad.pt")),
    }
    for name, paths in found.items():
        if not paths:
            print(f"[{name}] no bundle found under {base}/baselines")
            continue
        if name == "mhad" and args.mhad_rep:
            paths = [p for p in paths if p.parent.name == args.mhad_rep] or paths
        # One representation per method in the headline number; MHAD's others
        # are listed so the choice is visible.
        per = {}
        for p in paths:
            n, nbytes = count_arrays(load(p))
            per[p.parent.name if name == "mhad" else p.name] = {
                "elements": n, "bytes": nbytes, "file": str(p)}
        key = (args.mhad_rep if name == "mhad" and args.mhad_rep in per
               else next(iter(per)))
        out[name] = {**per[key], "variants": per}

    width = max(len(k) for k in out) if out else 6
    for name, info in out.items():
        mb = info["bytes"] / 1024 ** 2
        print(f"{name:<{width}}  {info['elements']:>12,} params  "
              f"{mb:9.3f} MiB"
              + (f"   ({info['probes']} probes)" if "probes" in info else ""))
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
