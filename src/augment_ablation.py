#!/usr/bin/env python3
"""Add a best single detector and a selected ensemble for every group.

    python -m src.augment_ablation --base <…/run1/<model>> \
        --bundle ablation_v3.pt --split validation --out ablation_v3_sites.pt

The ablation bundle already ensembles *every* detector of a group (all, each
pooling, each site). That answers "what if we did not select", but it is the
wrong comparison for "does ensembling help within one site": averaging all of a
site's detectors dilutes the good ones, so the ensemble looks weaker than it
is. This adds, for each group,

    <group> | single     the group's best detector on development data
    <group> | selected   the EnsemHalDet search restricted to the group,
                         combined by the mean -- the same procedure as the
                         main method, given only that group's detectors

so single and ensemble can be compared on equal terms, per site.

No probe is retrained. The bundle holds every detector with its
standardisation; scoring the development split's stored features reproduces
the matrix the main search saw, and the search is re-run on its columns.
`all | selected` re-runs the main search itself and should land on the main
result -- a built-in check that the reconstruction is faithful.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .ensemble_search import search_ensemble
    from .score_offline import base_scores
    from .streaming_detector import DetectorBundle, MetaModel
except ImportError:
    from ensemble_search import search_ensemble
    from score_offline import base_scores
    from streaming_detector import DetectorBundle, MetaModel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="…/run1/<model_tag>")
    ap.add_argument("--bundle", required=True, help="ablation bundle under detectors/")
    ap.add_argument("--split", default="validation",
                    help="Development split the main search used, e.g. "
                         "validation or validation.official_norefusal")
    ap.add_argument("--out", default=None,
                    help="Output name under detectors/ (default: <bundle>_sites.pt)")
    ap.add_argument("--groups", default="site,all",
                    help="Which groups to add: any of site, pooling, all")
    ap.add_argument("--max-bases", type=int, default=64)
    ap.add_argument("--search-ks", default="1,2,4,8,16,32",
                    help="Subset sizes to try; the main fit's default")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5,
                    help="Cross-validation repeats; 5 matches the main fit's default")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from sklearn.metrics import roc_auc_score

    base = Path(a.base)
    src = base / "detectors" / a.bundle
    out = base / "detectors" / (a.out or src.name.replace(".pt", "_sites.pt"))
    bundle = DetectorBundle.load(src)
    probes = bundle.probes
    names = list(bundle.score_names)

    labels = pd.read_csv(base / a.split / "evaluation_results.csv")
    labels = labels[["sample_id", "detector_label"]].dropna()
    ids = labels["sample_id"].astype(str).tolist()
    Z, kept = base_scores(base / a.split, bundle, ids, verbose=True)
    y = labels.set_index(labels["sample_id"].astype(str)).loc[kept, "detector_label"]
    y = y.astype(int).to_numpy()
    print(f"development matrix: {Z.shape[0]} samples x {Z.shape[1]} detectors "
          f"({y.mean():.1%} positive)")

    # Every variant shares one standardisation; reuse it so the new ones are
    # on exactly the same scale as the existing groups.
    ref = next(iter(bundle.meta_variants.values()))
    common = {"base_names": names, "mean": ref.mean, "scale": ref.scale}
    n = len(names)

    wanted = {g.strip() for g in a.groups.split(",") if g.strip()}
    groups: dict[str, np.ndarray] = {}
    if "all" in wanted:
        groups["all"] = np.ones(n, bool)
    if "pooling" in wanted:
        for pl in sorted({getattr(p, "pooling", "mean") for p in probes}):
            groups[f"pooling={pl}"] = np.array([getattr(p, "pooling", "mean") == pl for p in probes])
    if "site" in wanted:
        for s in sorted({p.site for p in probes}):
            groups[f"site={s}"] = np.array([p.site == s for p in probes])

    dev_auc = np.array([roc_auc_score(y, Z[:, j]) for j in range(n)])
    variants = dict(bundle.meta_variants)
    for g, mask in groups.items():
        idx = np.flatnonzero(mask)
        # single: the group's best detector on development data
        jb = idx[int(np.argmax(dev_auc[idx]))]
        variants[f"{g} | single"] = MetaModel(
            kind="linear", weight=np.eye(n, dtype=np.float32)[jb],
            bias=np.zeros(1, np.float32),
            meta={"group": g, "combiner": "single", "size": 1,
                  "probe": names[jb], "dev_auroc": float(dev_auc[jb])}, **common)

        # selected: the main search, restricted to the group, combined by mean
        sub_names = [names[j] for j in idx]
        sub_sites = [probes[j].site for j in idx]
        winner, _table, _rank = search_ensemble(
            Z[:, idx], y, sub_names, sub_sites, folds=a.folds, repeats=a.repeats,
            seed=a.seed, max_bases=a.max_bases, verbose=False,
            ks=[int(k) for k in a.search_ks.split(",") if k.strip()])
        chosen = idx[sorted(winner.selected)]
        w = np.zeros(n, np.float32)
        w[chosen] = 1.0 / len(chosen)
        variants[f"{g} | selected"] = MetaModel(
            kind="linear", weight=w, bias=np.zeros(1, np.float32),
            meta={"group": g, "combiner": "selected (mean)", "size": int(len(chosen)),
                  "search_winner": f"{winner.strategy} + {winner.meta}",
                  "cv_auroc": float(winner.auroc)}, **common)
        print(f"  {g:<18} single {names[jb]:<28} dev {dev_auc[jb]:.4f}   "
              f"selected {len(chosen):>2} detectors  cv {winner.auroc:.4f}")

    bundle.meta_variants = variants
    bundle.notes = (bundle.notes or "") + " | per-group single and selected ensembles added"
    bundle.save(out)
    print(f"wrote {out}  ({len(variants)} variants)")


if __name__ == "__main__":
    main()
