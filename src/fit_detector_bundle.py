#!/usr/bin/env python3
"""Bridge between the offline (validation) and streaming (test) pipelines.

Two subcommands:

``fit``
    Reads the pooled feature pickles written by the offline run on the
    validation split, sweeps candidate layers for one activation site, picks the
    best by AUROC, and exports a ``DetectorBundle`` ``.pt`` that
    ``eval_hallulens_precisewikiqa.py --detector-config`` can deploy.

    The probe is trained on the *mean-pooled* feature. That is deliberate: for a
    linear probe, the mean of per-token logits equals the logit of the mean
    feature, so a probe fitted here transfers to per-token scoring without any
    retraining and ``det_<name>_mean`` at test time reproduces the offline score.

``aggregate``
    Reads the ``[T, P]`` traces a streaming test run wrote, turns each into a
    fixed-length summary, and (optionally) fits/applies a stacking model on top
    of those summaries. Use this when the plain mean over tokens is not the
    aggregation you want.

Examples
--------
    python fit_detector_bundle.py fit \
        --run-dir runs/valid --site hs --layers 12,16,20,24 \
        --out detectors/hs_l20.pt --model-name meta-llama/Meta-Llama-3.1-8B-Instruct

    python fit_detector_bundle.py aggregate \
        --run-dir runs/test --out runs/test/token_score_features.csv
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .progress import Stage, ensure_unbuffered, log, track
except ImportError:
    from progress import Stage, ensure_unbuffered, log, track

try:  # works both as `python -m src.fit_detector_bundle` and as a script
    from .streaming_detector import (
        DetectorBundle,
        MetaModel,
        ProbeSpec,
        aggregate_token_scores,
        aggregate_token_stats,
        probe_from_sklearn,
    )
except ImportError:
    from streaming_detector import (
        DetectorBundle,
        MetaModel,
        ProbeSpec,
        aggregate_token_scores,
        aggregate_token_stats,
        probe_from_sklearn,
    )


# -----------------------------------------------------------------------------
# Shared IO
# -----------------------------------------------------------------------------

def load_labels(run_dir: Path) -> pd.DataFrame:
    """Read sample_id + detector_label, dropping refusals (label is NaN)."""
    for name in ("evaluation_results.csv", "detector_examples_non_refusal.csv"):
        path = run_dir / name
        if path.exists():
            df = pd.read_csv(path)
            break
    else:
        raise FileNotFoundError(
            f"No evaluation_results.csv / detector_examples_non_refusal.csv in {run_dir}"
        )
    if "detector_label" not in df.columns:
        raise ValueError(f"{path} has no detector_label column")
    df = df[["sample_id", "detector_label"]].dropna()
    df["detector_label"] = df["detector_label"].astype(int)
    return df.reset_index(drop=True)


def load_pooled_feature(feature_dir: Path, sample_id: str, tag: str) -> np.ndarray | None:
    path = feature_dir / f"{sample_id}_{tag}.pkl"
    if not path.exists():
        return None
    with path.open("rb") as f:
        return np.asarray(pickle.load(f), dtype=np.float32)


def load_token_trace(feature_dir: Path, sample_id: str) -> dict[str, Any] | None:
    path = feature_dir / f"{sample_id}_token_scores.pkl"
    if not path.exists():
        return None
    with path.open("rb") as f:
        payload = pickle.load(f)
    stats_path = feature_dir / f"{sample_id}_token_stats.pkl"
    stats = None
    if stats_path.exists():
        with stats_path.open("rb") as f:
            stats = pickle.load(f)["stats"]
    return {
        "sample_id": sample_id,
        "token_scores": payload["scores"],
        "names": payload["names"],
        "token_stats": stats,
    }


# -----------------------------------------------------------------------------
# fit
# -----------------------------------------------------------------------------

def cmd_fit(args: argparse.Namespace) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    run_dir = Path(args.run_dir)
    feature_dir = run_dir / "features"
    tag = f"{args.site}_{args.pooling}"

    labels = load_labels(run_dir)
    feats: list[np.ndarray] = []
    keep_rows: list[int] = []
    for i, sid in enumerate(labels["sample_id"].astype(str)):
        arr = load_pooled_feature(feature_dir, sid, tag)
        if arr is None:
            continue
        feats.append(arr)
        keep_rows.append(i)
    if not feats:
        raise RuntimeError(f"No {tag} pickles found under {feature_dir}")

    X_all = np.stack(feats)          # [N, L, D] or [N, L, H, hd]
    y = labels["detector_label"].to_numpy()[keep_rows]
    n_layers = X_all.shape[1]
    print(f"Loaded {X_all.shape[0]} samples, tensor {X_all.shape}, "
          f"positives {int(y.sum())}/{len(y)}")

    if args.layers:
        candidates = [int(v) if int(v) >= 0 else int(v) + n_layers
                      for v in args.layers.split(",")]
    else:
        candidates = list(range(n_layers))

    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    results = []
    for layer in candidates:
        Xl = X_all[:, layer]
        Xl = Xl.reshape(Xl.shape[0], -1)          # flattens heads if present
        aucs = []
        for tr, te in cv.split(Xl, y):
            sc = StandardScaler().fit(Xl[tr])
            clf = LogisticRegression(
                C=args.C, max_iter=args.max_iter, class_weight="balanced"
            ).fit(sc.transform(Xl[tr]), y[tr])
            aucs.append(roc_auc_score(y[te], clf.decision_function(sc.transform(Xl[te]))))
        mean_auc = float(np.mean(aucs))
        results.append((layer, mean_auc, float(np.std(aucs))))
        print(f"  layer {layer:>3}: AUROC {mean_auc:.4f} (+/- {np.std(aucs):.4f})")

    best_layer, best_auc, best_std = max(results, key=lambda r: r[1])
    print(f"\nBest layer: {best_layer} (AUROC {best_auc:.4f} +/- {best_std:.4f})")

    Xb = X_all[:, best_layer].reshape(X_all.shape[0], -1)
    scaler = StandardScaler().fit(Xb)
    clf = LogisticRegression(
        C=args.C, max_iter=args.max_iter, class_weight="balanced"
    ).fit(scaler.transform(Xb), y)

    probe = probe_from_sklearn(
        name=args.name or f"{args.site}_l{best_layer}",
        site=args.site,
        layers=[best_layer],
        classifier=clf,
        scaler=scaler,
        meta={
            "cv_auroc": best_auc,
            "cv_auroc_std": best_std,
            "n_train": int(len(y)),
            "trained_on": f"{args.site}_{args.pooling}",
            "run_dir": str(run_dir),
        },
    )
    bundle = DetectorBundle(
        probes=[probe],
        include_eos=args.include_eos,
        score_last_token=not args.no_score_last_token,
        model_name=args.model_name,
        notes=(
            f"Fitted on {args.pooling}-pooled {args.site} features from {run_dir}. "
            "Linear probe: mean over per-token logits == logit of mean feature."
        ),
    )
    out = bundle.save(args.out)
    print(f"\nWrote {out}")
    print(bundle.describe())

    sweep_path = Path(args.out).with_suffix(".layer_sweep.json")
    sweep_path.write_text(json.dumps(
        [{"layer": l, "auroc": a, "std": s} for l, a, s in results], indent=2
    ))
    print(f"Layer sweep -> {sweep_path}")


# -----------------------------------------------------------------------------
# fit-ensemble
# -----------------------------------------------------------------------------

def load_site_matrix(
    feature_dir: Path,
    sample_ids: list[str],
    tag: str,
    cache: bool = True,
) -> tuple[np.ndarray, list[int]]:
    """Stack ``[L, ...]`` pooled features for one site into ``[N, L, D]``.

    Per-head tensors are flattened to ``D = num_heads * head_dim`` so every site
    presents the same interface. Kept in float16 — the precision the pickles
    were written in — because all sites at once would otherwise be tens of
    gigabytes.

    Unpickling thousands of small files costs far more than the fit that follows,
    so the stacked array is cached next to them and reused. Delete
    ``features_cache/`` to force a rebuild.
    """
    cache_dir = feature_dir.parent / "features_cache"
    cache_npy = cache_dir / f"{tag}.npy"
    cache_ids = cache_dir / f"{tag}.ids.json"
    if cache and cache_npy.exists() and cache_ids.exists():
        cached_ids = json.loads(cache_ids.read_text())
        if cached_ids["requested"] == sample_ids:
            log(f"cache hit: {cache_npy.name}", 1)
            return np.load(cache_npy, mmap_mode=None), cached_ids["keep"]

    log(f"reading {len(sample_ids)} {tag} pickles from {feature_dir}", 1)
    rows: list[np.ndarray] = []
    keep: list[int] = []
    for i, sid in enumerate(track(sample_ids, label=f"{tag} pickles")):
        path = feature_dir / f"{sid}_{tag}.pkl"
        if not path.exists():
            continue
        with path.open("rb") as f:
            arr = np.asarray(pickle.load(f))
        flat = arr.reshape(arr.shape[0], -1)
        # Downcast only when float16 can actually hold the values. Casting
        # blindly is how a stored float32 feature becomes inf on the way in,
        # which then shows up as a probe that trains to NaN.
        if flat.dtype != np.float16:
            as16 = flat.astype(np.float16)
            flat = flat.astype(np.float32) if not np.isfinite(as16).all() else as16
        rows.append(flat)
        keep.append(i)
    if not rows:
        raise RuntimeError(f"No {tag} pickles under {feature_dir}")
    if len({r.dtype for r in rows}) > 1:
        rows = [r.astype(np.float32) for r in rows]
    stacked = np.stack(rows)

    # Non-finite features produce probes whose loss is NaN from the first
    # iteration and an AUROC call that dies hundreds of lines later. Name the
    # layers here instead.
    if not np.isfinite(stacked).all():
        bad = ~np.isfinite(stacked)
        per_layer = bad.any(axis=2).sum(axis=0) if stacked.ndim == 3 else None
        worst = (np.argsort(-per_layer)[:8].tolist()
                 if per_layer is not None else [])
        raise RuntimeError(
            f"{tag}: {int(bad.any(axis=(1, 2)).sum())} of {stacked.shape[0]} "
            f"samples contain non-finite values"
            + (f"; worst layers {worst} "
               f"(samples affected: {[int(per_layer[l]) for l in worst]})"
               if worst else "")
            + ". These features were most likely stored in float16 and "
              "overflowed its 65504 limit. Re-extract this model's features "
              "with the updated eval script, which falls back to float32."
        )
    if len(keep) < len(sample_ids):
        log(f"{len(sample_ids) - len(keep)} of {len(sample_ids)} samples had no "
            f"{tag} file and were skipped", 1)

    if cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_npy, stacked)
        cache_ids.write_text(json.dumps({"requested": sample_ids, "keep": keep}))
        log(f"cached to {cache_npy.name} ({stacked.nbytes / 1024**3:.2f} GiB)", 1)
    return stacked, keep


def to_probe_major(Xtr: np.ndarray, layers: list[int], n_heads: int | None):
    """[N, L, D] -> probe-major, one probe per layer or per (layer, slice).

    Per-head is the granularity attention probing actually wants: a single head
    can carry a signal that is invisible once all heads are concatenated into
    one 3584-dim vector and handed to one regression. It also multiplies the
    probe count by the head count, which is why the fit is batched and the
    streaming side gathers rather than loops.
    """
    sub = Xtr[:, layers]                      # [N, L', D]
    n, n_layers, dim = sub.shape
    if n_heads is None:
        return np.ascontiguousarray(sub.transpose(1, 0, 2)), None
    if dim % n_heads:
        raise ValueError(f"feature width {dim} not divisible by {n_heads} heads")
    head_dim = dim // n_heads
    reshaped = sub.reshape(n, n_layers, n_heads, head_dim)
    # [L', H, N, hd] -> probe-major [L'*H, N, hd]
    pm = np.ascontiguousarray(reshaped.transpose(1, 2, 0, 3)).reshape(
        n_layers * n_heads, n, head_dim)
    slots = [(l, h) for l in layers for h in range(n_heads)]
    return pm, slots


def pca_basis(X, k: int, q_extra: int = 16):
    """Per-probe PCA basis from probe-major data, on the GPU.

    ``X`` is ``[P, N, D]``; returns the per-probe centre ``[P, D]`` and the top-k
    components ``[P, D, k]``. Randomised SVD rather than a full decomposition:
    only the leading directions are wanted and D is in the thousands.

    torch is imported here rather than at module scope: the sklearn backend and
    the aggregate subcommand must keep working on a machine without it.
    """
    import torch

    centre = X.mean(dim=1)                                  # [P, D]
    Xc = X - centre[:, None, :]
    q = min(X.shape[2], X.shape[1], k + q_extra)
    _, _, V = torch.pca_lowrank(Xc, q=q, center=False)      # V: [P, D, q]
    return centre, V[:, :, :k].contiguous()


def fit_site_probes(
    Xtr: np.ndarray,     # [N, L, D] float16
    ytr: np.ndarray,     # [N]
    layers: list[int],
    *,
    backend: str,
    n_heads: int | None = None,
    C: float,
    max_iter: int,
    device: str = "auto",
    fit_dtype: str = "float32",
    pca_dim: int = 0,
    tol: float = 1e-4,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit one probe per requested layer. Returns ``(weight, bias, mean, scale)``.

    ``backend="torch"`` fits every layer of the site in one batched
    optimization; ``backend="sklearn"`` loops. The two agree to solver tolerance
    (identical AUROC, and identical coefficients when both are run tight), so
    the choice is purely about speed on the hardware at hand.
    """
    if backend == "torch":
        import torch

        try:
            from .gpu_logreg import estimate_memory_gb, fit_logistic_batch, pick_device
        except ImportError:
            from gpu_logreg import estimate_memory_gb, fit_logistic_batch, pick_device

        dev = pick_device(device)
        work_dtype = {"float16": torch.float16, "float32": torch.float32,
                      "float64": torch.float64}[fit_dtype]
        n = Xtr.shape[0]
        # Probe-major and contiguous: that layout is what lets the objective be
        # two plain batched GEMMs instead of a strided gather every iteration.
        probe_major, _slots = to_probe_major(Xtr, layers, n_heads)
        n_probes, _, dim = probe_major.shape
        if verbose:
            print(f"    torch backend on {dev}: [{n_probes}, {n}, {dim}] "
                  f"~{estimate_memory_gb(n, n_probes, dim, work_dtype.itemsize, True):.2f} GiB")
        Xt = torch.as_tensor(probe_major).to(dev).to(work_dtype)
        del probe_major

        # PCA is applied here and folded back into the weights below, so it
        # costs nothing at inference: for a linear probe,
        #   w . V(x - c) + b  ==  (V^T w) . (x - c) + b,
        # one dot product either way. What it buys is statistical — a 4096-wide
        # probe fitted on a few thousand development rows has more parameters
        # than samples, and restricting it to the leading directions puts hs,
        # ffn and attn_block on the same footing as the 128-wide per-head
        # probes they are competing against in the search.
        basis = centre = None
        if pca_dim and dim > pca_dim:
            t0 = time.perf_counter()
            centre, basis = pca_basis(Xt.float(), pca_dim)
            Xt = torch.bmm(Xt.float() - centre[:, None, :], basis).to(work_dtype)
            if verbose:
                print(f"    PCA {dim} -> {pca_dim} per probe "
                      f"in {time.perf_counter() - t0:.1f}s")

        res = fit_logistic_batch(
            Xt, ytr, C=C, class_weight="balanced", max_iter=max_iter,
            tol=tol, work_dtype=work_dtype, inplace=True, verbose=verbose,
        )
        del Xt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if verbose and not res.converged.all():
            print(f"    note: {int((~res.converged).sum())}/{n_probes} probes hit the "
                  f"iteration/precision floor (max grad {res.grad_norm.max():.2e})")

        if basis is None:
            return res.weight, res.bias, res.mean, res.scale

        # Fold the projection and the reduced-space standardisation into a
        # single weight vector over the original features.
        w_r = torch.as_tensor(res.weight, device=basis.device, dtype=torch.float32)
        m_r = torch.as_tensor(res.mean, device=basis.device, dtype=torch.float32)
        s_r = torch.as_tensor(res.scale, device=basis.device, dtype=torch.float32)
        w_scaled = w_r / s_r                                   # [P, k]
        w_full = torch.bmm(basis, w_scaled[:, :, None]).squeeze(-1)   # [P, D]
        bias = (torch.as_tensor(res.bias, device=basis.device, dtype=torch.float32)
                - (m_r * w_scaled).sum(dim=1))
        to_np = lambda t: t.detach().cpu().numpy().astype(np.float32)
        return (to_np(w_full), to_np(bias), to_np(centre),
                np.ones_like(to_np(centre)))

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if pca_dim:
        raise SystemExit("--pca-dim requires --backend torch")
    weights, biases, means, scales = [], [], [], []
    pm, _ = to_probe_major(Xtr, layers, n_heads)
    for j in range(pm.shape[0]):
        x = pm[j].astype(np.float32)
        scaler = StandardScaler().fit(x)
        clf = LogisticRegression(
            C=C, max_iter=max_iter, class_weight="balanced"
        ).fit(scaler.transform(x), ytr)
        weights.append(clf.coef_.reshape(-1).astype(np.float32))
        biases.append(float(clf.intercept_[0]))
        means.append(scaler.mean_.astype(np.float32))
        scales.append(scaler.scale_.astype(np.float32))
    return (np.stack(weights), np.array(biases, dtype=np.float32),
            np.stack(means), np.stack(scales))


def _repeated_oof_auc(estimator, Z, y, folds: int, repeats: int, seed: int) -> tuple[float, float]:
    """Mean and std of out-of-fold AUROC over several CV repeats.

    A single 5-fold split on a couple of hundred samples has enough variance to
    reorder candidates by chance, which is exactly how you end up shipping a
    meta-model that is worse than the plain mean. Repeating the split makes the
    comparison stable enough to pick on.
    """
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    aucs = []
    for r in range(repeats):
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed + r)
        try:
            oof = cross_val_predict(
                clone(estimator), Z, y, cv=cv, method="predict_proba"
            )[:, 1]
        except Exception:
            return float("nan"), float("nan")
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs)), float(np.std(aucs))


def _cv_best_single_auc(
    Zs: np.ndarray, y: np.ndarray, args: argparse.Namespace
) -> tuple[float, float]:
    """AUROC of the 'pick the best base detector' rule, under the same CV."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    aucs = []
    for r in range(args.meta_repeats):
        cv = StratifiedKFold(n_splits=args.folds, shuffle=True,
                             random_state=args.seed + r)
        oof = np.zeros(len(y), dtype=np.float32)
        for tr, te in cv.split(Zs, y):
            if len(set(y[tr])) < 2:
                continue
            scores = [roc_auc_score(y[tr], Zs[tr, j]) for j in range(Zs.shape[1])]
            oof[te] = Zs[te, int(np.argmax(scores))]
        if len(set(y)) > 1:
            aucs.append(roc_auc_score(y, oof))
    if not aucs:
        return float("nan"), float("nan")
    return float(np.mean(aucs)), float(np.std(aucs))


def build_ablation_bundle(probes, Z, y, names, args) -> None:
    """Write a bundle holding every detector plus one combiner per ablation.

    Each ablation is an ensemble over a fixed group of detectors -- all of one
    pooling, all of one site, or all of them -- combined by mean, stacking and
    vote, plus the single detector that was best on development data. Groups
    are expressed as masks over one shared set of probes, so a single offline
    pass scores every ablation at once.

    None of this is selected on the test set: the groups are defined in
    advance, and the stacking weights and vote thresholds are fitted on the
    development rows only.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    try:
        from .ensemble_search import MajorityVote
    except ImportError:
        from ensemble_search import MajorityVote

    scaler = StandardScaler().fit(Z)
    Zs = scaler.transform(Z)
    n = Z.shape[1]
    common = {"base_names": list(names),
              "mean": scaler.mean_.astype(np.float32),
              "scale": scaler.scale_.astype(np.float32)}
    thresholds = MajorityVote().fit(Zs, y).thresholds_.astype(np.float32)

    groups: dict[str, np.ndarray] = {"all": np.ones(n, bool)}
    for pooling in sorted({p.pooling for p in probes}):
        groups[f"pooling={pooling}"] = np.array([p.pooling == pooling for p in probes])
    for site in sorted({p.site for p in probes}):
        groups[f"site={site}"] = np.array([p.site == site for p in probes])

    variants: dict[str, MetaModel] = {}
    for gname, mask in groups.items():
        k = int(mask.sum())
        if k == 0:
            continue
        w = np.where(mask, 1.0 / k, 0.0).astype(np.float32)
        variants[f"{gname} | mean"] = MetaModel(
            kind="linear", weight=w, bias=np.zeros(1, np.float32),
            meta={"group": gname, "combiner": "mean", "size": k}, **common)
        variants[f"{gname} | vote"] = MetaModel(
            kind="vote", weight=thresholds, bias=mask.astype(np.float32),
            meta={"group": gname, "combiner": "vote", "size": k}, **common)
        # Stacking over a group that can have more detectors than development
        # rows: strong regularisation is not optional here.
        c = 0.003 if k > Zs.shape[0] / 4 else 0.03
        try:
            est = LogisticRegression(C=c, max_iter=args.max_iter,
                                     class_weight="balanced").fit(Zs[:, mask], y)
            wfull = np.zeros(n, np.float32)
            wfull[mask] = est.coef_.reshape(-1)
            variants[f"{gname} | stack"] = MetaModel(
                kind="linear", weight=wfull,
                bias=np.asarray(est.intercept_, np.float32),
                meta={"group": gname, "combiner": f"stack C={c:g}", "size": k},
                **common)
        except Exception as exc:
            log(f"  ablation {gname} | stack skipped: {exc}", 1)

    dev_auc = [roc_auc_score(y, Z[:, j]) for j in range(n)]
    jb = int(np.argmax(dev_auc))
    variants["single"] = MetaModel(
        kind="linear", weight=np.eye(n, dtype=np.float32)[jb],
        bias=np.zeros(1, np.float32),
        meta={"group": "single", "combiner": "none", "size": 1,
              "probe": names[jb], "dev_auroc": float(dev_auc[jb])}, **common)

    bundle = DetectorBundle(probes=list(probes), meta=variants["all | mean"],
                            meta_variants=variants,
                            include_eos=resolve_include_eos(args),
                            model_name=args.model_name,
                            notes="Ablation bundle: every detector, one combiner "
                                  "per group. Offline scoring only.")
    bundle.save(args.ablation_out)
    log(f"ablation bundle: {n} detectors, {len(variants)} ensembles "
        f"-> {args.ablation_out}")


def run_subset_search(Z, y, names, probes, base_report, args, Zdep=None):
    """Search which detectors to keep, then drop the rest from the bundle.

    Pruning is not just a quality measure: probes that survive are the only ones
    hooked at test time, so keeping 12 of 128 also removes 90% of the per-token
    detection work.
    """
    try:
        from .ensemble_search import search_ensemble
    except ImportError:
        from ensemble_search import search_ensemble
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    sites = [p.site for p in probes]
    ks = [int(v) for v in args.search_ks.split(",")] if args.search_ks else None
    winner, table, ranking = search_ensemble(
        Z, y, names, sites, folds=args.folds, repeats=args.meta_repeats,
        seed=args.seed, ks=ks, quick=args.search_quick, n_jobs=args.search_jobs,
        samples_per_base=args.samples_per_base, max_bases=args.max_bases,
    )

    # Ablations need every detector, not only the selected ones, so they are
    # built from the full matrix here, before the bundle is pruned for
    # streaming. They are written to a separate file and scored offline only.
    if getattr(args, "ablation_out", None):
        build_ablation_bundle(probes, Z, y, names, args)

    keep = sorted(winner.selected)
    probes = [probes[j] for j in keep]
    Z = Z[:, keep]
    if Zdep is not None:
        Zdep = Zdep[:, keep]
    names = [names[j] for j in keep]
    log(f"kept {len(keep)} of {len(ranking['ranking'])} base detectors "
        f"(mean pairwise |corr| across all was "
        f"{ranking['mean_pairwise_corr']:.2f})")

    scaler = StandardScaler().fit(Z)
    Zs = scaler.transform(Z)
    info = {"valid_auroc": winner.auroc, "valid_auroc_std": winner.std,

            "kind": f"{winner.strategy}+{winner.meta}", "n_valid": int(len(y)),
            "n_base_before": len(ranking["ranking"]), "n_base_after": len(keep)}
    common = {"base_names": names,
              "mean": scaler.mean_.astype(np.float32),
              "scale": scaler.scale_.astype(np.float32)}

    if winner.meta == "vote":
        try:
            from .ensemble_search import MajorityVote
        except ImportError:
            from ensemble_search import MajorityVote
        mv0 = MajorityVote().fit(Zs, y)
        meta = MetaModel(kind="vote", weight=mv0.thresholds_.astype(np.float32),
                         bias=np.ones(len(keep), dtype=np.float32),
                         meta=info, **common)
    elif winner.meta == "mean":
        meta = MetaModel(kind="linear",
                         weight=np.full(len(keep), 1.0 / len(keep), dtype=np.float32),
                         bias=np.zeros(1, dtype=np.float32), meta=info, **common)
    else:
        try:  # same fallback as the import at the top of this function
            from .ensemble_search import build_metas
        except ImportError:
            from ensemble_search import build_metas
        est = build_metas(args.seed, args.max_iter, args.search_quick)[winner.meta]()
        est.fit(Zs, y)
        if isinstance(est, LogisticRegression):
            meta = MetaModel(kind="linear",
                             weight=np.asarray(est.coef_, np.float32).reshape(-1),
                             bias=np.asarray(est.intercept_, np.float32),
                             meta=info, **common)
        else:
            meta = MetaModel(kind="sklearn", estimator_bytes=pickle.dumps(est),
                             meta=info, **common)

    # Three combiners over the same selected detectors, all fitted on the
    # development set. Reporting only the search's winner hides whether the
    # ensemble is doing anything: "stack" has to be an actually fitted model
    # even when the search preferred averaging, and the single-probe reference
    # has to be chosen here rather than on the test set, or its number is the
    # maximum over the detectors measured on the same data it is scored on.
    variants: dict[str, MetaModel] = {}
    common_v = {"base_names": names,
                "mean": scaler.mean_.astype(np.float32),
                "scale": scaler.scale_.astype(np.float32)}
    variants["mean"] = MetaModel(
        kind="linear", weight=np.full(len(keep), 1.0 / len(keep), dtype=np.float32),
        bias=np.zeros(1, dtype=np.float32),
        meta={"kind": "mean"}, **common_v)

    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    best_c, best_auc = None, -np.inf
    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for c in (0.003, 0.03, 0.3, 3.0):
        est = LogisticRegression(C=c, max_iter=args.max_iter,
                                 class_weight="balanced")
        try:
            oof = cross_val_predict(est, Zs, y, cv=cv, method="predict_proba")[:, 1]
            auc = float(roc_auc_score(y, oof))
        except Exception:
            continue
        if auc > best_auc:
            best_c, best_auc = c, auc
    if best_c is not None:
        est = LogisticRegression(C=best_c, max_iter=args.max_iter,
                                 class_weight="balanced").fit(Zs, y)
        variants["stack"] = MetaModel(
            kind="linear",
            weight=np.asarray(est.coef_, np.float32).reshape(-1),
            bias=np.asarray(est.intercept_, np.float32),
            meta={"kind": f"logistic_C{best_c:g}", "dev_auroc": best_auc},
            **common_v)

    # The single detector that looked best on development data, frozen.
    dev_auc = [roc_auc_score(y, Z[:, j]) if len(set(y.tolist())) > 1 else 0.5
               for j in range(Z.shape[1])]
    j_best = int(np.argmax(dev_auc))
    w_one = np.zeros(len(keep), dtype=np.float32)
    w_one[j_best] = 1.0
    variants["single"] = MetaModel(
        kind="linear", weight=w_one, bias=np.zeros(1, dtype=np.float32),
        meta={"kind": "single", "probe": names[j_best],
              "dev_auroc": float(dev_auc[j_best])}, **common_v)
    try:
        from .ensemble_search import MajorityVote
    except ImportError:
        from ensemble_search import MajorityVote
    mv = MajorityVote().fit(Zs, y)
    variants["vote"] = MetaModel(
        kind="vote", weight=mv.thresholds_.astype(np.float32),
        bias=np.ones(len(keep), dtype=np.float32),
        meta={"kind": "vote"}, **common_v)

    log(f"combiners stored: mean, vote, stack ({variants['stack'].meta['kind'] if 'stack' in variants else 'n/a'}), "
        f"single ({names[j_best]}, dev AUROC {dev_auc[j_best]:.4f})")
    args._meta_variants = variants

    args._search_table = [
        {"strategy": c.strategy, "meta": c.meta, "auroc": c.auroc,
         "std": c.std, "n_selected": c.n_selected} for c in table[:40]
    ]
    args._ranking = ranking
    return probes, Z, names, meta, winner.auroc


def select_meta_model(
    Z: np.ndarray,
    y: np.ndarray,
    names: list[str],
    base_report: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[MetaModel, float]:
    """Choose the stacking layer by repeated out-of-fold AUROC.

    Candidates include the two trivial ones — the plain mean of base scores and
    the single best base detector. Those are not filler: with few validation
    samples and strongly correlated base outputs (adjacent layers of one site
    are nearly the same signal), a fitted meta-model frequently loses to them,
    and shipping a fitted model that is worse than averaging would be a silent
    regression. The search makes that visible and picks whichever actually wins.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(Z)
    Zs = scaler.transform(Z)
    n, n_base = Z.shape

    # --- reference points ----------------------------------------------------
    mean_auc = float(roc_auc_score(y, Zs.mean(axis=1)))
    best_base = max(
        base_report,
        key=lambda r: r["valid_auroc"] if r["valid_auroc"] == r["valid_auroc"] else -1,
    )

    # "Pick the best base detector" is itself a fitting procedure: choosing the
    # argmax over P detectors on the same data it is scored on is optimistic by
    # exactly the amount that makes a real meta-model look bad. Score it under
    # the same CV as everything else — select on the training folds, evaluate on
    # the held-out fold.
    sel_auc, sel_std = _cv_best_single_auc(Zs, y, args)

    print(f"\nBest single base detector : {best_base['name']} "
          f"AUROC {best_base['valid_auroc']:.4f} (in-sample selection)")
    print(f"Plain mean of base scores : AUROC {mean_auc:.4f}")

    table: list[dict[str, Any]] = [
        {"name": "mean", "auroc": mean_auc, "std": 0.0, "fitted": False},
        {"name": f"best_single({best_base['name']})",
         "auroc": sel_auc, "std": sel_std, "fitted": False},
    ]

    # --- fitted candidates ---------------------------------------------------
    candidates: dict[str, Any] = {}
    if args.meta in ("auto", "logistic"):
        grid = ([0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
                if args.meta == "auto" else [args.meta_C])
        for c in grid:
            candidates[f"logistic_C{c:g}"] = LogisticRegression(
                C=c, max_iter=args.max_iter, class_weight="balanced"
            )
    if args.meta == "auto":
        # L1 picks a few layers instead of spreading weight over correlated ones.
        for c in [0.03, 0.1, 0.3, 1.0]:
            candidates[f"logistic_l1_C{c:g}"] = LogisticRegression(
                C=c, penalty="l1", solver="liblinear",
                max_iter=args.max_iter, class_weight="balanced",
            )
    if args.meta in ("auto", "gbm"):
        from sklearn.ensemble import GradientBoostingClassifier
        candidates["gbm"] = GradientBoostingClassifier(random_state=args.seed)
        if args.meta == "auto":
            candidates["gbm_shallow"] = GradientBoostingClassifier(
                random_state=args.seed, max_depth=2, n_estimators=80,
                learning_rate=0.05,
            )

    print(f"\nMeta-model search ({args.meta_repeats} x {args.folds}-fold on "
          f"{n} samples, {n_base} inputs):")
    fitted: dict[str, Any] = {}
    for name, est in candidates.items():
        auc, std = _repeated_oof_auc(est, Zs, y, args.folds, args.meta_repeats, args.seed)
        table.append({"name": name, "auroc": auc, "std": std, "fitted": True})
        fitted[name] = est
        print(f"  {name:<22}: OOF AUROC {auc:.4f} +/- {std:.4f}")

    ranked = sorted(
        table, key=lambda r: r["auroc"] if r["auroc"] == r["auroc"] else -1, reverse=True
    )
    winner = ranked[0]
    print(f"\nSelected: {winner['name']} (AUROC {winner['auroc']:.4f})")
    runner_up = ranked[1]
    if winner["auroc"] - runner_up["auroc"] < max(winner["std"], 0.005):
        print(f"  note: within noise of {runner_up['name']} "
              f"({runner_up['auroc']:.4f}); the choice is not well separated")

    args._meta_table = table  # picked up by the caller for the JSON report

    # --- build the MetaModel -------------------------------------------------
    common = {
        "base_names": names,
        "mean": scaler.mean_.astype(np.float32),
        "scale": scaler.scale_.astype(np.float32),
    }
    info = {"valid_auroc": winner["auroc"], "valid_auroc_std": winner["std"],
            "kind": winner["name"], "n_valid": int(n),
            "candidates": {r["name"]: r["auroc"] for r in table}}

    if winner["name"] == "mean":
        # Averaging standardised base scores is itself a linear model.
        return MetaModel(
            kind="linear",
            weight=np.full(n_base, 1.0 / n_base, dtype=np.float32),
            bias=np.zeros(1, dtype=np.float32),
            meta=info, **common,
        ), winner["auroc"]

    if winner["name"].startswith("best_single"):
        w = np.zeros(n_base, dtype=np.float32)
        w[names.index(best_base["name"])] = 1.0
        return MetaModel(
            kind="linear", weight=w, bias=np.zeros(1, dtype=np.float32),
            meta=info, **common,
        ), winner["auroc"]

    est = fitted[winner["name"]]
    est.fit(Zs, y)
    if isinstance(est, LogisticRegression):
        return MetaModel(
            kind="linear",
            weight=np.asarray(est.coef_, dtype=np.float32).reshape(-1),
            bias=np.asarray(est.intercept_, dtype=np.float32),
            meta=info, **common,
        ), winner["auroc"]
    return MetaModel(
        kind="sklearn", estimator_bytes=pickle.dumps(est), meta=info, **common,
    ), winner["auroc"]


def crossfit_base_scores(
    X: np.ndarray,      # [N, L, D] float16, train+valid concatenated
    y: np.ndarray,      # [N]
    layers: list[int],
    args: argparse.Namespace,
    n_heads: int | None = None,
) -> np.ndarray:
    """Out-of-fold base scores for every sample, via K-fold cross-fitting.

    The default setup trains bases on `train` and the meta-model on `valid`,
    which leaves the meta-model with only as many rows as `valid` has samples —
    a couple of hundred here, against a base detector count in the dozens. That
    is not enough to fit anything stable.

    Cross-fitting instead trains the bases K times on K-1 folds and predicts the
    held-out fold, so every sample in train+valid contributes one unbiased row
    to the stacking matrix. It costs K extra base fits per site, which the
    batched GPU backend makes cheap.
    """
    from sklearn.model_selection import StratifiedKFold

    n = X.shape[0]
    n_probes = len(layers) * (n_heads or 1)
    Z = np.zeros((n, n_probes), dtype=np.float32)
    cv = StratifiedKFold(n_splits=args.stack_folds, shuffle=True, random_state=args.seed)
    for k, (tr, te) in enumerate(cv.split(np.zeros(n), y)):
        W, B, M, S = fit_site_probes(
            X[tr], y[tr], layers, n_heads=n_heads,
            backend=args.backend, C=args.C, max_iter=args.max_iter,
            device=args.device, fit_dtype=args.fit_dtype,
            pca_dim=args.pca_dim, verbose=False,
        )
        pm_te, _ = to_probe_major(X[te], layers, n_heads)
        for j in range(n_probes):
            x = pm_te[j].astype(np.float32)
            Z[te, j] = ((x - M[j]) / S[j]) @ W[j] + B[j]
        del pm_te
        log(f"cross-fit fold {k + 1}/{args.stack_folds} done", 2)
    return Z


def resolve_include_eos(args: argparse.Namespace) -> bool:
    """Match the token set the offline features were pooled over.

    The offline mask is ``answer_ids != pad_token_id``. Where the tokenizer has
    no pad token the loader sets ``pad = eos``, so that expression also drops
    EOS; where pad and eos are distinct tokens it keeps EOS. The streaming path
    therefore has to follow the tokenizer, not a fixed choice, or the two paths
    average over token sets that differ by one element.
    """
    if args.include_eos != "auto":
        return args.include_eos == "true"
    if not args.model_name:
        log("--include-eos auto needs --model-name to inspect the tokenizer; "
            "assuming False")
        return False
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_name)
    except Exception as exc:
        log(f"could not load the tokenizer for {args.model_name} ({exc}); "
            "assuming include_eos=False")
        return False
    pad, eos = tok.pad_token_id, tok.eos_token_id
    distinct = pad is not None and eos is not None and pad != eos
    log(f"tokenizer pad={pad} eos={eos} -> include_eos={distinct} "
        f"({'kept' if distinct else 'dropped'} by the offline mask)")
    return bool(distinct)


def cmd_fit_ensemble(args: argparse.Namespace) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler

    train_dir = Path(args.train_run_dir)
    valid_dir = Path(args.valid_run_dir)
    sites = [s.strip() for s in args.sites.split(",") if s.strip()]

    ensure_unbuffered()
    train_labels = load_labels(train_dir)
    valid_labels = load_labels(valid_dir)
    log(f"train: {len(train_labels)} labelled samples | "
        f"valid: {len(valid_labels)} labelled samples")
    log(f"sites={sites} layers={args.layers} stride={args.layer_stride} "
        f"attn_head_mode={args.attn_head_mode} stack_on={args.stack_on} "
        f"search={args.search}")

    probes: list = []
    valid_columns: list[np.ndarray] = []
    base_report: list[dict[str, Any]] = []
    valid_keep_mask: np.ndarray | None = None
    y_meta_ref: np.ndarray | None = None
    # Same rows as valid_columns, but scored with the bases that will ship.
    deployed_columns: list[np.ndarray] = []

    poolings = [p.strip() for p in args.poolings.split(",") if p.strip()]
    pairs = [(s_, p_) for s_ in sites for p_ in poolings]
    for site_i, (site, pooling) in enumerate(pairs, 1):
        log(f"### {site_i}/{len(pairs)}: {site} ({pooling})")
        tag = f"{site}_{pooling}"
        Xtr, keep_tr = load_site_matrix(train_dir / "features", 
                                        train_labels["sample_id"].astype(str).tolist(), tag)
        ytr = train_labels["detector_label"].to_numpy()[keep_tr]
        Xva, keep_va = load_site_matrix(valid_dir / "features",
                                        valid_labels["sample_id"].astype(str).tolist(), tag)
        yva = valid_labels["detector_label"].to_numpy()[keep_va]

        if valid_keep_mask is None:
            valid_keep_mask = np.asarray(keep_va)
        elif not np.array_equal(valid_keep_mask, np.asarray(keep_va)):
            raise RuntimeError(
                f"Site {site!r} has a different set of validation samples than the "
                "previous sites; the stacking matrix would be misaligned. "
                "Re-run the offline extraction so every site covers the same ids."
            )

        n_layers = Xtr.shape[1]
        layers = parse_layers(args.layers, n_layers, args.layer_stride)
        log(f"{site}: train tensor {Xtr.shape}, valid {Xva.shape}", 1)

        # One probe per (layer, head) for attention, unless asked otherwise.
        per_head = (site == "attn_head" and args.attn_head_mode == "per-head")
        n_heads = args.num_heads if per_head else None
        # Slice the residual-stream sites the same way attention is already
        # sliced. Without this, hs/ffn/attn_block enter the search as single
        # 4096-dim probes while attention contributes hundreds of 128-dim ones,
        # and the search's preference for attention could just as well be a
        # preference for the better-conditioned candidate.
        group_size = 0
        if site != "attn_head" and args.group_dim:
            group_size = int(args.group_dim)
            width = Xtr.shape[2]
            if width % group_size:
                raise SystemExit(
                    f"--group-dim {group_size} does not divide the {site} width "
                    f"{width}")
            n_heads = width // group_size
            per_head = True
        if per_head and not n_heads:
            raise SystemExit(
                "--attn-head-mode per-head needs --num-heads (28 for "
                "Qwen2.5-7B, 32 for Llama-3.1-8B)")
        slots = ([(l, h) for l in layers for h in range(n_heads)] if per_head
                 else [(l, None) for l in layers])
        if group_size:
            log(f"{site}: {Xtr.shape[2]} dims -> {n_heads} slices of "
                f"{group_size}, {len(slots)} probes", 1)

        with Stage(f"{site}: fitting {len(slots)} base probes", 1):
            W, B, M, S = fit_site_probes(
                Xtr, ytr, layers, n_heads=n_heads,
                backend=args.backend, C=args.C, max_iter=args.max_iter,
                device=args.device, fit_dtype=args.fit_dtype,
                pca_dim=(0 if per_head else args.pca_dim), verbose=True,
            )

        # Validation scores are always computed, because they are the honest
        # per-detector report even when stacking uses a different matrix.
        pm_va, _ = to_probe_major(Xva, layers, n_heads)
        Zva = np.zeros((Xva.shape[0], len(slots)), dtype=np.float32)
        for j in range(len(slots)):
            xva = pm_va[j].astype(np.float32)
            Zva[:, j] = ((xva - M[j]) / S[j]) @ W[j] + B[j]
        del pm_va

        if args.stack_on == "train+valid":
            log(f"{site}: cross-fitting base scores over train+valid "
                f"({args.stack_folds} folds)", 1)
            X_all = np.concatenate([Xtr, Xva], axis=0)
            y_all = np.concatenate([ytr, yva])
            Zstack = crossfit_base_scores(X_all, y_all, layers, args,
                                          n_heads=n_heads)
            # The meta-model is fitted on out-of-fold base scores, but the
            # bases that actually ship were trained on the whole pool and
            # produce systematically different numbers: less noisy, and on a
            # different scale. The gap grows with the number of bases, which is
            # why keeping every detector looked best in cross-validation and
            # then lost the most on test. Scoring the pool with the deployed
            # bases gives the statistics needed to line the two up.
            pm_all, _ = to_probe_major(X_all, layers, n_heads)
            Zdep = np.zeros((X_all.shape[0], len(slots)), dtype=np.float32)
            for j in range(len(slots)):
                x = pm_all[j].astype(np.float32)
                Zdep[:, j] = ((x - M[j]) / S[j]) @ W[j] + B[j]
            del pm_all, X_all
            deployed_columns.extend(Zdep[:, j] for j in range(len(slots)))
            if y_meta_ref is None:
                y_meta_ref = y_all
        else:
            Zstack = Zva
            deployed_columns.extend(Zva[:, j] for j in range(len(slots)))
            if y_meta_ref is None:
                y_meta_ref = yva

        for j, (layer, head) in enumerate(slots):
            auc = (float(roc_auc_score(yva, Zva[:, j]))
                   if len(set(yva)) > 1 else float("nan"))
            unit = "h" if site == "attn_head" else "g"
            # The pooling is part of the name: hs_mean_l13 and hs_last_l13 read
            # the same layer but are different detectors.
            name = (f"{site}_{pooling}_l{layer}"
                    + (f"_{unit}{head}" if head is not None else ""))
            probes.append(
                ProbeSpec(
                    name=name, site=site, layers=[layer],
                    heads=None if head is None else [head],
                    weight=W[j][None, :], bias=np.array([B[j]], dtype=np.float32),
                    mean=M[j], scale=S[j],
                    group_size=group_size or None, pooling=pooling,
                    meta={"valid_auroc": auc, "trained_on": tag,
                          "n_train": int(len(ytr)), "backend": args.backend},
                )
            )
            valid_columns.append(Zstack[:, j])
            base_report.append({"name": name, "site": site, "pooling": pooling,
                                "layer": layer, "head": head, "valid_auroc": auc})
        # Hundreds of per-head probes would flood the log; show the best few.
        top = sorted(base_report[-len(slots):],
                     key=lambda r: -(r["valid_auroc"] if r["valid_auroc"] == r["valid_auroc"] else -1))
        for r in top[: (5 if per_head else min(len(slots), 40))]:
            log(f"{r['name']:>22}: valid AUROC {r['valid_auroc']:.4f}", 2)
        log(f"{site}: {len(slots)} probes, best {top[0]['valid_auroc']:.4f} / "
            f"median {np.median([r['valid_auroc'] for r in top]):.4f}", 1)

        del Xtr, Xva

    Z = np.stack(valid_columns, axis=1)  # [N_valid, P]
    names = [p.name for p in probes]
    src = ("cross-fitted train+valid" if args.stack_on == "train+valid"
           else "validation")
    log(f"stacking matrix: {Z.shape}  ({src} samples x base detectors)")
    if Z.shape[0] < 20 * Z.shape[1]:
        log(f"WARNING: {Z.shape[0]} samples for {Z.shape[1]} base detectors. "
            "The meta-model has little to learn from and its CV estimate will "
            "be noisy; consider --stack-on train+valid.", 1)

    y_meta = y_meta_ref
    Zdep = np.stack(deployed_columns, axis=1) if deployed_columns else None
    if Zdep is not None and Zdep.shape != Z.shape:
        Zdep = None
    if Zdep is not None and args.stack_on == "train+valid":
        shift = np.abs(Zdep.mean(0) - Z.mean(0)) / (Z.std(0) + 1e-9)
        ratio = (Zdep.std(0) + 1e-9) / (Z.std(0) + 1e-9)
        log(f"out-of-fold vs deployed base scores: mean shift "
            f"{shift.mean():.3f} sd (max {shift.max():.3f}), "
            f"sd ratio {ratio.mean():.3f} (reported, not corrected)")

    if args.search == "subset":
        probes, Z, names, meta_model, meta_auc = run_subset_search(
            Z, y_meta, names, probes, base_report, args, Zdep=Zdep)
    else:
        meta_model, meta_auc = select_meta_model(Z, y_meta, names, base_report, args)

    bundle = DetectorBundle(
        probes=probes,
        meta=meta_model,
        meta_variants=getattr(args, "_meta_variants", {}),
        include_eos=resolve_include_eos(args),
        score_last_token=not args.no_score_last_token,
        model_name=args.model_name,
        notes=(
            f"Base detectors fitted on {train_dir} ({args.poolings} pooling), "
            f"stacking fitted on {valid_dir}. Base scores are token-averaged "
            "logits, which equal the offline mean-pooled score for linear probes."
        ),
    )
    out = bundle.save(args.out)
    log(f"wrote {out}")
    print(bundle.describe())

    report_path = Path(args.out).with_suffix(".base_report.json")
    report_path.write_text(json.dumps(
        {"base": base_report,
         "meta_valid_auroc": meta_auc,
         "meta_selected": meta_model.meta.get("kind"),
         "meta_candidates": getattr(args, "_meta_table", []),
         "search_candidates": getattr(args, "_search_table", []),
         "base_ranking": getattr(args, "_ranking", {}).get("ranking", []),
         "stack_on": args.stack_on},
        indent=2,
    ))
    log(f"base-detector report -> {report_path}")


def parse_layers(spec: str | None, n_layers: int, stride: int) -> list[int]:
    if not spec or spec == "all":
        return list(range(0, n_layers, max(1, stride)))
    out = []
    for token in spec.split(","):
        token = token.strip()
        if "-" in token and not token.startswith("-"):
            lo, hi = token.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        else:
            v = int(token)
            out.append(v if v >= 0 else v + n_layers)
    return [l for l in out if 0 <= l < n_layers]


# -----------------------------------------------------------------------------
# aggregate
# -----------------------------------------------------------------------------

def cmd_aggregate(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    feature_dir = run_dir / "features"

    try:
        labels = load_labels(run_dir)
        label_map = dict(
            zip(labels["sample_id"].astype(str), labels["detector_label"])
        )
    except FileNotFoundError:
        label_map = {}

    traces = []
    for path in sorted(feature_dir.glob("*_token_scores.pkl")):
        sid = path.name[: -len("_token_scores.pkl")]
        trace = load_token_trace(feature_dir, sid)
        if trace is not None:
            traces.append(trace)
    if not traces:
        raise RuntimeError(f"No *_token_scores.pkl under {feature_dir}")
    print(f"Loaded {len(traces)} token-score traces")

    bundle = DetectorBundle.load(args.detector_config) if args.detector_config else None

    # The traces must come from this bundle. A directory left over from an
    # earlier run -- same output path, different detector -- would otherwise
    # be scored with probes it was never produced by.
    trace_names = list(traces[0]["names"])
    if bundle is not None and trace_names != bundle.score_names:
        raise SystemExit(
            f"The traces in {run_dir} were produced by a different detector:\n"
            f"  traces : {len(trace_names)} probes, e.g. {trace_names[:3]}\n"
            f"  bundle : {len(bundle.score_names)} probes, e.g. "
            f"{bundle.score_names[:3]}\n"
            "Regenerate with this bundle (RUN_STREAM=1), or pass the bundle "
            "that produced them. To compare detectors without generating, "
            "use score_offline instead.")

    # Reduce each probe's trace the way it was trained: averaged for "mean",
    # the final token for "last", the first for "first".
    if bundle is not None:
        pools = np.array([getattr(p, "pooling", "mean") for p in bundle.probes
                          for _ in range(p.out_dim)])
    else:
        pools = np.array(["mean"] * len(trace_names))

    def reduce(scores: np.ndarray) -> np.ndarray:
        if scores.shape[0] == 0:
            return np.zeros(len(trace_names), dtype=np.float32)
        out = scores.mean(axis=0)
        out = np.where(pools == "last", scores[-1], out)
        out = np.where(pools == "first", scores[0], out)
        return out.astype(np.float32)

    rows = []
    base_means = []
    for t in traces:
        row: dict[str, Any] = {"sample_id": t["sample_id"]}
        scores = np.asarray(t["token_scores"], dtype=np.float32)
        means = reduce(scores)
        base_means.append(means)
        for name, v in zip(t["names"], means):
            row[f"base_{name}"] = float(v)
        row["n_tokens"] = int(scores.shape[0])
        if args.full_summary:
            row.update(aggregate_token_scores(scores, t["names"]))
        if t["token_stats"] is not None:
            row.update(aggregate_token_stats(t["token_stats"]))
        if t["sample_id"] in label_map:
            row["detector_label"] = label_map[t["sample_id"]]
        rows.append(row)

    Z = np.stack(base_means)
    if bundle is not None and bundle.meta is not None:
        final = bundle.apply_meta(Z)
        for row, s in zip(rows, final):
            row["final_score"] = float(s)
            row["final_prob"] = float(1.0 / (1.0 + np.exp(-np.clip(s, -60, 60))))

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out}  ({df.shape[0]} rows x {df.shape[1]} cols)")

    if "detector_label" not in df.columns:
        return

    from sklearn.metrics import roc_auc_score

    # Every generated sample has a trace, but refusals carry no label. They have
    # to come out before any metric is computed, and Z has to be subset the same
    # way or the scores stop lining up with the labels.
    labelled = df["detector_label"].notna().to_numpy()
    n_missing = int((~labelled).sum())
    if n_missing:
        print(f"\nexcluding {n_missing} of {len(df)} samples with no label "
              f"(refusals); {int(labelled.sum())} remain")
    if labelled.sum() == 0:
        print("no labelled samples; nothing to score")
        return

    y = df.loc[labelled, "detector_label"].astype(int).to_numpy()
    Zl = Z[labelled]
    if len(set(y.tolist())) < 2:
        print(f"only one class present ({y[0]}); nothing to score")
        return

    pos = int(y.sum())
    print(f"hallucination rate {pos / len(y):.1%} "
          f"({pos} positive, {len(y) - pos} negative)")

    rows = []
    if bundle is not None and bundle.meta_variants:
        # Each combiner was fitted on the development set, so all three are
        # honest held-out numbers here and differ only in how the same base
        # scores are combined.
        for name, scores in bundle.apply_variants(Zl).items():
            info = bundle.meta_variants[name].meta or {}
            label = {"stack": "stack", "mean": "mean", "single": "single"}.get(name, name)
            detail = info.get("probe") or info.get("kind", "")
            rows.append((label, detail, float(roc_auc_score(y, scores))))
    else:
        print("(bundle has no stored combiners; falling back to what can be "
              "computed from the traces alone)")
        rows.append(("mean", "", float(roc_auc_score(y, Zl.mean(axis=1)))))
        if "final_score" in df.columns:
            rows.append(("exported meta", "",
                         float(roc_auc_score(y, df.loc[labelled, "final_score"].to_numpy()))))

    width = max(len(r[0]) for r in rows)
    for label, detail, auc in sorted(rows, key=lambda r: -r[2]):
        print(f"  {label:<{width}}  AUROC {auc:.4f}"
              + (f"   [{detail}]" if detail else ""))

    # Reported separately and labelled, because picking the maximum over the
    # detectors on the test set is not a method anyone can deploy.
    oracle = max(roc_auc_score(y, Zl[:, i]) for i in range(Zl.shape[1]))
    print(f"  (oracle single detector, chosen on test: {oracle:.4f} "
          "-- an upper bound, not a result)")
    # A couple of hundred samples in the minority class cannot separate two
    # points of AUROC, so the interval belongs next to the numbers.
    n_min = min(pos, len(y) - pos)
    print(f"(+/- ~{1.96 * np.sqrt(0.25 / max(n_min, 1)):.3f} at 95% for this "
          f"sample size; minority class has {n_min})")


# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fit", help="Fit a probe on validation features and export it")
    f.add_argument("--run-dir", required=True, help="Offline run output dir (validation split)")
    f.add_argument("--out", required=True, help="Destination .pt for the DetectorBundle")
    f.add_argument("--site", default="hs",
                   choices=["hs", "attn_block", "ffn", "attn_head"])
    f.add_argument("--pooling", default="mean", choices=["mean", "first", "last"])
    f.add_argument("--layers", default=None,
                   help="Comma-separated candidate layers; default sweeps all")
    f.add_argument("--name", default=None)
    f.add_argument("--model-name", default=None)
    f.add_argument("--backend", default="torch", choices=["torch", "sklearn"])
    f.add_argument("--device", default="auto")
    f.add_argument("--fit-dtype", default="float32",
                   choices=["float16", "float32", "float64"])
    f.add_argument("--C", type=float, default=1.0)
    f.add_argument("--max-iter", type=int, default=2000)
    f.add_argument("--folds", type=int, default=5)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--include-eos", action="store_true")
    f.add_argument("--no-score-last-token", action="store_true")
    f.set_defaults(func=cmd_fit)

    e = sub.add_parser(
        "fit-ensemble",
        help="Fit one base detector per internal representation + a stacking model",
    )
    e.add_argument("--train-run-dir", required=True,
                   help="Offline run used to fit the base detectors (train split)")
    e.add_argument("--valid-run-dir", required=True,
                   help="Offline run used to fit the stacking model (validation split)")
    e.add_argument("--out", required=True, help="Destination .pt for the DetectorBundle")
    e.add_argument("--sites", default="hs,attn_block,ffn",
                   help="Comma-separated sites: hs, attn_block, ffn, attn_head")
    e.add_argument("--poolings", default="mean,last",
                   help="Poolings to train a detector for, comma separated. "
                        "Every one of mean, last and first can be reproduced "
                        "while streaming -- a running average, the final "
                        "token's score, or the first token's score kept "
                        "aside -- so the choice is about accuracy, not "
                        "feasibility.")
    e.add_argument("--pooling", default="mean", choices=["mean", "first", "last"],
                   help="Which pooled pickle to train on; 'mean' is the one that "
                        "matches token-averaged streaming scores")
    e.add_argument("--layers", default="all",
                   help="'all', a comma list, or ranges like 8-24")
    e.add_argument("--layer-stride", type=int, default=1)
    e.add_argument("--backend", default="torch", choices=["torch", "sklearn"],
                   help="'torch' fits all layers of a site in one batched "
                        "optimization (use with --device cuda); 'sklearn' loops")
    e.add_argument("--device", default="auto",
                   help="torch backend device: auto, cuda, cuda:1, cpu")
    e.add_argument("--fit-dtype", default="float32",
                   choices=["float16", "float32", "float64"],
                   help="float16 halves memory traffic on GPU; float64 matches "
                        "sklearn coefficients exactly")
    e.add_argument("--attn-head-mode", default="per-head",
                   choices=["per-head", "concat"],
                   help="'per-head' fits one probe per (layer, head), which is "
                        "the granularity attention probing needs; 'concat' "
                        "treats all heads of a layer as one vector")
    e.add_argument("--group-dim", type=int, default=0,
                   help="Split hs/ffn/attn_block into slices this wide and fit "
                        "one probe per slice, matching the granularity of the "
                        "per-head attention probes. Set to head_dim (128 for "
                        "Llama/Qwen/Mistral) to put every site on the same "
                        "footing; 0 keeps one whole-layer probe per site.")
    e.add_argument("--num-heads", type=int, default=0,
                   help="Attention heads in the target model, needed for "
                        "per-head probes (28 for Qwen2.5-7B, 32 for Llama-3.1-8B)")
    e.add_argument("--search", default="subset", choices=["subset", "meta-only"],
                   help="'subset' searches which base detectors to keep and "
                        "prunes the rest from the bundle; 'meta-only' keeps "
                        "every detector and only tunes the stacking model")
    e.add_argument("--search-ks", default="1,2,4,8,16,32",
                   help="Subset sizes to try")
    e.add_argument("--search-quick", action="store_true",
                   help="Smaller meta grid, for a faster first pass")
    e.add_argument("--pca-dim", type=int, default=0,
                   help="Reduce each probe's input to this many principal "
                        "components before fitting. Costs nothing at inference: "
                        "for a linear probe the projection folds into the weight "
                        "vector, so scoring stays one dot product. Use it to put "
                        "the full-width sites (hs, ffn, attn_block) on the same "
                        "footing as the 128-wide per-head probes; per-head "
                        "probes are left alone. 0 disables it. Requires "
                        "--backend torch.")
    e.add_argument("--ablation-out", default=None,
                   help="Also write a bundle holding every detector with one "
                        "ensemble per group (all / each pooling / each site, "
                        "by mean, stack and vote) plus the best single "
                        "detector. Scored offline only; streaming uses the "
                        "pruned bundle given by --out.")
    e.add_argument("--max-bases", type=int, default=64,
                   help="Largest ensemble the search may select. Candidates "
                        "above it are still evaluated and reported -- 'all' "
                        "stays in the table as a comparison -- but cannot win, "
                        "because the maximum over hundreds of candidates "
                        "favours whichever one can best fit the CV's noise, and "
                        "that is the widest one. 0 disables the cap.")
    e.add_argument("--samples-per-base", type=float, default=0.0,
                   help="Optional second cap, expressed as development samples "
                        "required per detector. Combined with --max-bases by "
                        "taking whichever is smaller. 0 disables it.")
    e.add_argument("--search-jobs", type=int, default=-1,
                   help="Threads used to evaluate search candidates; -1 uses "
                        "every core, 1 runs serially")
    e.add_argument("--meta", default="auto",
                   choices=["auto", "logistic", "gbm"],
                   help="'auto' searches mean / best-single / logistic (L2 and "
                        "L1 grids) / gradient boosting and keeps the best by "
                        "repeated out-of-fold AUROC")
    e.add_argument("--meta-repeats", type=int, default=5,
                   help="CV repeats used when comparing meta-model candidates")
    e.add_argument("--stack-on", default="valid",
                   choices=["valid", "train+valid"],
                   help="'valid' fits the meta-model on validation base scores; "
                        "'train+valid' cross-fits the bases so every sample "
                        "contributes a row (use when validation is small)")
    e.add_argument("--stack-folds", type=int, default=5,
                   help="Folds for --stack-on train+valid cross-fitting")
    e.add_argument("--meta-C", type=float, default=1.0)
    e.add_argument("--C", type=float, default=1.0)
    e.add_argument("--max-iter", type=int, default=2000)
    e.add_argument("--folds", type=int, default=5)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--model-name", default=None)
    e.add_argument("--include-eos", default="auto",
                   choices=["auto", "true", "false"],
                   help="Whether the EOS token counts as an answer token. "
                        "'auto' reads the tokenizer: the offline mask keeps EOS "
                        "when pad and eos are different tokens (Qwen, Mistral, "
                        "Gemma) and drops it when they coincide (Llama).")
    e.add_argument("--no-score-last-token", action="store_true")
    e.set_defaults(func=cmd_fit_ensemble)

    a = sub.add_parser("aggregate", help="Summarize streaming traces and stack them")
    a.add_argument("--run-dir", required=True, help="Streaming run output dir (test split)")
    a.add_argument("--out", required=True, help="Destination CSV")
    a.add_argument("--detector-config", default=None,
                   help="Bundle used for the run; its meta-model produces final_score")
    a.add_argument("--full-summary", action="store_true",
                   help="Also emit std/max/quantile/slope statistics per base detector")
    a.add_argument("--folds", type=int, default=5)
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(func=cmd_aggregate)

    args = parser.parse_args()
    if getattr(args, "seed", None) is not None:   # --seed fixes every generator
        import random
        import numpy as _np
        import torch as _torch
        random.seed(args.seed)
        _np.random.seed(args.seed)
        _torch.manual_seed(args.seed)           # incl. torch.pca_lowrank, on every device
    args.func(args)


if __name__ == "__main__":
    main()
