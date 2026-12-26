#!/usr/bin/env python3
"""Search over which base detectors to keep, and which meta-model to stack them with.

Why selection is needed
-----------------------
Fitting one probe per (site, layer) gives on the order of a hundred base
detectors whose outputs are strongly correlated: adjacent layers of one site are
close to the same signal read twice. Handing all of them to a meta-model trained
on a thousand development samples is how the stacking ends up worse than simply
averaging. The fix is to choose a subset, and to choose it honestly.

Honestly means inside the cross-validation. Picking the subset on the whole
development set and then cross-validating only the meta-model reports the
selection's luck as if it were performance. Every strategy here is therefore
re-run on each training fold, and scored on the held-out fold it never saw.

Strategies
----------
all              every base detector; the baseline the search has to beat
top-k            the k best by AUROC on the training folds
corr-pruned-k    top-k, but skipping any base correlated above a threshold with
                 one already chosen, which is what actually removes the
                 "same layer three times" redundancy
per-site-best    one detector per site, so each activation family contributes
greedy-k         forward selection with replacement (Caruana-style): repeatedly
                 add whichever base most improves the AUROC of the running
                 average. Handles redundancy directly, since a base that adds
                 nothing new never gets picked.

Selection is not only a quality question. Probes that are not selected are
dropped from the exported bundle, so a search that keeps 12 of 128 detectors
also cuts the per-token work at test time by an order of magnitude.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

try:
    from .progress import log
except ImportError:
    from progress import log


# -----------------------------------------------------------------------------
# Selection strategies: (Z, y) -> column indices
# -----------------------------------------------------------------------------

def _auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def column_aucs(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """AUROC of every column at once, via the Mann-Whitney rank identity.

    Looping ``roc_auc_score`` over columns sorts the data once per column and
    pays Python overhead each time. Ranking the whole matrix in one call and
    applying ``AUC = (R1 - n1(n1+1)/2) / (n1 n0)`` gives identical values for
    two orders of magnitude less time, which matters because the search
    evaluates column AUCs tens of thousands of times.
    """
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.full(Z.shape[1], np.nan)
    try:
        from scipy.stats import rankdata
        ranks = rankdata(Z, axis=0)          # average ranks, ties handled
    except (ImportError, TypeError):         # older scipy has no axis argument
        from sklearn.metrics import roc_auc_score
        return np.array([roc_auc_score(y, Z[:, j]) for j in range(Z.shape[1])])
    r1 = ranks[y == 1].sum(axis=0)
    return (r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0)


@dataclass
class FoldStats:
    """Everything a selection strategy needs, computed once per fold.

    The column AUCs and the correlation matrix depend only on the training rows,
    not on which meta-model is being tried. Computing them inside each candidate
    meant redoing identical work once per meta-model — a two-hundred-fold
    redundancy on the dominant term of the search.
    """

    Z: np.ndarray          # training rows, raw
    Zs: np.ndarray         # training rows, standardised
    y: np.ndarray
    aucs: np.ndarray       # [P]
    _corr: np.ndarray | None = None

    @property
    def corr(self) -> np.ndarray:
        if self._corr is None:
            self._corr = np.nan_to_num(np.corrcoef(self.Z, rowvar=False))
        return self._corr


def make_fold_stats(Z: np.ndarray, y: np.ndarray) -> FoldStats:
    mu, sd = Z.mean(0), Z.std(0)
    return FoldStats(Z=Z, Zs=(Z - mu) / (sd + 1e-9), y=y, aucs=column_aucs(Z, y))


def strat_all(fs: FoldStats, **_) -> list[int]:
    return list(range(fs.Z.shape[1]))


def strat_topk(fs: FoldStats, k: int = 8, **_) -> list[int]:
    order = np.argsort(-fs.aucs)
    return sorted(int(j) for j in order[:k])


def strat_corr_pruned(fs: FoldStats, k: int = 8, thresh: float = 0.95,
                      **_) -> list[int]:
    """Top-k, skipping bases nearly identical to one already chosen."""
    order = np.argsort(-fs.aucs)
    corr = fs.corr
    chosen: list[int] = []
    for j in order:
        if len(chosen) >= k:
            break
        if not chosen or np.abs(corr[j, chosen]).max() < thresh:
            chosen.append(int(j))
    return sorted(chosen) if chosen else [int(order[0])]


def strat_per_site_best(fs: FoldStats, sites: list[str] | None = None,
                        **_) -> list[int]:
    if sites is None:
        return strat_topk(fs, k=4)
    chosen = []
    for site in sorted(set(sites)):
        cols = [j for j, s in enumerate(sites) if s == site]
        chosen.append(int(cols[int(np.argmax(fs.aucs[cols]))]))
    return sorted(chosen)


def strat_greedy(fs: FoldStats, k: int = 8, **_) -> list[int]:
    """Forward selection with replacement on the average of chosen scores.

    Each step scores every possible addition in one call. The naive form runs
    roc_auc_score once per candidate per step; since AUC is unchanged by a
    positive rescaling, the running sum can be broadcast against all columns and
    ranked together instead, giving the same selection for a fraction of the
    work.
    """
    Zs = fs.Zs
    n_col = Zs.shape[1]
    picked: list[int] = []
    running = np.zeros(Zs.shape[0], dtype=np.float64)
    best_so_far = -np.inf
    for _ in range(k):
        scores = column_aucs(running[:, None] + Zs, fs.y)
        best_j = int(np.nanargmax(scores))
        best_score = float(scores[best_j])
        # Stop when another member no longer helps at all.
        if best_score <= best_so_far + 1e-6 and picked:
            break
        running = running + Zs[:, best_j]
        picked.append(best_j)
        best_so_far = best_score
        if len(picked) >= n_col:
            break
    return sorted(set(picked)) if picked else [0]


def build_strategies(n_base: int, sites: list[str], ks: list[int]) -> dict[str, Callable]:
    ks = [k for k in ks if k <= n_base]
    out: dict[str, Callable] = {"all": strat_all}
    for k in ks:
        out[f"top{k}"] = lambda fs, k=k: strat_topk(fs, k=k)
        out[f"corr{k}"] = lambda fs, k=k: strat_corr_pruned(fs, k=k)
        out[f"greedy{k}"] = lambda fs, k=k: strat_greedy(fs, k=k)
    if len(set(sites)) > 1:
        out["per_site_best"] = lambda fs: strat_per_site_best(fs, sites=sites)
    return out


class MajorityVote:
    """Each detector votes; the score is the fraction voting "hallucination".

    A detector's threshold is the one that maximises Youden's J
    (TPR - FPR) on the training rows, so it is learned from labels like every
    other combiner here and never sees the held-out fold. Thresholding throws
    away the margin each detector reports, which is exactly the property
    being tested against averaging, where the margins are kept.
    """

    def fit(self, X, y):
        from sklearn.metrics import roc_curve

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        thr = np.zeros(X.shape[1])
        for j in range(X.shape[1]):
            fpr, tpr, t = roc_curve(y, X[:, j])
            k = int(np.argmax(tpr - fpr))
            thr[j] = t[k] if np.isfinite(t[k]) else np.median(X[:, j])
        self.thresholds_ = thr
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X > self.thresholds_).mean(axis=1)


def build_metas(seed: int, max_iter: int, quick: bool = False) -> dict[str, Any]:
    """Name -> factory. ``None`` means 'average the standardised scores'."""
    from sklearn.linear_model import LogisticRegression

    metas: dict[str, Any] = {"mean": None, "vote": lambda: MajorityVote()}
    grid = [0.03, 0.3, 3.0] if quick else [0.003, 0.03, 0.1, 0.3, 1.0, 3.0]
    for c in grid:
        metas[f"logistic_C{c:g}"] = (
            lambda c=c: LogisticRegression(C=c, max_iter=max_iter,
                                           class_weight="balanced")
        )
    if not quick:
        from sklearn.ensemble import HistGradientBoostingClassifier
        # Hist-based rather than the exact splitter: same role, but it does not
        # dominate the search's runtime the way the exact version does.
        metas["gbm"] = lambda: HistGradientBoostingClassifier(
            random_state=seed, max_depth=3, max_iter=100, learning_rate=0.05)
    return metas


# -----------------------------------------------------------------------------
# Nested evaluation
# -----------------------------------------------------------------------------

@dataclass
class Candidate:
    strategy: str
    meta: str
    auroc: float
    std: float
    n_selected: float          # mean across folds
    selected: list[int] = field(default_factory=list)   # refit on all data
    stability: dict[int, float] = field(default_factory=dict)


def _fit_predict(Ztr, ytr, Zte, meta_factory):
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(Ztr)
    A, B = scaler.transform(Ztr), scaler.transform(Zte)
    if meta_factory is None:
        return B.mean(axis=1)
    est = meta_factory()
    est.fit(A, ytr)
    if hasattr(est, "decision_function"):
        return est.decision_function(B)
    return est.predict_proba(B)[:, 1]


def _make_splits(Z, y, folds: int, repeats: int, seed: int):
    from sklearn.model_selection import StratifiedKFold

    out = []
    for r in range(repeats):
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed + r)
        for tr, te in cv.split(Z, y):
            out.append((r, tr, te))
    return out


def _fit_predict(Ztr, ytr, Zte, meta_factory):
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(Ztr)
    A, B = scaler.transform(Ztr), scaler.transform(Zte)
    if meta_factory is None:
        return B.mean(axis=1)
    est = meta_factory()
    est.fit(A, ytr)
    if hasattr(est, "decision_function"):
        return est.decision_function(B)
    return est.predict_proba(B)[:, 1]


def precompute_selections(
    Z: np.ndarray,
    y: np.ndarray,
    strategies: dict[str, Callable],
    splits: list,
    log_fn=None,
) -> tuple[dict[str, list[list[int]]], dict[str, int]]:
    """Run every strategy once per fold and reuse the result for every meta.

    This is where the search was losing most of its time: the subset a strategy
    picks depends on the training fold alone, so recomputing it for each of the
    eight meta-models multiplied the dominant cost by eight — and inside that,
    each strategy recomputed the per-column AUCs from scratch.

    Returns the per-fold selections and a signature per strategy so that
    strategies which happen to pick identical subsets everywhere (top-k and
    correlation-pruned top-k frequently do) can be collapsed into one.
    """
    import time

    fold_stats = []
    t0 = time.perf_counter()
    for _, tr, _te in splits:
        fold_stats.append(make_fold_stats(Z[tr], y[tr]))
    if log_fn:
        log_fn(f"fold statistics for {len(splits)} splits in "
               f"{time.perf_counter() - t0:.1f}s", 1)

    selections: dict[str, list[list[int]]] = {}
    signatures: dict[str, int] = {}
    for name, strategy in strategies.items():
        t1 = time.perf_counter()
        picks = [strategy(fs) for fs in fold_stats]
        selections[name] = picks
        signatures[name] = hash(tuple(tuple(p) for p in picks))
        if log_fn:
            log_fn(f"selection {name:<14} {time.perf_counter() - t1:5.1f}s "
                   f"(mean k={np.mean([len(p) for p in picks]):.1f})", 1)
    return selections, signatures


def evaluate_with_selection(
    Z: np.ndarray,
    y: np.ndarray,
    picks: list[list[int]],
    splits: list,
    meta_factory,
    repeats: int,
) -> tuple[float, float, float]:
    """OOF AUROC for one (selection, meta) pair, given precomputed subsets."""
    from sklearn.metrics import roc_auc_score

    oof = np.zeros((repeats, len(y)), dtype=np.float64)
    sizes = []
    for (r, tr, te), idx in zip(splits, picks):
        sizes.append(len(idx))
        try:
            oof[r, te] = _fit_predict(Z[tr][:, idx], y[tr], Z[te][:, idx], meta_factory)
        except Exception:
            return float("nan"), float("nan"), 0.0
    try:
        aucs = [roc_auc_score(y, oof[r]) for r in range(repeats)]
    except ValueError:
        return float("nan"), float("nan"), 0.0
    return float(np.mean(aucs)), float(np.std(aucs)), float(np.mean(sizes))


def search_ensemble(
    Z: np.ndarray,
    y: np.ndarray,
    names: list[str],
    sites: list[str],
    *,
    folds: int = 5,
    repeats: int = 3,
    seed: int = 0,
    ks: list[int] | None = None,
    quick: bool = False,
    n_jobs: int = -1,
    samples_per_base: float = 0.0,
    max_bases: int = 64,
    verbose: bool = True,
) -> tuple[Candidate, list[Candidate], dict[str, Any]]:
    """Return the winning (subset, meta) pair, the full table, and a base ranking."""
    n_base = Z.shape[1]
    ks = ks or [1, 2, 4, 8, 16, 32]
    strategies = build_strategies(n_base, sites, ks)
    metas = build_metas(seed, max_iter=2000, quick=quick)

    splits = _make_splits(Z, y, folds, repeats, seed)
    total = len(strategies) * len(metas)
    if verbose:
        log(f"ensemble search: {len(strategies)} subset strategies x "
            f"{len(metas)} meta-models = {total} candidates, "
            f"{repeats}x{folds}-fold on {Z.shape[0]} samples x {n_base} detectors")
        log(f"  strategies: {', '.join(strategies)}", 1)
        log(f"  metas     : {', '.join(metas)}", 1)

    selections, signatures = precompute_selections(
        Z, y, strategies, splits, log_fn=(log if verbose else None))

    # Strategies that picked the same subsets on every fold are the same
    # experiment run twice; evaluate one and copy the result to the others.
    by_signature: dict[int, list[str]] = {}
    for name, sig in signatures.items():
        by_signature.setdefault(sig, []).append(name)
    canonical = [names[0] for names in by_signature.values()]
    if verbose and len(canonical) < len(strategies):
        dupes = {names[0]: names[1:] for names in by_signature.values() if len(names) > 1}
        log(f"{len(strategies) - len(canonical)} strategies duplicate another "
            f"exactly and are evaluated once: "
            + "; ".join(f"{k}={v}" for k, v in list(dupes.items())[:4]), 1)

    jobs = [(sname, mname) for sname in canonical for mname in metas]
    started = time.perf_counter()

    def run(sname: str, mname: str):
        auc, std, size = evaluate_with_selection(
            Z, y, selections[sname], splits, metas[mname], repeats)
        return sname, mname, auc, std, size

    if n_jobs != 1 and len(jobs) > 1:
        from joblib import Parallel, delayed
        # Threads rather than processes: the work is inside sklearn's compiled
        # solvers, and Z would otherwise be pickled to every worker.
        raw = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(run)(s_, m_) for s_, m_ in jobs)
    else:
        raw = [run(s_, m_) for s_, m_ in jobs]

    results: list[Candidate] = []
    for sname, mname, auc, std, size in raw:
        if auc != auc:
            continue
        for alias in by_signature[signatures[sname]]:
            results.append(Candidate(alias, mname, auc, std, size))

    if verbose:
        elapsed = time.perf_counter() - started
        log(f"evaluated {len(jobs)} distinct candidates in {elapsed:.1f}s "
            f"({'threads x%d' % n_jobs if n_jobs != 1 else 'serial'})", 1)
        for sname in canonical:
            best = max((r for r in results if r.strategy == sname),
                       key=lambda r: r.auroc, default=None)
            if best:
                log(f"{sname:<14} best {best.meta:<16} "
                    f"AUROC {best.auroc:.4f} +/- {best.std:.4f} "
                    f"(k={best.n_selected:.1f})", 1)

    # Every candidate is scored and reported, but only those the development
    # set can actually support are eligible to win. Picking the maximum over a
    # couple of hundred candidates is itself a fitting procedure, and the
    # highest-capacity candidate is the one best placed to fit the
    # cross-validation's noise: with 1120 detectors and 1010 development rows
    # the meta-model has more parameters than samples, tops the CV table, and
    # then loses by a wide margin on held-out data. The cap is a prior about how
    # much data a linear model of that width needs, not a peek at the test set.
    # Two independent limits, whichever binds first; either can be switched off
    # with 0. The absolute one keeps the ensemble to a size that stays
    # comparable across models, since the development splits differ in size by
    # a factor of four and a ratio alone would let one model pick five times as
    # many detectors as another.
    caps = [Z.shape[1]]
    if max_bases > 0:
        caps.append(int(max_bases))
    if samples_per_base > 0:
        caps.append(max(1, int(Z.shape[0] / samples_per_base)))
    cap = min(caps)
    eligible = [r for r in results if r.n_selected <= cap]
    if verbose and len(eligible) < len(results):
        blocked = sorted({r.strategy for r in results if r.n_selected > cap})
        why = []
        if max_bases > 0:
            why.append(f"--max-bases {int(max_bases)}")
        if samples_per_base > 0:
            why.append(f"1 per {samples_per_base:g} samples "
                       f"= {max(1, int(Z.shape[0] / samples_per_base))}")
        log(f"selectable ensembles are capped at {cap} detectors "
            f"({'; '.join(why)}); "
            f"{len(results) - len(eligible)} candidates exceed it and are "
            f"reported but not selectable: {', '.join(blocked[:6])}"
            + (" ..." if len(blocked) > 6 else ""))
        over = max((r for r in results if r.n_selected > cap),
                   key=lambda r: r.auroc, default=None)
        if over:
            log(f"  best of those: {over.strategy}/{over.meta} "
                f"CV AUROC {over.auroc:.4f} with {over.n_selected:.0f} detectors", 1)
    if not eligible:
        log("no candidate fits under the cap; falling back to the smallest one")
        eligible = sorted(results, key=lambda r: r.n_selected)[:1]

    results.sort(key=lambda r: r.auroc, reverse=True)
    eligible.sort(key=lambda r: r.auroc, reverse=True)
    winner = eligible[0]

    # Prefer the smaller ensemble when the difference is inside its own noise:
    # fewer probes means less work per token, for no measurable loss.
    close = [r for r in eligible
             if r.auroc >= winner.auroc - max(winner.std, 0.003)]
    simplest = min(close, key=lambda r: (r.n_selected, r.meta != "mean"))
    if simplest is not winner and verbose:
        log(f"{winner.strategy}/{winner.meta} scored {winner.auroc:.4f}, but "
            f"{simplest.strategy}/{simplest.meta} reaches {simplest.auroc:.4f} "
            f"with {simplest.n_selected:.0f} detectors instead of "
            f"{winner.n_selected:.0f}; taking the smaller one.")
    winner = simplest

    # Refit the winning strategy on all development data for the export.
    winner.selected = strategies[winner.strategy](make_fold_stats(Z, y))
    counts: dict[int, int] = {}
    for picks in selections[winner.strategy]:
        for j in picks:
            counts[j] = counts.get(j, 0) + 1
    winner.stability = {j: c / max(1, len(splits)) for j, c in counts.items()}

    ranking = base_ranking(Z, y, names, sites, winner)
    if verbose:
        log(f"selected: {winner.strategy} + {winner.meta} -> "
            f"{len(winner.selected)} detectors, OOF AUROC "
            f"{winner.auroc:.4f} +/- {winner.std:.4f}")
        log("top base detectors (AUROC on the development set, 'stability' = "
            "fraction of folds that selected it):")
        for row in ranking["ranking"][:15]:
            mark = "*" if row["selected"] else " "
            log(f"{mark} {row['name']:<24} AUROC {row['auroc']:.4f}  "
                f"stability {row['stability']:.2f}  "
                f"max|corr| {row['max_corr']:.2f}", 1)
    return winner, results, ranking


def base_ranking(Z, y, names, sites, winner: Candidate) -> dict[str, Any]:
    """Per-detector AUROC, selection stability, and redundancy."""
    aucs = column_aucs(Z, y)
    corr = np.nan_to_num(np.corrcoef(Z, rowvar=False))
    np.fill_diagonal(corr, 0.0)
    rows = []
    for j, name in enumerate(names):
        rows.append({
            "name": name,
            "site": sites[j],
            "auroc": float(aucs[j]),
            "stability": float(winner.stability.get(j, 0.0)),
            # How close its nearest neighbour is: high means it duplicates
            # another detector and adds little to an ensemble.
            "max_corr": float(np.abs(corr[j]).max()) if len(names) > 1 else 0.0,
            "selected": j in set(winner.selected),
        })
    rows.sort(key=lambda r: -r["auroc"])
    return {
        "ranking": rows,
        "mean_pairwise_corr": float(np.abs(corr).sum() / max(1, corr.size - len(names))),
    }


__all__ = ["MajorityVote", "search_ensemble", "build_strategies", "build_metas", "Candidate",
           "base_ranking"]
