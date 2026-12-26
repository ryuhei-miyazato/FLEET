#!/usr/bin/env python3
"""Is it the representations FLEET selects, or the way it combines them? And is
selection needed at all?

For one model and dataset, with FLEET's selected probes S:

  FLEET (reproduced)   stacking over the probe scores, refitted here with the
                       same procedure as training (sanity check: equals the
                       main result)
  concat + linear      the inputs of the probes in S concatenated into one
                       vector, one logistic regression
  concat + MLP         the same vector, an MLP with one hidden layer
  random ensembles     |S| probes drawn at random from all probes, stacked the
                       same way, repeated --repeats times

The concatenated input is what each probe saw: full-width representations
projected onto their top-128 principal components (centred and computed on the
training split, as in training), attention heads as they are; each part is
standardised on the training split. Concat models are trained on the training
split with hyperparameters chosen on validation; stacking is fitted on the
validation scores, as in FLEET.

    python -m src.selection_ablation run --base $B --test-split test \
        --detector $B/detectors/ensemble_v3.pt --ablation $B/detectors/ablation_v3.pt \
        --out results/selection/hallulens_qwen25_7b.json
    python -m src.selection_ablation table --dir results/selection --out figs/analysis
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

C_GRID = (0.003, 0.03, 0.3, 3.0)          # the stacking grid used in training


# ------------------------------------------------------------------ data
def labelled_ids(split_dir: Path) -> tuple[list[str], np.ndarray]:
    d = pd.read_csv(split_dir / "evaluation_results.csv", dtype={"sample_id": str})
    d = d.dropna(subset=["detector_label"])
    return d.sample_id.tolist(), d.detector_label.astype(int).to_numpy()


def probe_key(p) -> tuple:
    return (p.site, tuple(p.layers), tuple(p.heads or ()), getattr(p, "pooling", "mean"))


def read_split(split_dir: Path, ids: list[str], score_probes, keep_raw=()):
    """One pass over a split's feature files.

    Returns the logits of every probe in `score_probes` ([N, P], computed on the
    fly, exactly as score_offline does) and the raw inputs of the probes in
    `keep_raw` (name -> [N, d]). Raw inputs are kept for those few probes only:
    holding all of them would take tens of GB. Samples without features are
    skipped; the ids kept are returned.
    """
    feat = split_dir / "features"
    score_names = [p.name for p in score_probes]
    probes = list(score_probes) + [p for p in keep_raw if p.name not in set(score_names)]
    groups: dict[tuple, list] = {}
    for p in probes:
        groups.setdefault((p.site, getattr(p, "pooling", "mean")), []).append(p)
    zcols = {n: [] for n in score_names}
    raw = {p.name: [] for p in keep_raw}
    kept = []
    for sid in ids:
        arrays = {}
        for site, pooling in groups:
            path = feat / f"{sid}_{site}_{pooling}.pkl"
            if not path.exists():
                break
            with path.open("rb") as f:
                arrays[(site, pooling)] = np.asarray(pickle.load(f), dtype=np.float32)
        else:
            kept.append(sid)
            for key, ps in groups.items():
                arr = arrays[key]
                for p in ps:
                    layer = arr[p.layers[0]]
                    x = np.asarray(layer[p.heads[0]] if p.heads else layer).reshape(-1)
                    if p.name in zcols:
                        zcols[p.name].append(float(((x - p.mean) / p.scale) @ p.weight[0] + p.bias[0]))
                    if p.name in raw:
                        raw[p.name].append(x)
    Z = (np.stack([zcols[n] for n in score_names], 1) if score_names
         else np.zeros((len(kept), 0)))
    return Z, {k: np.stack(v) for k, v in raw.items() if v}, kept


# ---------------------------------------------------------------- models
def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def stack_fit_predict(Zv, yv, Zt, seed=0):
    """Stacking as in training: standardise on validation, class-balanced
    logistic regression, C by 5-fold CV on validation, refit."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Zv)
    Zs, Zts = sc.transform(Zv), sc.transform(Zt)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    best = (-1.0, C_GRID[0])
    for c in C_GRID:
        est = LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
        oof = cross_val_predict(est, Zs, yv, cv=cv, method="predict_proba")[:, 1]
        best = max(best, (_auc(yv, oof), c))
    est = LogisticRegression(C=best[1], max_iter=2000, class_weight="balanced").fit(Zs, yv)
    return est.predict_proba(Zts)[:, 1]


def concat_inputs(Xtr: dict, others: list[dict], probes, pca_dim: int):
    """Per probe: PCA-128 (full width) or the head as is; standardised on train."""
    parts_tr, parts_o = [], [[] for _ in others]
    for p in probes:
        A = Xtr[p.name]
        if A.shape[1] > pca_dim:
            c = A.mean(0)
            _, _, Vt = np.linalg.svd(A - c, full_matrices=False)
            V = Vt[:pca_dim].T
            f = (lambda M, c=c, V=V: (M - c) @ V)
        else:
            f = (lambda M: M)
        Ptr = f(A)
        mu, sd = Ptr.mean(0), Ptr.std(0) + 1e-6
        parts_tr.append((Ptr - mu) / sd)
        for j, O in enumerate(others):
            parts_o[j].append((f(O[p.name]) - mu) / sd)
    return np.concatenate(parts_tr, 1), [np.concatenate(po, 1) for po in parts_o]


def concat_linear(Xtr, ytr, Xv, yv, Xt):
    from sklearn.linear_model import LogisticRegression
    best = (-1.0, None, None)
    for c in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1):
        m = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
        best = max(best, (_auc(yv, m.predict_proba(Xv)[:, 1]), c, m), key=lambda r: r[0])
    return best[2].predict_proba(Xt)[:, 1], {"C": best[1], "valid_auroc": best[0]}


def concat_mlp(Xtr, ytr, Xv, yv, Xt, seed=0):
    from sklearn.neural_network import MLPClassifier
    best = (-1.0, None, None)
    for alpha in (1e-3, 1e-2, 1e-1, 1.0):
        m = MLPClassifier(hidden_layer_sizes=(256,), alpha=alpha, max_iter=300,
                          early_stopping=True, n_iter_no_change=10, random_state=seed).fit(Xtr, ytr)
        best = max(best, (_auc(yv, m.predict_proba(Xv)[:, 1]), alpha, m), key=lambda r: r[0])
    return best[2].predict_proba(Xt)[:, 1], {"alpha": best[1], "valid_auroc": best[0]}


# ------------------------------------------------------------------- run
def load_bundle(path):
    try:
        from .streaming_detector import DetectorBundle
    except ImportError:
        from streaming_detector import DetectorBundle
    return DetectorBundle.load(path)


def cmd_run(a) -> None:
    base = Path(a.base)
    main_b, abl_b = load_bundle(a.detector), load_bundle(a.ablation)
    all_probes = list(abl_b.probes)
    by_key = {probe_key(p): p for p in all_probes}
    # FLEET's probes, found among the ablation bundle's (same probes, same weights)
    S = [by_key.get(probe_key(p), p) for p in main_b.probes]
    k = len(S)
    split = {"train": a.train_split, "validation": a.valid_split, "test": a.test_split}
    ids, y = {}, {}
    for s, d in split.items():
        ids[s], y[s] = labelled_ids(base / d)

    # -- scores of every probe on validation and test (random ensembles, FLEET)
    Z, raw = {}, {}
    for s in ("validation", "test"):
        print(f"  reading {split[s]} ...", flush=True)
        Z[s], raw[s], kept = read_split(base / split[s], ids[s], all_probes, keep_raw=S)
        y[s] = pd.Series(y[s], index=ids[s]).reindex(kept).to_numpy()
        ids[s] = kept
    Xv_sel, Xt_sel = raw["validation"], raw["test"]
    col = {p.name: i for i, p in enumerate(all_probes)}
    idx_S = [col[p.name] for p in S]
    res = {"k": k, "n_probes": len(all_probes),
           "n": {s: int(len(y[s])) for s in ("validation", "test")}}

    res["fleet"] = _auc(y["test"], stack_fit_predict(Z["validation"][:, idx_S], y["validation"],
                                                     Z["test"][:, idx_S]))
    rng = np.random.default_rng(a.seed)
    rand = []
    for r in range(a.repeats):
        sub = rng.choice(len(all_probes), size=k, replace=False)
        rand.append(_auc(y["test"], stack_fit_predict(Z["validation"][:, sub], y["validation"],
                                                      Z["test"][:, sub], seed=r)))
    res["random"] = rand

    # -- concatenated inputs of S: linear and MLP
    print(f"  reading {split['train']} ...", flush=True)
    _, Xtr_sel, kept = read_split(base / split["train"], ids["train"], [], keep_raw=S)
    ytr = pd.Series(y["train"], index=ids["train"]).reindex(kept).to_numpy()
    Ctr, (Cv, Ct) = concat_inputs(Xtr_sel, [Xv_sel, Xt_sel], S, a.pca_dim)
    res["concat_dim"] = int(Ctr.shape[1])
    p_lin, res["concat_linear_cfg"] = concat_linear(Ctr, ytr, Cv, y["validation"], Ct)
    p_mlp, res["concat_mlp_cfg"] = concat_mlp(Ctr, ytr, Cv, y["validation"], Ct, seed=a.seed)
    res["concat_linear"] = _auc(y["test"], p_lin)
    res["concat_mlp"] = _auc(y["test"], p_mlp)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    r = np.array(rand)
    print(f"k={k} of {len(all_probes)} probes; concat dim {res['concat_dim']}")
    print(f"  FLEET (stack)        {res['fleet']:.4f}")
    print(f"  concat + linear      {res['concat_linear']:.4f}")
    print(f"  concat + MLP         {res['concat_mlp']:.4f}")
    print(f"  random (n={len(r)})       mean {r.mean():.4f}  sd {r.std():.4f}  "
          f"max {r.max():.4f}  FLEET beats {(res['fleet'] > r).mean():.0%}")
    print(f"wrote {a.out}")


# ------------------------------------------------------------------ table
def cmd_table(a) -> None:
    rows = []
    for f in sorted(Path(a.dir).glob("*.json")):
        r = json.load(open(f))
        ds, model = f.stem.split("_", 1)
        rr = np.array(r["random"])
        rows.append({"dataset": ds, "model": model, "k": r["k"], "fleet": r["fleet"],
                     "concat_linear": r["concat_linear"], "concat_mlp": r["concat_mlp"],
                     "random_mean": rr.mean(), "random_sd": rr.std(), "random_max": rr.max(),
                     "beats_random": (r["fleet"] > rr).mean()})
    df = pd.DataFrame(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "selection_ablation.csv", index=False)
    lines = ["\\begin{tabular}{llccccc}", "\\toprule",
             "Dataset & Model & FLEET & Concat+linear & Concat+MLP & Random (mean $\\pm$ sd) & $|S|$ \\\\",
             "\\midrule"]
    for _, r in df.iterrows():
        best = max(r.fleet, r.concat_linear, r.concat_mlp)
        f = lambda v: f"\\textbf{{{v:.3f}}}" if round(v, 3) == round(best, 3) else f"{v:.3f}"
        lines.append(f"{r.dataset} & {r.model} & {f(r.fleet)} & {f(r.concat_linear)} & "
                     f"{f(r.concat_mlp)} & {r.random_mean:.3f} $\\pm$ {r.random_sd:.3f} & {r.k} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "table_selection_ablation.tex").write_text("\n".join(lines))
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nFLEET > concat+linear in {(df.fleet > df.concat_linear).sum()}/{len(df)}, "
          f"> concat+MLP in {(df.fleet > df.concat_mlp).sum()}/{len(df)}, "
          f"> best random in {(df.fleet > df.random_max).sum()}/{len(df)}")
    print(f"wrote {out}/table_selection_ablation.tex")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base", required=True)
    r.add_argument("--train-split", default="train")
    r.add_argument("--valid-split", default="validation")
    r.add_argument("--test-split", default="test")
    r.add_argument("--detector", required=True, help="FLEET bundle")
    r.add_argument("--ablation", required=True, help="bundle with every probe")
    r.add_argument("--pca-dim", type=int, default=128)
    r.add_argument("--repeats", type=int, default=20)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", required=True)
    t = sub.add_parser("table")
    t.add_argument("--dir", required=True)
    t.add_argument("--out", default="figs/analysis")
    a = ap.parse_args()
    {"run": cmd_run, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
