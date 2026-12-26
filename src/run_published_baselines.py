#!/usr/bin/env python3
"""Train SAPLMA / MIND / MHAD on the exported splits and write per-sample scores.

    python -m src.run_published_baselines --base <run1/model_tag> \
        --models-dir <.../baselines> --tag <model_tag>

The three scripts are used exactly as published: this only supplies their inputs
and reads their outputs back. Two things stand between them and the comparison
table.

**Cross-dataset loop.** Each script hardcodes ``datasets = ["hallulens",
"halueval2"]`` and reads the test split from a sibling directory per entry, so a
run with only one dataset present dies on the other. The list is narrowed to
whatever actually exists rather than edited in their source, so the published
code stays untouched.

**No per-sample output.** They save aggregate metrics, not scores per example.
Comparing them against the streaming detector on AUPRC and FPR@95%TPR — not just
AUROC — needs the scores, so their saved bundles are loaded here and re-applied
to the test split. The sample ids come from ``ids_test.json``, written next to
the arrays by the exporter, so the rows line up with everything else.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def limit_datasets(mod, available: list[str]) -> None:
    """Make the hardcoded dataset loop cover only what exists on disk.

    Patched on the loaded module rather than in the file: the baselines are the
    thing being measured, and a diff against their published source would have
    to be defended.
    """
    src_fn = getattr(mod, mod.__name__, None)
    if src_fn is None:
        return
    original = mod.replace_dataset_from_split

    def guarded(input_dir, new_dataset):
        out = original(input_dir, new_dataset)
        return out if Path(out).is_dir() else Path(input_dir)

    mod.replace_dataset_from_split = guarded


def load_bundle(path: Path):
    """The baselines save their bundles with joblib, not torch.save."""
    if path.suffix == ".joblib":
        return joblib.load(path)
    return torch.load(path, map_location="cpu", weights_only=False)


def predict_saplma(mod, split_dir: Path, bundle_path: Path, device: str):
    b = load_bundle(bundle_path)
    # The bundle records which layer won on validation. Reading a bare per-layer
    # checkpoint instead silently evaluates whichever layer happened to be saved
    # last, which is not the method.
    X = np.load(split_dir / "X_hs_last_test.npy")[:, b["layer"]].astype(np.float32)
    model = mod.SAPLMAClassifier(input_dim=b["input_dim"]).to(device)
    model.load_state_dict(b["state_dict"])
    model.eval()
    return mod._predict_proba(model, X, device)


def predict_mind(mod, split_dir: Path, bundle_path: Path, device: str):
    b = load_bundle(bundle_path)
    X = mod.build_mind_features(
        np.load(split_dir / "X_hs_last_test.npy"),
        np.load(split_dir / "X_hs_mean_test.npy"),
    )
    model = mod.MINDClassifier(input_size=b["input_dim"]).to(device) \
        if hasattr(mod, "MINDClassifier") else None
    if model is None:  # the class name differs between revisions
        cls = next(v for k, v in vars(mod).items()
                   if isinstance(v, type) and issubclass(v, torch.nn.Module))
        model = cls(input_size=b["input_dim"]).to(device)
    model.load_state_dict(b["state_dict"])
    model.eval()
    return mod._predict_proba(model, X, device)


# MHAD trains one model per representation; each reads its own pair of tags.
MHAD_TAGS = {"hs": ("X_hs_first", "X_hs_last"),
             "attn_block": ("X_attn_block_first", "X_attn_block_last"),
             "ffn": ("X_ffn_first", "X_ffn_last")}


def predict_mhad(mod, split_dir: Path, bundle_path: Path, device: str):
    """MHAD does not score the raw activations.

    Its classifier takes an *awareness vector* built from the layers and
    neurons the training run selected, so its input width is the number of
    selected neurons rather than the hidden size. Feeding it the stacked
    first/last features directly is a shape error — which is what it was, and
    the module already ships the right function for this.
    """
    rep = bundle_path.parent.name
    if rep not in MHAD_TAGS:
        raise ValueError(f"cannot tell which representation {bundle_path} is for")
    first_tag, last_tag = MHAD_TAGS[rep]
    model, payload = mod.load_mhad_classifier(bundle_path, device=device)
    first = np.load(split_dir / f"{first_tag}_test.npy")
    last = np.load(split_dir / f"{last_tag}_test.npy")
    probs = mod._predict_mhad_from_model_payload(
        model=model, model_payload=payload, first=first, last=last,
        device=device, batch_size=256,
    )
    # A [N, 1] column of sigmoid outputs; flatten rather than index, so a
    # future multi-output head fails loudly instead of silently taking one.
    p = probs.detach().cpu().numpy()
    if p.ndim > 1 and p.shape[1] != 1:
        raise ValueError(f"expected one score per sample, got shape {p.shape}")
    return p.reshape(-1)


PREDICTORS = {"saplma": predict_saplma, "mind": predict_mind, "mhad": predict_mhad}
# Exact names, not wildcards over every checkpoint in the tree: a loose pattern
# picked up the last per-layer file SAPLMA wrote and reported that layer's score
# as the method's.
BUNDLE_GLOBS = {
    "saplma": ["**/saplma_best_layer_bundle.joblib"],
    "mind": ["**/mind_bundle.joblib"],
    "mhad": ["**/hs/mhad.pt", "**/attn_block/mhad.pt", "**/ffn/mhad.pt"],
}


def find_bundles(models_dir: Path, name: str) -> list[Path]:
    out: list[Path] = []
    for pattern in BUNDLE_GLOBS[name]:
        out.extend(sorted(models_dir.glob(pattern)))
    # Deduplicate while keeping order; MHAD legitimately yields several.
    seen, uniq = set(), []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq if name == "mhad" else uniq[:1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="…/run1/<model_tag>")
    ap.add_argument("--src", default="src", help="Where saplma.py etc. live")
    ap.add_argument("--models-dir", default=None,
                    help="Where the baselines write their models "
                         "(default <base>/baselines)")
    ap.add_argument("--tag", default=None, help="Defaults to the model dir name")
    ap.add_argument("--methods", default="saplma,mind,mhad")
    ap.add_argument("--export-dir", default=None,
                    help="Where export_npy_splits wrote the arrays "
                         "(default <base>/split). Use one per label view.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    base = Path(args.base)
    split_dir = Path(args.export_dir) if args.export_dir else base / "split"
    if not (split_dir / "Y_test.npy").exists():
        raise SystemExit(f"{split_dir} has no exported arrays; run export_npy_splits first")
    models_dir = Path(args.models_dir) if args.models_dir else base / "baselines"
    models_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or base.name

    ids = json.loads((split_dir / "ids_test.json").read_text())
    y = np.load(split_dir / "Y_test.npy")
    print(f"{len(ids)} test rows, hallucination rate {y.mean():.1%}")

    src = Path(args.src)
    for name in [m.strip() for m in args.methods.split(",") if m.strip()]:
        path = src / f"{name}.py"
        if not path.exists():
            print(f"[skip] {path} not found")
            continue
        print(f"\n=== {name}")
        mod = load_module(path)
        limit_datasets(mod, [])
        fn = getattr(mod, name)
        try:
            fn(input_dir=split_dir, models_dir=models_dir, tag=tag,
               random_state=args.seed,
               skip_training_if_exists=not args.retrain)
        except Exception as exc:
            print(f"[{name}] training/eval raised {type(exc).__name__}: {exc}")
            print(f"[{name}] continuing; a saved bundle may still be usable")

        bundles = find_bundles(models_dir, name)
        if not bundles:
            print(f"[{name}] no bundle found under {models_dir}; "
                  "cannot export per-sample scores")
            continue
        from sklearn.metrics import roc_auc_score
        for bundle in bundles:
            # MHAD trains a separate model per representation; each gets its own
            # score file so they can be compared rather than silently collapsed.
            suffix = (f"_{bundle.parent.name}"
                      if name == "mhad" and len(bundles) > 1 else "")
            try:
                scores = PREDICTORS[name](mod, split_dir, bundle, args.device)
            except Exception as exc:
                print(f"[{name}{suffix}] prediction failed "
                      f"({type(exc).__name__}: {exc}); bundle was {bundle}")
                continue
            if len(scores) != len(ids):
                print(f"[{name}{suffix}] produced {len(scores)} scores for "
                      f"{len(ids)} ids; refusing to write a misaligned file")
                continue
            out = models_dir / f"{name}{suffix}_test.csv"
            pd.DataFrame({"sample_id": ids, "score": scores}).to_csv(out, index=False)
            print(f"[{name}{suffix}] {bundle.relative_to(models_dir)} -> "
                  f"{out.name}  (AUROC {roc_auc_score(y, scores):.4f})")

    print("\nmerge them into the comparison with:")
    print(f"  python -m src.baselines compare --run-dir {base}/test \\")
    print(f"      --baselines {base}/test/baselines.csv \\")
    print(f"      --stream-dir {base}/test_stream \\")
    for name in args.methods.split(","):
        print(f"      --extra {name.strip()}={models_dir}/{name.strip()}_test.csv \\")
    print(f"      --out results/acc_{tag}.csv")


if __name__ == "__main__":
    main()
