#!/usr/bin/env python3
"""Derive two labelled views of each split: the dataset's own metric, and the judge.

    python -m src.make_label_views --base <…/popqa/run1/<model_tag>> --dataset popqa

For every split directory (train / validation / test) this writes two siblings,
``<split>.official`` and ``<split>.judge``. Each holds its own
``evaluation_results.csv`` and symlinks to the original ``features/`` and
``generation.jsonl``, so the activations are stored once and every existing
training and scoring tool works on either view unchanged -- it is only a
different directory.

**Official labels are recomputed here**, from the stored generations and gold
answers, with the rule the dataset's paper uses (TriviaQA: normalised exact
match over aliases; PopQA: substring containment). They are deterministic, so
changing the rule costs nothing: rerun this script, no API calls.

**The judge labels** are the LLM-as-a-judge verdicts already in
``evaluation_results.csv`` (``judge_correct``).

**Refusals** are shared between the two views by default, taken from the
judge's abstention call, so the two label sets differ only in how correctness
is decided. ``--official-refusals none`` instead counts refusals as ordinary
answers, as accuracy in the original papers does.

The report at the end matters: if the official rule marks far fewer answers
correct than the judge does, the rule is not suited to free-form answers (exact
match against a sentence almost never fires), and that should be decided
before any detector is trained on it.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .labeling import OFFICIAL_RULE, heuristic_refusal, official_label
except ImportError:
    from labeling import OFFICIAL_RULE, heuristic_refusal, official_label

SPLITS = ("train", "validation", "test")
# The feature cache is shared too. Each view would otherwise rebuild its own
# copy of the same activations -- around 10 GB per view for an 8B model's
# training split. Sharing is safe: the cache stores the sample ids it was built
# for and is rebuilt whenever they do not match, which only happens if two views
# exclude different refusals; run such views one after the other.
LINKED = ("features", "generation.jsonl", "features_cache")


def parse_aliases(v) -> list[str]:
    if isinstance(v, (list, tuple, np.ndarray)):
        return [str(x) for x in v]
    if not isinstance(v, str) or not v.strip():
        return []
    for parser in (json.loads, ast.literal_eval):
        try:
            out = parser(v)
            if isinstance(out, (list, tuple)):
                return [str(x) for x in out]
        except Exception:
            continue
    return [v]


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink():
            dst.unlink()
        else:
            return          # a real directory is left alone, never overwritten
    os.symlink(os.path.relpath(src, dst.parent), dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="…/<dataset>/run1/<model_tag>")
    ap.add_argument("--dataset", required=True, choices=sorted(OFFICIAL_RULE))
    ap.add_argument("--official-rule", default=None,
                    choices=["exact_match", "contains"],
                    help="Override the dataset's own rule")
    ap.add_argument("--official-refusals", default=None,
                    choices=["judge", "heuristic", "none"],
                    help="judge: share the judge's refusals (default); "
                         "heuristic: detect them without the judge; "
                         "none: count refusals as answers, as paper accuracy does")
    ap.add_argument("--show", type=int, default=0,
                    help="Print this many removed refusals and kept "
                         "hallucinations from the test split, to check the "
                         "refusal rule by eye")
    ap.add_argument("--view-suffix", default="",
                    help="Appended to the official view's name, e.g. "
                         "'_norefusal' writes <split>.official_norefusal. Lets a "
                         "second refusal policy sit beside the first instead of "
                         "overwriting the labels a detector was trained on.")
    args = ap.parse_args()

    rule = args.official_rule or OFFICIAL_RULE[args.dataset]
    base = Path(args.base)
    if args.official_refusals is None:
        # With a judge, share its refusals; without one, follow the papers,
        # whose accuracy counts a refusal as a wrong answer.
        any_judge = any((base / s_ / "evaluation_results.csv").exists() for s_ in SPLITS)
        args.official_refusals = "judge" if any_judge else "none"
    if rule is None:
        raise SystemExit(f"{args.dataset} has no published deterministic rule")
    print(f"{args.dataset}: official rule = {rule}, refusals = {args.official_refusals}")

    for split in SPLITS:
        src = base / split
        res = src / "evaluation_results.csv"
        gen = src / "generation.jsonl"
        if res.exists():
            df = pd.read_csv(res)
        elif gen.exists():
            # No judge was run. The generations carry every dataset column,
            # gold answer and aliases included, which is all the official
            # rule needs; no API is involved.
            df = pd.DataFrame([json.loads(l) for l in gen.open() if l.strip()])
        else:
            print(f"[{split}] neither evaluation_results.csv nor generation.jsonl; skipped")
            continue
        need = {"sample_id", "generation", "answer"}
        if not need <= set(df.columns):
            raise SystemExit(f"{res} is missing {sorted(need - set(df.columns))}")
        alias_col = next((c for c in ("answer_aliases", "aliases") if c in df.columns), None)
        aliases = (df[alias_col].map(parse_aliases) if alias_col
                   else pd.Series([[]] * len(df)))

        has_judge = "is_refusal" in df.columns and "judge_correct" in df.columns
        judge_refusal = df["is_refusal"].fillna(False).astype(bool) \
            if "is_refusal" in df.columns else pd.Series(False, index=df.index)
        if args.official_refusals == "judge":
            if not has_judge:
                raise SystemExit(
                    f"[{split}] --official-refusals judge needs the judge's "
                    "verdicts, and none were found. Use none (refusals count "
                    "as answers, as in the original papers) or heuristic.")
            off_refusal = judge_refusal
        elif args.official_refusals == "heuristic":
            # Only answers the rule marked wrong can be refusals: one that
            # contains the gold answer answered the question, however hedged.
            # This is what makes a broad refusal pattern list safe to use.
            flagged = df["generation"].astype(str).map(heuristic_refusal)
            off_refusal = flagged & pd.Series(~np.array([
                bool(official_label(args.dataset, str(g), str(a), al, rule=rule))
                for g, a, al in zip(df["generation"], df["answer"], aliases)]),
                index=df.index)
        else:
            off_refusal = pd.Series(False, index=df.index)

        off_correct = np.array([
            bool(official_label(args.dataset, str(g), str(a), al, rule=rule))
            for g, a, al in zip(df["generation"], df["answer"], aliases)])
        judge_correct = None if not has_judge else (df["judge_correct"].map(
            lambda v: str(v).lower() in ("true", "1", "1.0"))
            )

        def write(view: str, correct: np.ndarray, refusal: pd.Series) -> pd.DataFrame:
            out_dir = base / f"{split}.{view}"
            out_dir.mkdir(exist_ok=True)
            (src / "features_cache").mkdir(exist_ok=True)
            for name in LINKED:
                if (src / name).exists():
                    link(src / name, out_dir / name)
            v = df.copy()
            v["is_refusal"] = refusal.to_numpy()
            v["is_correct"] = correct
            v["is_hallucination"] = (~refusal.to_numpy()) & (~correct)
            v["detector_label"] = np.where(refusal.to_numpy(), np.nan,
                                           v["is_hallucination"].astype(float))
            v["label_source"] = view
            # Record how these labels were made, so a view can never be
            # mistaken for one built under a different rule.
            is_off = view.startswith("official")
            v["label_rule"] = rule if is_off else "llm_judge"
            v["refusal_rule"] = args.official_refusals if is_off else "llm_judge"
            v.to_csv(out_dir / "evaluation_results.csv", index=False)
            return v

        off_name = f"official{args.view_suffix}"
        vo = write(off_name, off_correct, off_refusal)
        (base / f"{split}.{off_name}" / "label_meta.json").write_text(json.dumps(
            {"dataset": args.dataset, "rule": rule,
             "paper_rule": OFFICIAL_RULE[args.dataset],
             "refusals": args.official_refusals}, indent=2))
        if judge_correct is not None:
            vj = write("judge", judge_correct.to_numpy(), judge_refusal)
        else:
            vj = None

        n = len(df)
        lo = vo["detector_label"].dropna()
        if args.show and split == "test":
            # Eyeball both sides of the boundary: what was removed as a refusal,
            # and what was kept as a hallucination.
            ref_ex = df.loc[off_refusal.to_numpy(), "generation"].astype(str).head(args.show)
            hal_ex = vo.loc[vo["detector_label"] == 1, "generation"].astype(str).head(args.show)
            print(f"  [{split}] removed as refusals, e.g.:")
            for g in ref_ex: print("     - " + g.replace("\n", " ")[:110])
            print(f"  [{split}] kept as hallucinations, e.g.:")
            for g in hal_ex: print("     - " + g.replace("\n", " ")[:110])
        if rule == "exact_match":
            # Without a judge, the only check on exact match is how much
            # containment would have accepted instead. A large gap means the
            # answers are sentences and exact match is failing on correct ones.
            cont = np.array([
                bool(official_label(args.dataset, str(g), str(a), al, rule="contains"))
                for g, a, al in zip(df["generation"], df["answer"], aliases)])
            print(f"[{split}] correct under exact match {off_correct.mean():.1%} "
                  f"vs containment {cont.mean():.1%}")
            if cont.mean() > 0 and off_correct.mean() < 0.5 * cont.mean():
                print("    WARNING: exact match accepts under half of what "
                      "containment does -- the answers are mostly sentences. "
                      "Labels under exact match will call many correct answers "
                      "hallucinations.")
        line = (f"[{split}] n={n}  official: refusals {int(off_refusal.sum())}, "
                f"hallucination {lo.mean():.1%} of {len(lo)}")
        if vj is not None:
            lj = vj["detector_label"].dropna()
            both = (~judge_refusal) & (~off_refusal)
            a = off_correct[both.to_numpy()]
            b = judge_correct.to_numpy()[both.to_numpy()]
            line += (f"  | judge: refusals {int(judge_refusal.sum())}, "
                     f"hallucination {lj.mean():.1%} of {len(lj)}"
                     f"  | correct: official {a.mean():.1%} vs judge {b.mean():.1%}, "
                     f"agreement {(a == b).mean():.1%}, kappa {kappa(a, b):.2f}")
            if b.mean() > 0 and a.mean() < 0.5 * b.mean():
                line += ("\n    WARNING: the official rule accepts under half of "
                         "what the judge accepts. On free-form answers exact match "
                         "rarely fires; consider --official-rule contains.")
        print(line)


if __name__ == "__main__":
    main()
