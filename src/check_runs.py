#!/usr/bin/env python3
"""Check whether a split has finished offline extraction and evaluation.

    python -m src.check_runs /path/to/run1/llama31_8b

Reports, per split: how many samples were generated, which feature families are
on disk and for how many samples, whether labels exist, and whether the label
distribution is usable for fitting.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

SITES = ["hs", "attn_head", "ffn", "attn_block"]
POOLINGS = ["mean", "first", "last"]


def check_split(split_dir: Path) -> bool:
    print(f"\n=== {split_dir.name}  ({split_dir})")
    if not split_dir.is_dir():
        print("  MISSING directory")
        return False

    gen = split_dir / "generation.jsonl"
    n_gen = sum(1 for _ in gen.open()) if gen.exists() else 0
    print(f"  generation.jsonl : {n_gen if gen.exists() else 'MISSING'}")

    shards = sorted(split_dir.glob("generation.shard*.jsonl"))
    if shards:
        total = sum(sum(1 for _ in s.open()) for s in shards)
        state = "not merged" if n_gen == 0 else "merged"
        print(f"  shard files      : {len(shards)} ({total} rows, {state})")

    feat = split_dir / "features"
    counts: dict[str, int] = {}
    if feat.is_dir():
        for site in SITES:
            for pool in POOLINGS:
                n = sum(1 for _ in feat.glob(f"*_{site}_{pool}.pkl"))
                if n:
                    counts[f"{site}_{pool}"] = n
        n_stream = sum(1 for _ in feat.glob("*_token_scores.pkl"))
        if n_stream:
            counts["token_scores"] = n_stream
    if not counts:
        print("  features/        : NONE")
    else:
        for tag, n in counts.items():
            flag = "" if n == n_gen else f"  <-- differs from generation ({n_gen})"
            print(f"  {tag:<20}: {n}{flag}")

    csv = split_dir / "evaluation_results.csv"
    labelled = 0
    if not csv.exists():
        print("  evaluation_results.csv : MISSING  (70B judging not run)")
    else:
        import csv as _csv

        with csv.open(newline="", encoding="utf-8") as f:
            rows = list(_csv.DictReader(f))
        if "detector_label" not in (rows[0] if rows else {}):
            print(f"  evaluation_results.csv : {len(rows)} rows, NO detector_label column")
        else:
            dist = Counter(
                (r["detector_label"] or "NaN").strip() or "NaN" for r in rows
            )
            labelled = sum(v for k, v in dist.items() if k not in ("NaN", "nan", ""))
            print(f"  evaluation_results.csv : {len(rows)} rows | {dict(dist)}")
            print(f"  usable labels    : {labelled} "
                  f"(refusals/NaN excluded)")

    # A split is fit-ready when pooled features and both classes are present.
    has_pooled = any(k.endswith("_mean") for k in counts)
    ok = n_gen > 0 and has_pooled and labelled > 0
    print(f"  -> {'READY for fitting' if ok else 'NOT ready'}")
    return ok


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    base = Path(sys.argv[1])
    splits = sys.argv[2:] or ["train", "validation", "test", "test_stream"]

    ready = {}
    for name in splits:
        d = base / name
        if name == "test_stream" and not d.exists():
            continue  # not created until the streaming run
        ready[name] = check_split(d)

    print("\n" + "=" * 50)
    need = [s for s in ("train", "validation") if not ready.get(s)]
    if need:
        print(f"Cannot fit the ensemble yet: {', '.join(need)} not ready.")
    else:
        print("train and validation are ready -> export_hallulens_stream.sh can run.")


if __name__ == "__main__":
    main()
