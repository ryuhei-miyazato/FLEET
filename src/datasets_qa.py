#!/usr/bin/env python3
"""Adapters that put TriviaQA and PopQA into the PreciseWikiQA schema.

The pipeline needs four things from a short-answer QA dataset: a question, a
gold answer, a stable id, and a grouping key that keeps related questions on the
same side of a train/test split. Everything else — generation, feature
extraction, judging, detector fitting — is dataset-agnostic once those exist.

Column detection rather than hardcoding
---------------------------------------
Field names differ between datasets and change between revisions, so each
adapter lists candidate names per role and takes the first that is present,
reporting what it found. A hardcoded name that silently disappears would show up
as an empty answer column and a run full of "incorrect" labels, which is a
failure mode worth designing out.

Splits
------
Neither dataset ships the three splits this project uses. TriviaQA's test split
has no answers, and PopQA is distributed as a single split. Both are therefore
re-split here, deterministically and **grouped**: all questions sharing a
grouping key (the subject entity for PopQA, the Wikipedia page for
PreciseWikiQA) land in the same split. Splitting at random instead would put
near-duplicate questions about one entity on both sides and inflate the test
numbers.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd


@dataclass
class DatasetSpec:
    """How to load one QA dataset and map it onto the common schema."""

    name: str
    hf_path: str
    hf_config: str | None
    # Candidate column names, in priority order, per role.
    question_cols: tuple[str, ...]
    answer_cols: tuple[str, ...]
    id_cols: tuple[str, ...] = ()
    group_cols: tuple[str, ...] = ()
    # Upstream splits usable as-is. Only honoured when all three of
    # train/validation/test are present; otherwise the dataset is re-split.
    native_splits: tuple[str, ...] = ()
    # Upstream splits concatenated to form the pool for a re-split.
    pool_splits: tuple[str, ...] = ("train",)
    answer_parser: Callable[[Any], tuple[str, list[str]]] | None = None
    # Drop rows whose question text repeats with a different gold answer.
    drop_conflicting_duplicates: bool = False
    notes: str = ""


def _pick(df: pd.DataFrame, candidates: tuple[str, ...], role: str,
          required: bool = True) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise ValueError(
            f"No column for {role}: tried {candidates}, "
            f"dataset has {sorted(df.columns.tolist())}"
        )
    return None


# -----------------------------------------------------------------------------
# Answer parsers
# -----------------------------------------------------------------------------

def parse_plain(value: Any) -> tuple[str, list[str]]:
    return str(value).strip(), []


def _as_list(v: Any) -> list:
    """A list from whatever the loader produced.

    Converting the HF dataset to pandas turns nested lists into numpy arrays,
    and ``array or default`` raises because an array has no single truth value.
    """
    if v is None:
        return []
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return list(v)
    return [v]


def _first_present(*values: Any) -> Any:
    """The first value that is not None and not empty, arrays included."""
    for v in values:
        if v is None:
            continue
        if isinstance(v, np.ndarray):
            if v.size:
                return v
            continue
        if isinstance(v, (list, tuple, str)) and len(v) == 0:
            continue
        return v
    return None


def parse_triviaqa_answer(value: Any) -> tuple[str, list[str]]:
    """TriviaQA stores a dict with a canonical value plus alias lists.

    The aliases matter: a judge shown only "Zubin Mehta" will mark "Mehta"
    wrong, so they are carried through and shown to the judge alongside the
    canonical answer.
    """
    if isinstance(value, dict):
        primary = str(_first_present(value.get("value"),
                                     value.get("normalized_value")) or "").strip()
        aliases = _as_list(_first_present(value.get("aliases"),
                                          value.get("normalized_aliases")))
    else:
        primary, aliases = str(value).strip(), []
    aliases = [str(a).strip() for a in aliases if str(a).strip()]
    aliases = [a for a in dict.fromkeys(aliases) if a.lower() != primary.lower()]
    return primary, aliases


def parse_list_answer(value: Any) -> tuple[str, list[str]]:
    """PopQA stores acceptable answers as a JSON-encoded list of strings."""
    items: list[str] = []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            items = [str(v) for v in parsed] if isinstance(parsed, list) else [value]
        except json.JSONDecodeError:
            items = [value]
    elif isinstance(value, (list, tuple)):
        items = [str(v) for v in value]
    else:
        items = [str(value)]
    items = [i.strip() for i in items if str(i).strip()]
    if not items:
        return "", []
    return items[0], items[1:]


# -----------------------------------------------------------------------------
# Registry
# -----------------------------------------------------------------------------

SPECS: dict[str, DatasetSpec] = {
    "precise_wikiqa": DatasetSpec(
        name="precise_wikiqa",
        hf_path="WangResearchLab/SteeringSafety",
        hf_config="PreciseWiki",
        question_cols=("prompt", "question"),
        answer_cols=("answer", "gold_answer"),
        id_cols=("pageid", "title"),
        group_cols=("pageid", "title"),
        native_splits=("train", "validation", "test"),
        pool_splits=("train", "validation", "test"),
        answer_parser=parse_plain,
        notes="HalluLens PreciseWikiQA as prepared by SteeringSafety.",
    ),
    "triviaqa": DatasetSpec(
        name="triviaqa",
        hf_path="mandarjoshi/trivia_qa",
        hf_config="rc.nocontext",
        question_cols=("question",),
        answer_cols=("answer",),
        id_cols=("question_id", "id"),
        group_cols=("question_id", "id"),
        # The upstream test split has no answers, so it cannot be judged. Using
        # upstream train/validation as-is and carving a test set out of train
        # would put the same rows in both, so all three splits are rebuilt from
        # the labelled pool instead.
        native_splits=(),
        pool_splits=("train", "validation"),
        answer_parser=parse_triviaqa_answer,
        notes="Use rc.nocontext so the model answers from parametric knowledge.",
    ),
    "popqa": DatasetSpec(
        name="popqa",
        hf_path="akariasai/PopQA",
        hf_config=None,
        question_cols=("question",),
        answer_cols=("possible_answers", "obj"),
        id_cols=("id",),
        # Grouping on the question text, not the subject: 14.6% of PopQA rows
        # share their exact question string with another row, and grouping only
        # by subject would still let an identical question appear on both sides
        # of a split.
        group_cols=("question",),
        native_splits=(),
        pool_splits=("test",),
        answer_parser=parse_list_answer,
        # Measured on the released popQA.tsv (14,267 rows): 881 question strings
        # occur more than once and 559 of those carry mutually inconsistent gold
        # answers, covering 1,333 rows (9.3%). "Who was the director of Pilot?"
        # appears 22 times with a different director each time, because the
        # subject is an ambiguous episode title. Correctness is undefined for
        # those rows under any metric, so they are dropped by default.
        drop_conflicting_duplicates=True,
        notes=("Single upstream split; entity popularity is in s_pop/o_pop. "
               "~9% of rows are ambiguous duplicates and are dropped."),
    ),
}


# -----------------------------------------------------------------------------
# Loading and splitting
# -----------------------------------------------------------------------------

def _stable_bucket(key: str, buckets: int, salt: str) -> int:
    """Deterministic hash bucket, stable across processes and Python versions.

    ``hash()`` is salted per process, so it cannot be used: a resumed run would
    land samples in different splits than the original.
    """
    digest = hashlib.sha1(f"{salt}:{key}".encode()).hexdigest()
    return int(digest[:8], 16) % buckets


def grouped_split(
    df: pd.DataFrame,
    group_col: str,
    split: str,
    fractions: dict[str, float],
    salt: str = "",
) -> pd.DataFrame:
    """Assign rows to a split by hashing their group key.

    Grouping is the point: questions sharing an entity go together, so a test
    score is not helped by having seen a near-identical question in training.
    """
    order = ["train", "validation", "test"]
    weights = [fractions.get(s, 0.0) for s in order]
    total = sum(weights)
    if total <= 0:
        raise ValueError("split fractions must sum to something positive")
    cum, edges = 0.0, []
    for w in weights:
        cum += w / total
        edges.append(cum)

    keys = df[group_col].astype(str)
    buckets = keys.map(lambda k: _stable_bucket(k, 10_000, salt) / 10_000.0)
    assigned = pd.cut(buckets, [0.0] + edges, labels=order, include_lowest=True)
    out = df[assigned == split].reset_index(drop=True)
    return out


def load_qa_dataset(
    dataset: str,
    split: str,
    *,
    hf_path: str | None = None,
    hf_config: str | None = None,
    fractions: dict[str, float] | None = None,
    subsample: int = 0,
    seed: int | None = None,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    """Return a DataFrame with prompt / answer / answer_aliases / group key.

    Also attaches ``_dataset_split`` and, when the dataset has no native split
    of that name, performs the grouped re-split described above.
    """
    from datasets import load_dataset

    if dataset not in SPECS:
        raise ValueError(f"Unknown dataset {dataset!r}; known: {sorted(SPECS)}")
    spec = SPECS[dataset]
    path = hf_path or spec.hf_path
    config = hf_config if hf_config is not None else spec.hf_config

    # Native splits are used only when the dataset provides all three. A mix
    # would silently overlap: taking train as-is while carving test out of it
    # puts the same rows on both sides.
    native = {"train", "validation", "test"}.issubset(set(spec.native_splits))
    load_splits = [split] if native else list(spec.pool_splits)
    log(f"loading {path}" + (f" / {config}" if config else "")
        + f" / {'+'.join(load_splits)}")

    frames = []
    for sp in load_splits:
        ds = (load_dataset(path, config, split=sp) if config
              else load_dataset(path, split=sp))
        frames.append(ds.to_pandas())
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    log(f"  {len(df)} rows, columns: {sorted(df.columns.tolist())}")

    q_col = _pick(df, spec.question_cols, "question")
    a_col = _pick(df, spec.answer_cols, "answer")
    id_col = _pick(df, spec.id_cols, "id", required=False)
    g_col = _pick(df, spec.group_cols, "group key", required=False)
    log(f"  using question={q_col!r} answer={a_col!r} id={id_col!r} group={g_col!r}")

    parser = spec.answer_parser or parse_plain
    parsed = df[a_col].map(parser)
    out = pd.DataFrame({
        "prompt": df[q_col].astype(str).str.strip(),
        "answer": [p[0] for p in parsed],
        "answer_aliases": [p[1] for p in parsed],
    })
    out["_group_key"] = (df[g_col].astype(str) if g_col
                         else out["prompt"].map(lambda s: s[:64]))
    out["_source_id"] = (df[id_col].astype(str) if id_col
                         else out.index.map(lambda i: f"row{i:06d}"))
    # Carry through anything useful for later analysis without renaming it.
    for extra in ("s_pop", "o_pop", "prop", "subj", "obj", "h_score_cat",
                  "title", "pageid"):
        if extra in df.columns:
            out[extra] = df[extra]

    # One row per source question. TriviaQA's rc configs pair each question
    # with its Wikipedia and its web evidence separately, so the same
    # question_id appears more than once. Duplicates share a sample id, are
    # generated twice, and collapse to one when shards are merged -- a subsample
    # of N then comes back as roughly N / 1.7 questions.
    dup = out["_source_id"].duplicated(keep="first")
    if int(dup.sum()):
        log(f"  dropping {int(dup.sum())} rows that repeat a question id "
            f"({dup.mean():.1%}); {int((~dup).sum())} unique questions remain")
        out = out[~dup].reset_index(drop=True)

    if spec.drop_conflicting_duplicates:
        # Same question, different gold answer: whatever the model says is
        # simultaneously right and wrong depending on which row it is scored
        # against, so these rows add label noise in both directions.
        sig = out.groupby("prompt")["answer"].transform(
            lambda s: s.str.lower().nunique())
        conflicting = (out["prompt"].duplicated(keep=False)) & (sig > 1)
        if int(conflicting.sum()):
            log(f"  dropping {int(conflicting.sum())} rows "
                f"({conflicting.mean():.1%}) whose question text repeats with a "
                f"different gold answer")
            out = out[~conflicting].reset_index(drop=True)

    empty = int((out["answer"].str.len() == 0).sum())
    if empty:
        log(f"  dropping {empty} rows with an empty gold answer")
        out = out[out["answer"].str.len() > 0].reset_index(drop=True)

    if not native:
        fr = fractions or {"train": 0.6, "validation": 0.15, "test": 0.25}
        before = len(out)
        out = grouped_split(out, "_group_key", split, fr, salt=dataset)
        log(f"  grouped re-split ({fr}) -> {len(out)} of {before} rows for "
            f"{split!r}; groups do not cross splits")

    if subsample and len(out) > subsample:
        # Deterministic by source id, not by shuffling: every model and every
        # resumed shard must see the same subset, or cross-model numbers are
        # measured on different questions.
        keys = out["_source_id"].astype(str)
        rank = keys.map(lambda k: _stable_bucket(k, 1_000_000, f"{dataset}:sub"))
        out = out.loc[rank.sort_values().index[:subsample]].reset_index(drop=True)
        log(f"  subsampled to {len(out)} rows (deterministic by source id)")

    out["_dataset_split"] = split
    if seed is not None:
        out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


def describe_specs() -> str:
    lines = []
    for name, s in SPECS.items():
        lines.append(
            f"{name}: {s.hf_path}" + (f" / {s.hf_config}" if s.hf_config else "")
            + f" | native splits: {s.native_splits or '(none)'}"
        )
        if s.notes:
            lines.append(f"    {s.notes}")
    return "\n".join(lines)


__all__ = ["SPECS", "DatasetSpec", "load_qa_dataset", "grouped_split",
           "describe_specs"]
