#!/usr/bin/env python3
"""Deterministic correctness labels, following each dataset's own evaluation.

Verified against the reference implementations rather than reconstructed from
the papers:

* **TriviaQA** (``mandarjoshi90/triviaqa``, ``evaluation/triviaqa_evaluation.py``)
  normalises by lowercasing, replacing underscores, stripping punctuation and
  the articles a/an/the, collapsing whitespace, then takes exact match maximised
  over the alias list.
* **PopQA** (``AlexTMallen/adaptive-retrieval``, ``run_model.py``) marks a
  prediction correct if any acceptable answer appears **as a substring** of it,
  trying the raw, lowercased and capitalised forms.

Why both are offered, and why containment is the default for generation
----------------------------------------------------------------------
TriviaQA's exact match assumes a short extracted span. An instruction-tuned
model answering "The answer is politician." fails exact match against
"politician" even though it is right, so strict EM applied to free-form
generation systematically labels correct answers as hallucinations. Containment
is the rule that survives the change of setting, which is presumably why PopQA —
released for exactly this generative setting — uses it.

The trade-off runs the other way too: containment fires on a long answer that
happens to include the gold string somewhere, so it over-credits verbose
output. Neither rule is free, which is the argument for measuring their
agreement with the LLM judge rather than assuming one is ground truth.
"""

from __future__ import annotations

import re
import string
from typing import Iterable, Sequence

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation + "".join(["\u2018", "\u2019", "\u00b4", "`"]))


def normalize_answer(s: str) -> str:
    """TriviaQA's official normalisation, kept operation-for-operation."""
    s = s.lower().replace("_", " ")
    s = "".join(ch if ch not in _PUNCT else " " for ch in s)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split()).strip()


def gold_variants(answer: str, aliases: Iterable[str] | None = None) -> list[str]:
    out = [str(answer)] + [str(a) for a in (aliases or [])]
    return [v for v in dict.fromkeys(out) if v.strip()]


def exact_match(prediction: str, answer: str,
                aliases: Iterable[str] | None = None) -> bool:
    """Normalised exact match, maximised over the gold variants (TriviaQA)."""
    pred = normalize_answer(prediction)
    return any(pred == normalize_answer(g) for g in gold_variants(answer, aliases))


def contains_match(prediction: str, answer: str,
                   aliases: Iterable[str] | None = None) -> bool:
    """Substring containment of any gold variant (PopQA).

    Matches the reference implementation's three surface forms rather than
    normalising, because normalising would also strip punctuation from the
    prediction and change which strings are found.
    """
    for g in gold_variants(answer, aliases):
        if g in prediction or g.lower() in prediction.lower() or g.capitalize() in prediction:
            return True
    return False


def token_f1(prediction: str, answer: str,
             aliases: Iterable[str] | None = None) -> float:
    """TriviaQA's token F1, useful as a soft diagnostic next to the hard labels."""
    from collections import Counter

    best = 0.0
    pred_tokens = normalize_answer(prediction).split()
    for g in gold_variants(answer, aliases):
        gold_tokens = normalize_answer(g).split()
        if not pred_tokens or not gold_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gold_tokens)
        same = sum(common.values())
        if same == 0:
            continue
        precision = same / len(pred_tokens)
        recall = same / len(gold_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


# Each dataset's own rule, so "official" means the same thing the source paper meant.
OFFICIAL_RULE = {
    "triviaqa": "exact_match",
    "popqa": "contains",
    "precise_wikiqa": None,      # no deterministic rule published; judge only
}


def official_label(
    dataset: str,
    prediction: str,
    answer: str,
    aliases: Sequence[str] | None = None,
    rule: str | None = None,
) -> bool | None:
    """Correctness under the dataset's published rule, or ``None`` if it has none."""
    rule = rule or OFFICIAL_RULE.get(dataset)
    if rule is None:
        return None
    if rule == "exact_match":
        return exact_match(prediction, answer, aliases)
    if rule == "contains":
        return contains_match(prediction, answer, aliases)
    raise ValueError(f"Unknown rule {rule!r}")


# -----------------------------------------------------------------------------
# Refusal
# -----------------------------------------------------------------------------

# Refusal openings across the three model families. Llama tends to "I don't
# have information on ...", Qwen and Mistral to "I'm sorry, but ..." or "I
# couldn't find ...". The first version of this list only covered the Llama
# style and found no refusals at all for Qwen, which refused a fifth of the time
# on PreciseWikiQA -- so the list is deliberately broad, and the guard against
# over-matching lives in how it is used (see heuristic_refusal).
_NEG = r"(?:do not|don't|did not|didn't|could not|couldn't|cannot|can't|am unable to|'m unable to|am not able to|'m not able to|have no|lack)"
_REFUSAL_PATTERNS = [
    rf"^i {_NEG}\b",
    rf"^i(?: am|'m) (?:sorry|afraid)\b",
    r"^(?:sorry|unfortunately|apologies|i apologize)\b",
    r"^i(?: am|'m) not (?:sure|aware|familiar|certain|able|confident)\b",
    r"^i(?: do not|don't) know\b",
    r"^(?:there is|there's|there are|there isn't|there aren't) (?:no|not|little|limited|insufficient)\b",
    r"^no (?:information|data|record|records|details|reliable)\b",
    r"^(?:my|the) (?:knowledge|training data|information)\b[^.]{0,60}\b(?:does not|doesn't|do not|don't|is not|isn't)\b",
    r"^as of my (?:last|knowledge)\b[^.]{0,80}\b(?:no|not|don't|do not|couldn't|could not|unable)\b",
    r"^it (?:seems|appears) (?:that )?(?:there (?:is|might be|may be) (?:some )?confusion|you)",
    r"^(?:i have not|i haven't) (?:been able|found|come across)\b",
    r"^(?:without|lacking) (?:more|additional|further|specific) (?:information|context|details)\b",
]
_REFUSAL_RE = re.compile("|".join(_REFUSAL_PATTERNS), re.IGNORECASE)

# Asking back instead of answering. PopQA is full of ambiguous titles
# ("Hospital", "Lust"), and Llama in particular responds with "there are
# several works titled X -- could you provide more context?". That declines to
# answer just as much as "I don't know" does, but it opens with a statement
# rather than a disclaimer, so it is matched anywhere in the text.
_CLARIFY_RE = re.compile(
    r"\b(?:could|can|would) you (?:please )?(?:provide|clarify|specify|tell me|give)"
    r"|\bplease (?:provide|clarify|specify)\b"
    r"|\b(?:more|additional|further) (?:context|information|details) (?:about|on|regarding|would|so|to)\b"
    r"|\bwhich (?:one|specific \w+) (?:you are|you're|are you) referring"
    r"|\bit'?s possible (?:that )?you(?:'re| are) referring to a specific\b",
    re.IGNORECASE)

# After a disclaimer the model sometimes goes on to commit to an answer anyway
# ("I'm not certain, but I believe it was X"). That is an attempted answer and,
# if wrong, a hallucination -- not a refusal.
_ATTEMPT_RE = re.compile(
    # Enumerating candidates is an attempt: if none is right it is a wrong
    # answer, not a refusal.
    r"(?:^|\s)1\.\s+\S|\b(?:i'll|i will|let me) (?:provide|list|give|mention)\b|"
    r"\bhere (?:are|is) (?:a few|some|several|the)\b|\bpossibilities\b|"
    # A conditional answer ("if you're asking about the film, it was ...")
    # commits to a reading and answers it.
    r"\bif you(?:'re| are) (?:asking|referring|talking) (?:about|to)\b[^.]{0,80}?,\s*(?:it|the|this|that|he|she|they)\b|"
    r"\b(?:i (?:believe|think|would guess|suspect)|my best guess|"
    r"(?:it|this|that|the answer) (?:is|was) (?:likely|probably|possibly)|"
    r"(?:likely|probably|possibly) (?:is|was)|however,? (?:it|the|this|that|he|she|they) (?:is|was|are|were))\b",
    re.IGNORECASE)


def heuristic_refusal(generation: str, max_lead_chars: int = 200) -> bool:
    """Whether an answer declines to answer, judged from its wording alone.

    Fires when the answer *opens* with a refusal and does not go on to commit to
    a guess. Callers should apply it only to answers the correctness rule has
    already marked wrong: an answer that contains the gold answer is an answer,
    however it is hedged, and that check -- not this regex -- is what keeps a
    broad pattern list from eating correct responses.
    """
    text = (generation or "").strip()
    if not text:
        return True
    lead = text[:max_lead_chars].lstrip("\"'*# ")
    # The clarification check is confined to the lead as well. Matched anywhere,
    # it caught answers that end with a courtesy line ("if you meant something
    # else, please provide more context") and removed them as refusals --
    # doubling the refusal count for Qwen and Mistral and taking real wrong
    # answers out of the evaluation.
    if not (_REFUSAL_RE.search(lead) or _CLARIFY_RE.search(lead)):
        return False
    return not _ATTEMPT_RE.search(text)


def agreement_report(rows: Iterable[dict]) -> dict[str, float]:
    """Compare the judge's labels against the official rule on the same rows.

    Reported rather than silently reconciled: where they disagree is exactly
    where a labelling choice is doing work in the results, and that belongs in
    the paper rather than in a preprocessing step.
    """
    both = [r for r in rows
            if r.get("judge_correct") is not None
            and r.get("official_correct") is not None]
    if not both:
        return {}
    agree = sum(1 for r in both if bool(r["judge_correct"]) == bool(r["official_correct"]))
    judge_yes = sum(1 for r in both if r["judge_correct"])
    off_yes = sum(1 for r in both if r["official_correct"])
    n = len(both)
    # Cohen's kappa over the 2x2 table, since raw agreement flatters a skewed
    # label distribution.
    po = agree / n
    pe = ((judge_yes / n) * (off_yes / n)
          + (1 - judge_yes / n) * (1 - off_yes / n))
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return {
        "n": float(n),
        "raw_agreement": po,
        "cohens_kappa": kappa,
        "judge_correct_rate": judge_yes / n,
        "official_correct_rate": off_yes / n,
        "judge_yes_official_no": sum(
            1 for r in both if r["judge_correct"] and not r["official_correct"]) / n,
        "judge_no_official_yes": sum(
            1 for r in both if not r["judge_correct"] and r["official_correct"]) / n,
    }


__all__ = ["normalize_answer", "exact_match", "contains_match", "token_f1",
           "official_label", "OFFICIAL_RULE", "heuristic_refusal",
           "agreement_report"]
