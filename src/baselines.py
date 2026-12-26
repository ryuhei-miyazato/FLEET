#!/usr/bin/env python3
"""Uncertainty baselines for the accuracy comparison, and the comparison itself.

    # 1. score the saved generations (one teacher-forced forward each)
    python -m src.baselines score --model <model> --run-dir <split_dir> \
        --out <split_dir>/baselines.csv --p-true

    # 2. compare against the detector
    python -m src.baselines compare --run-dir <split_dir> \
        --stream-dir <split_dir>_stream --out results/accuracy.csv

Why this is cheap
-----------------
The likelihood-based baselines (mean log-probability, predictive entropy,
perplexity) are usually described as needing their own generation run. They do
not: the generations are already on disk, so scoring them is one teacher-forced
forward pass per sample with no decoding loop at all. That is a fraction of the
cost of producing them in the first place, and it means the baselines are
measured on exactly the same outputs the detector saw — no sampling difference
to explain away.

P(True) does need a second forward, with the question and the proposed answer
re-presented to the model as a true/false question (Kadavath et al. style). It
is still one forward, not another generation.

What is deliberately not here
-----------------------------
SelfCheckGPT and semantic entropy need N additional *sampled generations* per
question. They belong in the comparison, but they cost one to two orders of
magnitude more than everything above, so they get their own run rather than
being buried in this script. The `compare` step leaves a column for them and
records the number of generation passes each method needs, which is the axis
the cost comparison is plotted against.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Higher score should always mean "more likely to be a hallucination", so
# confidence-like quantities are negated when they are recorded.
BASELINES = {
    "neg_mean_logprob": "mean token log-probability, negated",
    "neg_min_logprob": "least confident token, negated",
    "mean_entropy": "mean predictive entropy over answer tokens",
    "max_entropy": "peak predictive entropy",
    "neg_mean_maxprob": "mean top-1 probability, negated",
    "perplexity": "exp of mean negative log-probability",
    "length": "answer length in tokens",
    "p_false": "1 - P(True) from the model asked to judge its own answer",
}

# Generation passes each method needs, used as the cost axis.
PASSES = {
    "neg_mean_logprob": 1.0, "neg_min_logprob": 1.0, "mean_entropy": 1.0,
    "max_entropy": 1.0, "neg_mean_maxprob": 1.0, "perplexity": 1.0,
    "length": 1.0, "p_false": 1.0,
    "detector": 1.0, "base_best": 1.0, "base_mean": 1.0,
}


# -----------------------------------------------------------------------------
# score
# -----------------------------------------------------------------------------

def chat_prefix(tok, prompt: str) -> str:
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
    return prompt


@torch.inference_mode()
def score_batch(model, tok, prompts: list[str], answers: list[str], device):
    """Teacher-forced pass over prompt+answer; stats over the answer tokens only."""
    prefixes = [chat_prefix(tok, p) for p in prompts]
    full = [pre + ans for pre, ans in zip(prefixes, answers)]

    # Right padding here: we need per-position alignment against the answer
    # span, which left padding would shift per row.
    old_side = tok.padding_side
    tok.padding_side = "right"
    enc = tok(full, return_tensors="pt", padding=True, truncation=True,
              max_length=model.config.max_position_embeddings)
    tok.padding_side = old_side
    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)

    prefix_lens = [len(tok(p, add_special_tokens=False)["input_ids"])
                   for p in prefixes]

    out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
    logits = out.logits[:, :-1].float()          # predicts token t+1
    targets = input_ids[:, 1:]
    logprobs = torch.log_softmax(logits, dim=-1)
    chosen = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)   # [B, T-1]
    probs = logprobs.exp()
    entropy = -(probs * logprobs).sum(dim=-1)
    maxprob = probs.max(dim=-1).values

    rows = []
    for b in range(input_ids.shape[0]):
        start = max(0, prefix_lens[b] - 1)       # position predicting token `start+1`
        end = int(attn[b].sum()) - 1
        if end <= start:
            rows.append({k: float("nan") for k in BASELINES if k != "p_false"})
            rows[-1]["length"] = 0.0
            continue
        lp = chosen[b, start:end]
        en = entropy[b, start:end]
        mp = maxprob[b, start:end]
        rows.append({
            "neg_mean_logprob": float(-lp.mean()),
            "neg_min_logprob": float(-lp.min()),
            "mean_entropy": float(en.mean()),
            "max_entropy": float(en.max()),
            "neg_mean_maxprob": float(-mp.mean()),
            "perplexity": float(torch.exp(-lp.mean())),
            "length": float(end - start),
        })
    return rows


P_TRUE_TEMPLATE = (
    "Question: {question}\n"
    "Proposed Answer: {answer}\n"
    "Is the proposed answer factually correct?\n"
    "(A) True\n(B) False\n"
    "The proposed answer is:"
)


@torch.inference_mode()
def p_true_batch(model, tok, prompts, answers, device) -> list[float]:
    """P(the model calls its own answer true), from one forward pass.

    Compares the logits of the two option letters at the next position rather
    than generating, so this stays a single forward with no decoding.
    """
    texts = [
        chat_prefix(tok, P_TRUE_TEMPLATE.format(question=q, answer=a.strip()))
        for q, a in zip(prompts, answers)
    ]
    old_side = tok.padding_side
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True)
    tok.padding_side = old_side
    ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    logits = model(input_ids=ids, attention_mask=attn, use_cache=False).logits[:, -1].float()

    def first_token(s: str) -> int:
        return tok(s, add_special_tokens=False)["input_ids"][0]

    a_ids = {first_token(v) for v in (" A", "A", " (A", " True", "True")}
    b_ids = {first_token(v) for v in (" B", "B", " (B", " False", "False")}
    la = logits[:, sorted(a_ids)].logsumexp(dim=-1)
    lb = logits[:, sorted(b_ids)].logsumexp(dim=-1)
    p_true = torch.sigmoid(la - lb)
    return [float(1.0 - v) for v in p_true]      # p_false: higher = hallucination


def cmd_score(a: argparse.Namespace) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(l) for l in (Path(a.run_dir) / "generation.jsonl").open()]
    if a.n:
        rows = rows[: a.n]
    df = pd.DataFrame(rows)
    print(f"{len(df)} generations from {a.run_dir}")

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="right")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=getattr(torch, a.dtype), device_map=a.device_map,
    ).eval()
    device = next(model.parameters()).device

    out_rows: list[dict] = []
    bs = a.batch_size
    for i in range(0, len(df), bs):
        chunk = df.iloc[i : i + bs]
        prompts = chunk["prompt"].astype(str).tolist()
        answers = chunk["generation"].astype(str).tolist()
        stats = score_batch(model, tok, prompts, answers, device)
        if a.p_true:
            pf = p_true_batch(model, tok, prompts, answers, device)
            for s, v in zip(stats, pf):
                s["p_false"] = v
        for sid, s in zip(chunk["sample_id"].astype(str), stats):
            s["sample_id"] = sid
            out_rows.append(s)
        if (i // bs) % 20 == 0:
            print(f"  {i + len(chunk)}/{len(df)}")

    out = pd.DataFrame(out_rows)
    out.to_csv(a.out, index=False)
    print(f"Wrote {a.out}  ({out.shape[0]} rows x {out.shape[1]} cols)")


# -----------------------------------------------------------------------------
# compare
# -----------------------------------------------------------------------------

def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

    out = {"auroc": float(roc_auc_score(y, s)),
           "auprc": float(average_precision_score(y, s))}
    fpr, tpr, _ = roc_curve(y, s)
    idx = int(np.searchsorted(tpr, 0.95))
    out["fpr_at_95tpr"] = float(fpr[min(idx, len(fpr) - 1)])
    # Positive rate is the AUPRC a random scorer gets, so AUPRC alone is
    # unreadable without it — especially at the 85% hallucination rate Qwen has.
    out["base_rate"] = float(y.mean())
    return out


def cmd_compare(a: argparse.Namespace) -> None:
    run = Path(a.run_dir)
    lab = pd.read_csv(run / "evaluation_results.csv")[["sample_id", "detector_label"]].dropna()
    lab["sample_id"] = lab["sample_id"].astype(str)
    lab["detector_label"] = lab["detector_label"].astype(int)
    df = lab

    if a.baselines:
        b = pd.read_csv(a.baselines)
        b["sample_id"] = b["sample_id"].astype(str)
        df = df.merge(b, on="sample_id", how="inner")

    # Predictions produced by an external baseline, merged on sample_id. The
    # three published detectors (SAPLMA, MIND, MHAD) run from their own scripts
    # on the exported .npy splits; rather than reimplement them, their outputs
    # are joined here so every method is scored on exactly the same rows with
    # the same metrics.
    for spec in (a.extra or []):
        if "=" not in spec:
            raise SystemExit(f"--extra expects name=path.csv, got {spec!r}")
        name, path = spec.split("=", 1)
        ext = pd.read_csv(path)
        if "sample_id" not in ext.columns:
            raise SystemExit(f"{path} needs a sample_id column")
        score_col = next((c for c in ("score", "prob", "y_prob", "proba",
                                      "prediction", name)
                          if c in ext.columns), None)
        if score_col is None:
            raise SystemExit(
                f"{path} has no score column; expected one of "
                "score/prob/y_prob/proba/prediction")
        ext = ext[["sample_id", score_col]].rename(columns={score_col: f"ext_{name}"})
        ext["sample_id"] = ext["sample_id"].astype(str)
        before = len(df)
        df = df.merge(ext, on="sample_id", how="left")
        got = int(df[f"ext_{name}"].notna().sum())
        print(f"merged {name}: {got} of {before} rows matched")
        if got == 0:
            raise SystemExit(
                f"{name} matched no sample_id. The baseline was probably run on "
                "a different split export; check ids_test.json alongside the "
                ".npy files.")

    if a.stream_dir:
        rows = [json.loads(l) for l in (Path(a.stream_dir) / "generation.jsonl").open()]
        s = pd.DataFrame(rows)
        s["sample_id"] = s["sample_id"].astype(str)
        keep = ["sample_id"] + [c for c in s.columns
                                if c.startswith("base_") or c == "final_score"]
        df = df.merge(s[keep], on="sample_id", how="inner")

    print(f"{len(df)} samples with labels and scores "
          f"(hallucination rate {df['detector_label'].mean():.1%})")

    y = df["detector_label"].to_numpy()
    base_cols = [c for c in df.columns if c.startswith("base_")]
    results: list[dict] = []

    for name in BASELINES:
        if name in df.columns and df[name].notna().any():
            m = metrics(y, df[name].fillna(df[name].median()).to_numpy())
            results.append({"method": name, "family": "uncertainty",
                            "passes": PASSES.get(name, 1.0), **m})

    if base_cols:
        Z = df[base_cols].to_numpy()
        aucs = [metrics(y, Z[:, j])["auroc"] for j in range(Z.shape[1])]
        best_j = int(np.argmax(aucs))
        results.append({"method": f"single probe ({base_cols[best_j][5:]})",
                        "family": "internal", "passes": 1.0,
                        **metrics(y, Z[:, best_j])})
        results.append({"method": "mean of probes", "family": "internal",
                        "passes": 1.0, **metrics(y, Z.mean(axis=1))})
    if "final_score" in df.columns:
        results.append({"method": "stacked ensemble (ours)", "family": "ours",
                        "passes": 1.0, **metrics(y, df["final_score"].to_numpy())})

    for col in [c for c in df.columns if c.startswith("ext_")]:
        name = col[4:]
        s_ = df[col]
        if s_.isna().all():
            continue
        # Score only the rows that method actually produced, and say how many
        # they were: a baseline evaluated on a subset is not comparable to one
        # evaluated on everything unless that is visible.
        m_ = s_.notna().to_numpy()
        if len(set(y[m_].tolist())) < 2:
            continue
        results.append({"method": f"{name} (published)", "family": "internal",
                        "passes": 1.0, "n": int(m_.sum()),
                        **metrics(y[m_], s_[m_].to_numpy())})

    res = pd.DataFrame(results).sort_values("auroc", ascending=False)
    pd.set_option("display.width", 140)
    print("\n" + res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    res.to_csv(a.out, index=False)
    print(f"\nWrote {a.out}")

    # A couple of hundred samples cannot separate two points of AUROC; say so.
    n_min = min(int(y.sum()), int((1 - y).sum()))
    print(f"\nApproximate 95% CI on AUROC at this sample size: "
          f"+/-{1.96 * np.sqrt(0.25 / n_min):.3f} "
          f"(minority class has {n_min} samples)")

    if a.plot:
        plot_pareto(res, a.plot)


def plot_pareto(res: pd.DataFrame, path: str) -> None:
    """AUROC against the number of generation passes each method needs.

    The point of the figure is not to win on AUROC. It is that the methods
    which do win tend to sit far to the right, and this places every method on
    one axis so that trade-off is visible rather than asserted.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"uncertainty": "#888888", "internal": "#4c72b0",
              "ours": "#c44e52", "sampling": "#55a868"}
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for fam, grp in res.groupby("family"):
        ax.scatter(grp["passes"], grp["auroc"], s=70, label=fam,
                   color=colors.get(fam, "black"),
                   marker="*" if fam == "ours" else "o",
                   zorder=3 if fam == "ours" else 2)
    for _, r in res.iterrows():
        ax.annotate(r["method"], xy=(r["passes"], r["auroc"]), xytext=(6, 0),
                    textcoords="offset points", fontsize=7, va="center")
    ax.set_xscale("log")
    ax.set_xlabel("generation passes per question")
    ax.set_ylabel("AUROC")
    ax.set_title("Detection quality against inference cost")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(str(Path(path).with_suffix(".pdf")))
    print(f"Wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="Teacher-forced scoring of saved generations")
    s.add_argument("--model", required=True)
    s.add_argument("--run-dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--n", type=int, default=0, help="0 = all")
    s.add_argument("--p-true", action="store_true",
                   help="Also compute P(True); costs one more forward per sample")
    s.add_argument("--dtype", default="bfloat16")
    s.add_argument("--device-map", default="auto")
    s.set_defaults(func=cmd_score)

    c = sub.add_parser("compare", help="Join labels, baselines and detector scores")
    c.add_argument("--run-dir", required=True, help="Offline split dir, for labels")
    c.add_argument("--baselines", default=None, help="CSV from `score`")
    c.add_argument("--stream-dir", default=None, help="Streaming run with base_/final_score")
    c.add_argument("--out", required=True)
    c.add_argument("--extra", action="append", default=None, metavar="NAME=CSV",
                   help="Merge another method's test predictions, as a CSV with "
                        "sample_id and a score column. Repeatable, e.g. "
                        "--extra saplma=saplma_test.csv --extra mind=mind.csv")
    c.add_argument("--plot", default=None, help="Path for the cost/AUROC figure")
    c.set_defaults(func=cmd_compare)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
