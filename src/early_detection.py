#!/usr/bin/env python3
"""How early can a hallucination be detected? Accuracy from a prefix of the answer.

Every method is asked the same question at each point of the answer: "if
generation had stopped here, what would you predict?" The stored answers of the
test split are fed to the model one token at a time (teacher forcing with the KV
cache, so the internal states are those of generation), and after each token
every method scores the prefix seen so far, by its own definition:

  FLEET      mean-pooled probes: running mean of the per-token logits;
             last-token probes: the logit at the current token; then stacking
  SAPLMA     its classifier on the current token's state (as the "last" token)
  MIND       last-token states of all layers at the current token, and the
             last layer's mean over the prefix
  MHAD       the first token, and the current token as the "last" token
  entropy /  mean and maximum (entropy) or mean and minimum (log-probability)
  log-prob   over the prefix

Scores are recorded at fractions of the answer length (10%, ..., 100%) and at
fixed token counts (1, 2, 4, ...; an answer shorter than the count is scored
in full).

    python -m src.early_detection score --base $B --split test \
        --model Qwen/Qwen2.5-7B-Instruct --detector $B/detectors/ensemble_v3.pt \
        --baselines-dir $B/test/baselines --baseline-src src \
        --mhad-bundle <mhad bundle> --out results/early_qwen25_7b.csv
    python -m src.early_detection plot \
        --scores "Qwen2.5-7B|results/early_qwen25_7b.csv|$B/test" --out figs/early
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TOKENS = [1, 2, 4, 8, 16, 32, 64]


def includes_eos(tok) -> bool:
    """Whether the extraction pipeline pooled the EOS token with the answer.

    It masks answer tokens with ``answer_ids != pad_token_id``; with no pad token
    of its own the pad is set to EOS, so EOS is dropped (Llama, Mistral), while a
    tokenizer with a separate pad token keeps it (Qwen). Must be called before
    the pad token is set here.
    """
    return tok.pad_token_id is not None and tok.pad_token_id != tok.eos_token_id


class PrefixCol:
    """What bench_sweep.Published.predict() reads, cut at a prefix length.

    seqs: (site, layer) -> [B, T, d] states of the answer tokens
    t:    [B] prefix length of each answer (>= 1)
    """

    def __init__(self, seqs, t):
        import torch
        self.seqs, self.t = seqs, t
        self.rows = torch.arange(len(t), device=t.device)

    def pooled(self, key, pooling):
        seq = self.seqs[key]
        if pooling == "first":
            return seq[:, 0].float()
        if pooling == "last":
            return seq[self.rows, self.t - 1].float()
        csum = seq.float().cumsum(1)                         # mean over the prefix
        return csum[self.rows, self.t - 1] / self.t[:, None].float()


def cmd_score(a) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        from . import run_published_baselines as _rpb
        from .bench_sweep import Collector, Published
        from .streaming_detector import DetectorBundle, StreamingDetector, find_decoder_layers
    except ImportError:
        import run_published_baselines as _rpb
        from bench_sweep import Collector, Published
        from streaming_detector import DetectorBundle, StreamingDetector, find_decoder_layers

    tok = AutoTokenizer.from_pretrained(a.model)
    with_eos = includes_eos(tok) if a.eos == "auto" else a.eos == "yes"
    print(f"EOS counted as an answer token: {with_eos}")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"                                # prompts: last position is real
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    device = next(model.parameters()).device
    n_layers = len(find_decoder_layers(model)[0])

    bundle = DetectorBundle.load(a.detector)
    pool = [getattr(p, "pooling", "mean") for p in bundle.probes]
    is_mean = torch.tensor([p == "mean" for p in pool], device=device)
    is_first = torch.tensor([p == "first" for p in pool], device=device)
    detector = StreamingDetector(model, bundle)

    pubs = {}
    for name in [m for m in a.baselines.split(",") if m]:
        if name == "mhad":
            if not a.mhad_bundle:
                print("[skip] mhad: --mhad-bundle not given"); continue
            path = Path(a.mhad_bundle)
        else:
            found = _rpb.find_bundles(Path(a.baselines_dir), name)
            if not found:
                print(f"[skip] {name}: no trained bundle under {a.baselines_dir}"); continue
            path = found[0]
        pubs[name] = Published(name, path, Path(a.baseline_src), device, n_layers)
        print(f"[{name}] {path}")
    keys = {(s, li) for p in pubs.values() for s, li, _ in p.captures}
    poolings = {}
    for p in pubs.values():
        for s, li, pl in p.captures:
            poolings.setdefault((s, li), set()).add(pl)
    col = Collector(model, keys, poolings, "tokens") if keys else None

    d = pd.read_csv(Path(a.base) / a.split / "evaluation_results.csv")
    qcol = next(c for c in ("prompt", "question", "input") if c in d.columns)
    d["generation"] = d["generation"].fillna("").astype(str)
    if a.limit:
        d = d.head(a.limit)
    if a.num_shards > 1:                 # every num_shards-th answer, from shard_index
        d = d.iloc[a.shard_index::a.num_shards]
        print(f"shard {a.shard_index + 1}/{a.num_shards}: {len(d)} answers")
    prompts = d[qcol].astype(str).tolist()
    if getattr(tok, "chat_template", None):
        prompts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                           add_generation_prompt=True) for q in prompts]
    rows = []

    def emit(ids, kind, x, method, scores):
        for sid, sc in zip(ids, np.asarray(scores, dtype=float).reshape(-1)):
            rows.append((sid, kind, x, method, sc))

    for s in range(0, len(d), a.batch_size):
        sl = slice(s, s + a.batch_size)
        ids = d["sample_id"].astype(str).tolist()[sl]
        ans = [tok(g, add_special_tokens=False).input_ids[:a.max_tokens] or [tok.eos_token_id]
               for g in d["generation"].tolist()[sl]]
        if with_eos:                       # as in extraction: the answer ends with EOS
            ans = [x + [tok.eos_token_id] for x in ans]
        lens = torch.tensor([len(x) for x in ans], device=device)
        B, T = len(ans), int(lens.max())
        A = torch.full((B, T), tok.pad_token_id, device=device)
        for i, x in enumerate(ans):
            A[i, :len(x)] = torch.tensor(x, device=device)

        enc = tok(prompts[sl], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        if col is not None:
            col.reset()
        detector.enable(False)
        with torch.no_grad():
            out = model(**enc, use_cache=True)                 # prefill: the prompt
        past, att = out.past_key_values, enc.attention_mask
        prev = out.logits[:, -1].float()                       # predicts answer token 0
        Z, ENT, LP = [], [], []
        detector.enable(True)
        for t in range(T):
            logp = torch.log_softmax(prev, -1)
            ENT.append(-(logp.exp() * logp).sum(-1))
            LP.append(logp.gather(1, A[:, t:t + 1]).squeeze(1))
            att = torch.cat([att, torch.ones((B, 1), dtype=att.dtype, device=device)], 1)
            with torch.no_grad():
                out = model(input_ids=A[:, t:t + 1], attention_mask=att,
                            past_key_values=past, use_cache=True)
            past, prev = out.past_key_values, out.logits[:, -1].float()
            Z.append(detector.score_step().float())            # [B, P] per-token probe logits
        detector.enable(False)
        Z = torch.stack(Z, 1)                                   # [B, T, P]
        ENT, LP = torch.stack(ENT, 1), torch.stack(LP, 1)       # [B, T]
        seqs = ({k: torch.stack(v, 1) for k, v in col.tokens.items()} if col is not None else {})
        ar = torch.arange(B, device=device)
        valid = torch.arange(T, device=device)[None, :] < lens[:, None]
        Zc = Z.cumsum(1)
        ent_c, lp_c = ENT.cumsum(1), LP.cumsum(1)
        ent_m = torch.where(valid, ENT, torch.full_like(ENT, -1e9)).cummax(1).values
        lp_m = torch.where(valid, LP, torch.full_like(LP, 1e9)).cummin(1).values

        points = ([("frac", f, torch.clamp((f * lens.float()).ceil().long(), min=1)) for f in FRACTIONS]
                  + [("tok", k, torch.clamp(lens, max=k)) for k in TOKENS])
        for kind, x, tl in points:
            i = tl - 1
            S = torch.where(is_mean[None, :], Zc[ar, i] / tl[:, None].float(), Z[ar, i])
            S = torch.where(is_first[None, :], Z[:, 0], S)
            for vname, sc in bundle.apply_variants(S.cpu().numpy()).items():
                emit(ids, kind, x, "fleet" if vname == a.variant else f"fleet ({vname})", sc)
            if pubs:
                pc = PrefixCol(seqs, tl)
                for name, p in pubs.items():
                    emit(ids, kind, x, name, p.predict(pc))
            emit(ids, kind, x, "mean entropy", (ent_c[ar, i] / tl.float()).cpu().numpy())
            emit(ids, kind, x, "max entropy", ent_m[ar, i].cpu().numpy())
            emit(ids, kind, x, "mean log-prob", (-lp_c[ar, i] / tl.float()).cpu().numpy())
            emit(ids, kind, x, "min log-prob", (-lp_m[ar, i]).cpu().numpy())
        emit(ids, "len", 0, "n_tokens", lens.cpu().numpy())
        print(f"  {min(s + a.batch_size, len(d))}/{len(d)}", end="\r")

    detector.close()
    if col is not None:
        col.close()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["sample_id", "kind", "x", "method", "score"]).to_csv(a.out, index=False)
    print(f"\nwrote {a.out}")


# ------------------------------------------------------------------ plot
NICE = {"saplma": "SAPLMA", "mind": "MIND", "mhad": "MHAD"}
COLOR = {"fleet": "#4C72B0", "saplma": "#8172B3", "mind": "#937860", "mhad": "#DA8BC3",
         "max entropy": "#999999", "mean entropy": "#BBBBBB"}
SHOW = ["fleet", "mhad", "saplma", "mind", "max entropy"]


def auroc_table(scores_csv: str, label_dir: str) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score
    s = pd.read_csv(scores_csv, dtype={"sample_id": str})
    lab = pd.read_csv(Path(label_dir) / "evaluation_results.csv", dtype={"sample_id": str})
    lab = lab[["sample_id", "detector_label"]].dropna()
    s = s[s.kind != "len"].merge(lab, on="sample_id")
    out = []
    for (kind, x, m), g in s.groupby(["kind", "x", "method"]):
        g = g.dropna(subset=["score"])
        if g.detector_label.nunique() == 2:
            out.append({"kind": kind, "x": x, "method": m, "n": len(g),
                        "auroc": roc_auc_score(g.detector_label.astype(int), g.score)})
    return pd.DataFrame(out)


def cmd_plot(a) -> None:
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    method = os.environ.get("METHOD_NAME", "FLEET")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    specs = [x.split("|") for x in a.scores]
    tabs = {name: auroc_table(csv, lab) for name, csv, lab in specs}
    pd.concat([t.assign(condition=n) for n, t in tabs.items()]).to_csv(out / "early_auroc.csv", index=False)

    fs = float(os.environ.get("FIG_TRUE_SCALE", "0.85"))
    rc = {"font.size": 10 * fs, "axes.labelsize": 10 * fs, "axes.titlesize": 10 * fs,
          "xtick.labelsize": 9 * fs, "ytick.labelsize": 9 * fs, "legend.fontsize": 8.5 * fs,
          "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3.5}
    for kind, xlabel, fname in (("frac", "fraction of the answer generated", "fig_early_fraction"),
                                ("tok", "answer tokens generated", "fig_early_tokens")):
        with plt.rc_context(rc):
            fig, axes = plt.subplots(1, len(tabs), figsize=(3.35 if len(tabs) == 1 else 6.9, 2.3),
                                     sharey=True, squeeze=False)
            for ax, (name, t) in zip(axes[0], tabs.items()):
                t = t[t.kind == kind]
                for m in SHOW:
                    g = t[t.method == m].sort_values("x")
                    if g.empty:
                        continue
                    ax.plot(g.x, g.auroc, "-o", color=COLOR.get(m, "gray"),
                            label=method if m == "fleet" else NICE.get(m, m),
                            lw=1.8 if m == "fleet" else 1.1, zorder=4 if m == "fleet" else 3)
                if kind == "tok":
                    ax.set_xscale("log", base=2)
                else:
                    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
                    ax.set_xticklabels(["20%", "40%", "60%", "80%", "100%"])
                ax.set_xlabel(xlabel)
                if len(tabs) > 1:
                    ax.set_title(name)
                ax.grid(alpha=0.3)
            axes[0][0].set_ylabel("AUROC")
            h, l = axes[0][0].get_legend_handles_labels()
            fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.55, 1.0), ncol=len(l),
                       frameon=False, columnspacing=0.9, handlelength=1.4, handletextpad=0.4)
            fig.tight_layout(pad=0.2)
            for ext in ("png", "pdf"):
                fig.savefig(out / f"{fname}.{ext}", dpi=300, bbox_inches="tight")
            plt.close(fig)

    # how much of the final accuracy is reached at each point
    print("AUROC from a prefix of the answer (fraction of the answer):")
    for name, t in tabs.items():
        t = t[t.kind == "frac"]
        piv = t.pivot(index="method", columns="x", values="auroc")
        print(f"\n{name}")
        for m in [m for m in SHOW if m in piv.index]:
            r = piv.loc[m]
            print(f"  {(method if m == 'fleet' else NICE.get(m, m)):<12}"
                  + " ".join(f"{r[f]:.3f}" for f in (0.1, 0.3, 0.5, 0.7, 1.0) if f in r.index)
                  + f"   reaches 99% of its final AUROC at "
                  + next((f"{int(f * 100)}%" for f in sorted(r.index) if r[f] >= 0.99 * r.iloc[-1]), "100%"))
    print(f"\nwrote {out}/fig_early_fraction.png, fig_early_tokens.png, early_auroc.csv")


# --------------------------------------------------------------- per answer
def plot_answer(path: Path, tokens, probs, ent, label: int, question: str, final: float,
                method: str = "FLEET", generation: str = "", reference: str = "",
                sample_id: str = "") -> None:
    """One answer: the prefix score after every token, and the token entropy."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fs = float(os.environ.get("FIG_TRUE_SCALE", "0.85"))
    T = len(tokens)
    color = "#C44E52" if label == 1 else "#4C72B0"
    with plt.rc_context({"font.size": 9 * fs, "axes.labelsize": 9 * fs,
                         "xtick.labelsize": 7.5 * fs, "ytick.labelsize": 8 * fs}):
        W = max(6.9, 0.16 * T + 1.2)
        text, n_lines = answer_header({"sample_id": sample_id, "probs": probs, "label": label,
                                       "question": question, "generation": generation,
                                       "reference": reference}, int(W * 14 / fs))
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(W, 3.6 + 0.14 * n_lines), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1]})
        x = np.arange(T)
        ax.bar(x, probs, color=color, alpha=0.85, width=0.8)
        ax.axhline(0.5, color="gray", lw=0.6, ls=":")
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"{method}\nP(hallucination)")
        ax.set_title(text, fontsize=8 * fs, loc="left", linespacing=1.25)
        ax.grid(axis="y", alpha=0.3)
        ax2.bar(x, ent, color="#888888", width=0.8)
        ax2.set_ylabel("entropy")
        ax2.set_xticks(x)
        ax2.set_xticklabels(tokens, rotation=90)
        ax2.set_xlim(-0.6, T - 0.4)
        fig.tight_layout(pad=0.3, h_pad=0.2)
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def answer_header(it: dict, width: int, threshold: float = 0.5) -> tuple[str, int]:
    """Score, predicted and true label, question, generated and reference
    answer, wrapped to `width` characters. Returns the text and its line count."""
    import textwrap
    score = float(it["probs"][-1])
    pred = int(score >= threshold)
    name = {1: "hallucination", 0: "correct"}
    mark = "\u2713" if pred == it["label"] else "\u2717"
    head = (f"{it['sample_id']}   score {score:.3f}   predicted: {name[pred]}   "
            f"true: {name[it['label']]}  {mark}")

    def field(lab, txt, limit):
        txt = " ".join(str(txt).split())
        txt = txt if len(txt) <= limit else txt[:limit - 3] + "..."
        return textwrap.wrap(f"{lab}: {txt}", width=width, subsequent_indent="    ") or [f"{lab}:"]
    lines = [head] + field("Q", it["question"], 200) + field("Generated", it["generation"], 320) \
        + field("Reference", it["reference"], 160)
    return "\n".join(lines), len(lines)


def plot_group(path: Path, items, title: str, method: str = "FLEET") -> None:
    """Several answers of one label, one row each: the prefix score per token."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not items:
        return
    fs = float(os.environ.get("FIG_TRUE_SCALE", "0.85"))
    longest = max(len(it["tokens"]) for it in items)
    with plt.rc_context({"font.size": 9 * fs, "axes.labelsize": 9 * fs,
                         "xtick.labelsize": 7 * fs, "ytick.labelsize": 7.5 * fs}):
        W = max(6.9, 0.15 * longest + 1.2)
        width = int(W * 15 / fs)                      # characters per header line
        heads = [answer_header(it, width) for it in items]
        row_h = [1.35 + 0.13 * n for _, n in heads]    # bars + header lines
        fig, axes = plt.subplots(len(items), 1, squeeze=False, figsize=(W, sum(row_h) + 0.4),
                                 gridspec_kw={"height_ratios": row_h})
        for ax, it in zip(axes[:, 0], items):
            T = len(it["tokens"])
            color = "#C44E52" if it["label"] == 1 else "#4C72B0"
            ax.bar(np.arange(T), it["probs"], color=color, alpha=0.85, width=0.8)
            ax.axhline(0.5, color="gray", lw=0.6, ls=":")
            ax.set_ylim(0, 1)
            ax.set_xlim(-0.6, longest - 0.4)           # same scale on every row
            ax.set_xticks(np.arange(T))
            ax.set_xticklabels(it["tokens"], rotation=90)
            text, _ = heads[[h is it for h in items].index(True)]
            ax.set_title(text, fontsize=7.5 * fs, loc="left", linespacing=1.25)
            ax.set_ylabel("P(halluc.)")
            ax.grid(axis="y", alpha=0.3)
        # Reserve a strip at the top for the figure title, so it sits above the
        # first row's (multi-line) header instead of on it.
        H = fig.get_figheight()
        fig.tight_layout(pad=0.3, h_pad=0.4, rect=(0, 0, 1, 1 - 0.35 / H))
        fig.suptitle(f"{title} ({method})", x=0.01, y=1 - 0.06 / H, ha="left", va="top",
                     fontsize=10 * fs, fontweight="bold")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def show_token(t: str) -> str:
    """A token as text on an axis: whitespace made visible, length capped."""
    t = t.replace("\n", "\u23ce").replace("\t", "\u21e5")
    t = t if t.strip() else "\u2423"
    return t if len(t) <= 14 else t[:13] + "\u2026"


def cmd_tokens(a) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        from .streaming_detector import DetectorBundle, StreamingDetector
    except ImportError:
        from streaming_detector import DetectorBundle, StreamingDetector

    d = pd.read_csv(Path(a.base) / a.split / "evaluation_results.csv", dtype={"sample_id": str})
    d = d.dropna(subset=["detector_label"])
    d["generation"] = d["generation"].fillna("").astype(str)
    if a.ids:
        d = d[d.sample_id.isin(a.ids.split(","))]
    else:                                                    # balanced: n/2 of each label
        half = a.n // 2
        d = pd.concat([d[d.detector_label == 1].sample(n=min(half, (d.detector_label == 1).sum()), random_state=a.seed),
                       d[d.detector_label == 0].sample(n=min(a.n - half, (d.detector_label == 0).sum()), random_state=a.seed)])
    qcol = next(c for c in ("prompt", "question", "input") if c in d.columns)
    refcol = next((c for c in ("answer", "gold_answer", "reference", "answers") if c in d.columns), None)

    tok = AutoTokenizer.from_pretrained(a.model)
    with_eos = includes_eos(tok) if a.eos == "auto" else a.eos == "yes"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    device = next(model.parameters()).device
    bundle = DetectorBundle.load(a.detector)
    pool = [getattr(p, "pooling", "mean") for p in bundle.probes]
    is_mean = torch.tensor([p == "mean" for p in pool], device=device)
    is_first = torch.tensor([p == "first" for p in pool], device=device)
    detector = StreamingDetector(model, bundle)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    records, items = [], {}

    for r in d.itertuples():
        q = str(getattr(r, qcol))
        prompt = (tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                          add_generation_prompt=True)
                  if getattr(tok, "chat_template", None) else q)
        ans = tok(r.generation, add_special_tokens=False).input_ids[:a.max_tokens] or [tok.eos_token_id]
        if with_eos:
            ans = ans + [tok.eos_token_id]
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        detector.enable(False)
        with torch.no_grad():
            o = model(**enc, use_cache=True)
        past, prev = o.past_key_values, o.logits[:, -1].float()
        Z, ENT = [], []
        detector.enable(True)
        for t, tid in enumerate(ans):
            lp = torch.log_softmax(prev, -1)
            ENT.append(float(-(lp.exp() * lp).sum()))
            with torch.no_grad():
                o = model(input_ids=torch.tensor([[tid]], device=device),
                          past_key_values=past, use_cache=True)
            past, prev = o.past_key_values, o.logits[:, -1].float()
            Z.append(detector.score_step().float()[0])
        detector.enable(False)
        Z = torch.stack(Z)                                          # [T, P]
        tl = torch.arange(1, len(ans) + 1, device=device)[:, None].float()
        S = torch.where(is_mean[None, :], Z.cumsum(0) / tl, Z)      # score if stopped at t
        S = torch.where(is_first[None, :], Z[:1].expand_as(Z), S)
        probs = bundle.apply_variants(S.cpu().numpy())[a.variant]
        tokens = [show_token(tok.decode([i])) for i in ans]
        group = "hallucination" if int(r.detector_label) == 1 else "correct"
        (out / group).mkdir(exist_ok=True)
        ref = str(getattr(r, refcol)) if refcol else ""
        plot_answer(out / group / f"{r.sample_id}.png", tokens, probs, ENT,
                    int(r.detector_label), q, float(probs[-1]),
                    generation=r.generation, reference=ref, sample_id=r.sample_id)
        items.setdefault(group, []).append({"sample_id": r.sample_id, "label": int(r.detector_label),
                                            "tokens": tokens, "probs": probs, "question": q,
                                            "generation": r.generation, "reference": ref})
        for t, (tk, p, e) in enumerate(zip(tokens, probs, ENT)):
            records.append({"sample_id": r.sample_id, "label": int(r.detector_label),
                            "t": t, "token": tk, "prob": float(p), "entropy": e,
                            "predicted": int(probs[-1] >= 0.5)})
        print(f"  {r.sample_id}: label {int(r.detector_label)}, {len(ans)} tokens, "
              f"final {probs[-1]:.3f}")
    detector.close()
    for group, title in (("hallucination", "Hallucinated answers"), ("correct", "Correct answers")):
        for ext in ("png", "pdf"):
            plot_group(out / f"{group}.{ext}", items.get(group, []), title)
    pd.DataFrame(records).to_csv(out / "token_scores.csv", index=False)
    print(f"wrote {out}/hallucination.png, {out}/correct.png, the per-answer figures in "
          f"{out}/hallucination/ and {out}/correct/, and token_scores.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--base", required=True)
    s.add_argument("--split", default="test")
    s.add_argument("--model", required=True)
    s.add_argument("--detector", required=True, help="FLEET bundle (ensemble_*.pt)")
    s.add_argument("--variant", default="stack", help="combiner reported as the method")
    s.add_argument("--baselines", default="saplma,mind,mhad")
    s.add_argument("--baselines-dir", default="")
    s.add_argument("--baseline-src", default="src")
    s.add_argument("--mhad-bundle", default="")
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--max-tokens", type=int, default=256)
    s.add_argument("--limit", type=int, default=0, help="first N answers only (smoke test)")
    s.add_argument("--num-shards", type=int, default=1, help="split the answers into this many parts")
    s.add_argument("--shard-index", type=int, default=0, help="which part to score (0-based)")
    s.add_argument("--eos", choices=["auto", "yes", "no"], default="auto",
                    help="count EOS as the last answer token (auto: as the extraction pipeline)")
    s.add_argument("--out", required=True)
    p = sub.add_parser("plot")
    p.add_argument("--scores", action="append", required=True,
                   help="name|scores.csv|directory with evaluation_results.csv (labels)")
    p.add_argument("--out", default="figs/early")
    k = sub.add_parser("tokens", help="per-answer bar charts of the prefix score")
    k.add_argument("--base", required=True)
    k.add_argument("--split", default="test")
    k.add_argument("--model", required=True)
    k.add_argument("--detector", required=True)
    k.add_argument("--variant", default="stack")
    k.add_argument("--n", type=int, default=10, help="answers, half of each label")
    k.add_argument("--ids", default="", help="comma-separated sample ids instead")
    k.add_argument("--seed", type=int, default=0)
    k.add_argument("--max-tokens", type=int, default=256)
    k.add_argument("--eos", choices=["auto", "yes", "no"], default="auto",
                    help="count EOS as the last answer token (auto: as the extraction pipeline)")
    k.add_argument("--out", default="figs/early_tokens")
    a = ap.parse_args()
    {"score": cmd_score, "plot": cmd_plot, "tokens": cmd_tokens}[a.cmd](a)


if __name__ == "__main__":
    main()
