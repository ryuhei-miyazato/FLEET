#!/usr/bin/env python3
"""Measured equivalence of streaming and offline FLEET, from one generation.

For every test prompt the answer is generated once (greedy). Three scores are
computed for it:

  streaming    FLEET as deployed: at each generated token every selected probe
               scores the token's representation, and the logits are averaged
               (or the last one kept) on the fly; nothing else is stored
  offline-1    the same internal states, pooled first (mean / last over the
               answer) and scored once: the same activations, the other order
  offline-2    the conventional pipeline: after generation, the prompt and the
               generated answer ids are fed to the model again and the
               representations are extracted from that second pass

streaming vs offline-1 differ only by floating-point rounding; streaming vs
offline-2 also include the numerical differences of recomputing the states in
a second forward pass. AUROC is computed for all three on the answers whose
text matches the stored (labelled) generation.

    python -m src.stream_parity --model Qwen/Qwen2.5-7B-Instruct \
        --base $R/hallulens/run1/qwen25_7b --split test \
        --detector $R/hallulens/run1/qwen25_7b/detectors/ensemble_v3.pt \
        --out results/parity/hallulens_qwen25_7b.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def includes_eos(tok) -> bool:
    """The extraction pipeline keeps EOS iff the tokenizer has its own pad token."""
    return tok.pad_token_id is not None and tok.pad_token_id != tok.eos_token_id


class Capture:
    """Forward hooks that hand the activations each probe reads to a callback.

    Sites as in extraction: hs = decoder layer output, attn_block = attention
    output, ffn = MLP output, attn_head = input of the attention output
    projection (split into heads by the probe).
    """

    def __init__(self, model, keys, find_layers):
        self.layers = find_layers(model)[0]
        self.handles, self.current, self.on = [], {}, False
        for site, li in keys:
            layer = self.layers[li]
            if site == "hs":
                self.handles.append(layer.register_forward_hook(self._out(site, li)))
            elif site == "attn_block":
                self.handles.append(layer.self_attn.register_forward_hook(self._out(site, li)))
            elif site == "ffn":
                self.handles.append(layer.mlp.register_forward_hook(self._out(site, li)))
            elif site == "attn_head":
                self.handles.append(layer.self_attn.o_proj.register_forward_pre_hook(self._in(site, li)))
            else:
                raise ValueError(site)

    def _out(self, site, li):
        def hook(_m, _i, out):
            if self.on:
                self.current[(site, li)] = (out[0] if isinstance(out, tuple) else out).float()
        return hook

    def _in(self, site, li):
        def hook(_m, inp):
            if self.on:
                self.current[(site, li)] = inp[0].float()
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


def probe_inputs(act: dict, probes):
    """[B, T, d] input of each probe, from the captured [B, T, D] activations."""
    out = []
    for p in probes:
        a = act[(p.site, p.layers[0])]
        if p.heads:                      # head probes are not PCA'd: len(mean) = head dim
            hd = len(p.mean)
            a = a[..., p.heads[0] * hd:(p.heads[0] + 1) * hd]
        out.append(a)
    return out


def score_pooled(xs, probes, device):
    """Probe logits of pooled inputs, as score_offline computes them."""
    import torch
    cols = []
    for x, p in zip(xs, probes):
        mean = torch.as_tensor(p.mean, device=device, dtype=torch.float32)
        scale = torch.as_tensor(p.scale, device=device, dtype=torch.float32)
        w = torch.as_tensor(p.weight[0], device=device, dtype=torch.float32)
        cols.append(((x - mean) / scale) @ w + float(p.bias[0]))
    return torch.stack(cols, 1)


def main() -> None:
    import torch
    from sklearn.metrics import roc_auc_score
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        from .streaming_detector import DetectorBundle, StreamingDetector, find_decoder_layers
    except ImportError:
        from streaming_detector import DetectorBundle, StreamingDetector, find_decoder_layers

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--detector", required=True)
    ap.add_argument("--variant", default="stack")
    ap.add_argument("--n", type=int, default=1000, help="test prompts (0 = all)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = pd.read_csv(Path(a.base) / a.split / "evaluation_results.csv", dtype={"sample_id": str})
    d = d.dropna(subset=["detector_label"])
    if a.n:
        d = d.sample(n=min(a.n, len(d)), random_state=0)
    qcol = next(c for c in ("prompt", "question", "input") if c in d.columns)

    tok = AutoTokenizer.from_pretrained(a.model)
    with_eos = includes_eos(tok)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    dev = next(model.parameters()).device
    bundle = DetectorBundle.load(a.detector)
    probes = list(bundle.probes)
    is_mean = torch.tensor([getattr(p, "pooling", "mean") == "mean" for p in probes], device=dev)
    keys = sorted({(p.site, p.layers[0]) for p in probes})
    detector = StreamingDetector(model, bundle)
    cap = Capture(model, keys, find_decoder_layers)

    prompts = d[qcol].astype(str).tolist()
    if getattr(tok, "chat_template", None):
        prompts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                           add_generation_prompt=True) for q in prompts]
    S_stream, S_off1, S_off2, texts = [], [], [], []

    for s in range(0, len(d), a.batch_size):
        P = prompts[s:s + a.batch_size]
        enc = tok(P, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        B = enc.input_ids.shape[0]
        cap.on, cap.current = False, {}
        detector.enable(False)
        with torch.no_grad():
            out = model(**enc, use_cache=True)
        past, att = out.past_key_values, enc.attention_mask
        nxt = out.logits[:, -1].argmax(-1)
        alive = torch.ones(B, dtype=torch.bool, device=dev)
        z_sum = torch.zeros(B, len(probes), device=dev); z_last = torch.zeros_like(z_sum)
        cnt = torch.zeros(B, device=dev)
        x_sum = None; x_last = None
        gen = [[] for _ in range(B)]
        detector.enable(True); cap.on = True
        for _ in range(a.max_new_tokens + 1):
            is_eos = nxt == tok.eos_token_id
            keep = alive & (~is_eos | torch.tensor(with_eos, device=dev))
            if not keep.any():
                break
            for i in range(B):
                if keep[i]:
                    gen[i].append(int(nxt[i]))
            att = torch.cat([att, torch.ones((B, 1), dtype=att.dtype, device=dev)], 1)
            with torch.no_grad():
                out = model(input_ids=nxt[:, None], attention_mask=att, past_key_values=past,
                            use_cache=True)
            past = out.past_key_values
            z = detector.score_step().float()                     # streaming: per-token logits
            k = keep.float()
            z_sum += z * k[:, None]
            z_last = torch.where(keep[:, None], z, z_last)
            cnt += k
            xs = [x[:, -1] for x in probe_inputs(cap.current, probes)]  # same activations
            if x_sum is None:
                x_sum = [torch.zeros_like(x) for x in xs]; x_last = [torch.zeros_like(x) for x in xs]
            for j, x in enumerate(xs):
                x_sum[j] += x * k[:, None]
                x_last[j] = torch.where(keep[:, None], x, x_last[j])
            alive = alive & ~is_eos & (cnt < a.max_new_tokens)
            if not alive.any():
                break
            nxt = out.logits[:, -1].argmax(-1)
        detector.enable(False); cap.on = False
        c = cnt.clamp(min=1)[:, None]
        S_stream.append(torch.where(is_mean[None], z_sum / c, z_last).cpu().numpy())
        pooled = [torch.where(is_mean[j], x_sum[j] / c, x_last[j]) for j in range(len(probes))]
        S_off1.append(score_pooled(pooled, probes, dev).cpu().numpy())

        # offline-2: a second forward pass over prompt + the generated answer ids
        p_ids = [tok(p, add_special_tokens=False).input_ids for p in P]
        seqs = [pi + gi for pi, gi in zip(p_ids, gen)]
        T = max(map(len, seqs))
        ids = torch.full((B, T), tok.pad_token_id, device=dev)
        am = torch.zeros((B, T), dtype=torch.long, device=dev)
        for i, q in enumerate(seqs):
            ids[i, :len(q)] = torch.tensor(q, device=dev); am[i, :len(q)] = 1
        cap.on, cap.current = True, {}
        with torch.no_grad():
            model(input_ids=ids, attention_mask=am)
        cap.on = False
        full = probe_inputs(cap.current, probes)
        pooled2 = []
        for j, p in enumerate(probes):
            rows = []
            for i in range(B):
                lo, hi = len(p_ids[i]), len(seqs[i])
                seg = full[j][i, lo:hi] if hi > lo else full[j][i, lo - 1:lo]
                rows.append(seg.mean(0) if is_mean[j] else seg[-1])
            pooled2.append(torch.stack(rows))
        S_off2.append(score_pooled(pooled2, probes, dev).cpu().numpy())
        texts += [tok.decode(g, skip_special_tokens=True).strip() for g in gen]
        print(f"  {min(s + a.batch_size, len(d))}/{len(d)}", end="\r", flush=True)

    detector.close(); cap.close()
    S = {k: np.concatenate(v) for k, v in (("stream", S_stream), ("offline_same", S_off1),
                                           ("offline_2pass", S_off2))}
    prob = {k: bundle.apply_variants(v)[a.variant] for k, v in S.items()}
    same = np.array([t == str(g).strip() for t, g in zip(texts, d.generation.fillna(""))])
    y = d.detector_label.astype(int).to_numpy()
    res = {"n": int(len(d)), "identical_text": float(same.mean()), "variant": a.variant,
           "eos_in_answer": with_eos}
    for other in ("offline_same", "offline_2pass"):
        res[f"probe_logit_maxabs_{other}"] = float(np.abs(S["stream"] - S[other]).max())
        res[f"prob_maxabs_{other}"] = float(np.abs(prob["stream"] - prob[other]).max())
        res[f"prob_meanabs_{other}"] = float(np.abs(prob["stream"] - prob[other]).mean())
    for k in prob:
        res[f"auroc_{k}"] = float(roc_auc_score(y[same], prob[k][same])) if same.sum() > 10 else None
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"\n{len(d)} answers, {same.mean():.1%} identical to the stored generation")
    for other in ("offline_same", "offline_2pass"):
        print(f"  stream vs {other:<14} max |dlogit| {res[f'probe_logit_maxabs_{other}']:.2e}   "
              f"max |dP| {res[f'prob_maxabs_{other}']:.2e}   mean |dP| {res[f'prob_meanabs_{other}']:.2e}")
    print("  AUROC  " + "   ".join(f"{k} {res[f'auroc_{k}']:.4f}" for k in prob if res[f"auroc_{k}"]))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
