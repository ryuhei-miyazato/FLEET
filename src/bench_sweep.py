#!/usr/bin/env python3
"""Batch-size sweep for the three inference conditions, with repeats and OOM capture.

    python -m src.bench_sweep \
        --model meta-llama/Meta-Llama-3.1-8B-Instruct \
        --detector .../detectors/ensemble.pt \
        --run-dir  .../run1/llama31_8b/test \
        --batch-sizes 1,4,8,16,32 --repeats 3 --n 32 \
        --write-to /tmp/bench_writes \
        --out logs/sweep_llama31_8b.json

Why a sweep rather than a single point
--------------------------------------
At batch size 4 the three conditions differ by a couple of percent in time and
half a gigabyte in peak memory, which is not a result — it is within the noise
of a single run, and it hides the actual difference. Offline extraction holds
activations for the whole batch at every layer and every site, so its footprint
grows with batch x sequence x layers; streaming holds one scalar per detector
per token, which does not grow with any of those. The gap therefore only appears
as the batch grows, and the sharpest form of the claim is the batch size at
which offline runs out of memory and streaming does not.

What this measures that the single-point benchmark did not
----------------------------------------------------------
- Several batch sizes, with OOM recorded as a result rather than a crash.
- Repeats, so the time difference comes with a standard deviation and can be
  compared against it honestly.
- Optional real disk writes (`--write-to`), because pickling 3 MB per sample to
  network storage is part of what the offline pipeline actually costs and the
  in-memory byte count understates it.
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import shutil
import statistics
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from .streaming_detector import (
        DetectorBundle, StreamingDetector, find_decoder_layers,
        stream_generate_with_scores)
except ImportError:
    from streaming_detector import (
        DetectorBundle, StreamingDetector, find_decoder_layers,
        stream_generate_with_scores)

SITES = ("hs", "attn_block", "ffn", "attn_head")
POOLINGS = ("mean", "first", "last")


@dataclass
class Point:
    condition: str
    batch_size: int
    n_samples: int
    ok: bool
    error: str = ""
    seconds: list[float] = field(default_factory=list)
    gen_tokens: int = 0
    peak_gib: float = 0.0
    bytes_per_sample: float = 0.0
    write_seconds: list[float] = field(default_factory=list)

    @property
    def mean_s(self) -> float:
        return statistics.mean(self.seconds) if self.seconds else float("nan")

    @property
    def std_s(self) -> float:
        return statistics.stdev(self.seconds) if len(self.seconds) > 1 else 0.0

    @property
    def tokens_per_s(self) -> float:
        return self.gen_tokens / self.mean_s if self.seconds else float("nan")


# -----------------------------------------------------------------------------

def encode(tok, texts, device):
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True)
    if hasattr(enc, "to"):
        return enc.to(device)
    return {k: v.to(device) for k, v in enc.items()}


def chat_format(tok, prompts):
    if getattr(tok, "chat_template", None):
        return [
            tok.apply_chat_template([{"role": "user", "content": p}],
                                    tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
    return list(prompts)


def batches(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def reset_peak(device):
    if device.type == "cuda":
        sync(device)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def peak_gib(device):
    if device.type != "cuda":
        return 0.0
    sync(device)
    return torch.cuda.max_memory_allocated() / 1024 ** 3


def free_gib(device):
    if device.type != "cuda":
        return 0.0
    free, _ = torch.cuda.mem_get_info()
    return free / 1024 ** 3


# -----------------------------------------------------------------------------
# Conditions
# -----------------------------------------------------------------------------

@torch.inference_mode()
def cond_generate(model, tok, prompts, bs, args, device, writer):
    total = 0
    for chunk in batches(prompts, bs):
        enc = encode(tok, chat_format(tok, chunk), device)
        out = model.generate(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.min_new_tokens or None,
            do_sample=False, pad_token_id=tok.pad_token_id,
        )
        total += int((out[:, enc["input_ids"].shape[1]:] != tok.pad_token_id).sum())
    return total, 0.0, 0


@torch.inference_mode()
def cond_offline(model, tok, prompts, bs, args, device, writer):
    layers, _cfg = find_decoder_layers(model)
    n_heads = int(_cfg.num_attention_heads)
    head_dim = int(getattr(_cfg, "head_dim", 0) or _cfg.hidden_size // n_heads)
    cap: dict[tuple[str, int], torch.Tensor] = {}
    handles = []
    for li, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(
            lambda m, i, o, li=li: cap.__setitem__(
                ("hs", li), o[0] if isinstance(o, tuple) else o)))
        handles.append(layer.self_attn.register_forward_hook(
            lambda m, i, o, li=li: cap.__setitem__(
                ("attn_block", li), o[0] if isinstance(o, tuple) else o)))
        handles.append(layer.mlp.register_forward_hook(
            lambda m, i, o, li=li: cap.__setitem__(
                ("ffn", li), o[0] if isinstance(o, tuple) else o)))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(
            lambda m, i, li=li: cap.__setitem__(("attn_head", li), i[0])))

    total, written, write_s = 0, 0, 0.0
    idx_sample = 0
    try:
        for chunk in batches(prompts, bs):
            enc = encode(tok, chat_format(tok, chunk), device)
            pw = enc["input_ids"].shape[1]
            gen = model.generate(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens or None,
                do_sample=False, pad_token_id=tok.pad_token_id,
            )
            answer = gen[:, pw:]
            keep = answer.ne(tok.pad_token_id)
            total += int(keep.sum())

            full_mask = torch.ones_like(gen)
            full_mask[:, :pw] = enc["attention_mask"]
            full_mask[:, pw:] = keep.long()
            amask = torch.zeros_like(gen, dtype=torch.bool)
            amask[:, pw:] = keep

            cap.clear()
            # The second pass is the part streaming removes: it re-runs the
            # whole sequence with every site hooked, so activations for the
            # entire batch are live at once.
            model(input_ids=gen, attention_mask=full_mask, use_cache=False)

            for b in range(gen.shape[0]):
                sel = torch.nonzero(amask[b]).flatten()
                if sel.numel() == 0:
                    idx_sample += 1
                    continue
                payload = {}
                for site in SITES:
                    per_layer = []
                    for li in range(len(layers)):
                        x = cap[(site, li)][b].index_select(0, sel)
                        if site == "attn_head":
                            x = x.reshape(x.shape[0], n_heads, head_dim)
                        per_layer.append(x)
                    payload[f"{site}_mean"] = torch.stack(
                        [x.mean(0) for x in per_layer]).to(torch.float16)
                    payload[f"{site}_first"] = torch.stack(
                        [x[0] for x in per_layer]).to(torch.float16)
                    payload[f"{site}_last"] = torch.stack(
                        [x[-1] for x in per_layer]).to(torch.float16)
                for tag, t in payload.items():
                    written += t.numel() * 2
                if writer is not None:
                    write_s += writer(idx_sample, payload)
                idx_sample += 1
            cap.clear()
    finally:
        for h in handles:
            h.remove()
    return total, write_s, written / max(1, len(prompts))


def offline_feature_bytes(bundle) -> int:
    """Bytes of pooled feature vectors the bundle's probes read, per sample.

    Each distinct (site, layer, pooling, head) vector is counted once, at the
    width the probe actually consumes, in half precision.
    """
    seen = {}
    for p in bundle.probes:
        key = (p.site, p.layers[0], getattr(p, "pooling", "mean"),
               p.heads[0] if p.heads is not None else None)
        seen[key] = int(p.feat_dim)
    return 2 * sum(seen.values())


@torch.inference_mode()
def cond_offline_detector(model, tok, prompts, bs, args, device, writer, bundle):
    """The proposed detector computed the offline way: decode, re-run, pool, score.

    This is the same detector as the streaming condition and produces the same
    scores; only *when* the probes are applied differs. It separates two things
    that the offline-versus-streaming comparison otherwise conflates: the cost of
    retaining activations at all, and the cost of retaining *everything*. This
    condition hooks only the handful of (site, layer) pairs the selected probes
    read, so what remains against the streaming column is the price of the
    second forward pass and of holding one batch of activations.
    """
    layers, _cfg = find_decoder_layers(model)
    n_heads = int(_cfg.num_attention_heads)
    head_dim = int(getattr(_cfg, "head_dim", 0) or _cfg.hidden_size // n_heads)
    needed = {(p.site, p.layers[0]) for p in bundle.probes}

    cap: dict[tuple[str, int], torch.Tensor] = {}
    handles = []
    for site, li in needed:
        layer = layers[li]
        if site == "hs":
            handles.append(layer.register_forward_hook(
                lambda m, i, o, k=(site, li): cap.__setitem__(
                    k, o[0] if isinstance(o, tuple) else o)))
        elif site == "attn_block":
            handles.append(layer.self_attn.register_forward_hook(
                lambda m, i, o, k=(site, li): cap.__setitem__(
                    k, o[0] if isinstance(o, tuple) else o)))
        elif site == "ffn":
            handles.append(layer.mlp.register_forward_hook(
                lambda m, i, o, k=(site, li): cap.__setitem__(
                    k, o[0] if isinstance(o, tuple) else o)))
        else:
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(
                lambda m, i, k=(site, li): cap.__setitem__(k, i[0])))

    total, written = 0, 0
    try:
        for chunk in batches(prompts, bs):
            enc = encode(tok, chat_format(tok, chunk), device)
            pw = enc["input_ids"].shape[1]
            gen = model.generate(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens or None,
                do_sample=False, pad_token_id=tok.pad_token_id,
            )
            keep = gen[:, pw:].ne(tok.pad_token_id)
            total += int(keep.sum())
            full_mask = torch.ones_like(gen)
            full_mask[:, :pw] = enc["attention_mask"]
            full_mask[:, pw:] = keep.long()
            amask = torch.zeros_like(gen, dtype=torch.bool)
            amask[:, pw:] = keep

            cap.clear()
            model(input_ids=gen, attention_mask=full_mask, use_cache=False)

            for b in range(gen.shape[0]):
                sel = torch.nonzero(amask[b]).flatten()
                if sel.numel() == 0:
                    continue
                for probe in bundle.probes:
                    x = cap[(probe.site, probe.layers[0])][b].index_select(0, sel)
                    if probe.site == "attn_head":
                        x = x.reshape(x.shape[0], n_heads, head_dim)
                        x = (x[:, probe.heads[0]] if probe.heads is not None
                             else x.reshape(x.shape[0], -1))
                    pool = getattr(probe, "pooling", "mean")
                    pooled = (x[-1] if pool == "last" else
                              x[0] if pool == "first" else x.mean(0)).float()
                    w = torch.as_tensor(probe.weight[0], device=pooled.device)
                    _ = float(pooled @ w)          # the score itself
                # What the offline path has to produce per sample is the pooled
                # feature vectors the probes read, not the scores: that is the
                # thing it materialises and, in a pipeline that extracts now
                # and scores later, writes out. Counted the same way as for
                # SAPLMA / MIND / MHAD -- each distinct vector once, in half
                # precision -- so the five methods are compared on one footing.
                written += offline_feature_bytes(bundle)
            cap.clear()
    finally:
        for h in handles:
            h.remove()
    return total, 0.0, written / max(1, len(prompts))


def mhad_selected_layers(path: str | None, n: int) -> tuple[list[int], list[int]]:
    """Layers MHAD actually reads: (first-token layers, last-token layers).

    MHAD selects its top-k layers per token position (k = 4 by default) and
    only those are needed at test time. Read from a trained mhad.pt when one is
    given; otherwise use k = 4 disjoint layers per position, which is the
    largest the method can need and so does not flatter the comparison.
    """
    if path:
        import torch as _t
        pay = _t.load(path, map_location="cpu", weights_only=False)
        sel = {int(k): [int(x) for x in v]
               for k, v in (pay.get("selected_layers") or {}).items()}
        if 0 in sel and 1 in sel:
            return sel[0], sel[1]
        print(f"[mhad] {path} has no selected_layers; using the default k=4")
    mid = n // 2
    return list(range(mid - 4, mid)), list(range(mid, mid + 4))


def baseline_specs(model, mhad_bundle: str | None = None) -> dict[str, dict]:
    """What each published detector must extract at test time.

    Kept to the minimum each method actually reads, so the comparison does not
    charge a baseline for features it never uses. The layer each method picks
    is irrelevant to the cost, so a representative one stands in.

    SAPLMA  hidden state at one layer, last answer token
    MIND    hidden state at every layer, last token; plus the last layer's mean
    MHAD    one representation at every layer, first and last token
    """
    layers, cfg = find_decoder_layers(model)
    n = len(layers)
    d = int(cfg.hidden_size)
    mhad_first, mhad_last = mhad_selected_layers(mhad_bundle, n)
    return {
        "saplma": {"captures": [("hs", n // 2, "last")],
                   "head_in": d},
        "mind": {"captures": [("hs", li, "last") for li in range(n)]
                             + [("hs", n - 1, "mean")],
                 "head_in": 2 * d},
        # Only its selected layers -- the first version of this spec hooked
        # every layer and so charged MHAD for memory it never uses.
        "mhad": {"captures": [("hs", li, "first") for li in mhad_first]
                             + [("hs", li, "last") for li in mhad_last],
                 "head_in": (len(mhad_first) + len(mhad_last)) * d // 8},
    }


@torch.inference_mode()
def cond_offline_spec(model, tok, prompts, bs, args, device, writer, spec):
    """Decode, re-run the sequence, and pool only the captures a method needs.

    Every offline method pays for the second forward pass whatever it extracts,
    which is what the full-extraction and offline-detector curves already
    suggested; this measures it per method rather than inferring it.
    """
    layers, _cfg = find_decoder_layers(model)
    needed = sorted({(site, li) for site, li, _ in spec["captures"]})
    cap: dict[tuple[str, int], torch.Tensor] = {}
    handles = [layers[li].register_forward_hook(
        lambda m, i, o, k=(site, li): cap.__setitem__(
            k, o[0] if isinstance(o, tuple) else o))
        for site, li in needed if site == "hs"]

    head = torch.nn.Linear(spec["head_in"], 1).to(device).to(torch.float32)
    total, written = 0, 0
    try:
        for chunk in batches(prompts, bs):
            enc = encode(tok, chat_format(tok, chunk), device)
            pw = enc["input_ids"].shape[1]
            gen = model.generate(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens or None,
                do_sample=False, pad_token_id=tok.pad_token_id,
            )
            keep = gen[:, pw:].ne(tok.pad_token_id)
            total += int(keep.sum())
            full_mask = torch.ones_like(gen)
            full_mask[:, :pw] = enc["attention_mask"]
            full_mask[:, pw:] = keep.long()
            amask = torch.zeros_like(gen, dtype=torch.bool)
            amask[:, pw:] = keep

            cap.clear()
            model(input_ids=gen, attention_mask=full_mask, use_cache=False)
            for b in range(gen.shape[0]):
                sel = torch.nonzero(amask[b]).flatten()
                if sel.numel() == 0:
                    continue
                parts = []
                for site, li, pool in spec["captures"]:
                    x = cap[(site, li)][b].index_select(0, sel)
                    parts.append(x[0] if pool == "first" else
                                 x[-1] if pool == "last" else x.mean(0))
                feat = torch.cat(parts).float()
                # The classifier head, at its real input width, so its cost is
                # measured rather than assumed negligible.
                w = feat[: spec["head_in"]]
                if w.numel() < spec["head_in"]:
                    w = torch.nn.functional.pad(w, (0, spec["head_in"] - w.numel()))
                _ = head(w)
                written += feat.numel() * 2      # stored in half precision
            cap.clear()
    finally:
        for h in handles:
            h.remove()
    return total, 0.0, written / max(1, len(prompts))


# ---------------------------------------------------------------------------
# Online collection: the non-streaming methods without a second pass
# ---------------------------------------------------------------------------
class Collector:
    """Gather the representations a detector needs *during* decoding.

    Forward hooks on the required (site, layer) modules read each answer
    token's representation as the decode loop feeds it in, so no second pass
    over the sequence is needed. What is kept depends on `mode`:

      pooled  pool on the fly -- a running sum for "mean", the latest vector
              for "last", the first for "first". O(layers x width) per
              sequence, independent of its length: the most favourable way an
              offline detector can be run, and the default.
      tokens  keep every answer token's vector and pool after decoding.
              O(tokens x layers x width): what a pipeline that stores
              activations for later scoring holds.

    Only single-token forwards are recorded: the prompt is processed in one
    multi-token prefill, and every answer token afterwards goes through the
    model alone, so this picks out exactly the answer tokens the offline
    extraction pools over. Valid for fixed-length runs (min = max new tokens),
    where no sequence finishes early and feeds padding.
    """

    def __init__(self, model, keys: set[tuple[str, int]], poolings: dict, mode: str):
        self.mode = mode
        self.poolings = poolings          # (site, layer) -> set of poolings needed
        self.handles = []
        layers, _ = find_decoder_layers(model)
        for site, li in keys:
            layer = layers[li]
            k = (site, li)
            if site == "hs":
                h = layer.register_forward_hook(lambda m, i, o, k=k: self._take(k, o))
            elif site == "attn_block":
                h = layer.self_attn.register_forward_hook(lambda m, i, o, k=k: self._take(k, o))
            elif site == "ffn":
                h = layer.mlp.register_forward_hook(lambda m, i, o, k=k: self._take(k, o))
            else:
                h = layer.self_attn.o_proj.register_forward_pre_hook(
                    lambda m, i, k=k: self._take(k, i[0]))
            self.handles.append(h)
        self.reset()

    def reset(self):
        self.sum, self.last, self.first, self.tokens, self.count = {}, {}, {}, {}, {}

    def _take(self, key, out):
        x = out[0] if isinstance(out, tuple) else out
        if x.dim() != 3 or x.shape[1] != 1:          # prefill: prompt tokens
            return
        x = x[:, 0, :].detach()
        if self.mode == "tokens":
            self.tokens.setdefault(key, []).append(x)
            return
        need = self.poolings[key]
        if "mean" in need:
            self.sum[key] = self.sum[key] + x.float() if key in self.sum else x.float()
        if "last" in need:
            self.last[key] = x
        if "first" in need and key not in self.first:
            self.first[key] = x
        self.count[key] = self.count.get(key, 0) + 1

    def pooled(self, key, pooling):
        if self.mode == "tokens":
            seq = torch.stack(self.tokens[key], dim=1)        # [B, T, d]
            return (seq.float().mean(1) if pooling == "mean" else
                    seq[:, -1] if pooling == "last" else seq[:, 0]).float()
        if pooling == "mean":
            return self.sum[key] / self.count[key]
        return (self.last if pooling == "last" else self.first)[key].float()

    def close(self):
        for h in self.handles:
            h.remove()


def _run_loop(model, tok, chunk, args, detector):
    return stream_generate_with_scores(
        model, tok, chunk, detector, max_new_tokens=args.max_new_tokens,
        min_new_tokens=args.min_new_tokens, do_sample=False,
        apply_chat_template=True, collect_logit_stats=False, detect=False,
        keep_trace=False)


def cond_collect_ours(model, tok, prompts, bs, args, device, writer, bundle, mode):
    """Our detector run without streaming: vectors are gathered during decoding
    (every token's for mode="tokens", a running aggregate for mode="pooled"),
    then pooled, standardised, scored by each probe and combined, after
    generation -- the same arithmetic the streaming path does token by token."""
    layers, cfg = find_decoder_layers(model)
    n_heads = int(cfg.num_attention_heads)
    head_dim = int(getattr(cfg, "head_dim", 0) or cfg.hidden_size // n_heads)
    keys = {(p.site, p.layers[0]) for p in bundle.probes}
    pools: dict = {}
    for p in bundle.probes:
        pools.setdefault((p.site, p.layers[0]), set()).add(getattr(p, "pooling", "mean"))
    detector = StreamingDetector(model, bundle)        # drives the loop; scoring off
    col = Collector(model, keys, pools, mode)

    def t(v):
        return None if v is None else torch.as_tensor(np.asarray(v), device=device,
                                                      dtype=torch.float32).reshape(-1)
    prm = [(p, t(p.weight[0]), float(np.asarray(p.bias).reshape(-1)[0]),
            t(p.mean), t(p.scale)) for p in bundle.probes]
    meta = (bundle.meta_variants.get("mean") if getattr(bundle, "meta_variants", None)
            else None) or bundle.meta
    total = 0
    try:
        for chunk in batches(prompts, bs):
            col.reset()
            res = _run_loop(model, tok, chunk, args, detector)
            total += sum(s.shape[0] for s in res.token_scores)
            cols = []
            for p, w, b0, mu, sd in prm:
                x = col.pooled((p.site, p.layers[0]), getattr(p, "pooling", "mean"))
                if p.site == "attn_head":
                    x = x.view(x.shape[0], n_heads, head_dim)
                    x = x[:, p.heads[0]] if p.heads is not None else x.reshape(x.shape[0], -1)
                if mu is not None:
                    x = x - mu
                if sd is not None:
                    x = x / sd
                cols.append(x @ w + b0)
            Z = torch.stack(cols, 1).cpu().numpy()
            if meta is not None:
                _ = 1 / (1 + np.exp(-meta.predict(Z)))       # combine, sigma once
    finally:
        col.close()
        detector.close()
    return total, 0.0, 0.0


class Published:
    """A published detector run as its original code runs it.

    The trained model is loaded from the run's own bundle, and prediction goes
    through the method's own functions (SAPLMA's and MIND's _predict_proba,
    MIND's build_mind_features, MHAD's awareness-vector construction), fed
    arrays in the shape they were trained on. What is hooked is exactly what
    each needs at test time:

      SAPLMA  hs at the layer its training selected, last token
      MIND    hs at every layer, last token (averaged over layers by
              build_mind_features), and the last layer's token mean
      MHAD    its chosen representation at the layers it selected for the
              first and for the last token
    """

    def __init__(self, name: str, path: Path, src: Path, device, n_layers: int):
        import importlib.util
        try:
            from . import run_published_baselines as rpb
        except ImportError:
            import run_published_baselines as rpb
        self.name, self.device, self.n = name, str(device), n_layers
        self.mod = rpb.load_module(src / f"{name}.py")
        if name == "saplma":
            b = rpb.load_bundle(path)
            self.layer = int(b["layer"])
            self.model = self.mod.SAPLMAClassifier(input_dim=b["input_dim"]).to(device)
            self.model.load_state_dict(b["state_dict"]); self.model.eval()
            self.captures = [("hs", self.layer, "last")]
        elif name == "mind":
            b = rpb.load_bundle(path)
            cls = getattr(self.mod, "MINDClassifier", None) or next(
                v for v in vars(self.mod).values()
                if isinstance(v, type) and issubclass(v, torch.nn.Module))
            self.model = cls(input_size=b["input_dim"]).to(device)
            self.model.load_state_dict(b["state_dict"]); self.model.eval()
            self.captures = ([("hs", li, "last") for li in range(n_layers)]
                             + [("hs", n_layers - 1, "mean")])
        elif name == "mhad":
            self.rep = path.parent.name
            self.model, self.payload = self.mod.load_mhad_classifier(path, device=str(device))
            sel = {int(k): [int(x) for x in v]
                   for k, v in self.payload["selected_layers"].items()}
            self.sel = sel
            self.captures = ([(self.rep, li, "first") for li in sel[0]]
                             + [(self.rep, li, "last") for li in sel[1]])
        else:
            raise ValueError(name)

    def predict(self, col):
        if self.name == "saplma":
            X = col.pooled(("hs", self.layer), "last").cpu().numpy()
            return self.mod._predict_proba(self.model, X, self.device)
        if self.name == "mind":
            hs_last = torch.stack([col.pooled(("hs", li), "last") for li in range(self.n)], 1)
            hs_mean = col.pooled(("hs", self.n - 1), "mean")[:, None, :]
            X = self.mod.build_mind_features(hs_last.cpu().numpy(), hs_mean.cpu().numpy())
            return self.mod._predict_proba(self.model, X, self.device)
        # MHAD reads [N, L, H] arrays at its selected layers and neurons only;
        # the other layers are never looked at, so they are left as zeros.
        ref = col.pooled((self.rep, self.sel[1][0]), "last")
        B, H = ref.shape
        first = torch.zeros(B, self.n, H)
        last = torch.zeros(B, self.n, H)
        for li in self.sel[0]:
            first[:, li] = col.pooled((self.rep, li), "first").cpu()
        for li in self.sel[1]:
            last[:, li] = col.pooled((self.rep, li), "last").cpu()
        return self.mod._predict_mhad_from_model_payload(
            model=self.model, model_payload=self.payload, first=first.numpy(),
            last=last.numpy(), device=self.device, batch_size=256)


def cond_collect_published(model, tok, prompts, bs, args, device, writer, bundle, pub):
    """Hook what the method needs, keep every answer token's vector, and after
    decoding pool them and run the method's own classifier."""
    keys = {(s, li) for s, li, _ in pub.captures}
    pools: dict = {}
    for s, li, pl in pub.captures:
        pools.setdefault((s, li), set()).add(pl)
    detector = StreamingDetector(model, bundle)        # drives the loop; scoring off
    col = Collector(model, keys, pools, "tokens")
    total = 0
    try:
        for chunk in batches(prompts, bs):
            col.reset()
            res = _run_loop(model, tok, chunk, args, detector)
            total += sum(s.shape[0] for s in res.token_scores)
            _ = pub.predict(col)
    finally:
        col.close()
        detector.close()
    return total, 0.0, 0.0


def cond_loop_nodetect(model, tok, prompts, bs, args, device, writer, bundle):
    """The streaming decode loop with scoring switched off.

    Streaming's overhead is measured against this rather than against
    model.generate(): the two are different implementations, and generate()
    carries per-step bookkeeping the hand-written loop does not, so comparing
    across them folds the loops' speed difference into the detector's cost --
    which is how an overhead can come out negative.
    """
    detector = StreamingDetector(model, bundle)
    total = 0
    try:
        for chunk in batches(prompts, bs):
            res = stream_generate_with_scores(
                model, tok, chunk, detector,
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens,
                do_sample=False, apply_chat_template=True,
                collect_logit_stats=False, detect=False, keep_trace=False)
            total += sum(s.shape[0] for s in res.token_scores)
    finally:
        detector.close()
    return total, 0.0, 0.0


def cond_streaming(model, tok, prompts, bs, args, device, writer, bundle):
    detector = StreamingDetector(model, bundle)
    total, written, write_s = 0, 0, 0.0
    idx_sample = 0
    try:
        for chunk in batches(prompts, bs):
            res = stream_generate_with_scores(
                model, tok, chunk, detector,
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens,
                do_sample=False, apply_chat_template=True,
                # Same loop settings as every other condition: no logit
                # statistics (analysis only, a softmax over the whole vocabulary
                # per token) and no per-token trace (a device sync and B list
                # appends per step) unless --count-trace asks for it.
                collect_logit_stats=bool(args.count_trace and not args.no_logit_stats),
                keep_trace=bool(args.count_trace),
            )
            for i, s in enumerate(res.token_scores):
                total += s.shape[0]
                # Detection needs one running sum per probe, the same P floats
                # the offline path writes. The per-token trace and the logit
                # statistics are kept for analysis and early detection, not for
                # the score, so counting them made streaming look larger than
                # offline when it is not.
                final = res.base_means[i] if res.base_means is not None else s.mean(0)
                if args.count_trace:
                    written += s.nbytes
                    payload = {"token_scores": s}
                    if res.token_stats is not None:
                        payload["token_stats"] = res.token_stats[i]
                        written += res.token_stats[i].nbytes
                else:
                    written += np.asarray(final, dtype=np.float32).nbytes
                    payload = {"scores": np.asarray(final, dtype=np.float32)}
                if writer is not None:
                    write_s += writer(idx_sample, payload)
                idx_sample += 1
    finally:
        detector.close()
    return total, write_s, written / max(1, len(prompts))


# -----------------------------------------------------------------------------

def truncate_bundle(bundle: DetectorBundle, k: int) -> DetectorBundle:
    """A copy keeping the first k base detectors, for the scaling curve.

    The meta-model is dropped because its input width no longer matches, and it
    runs once per sample anyway — the thing being measured here is the per-token
    cost, which is entirely in the base detectors.
    """
    return DetectorBundle(
        probes=list(bundle.probes[:k]),
        include_eos=bundle.include_eos,
        score_last_token=bundle.score_last_token,
        model_name=bundle.model_name,
        meta=None,
    )


def make_writer(root: Path | None, condition: str):
    """Return a function that pickles one sample's payload and times the write."""
    if root is None:
        return None
    out = root / condition
    out.mkdir(parents=True, exist_ok=True)

    def write(idx: int, payload: dict) -> float:
        t0 = time.perf_counter()
        for tag, obj in payload.items():
            arr = obj.cpu().numpy() if hasattr(obj, "cpu") else obj
            with (out / f"s{idx}_{tag}.pkl").open("wb") as f:
                pickle.dump(arr, f)
        return time.perf_counter() - t0

    return write


def run_point(fn, model, tok, prompts, bs, args, device, writer) -> Point:
    cond = fn.__name__.replace("cond_", "")
    p = Point(condition=cond, batch_size=bs, n_samples=len(prompts), ok=True)
    try:
        # Warmup: first kernel launch and first big workspace allocation are
        # not representative of steady state.
        fn(model, tok, prompts[: min(bs, len(prompts))], bs, args, device, None)
        reset_peak(device)
        for _ in range(args.repeats):
            sync(device)
            t0 = time.perf_counter()
            toks, wsec, per_sample = fn(model, tok, prompts, bs, args, device, writer)
            sync(device)
            p.seconds.append(time.perf_counter() - t0 - wsec)
            if wsec:
                p.write_seconds.append(wsec)
            p.gen_tokens = toks
            p.bytes_per_sample = per_sample
            writer = None  # only write once, timing it on the first repeat
        p.peak_gib = peak_gib(device)
    except torch.cuda.OutOfMemoryError as e:
        p.ok = False
        p.error = "OOM"
        print(f"    {cond} bs={bs}: OOM")
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            p.ok, p.error = False, "OOM"
            print(f"    {cond} bs={bs}: OOM")
        else:
            raise
    finally:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--detector", required=True)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--n", type=int, default=32, help="Samples per measurement")
    ap.add_argument("--batch-sizes", default="1,2,4,8,16,32,64")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--min-new-tokens", type=int, default=0,
                    help="Force every sequence to this length by suppressing "
                         "EOS. Set equal to --max-new-tokens for benchmarking: "
                         "otherwise a batch runs until its longest member "
                         "finishes, so time and memory reflect which prompts "
                         "happened to share a batch rather than the batch size.")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--no-logit-stats", action="store_true")
    ap.add_argument("--skip-offline", action="store_true",
                    help="Skip the full extraction condition (the slow one)")
    ap.add_argument("--skip-offline-detector", action="store_true",
                    help="Skip the offline version of the proposed detector")
    ap.add_argument("--offline-mode", default="collect", choices=["collect", "second-pass"],
                    help="How the non-streaming methods get their representations: "
                         "collect them during decoding (default; no second pass) or "
                         "re-run the generated sequence through the model afterwards")
    ap.add_argument("--collect", default="pooled", choices=["pooled", "tokens"],
                    help="With --offline-mode collect: pool on the fly (default, the "
                         "least memory an offline detector can use) or keep every "
                         "answer token's vector and pool after decoding")
    ap.add_argument("--baselines-dir", default=None,
                    help="Trained published detectors (default: <run-dir>/../baselines)")
    ap.add_argument("--baseline-src", default="src",
                    help="Directory holding saplma.py / mind.py / mhad.py")
    ap.add_argument("--mhad-bundle", default=None,
                    help="A trained mhad.pt; the MHAD condition then hooks only "
                         "the layers it selected (default: 4 per token position)")
    ap.add_argument("--count-trace", action="store_true",
                    help="Count the per-token trace and logit statistics in "
                         "streaming's storage. Off by default: detection needs "
                         "only one running sum per probe, the same as offline.")
    ap.add_argument("--baselines", default="",
                    help="Also time the published detectors' offline extraction, "
                         "e.g. saplma,mind,mhad. Each extracts only what it "
                         "needs at test time.")
    ap.add_argument("--probe-counts", default=None,
                    help="Also sweep the number of base detectors, e.g. "
                         "1,8,32,128. Shows whether per-token detection cost "
                         "grows with the ensemble size or stays flat, which is "
                         "what the grouped implementation is meant to ensure. "
                         "Uses the first k probes of the bundle.")
    ap.add_argument("--probe-batch-size", type=int, default=8,
                    help="Batch size used for the probe-count sweep")
    ap.add_argument("--write-to", default=None,
                    help="Directory to actually pickle features into, so disk "
                         "cost is measured. Put it on the same storage the real "
                         "runs use. Contents are deleted afterwards.")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    sizes = [int(x) for x in a.batch_sizes.split(",")]

    if a.run_dir:
        rows = [json.loads(l) for l in (Path(a.run_dir) / "generation.jsonl").open()]
        prompts = [str(r["prompt"]) for r in rows][: a.n]
    else:
        prompts = [f"Question number {i} about an obscure entity?" for i in range(a.n)]
    if len(prompts) < a.n:
        raise RuntimeError(f"only {len(prompts)} prompts available")

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=getattr(torch, a.dtype), device_map=a.device_map,
    ).eval()
    device = next(model.parameters()).device
    bundle = DetectorBundle.load(a.detector)

    write_root = Path(a.write_to) if a.write_to else None
    print(f"{a.model} on {device} | {len(prompts)} samples, "
          f"{a.max_new_tokens} new tokens, {a.repeats} repeats")
    print(f"detector: {len(bundle.probes)} base detectors | "
          f"free memory {free_gib(device):.1f} GiB")
    if write_root:
        print(f"writing features to {write_root} (disk cost included)")
    print()

    usable = [b for b in sizes if b <= len(prompts)]
    dropped = [b for b in sizes if b > len(prompts)]
    if dropped:
        print(f"skipping batch sizes {dropped}: only {len(prompts)} samples, so "
              f"they would run the same single batch as bs={len(prompts)} and "
              f"duplicate its numbers. Raise --n to measure them.\n")
    sizes = usable

    if args_min := a.min_new_tokens:
        print(f"forcing every sequence to {args_min} new tokens\n")

    published = []
    if a.offline_mode == "collect" and a.baselines.strip():
        try:
            from . import run_published_baselines as _rpb
        except ImportError:
            import run_published_baselines as _rpb
        bl_dir = Path(a.baselines_dir) if a.baselines_dir else \
            Path(a.run_dir).parent / "baselines"
        n_layers = len(find_decoder_layers(model)[0])
        for name in [x.strip() for x in a.baselines.split(",") if x.strip()]:
            if name == "mhad":
                if not a.mhad_bundle:
                    raise SystemExit("--mhad-bundle is required for mhad (the representation "
                                     "chosen on validation)")
                path = Path(a.mhad_bundle)
            else:
                found = _rpb.find_bundles(bl_dir, name)
                if not found:
                    raise SystemExit(f"no trained {name} bundle under {bl_dir}")
                path = found[0]
            pub = Published(name, path, Path(a.baseline_src), device, n_layers)
            print(f"[{name}] {path}\n    hooks: " + ", ".join(
                f"{s_}@{li}/{pl}" for s_, li, pl in pub.captures[:6])
                + (f" ... ({len(pub.captures)} in all)" if len(pub.captures) > 6 else ""))
            published.append(pub)

    points: list[Point] = []
    for bs in sizes:
        print(f"batch size {bs}")
        conds = [cond_generate]
        f_nd = (lambda m, t, p, b, ar, d, w:
                cond_loop_nodetect(m, t, p, b, ar, d, w, bundle))
        f_nd.__name__ = "cond_loop_nodetect"
        conds.append(f_nd)
        if not a.skip_offline:
            conds.append(cond_offline)
        # Collected during decoding (default): ours three ways -- every token's
        # vector kept ("offline"), aggregated on the fly ("pooled"), and
        # streaming -- and the published detectors as their own code runs
        # them, on every token's vector kept and pooled after decoding.
        if a.offline_mode == "collect":
            if not a.skip_offline_detector:
                for nm, mode in (("offline_detector", "tokens"), ("pooled_detector", "pooled")):
                    f = (lambda m, t, p, b, ar, d, w, md=mode:
                         cond_collect_ours(m, t, p, b, ar, d, w, bundle, md))
                    f.__name__ = f"cond_{nm}"
                    conds.append(f)
            for pub in published:
                f = (lambda m, t, p, b, ar, d, w, pb=pub:
                     cond_collect_published(m, t, p, b, ar, d, w, bundle, pb))
                f.__name__ = f"cond_{pub.name}"
                conds.append(f)
        else:
            if not a.skip_offline_detector:
                f_od = (lambda m, t, p, b, ar, d, w:
                        cond_offline_detector(m, t, p, b, ar, d, w, bundle))
                f_od.__name__ = "cond_offline_detector"
                conds.append(f_od)
            specs = baseline_specs(model, a.mhad_bundle)
            for name in [x.strip() for x in a.baselines.split(",") if x.strip()]:
                f_b = (lambda m, t, p, b, ar, d, w, sp=specs[name]:
                       cond_offline_spec(m, t, p, b, ar, d, w, sp))
                f_b.__name__ = f"cond_{name}"
                conds.append(f_b)
        conds.append(
            lambda m, t, p, b, ar, d, w: cond_streaming(m, t, p, b, ar, d, w, bundle)
        )
        conds[-1].__name__ = "cond_streaming"
        for fn in conds:
            pt = run_point(fn, model, tok, prompts, bs, a, device,
                           make_writer(write_root, fn.__name__.replace("cond_", "")))
            points.append(pt)
            if pt.ok:
                w = (f" | write {statistics.mean(pt.write_seconds):.2f}s"
                     if pt.write_seconds else "")
                print(f"    {pt.condition:<10} {pt.mean_s:7.2f} +/- {pt.std_s:.2f} s "
                      f"| {pt.tokens_per_s:7.1f} tok/s | peak {pt.peak_gib:5.2f} GiB "
                      f"| {pt.bytes_per_sample / 1024:.1f} KiB/sample{w}")
        if write_root and write_root.exists():
            shutil.rmtree(write_root)

    # ---- summary table -----------------------------------------------------
    print("\n" + "=" * 78)
    cols = ("generate", "offline", "offline_detector", "streaming")
    print(f"{'bs':>4} | " + " | ".join(f"{c:>18}" for c in cols))
    print("-" * 98)
    for bs in sizes:
        cells = []
        for cond in cols:
            pt = next((p for p in points if p.condition == cond and p.batch_size == bs), None)
            if pt is None:
                cells.append(f"{'-':>18}")
            elif not pt.ok:
                cells.append(f"{pt.error:>18}")
            else:
                cells.append(f"{pt.mean_s:6.2f}s {pt.peak_gib:5.2f}GiB")
        print(f"{bs:>4} | " + " | ".join(cells))

    # Each method against what it actually runs on: the decode loop without
    # detection for streaming (and for every method when representations are
    # collected during decoding), model.generate() for second-pass methods.
    collect = getattr(a, "offline_mode", "second-pass") == "collect"
    print("\nOverhead vs the same generation without detection (time, mean of repeats):")
    for bs in sizes:
        def find(c):
            return next((p for p in points if p.condition == c
                         and p.batch_size == bs and p.ok), None)
        gen, loop = find("generate"), find("loop_nodetect")
        for cond in ("offline", "offline_detector", "saplma", "mind", "mhad", "streaming"):
            pt = next((p for p in points if p.condition == cond
                       and p.batch_size == bs), None)
            if pt is None or not pt.ok:
                continue
            on_loop = cond == "streaming" or (collect and cond != "offline")
            base = loop if (on_loop and loop is not None) else gen
            if base is None:
                continue
            delta = (pt.mean_s / base.mean_s - 1) * 100
            # Propagated noise, so a difference can be read against it.
            noise = 100 * (pt.std_s / base.mean_s
                           + pt.mean_s * base.std_s / base.mean_s ** 2)
            sig = "" if abs(delta) > 2 * noise else "  (within noise)"
            ref = "loop" if base is loop else "generate"
            print(f"  bs={bs:<3} {cond:<16} {delta:+6.1f}% +/- {noise:.1f}%  vs {ref}{sig}")

    # ---- probe-count sweep -------------------------------------------------
    if a.probe_counts:
        counts = [int(x) for x in a.probe_counts.split(",")]
        counts = [c for c in counts if c <= len(bundle.probes)]
        if len(bundle.probes) not in counts:
            counts.append(len(bundle.probes))
        bs = a.probe_batch_size
        print(f"\nPer-token cost vs ensemble size (batch {bs}):")
        base_pt = next((p for p in points if p.condition == "generate"
                        and p.batch_size == bs and p.ok), None)
        probe_points = []
        for k in sorted(set(counts)):
            sub = truncate_bundle(bundle, k)
            fn = (lambda m, t, p, b, ar, d, w, sub=sub:
                  cond_streaming(m, t, p, b, ar, d, w, sub))
            fn.__name__ = f"cond_streaming_k{k}"
            pt = run_point(fn, model, tok, prompts, bs, a, device, None)
            probe_points.append(pt)
            points.append(pt)
            if pt.ok:
                ov = ((pt.mean_s / base_pt.mean_s - 1) * 100
                      if base_pt else float("nan"))
                print(f"    {k:>4} detectors: {pt.mean_s:7.2f} +/- {pt.std_s:.2f} s "
                      f"| overhead {ov:+5.1f}% | peak {pt.peak_gib:5.2f} GiB")
        ok = [p for p in probe_points if p.ok]
        if len(ok) > 1 and base_pt:
            lo, hi = ok[0], ok[-1]
            print(f"  going from {lo.condition.split('_k')[-1]} to "
                  f"{hi.condition.split('_k')[-1]} detectors costs "
                  f"{(hi.mean_s / lo.mean_s - 1) * 100:+.1f}% more time")

    max_ok = {c: max((p.batch_size for p in points if p.condition == c and p.ok),
                     default=0)
              for c in ("offline", "offline_detector", "streaming")}
    if max_ok["streaming"] > 0 and max_ok["offline"] > 0:
        print("\nLargest batch that fits: "
              + ", ".join(f"{c} {max_ok[c]}" for c in max_ok if max_ok[c])
              + f"  ({max_ok['streaming'] / max_ok['offline']:.0f}x "
                "streaming over full extraction)")

    if a.out:
        Path(a.out).write_text(json.dumps(
            {"config": vars(a), "points": [asdict(p) for p in points]}, indent=2))
        print(f"\nWrote {a.out}")


if __name__ == "__main__":
    main()
