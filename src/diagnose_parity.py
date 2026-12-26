#!/usr/bin/env python3
"""Find why offline pooling and streaming scores disagree.

    python -m src.diagnose_parity --model Qwen/Qwen2.5-7B-Instruct \
        --run-dir <split_dir> --detector <bundle.pt> --n 16

Both paths run in the same process, on the same prompts, at batch size 1, so
the generated text is identical by construction and the "the two runs answered
differently" confound is removed. What remains is compared under several
pooling conventions at once.

The conventions matter because the offline mask is written as
``answer_ids != pad_token_id``. On Llama the tokenizer has no pad token and the
loader sets ``pad = eos``, so that expression silently also drops EOS. On Qwen
pad and eos are different tokens, so the same expression *keeps* EOS while the
streaming path drops it — the two paths then average over token sets that
differ by one element, and a single outlier token is enough to move a mean by
several percent. This script checks that explanation instead of assuming it,
and reports which combination actually lines up.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from .streaming_detector import (DetectorBundle, StreamingDetector,
                                     find_decoder_layers,
                                     stream_generate_with_scores)
except ImportError:
    from streaming_detector import (DetectorBundle, StreamingDetector,
                                    find_decoder_layers,
                                    stream_generate_with_scores)

SITES = ("hs", "attn_block", "ffn", "attn_head")


def probe_score(probe, vec: np.ndarray) -> float:
    x = (vec - probe.mean) / probe.scale
    return float(x @ probe.weight[0] + probe.bias[0])


@torch.inference_mode()
def offline_variants(model, tok, prompt: str, bundle, device, max_new_tokens: int):
    """Generate once, then pool under each mask convention."""
    layers, cfg = find_decoder_layers(model)
    n_heads = int(cfg.num_attention_heads)
    head_dim = int(getattr(cfg, "head_dim", 0) or cfg.hidden_size // n_heads)

    text = (tok.apply_chat_template([{"role": "user", "content": prompt}],
                                    tokenize=False, add_generation_prompt=True)
            if getattr(tok, "chat_template", None) else prompt)
    # A list, not a bare string: the streaming path always tokenizes batches,
    # and matching that avoids any difference in how the tokenizer is entered.
    enc = tok([text], return_tensors="pt")
    enc = enc.to(device) if hasattr(enc, "to") else {k: v.to(device) for k, v in enc.items()}
    pw = enc["input_ids"].shape[1]
    gen = model.generate(
        input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
        max_new_tokens=max_new_tokens, do_sample=False,
        pad_token_id=tok.pad_token_id,
    )
    answer_ids = gen[0, pw:]
    generated_text = tok.decode(answer_ids.tolist(), skip_special_tokens=True).strip()

    masks = {
        # Exactly what the offline pipeline computes today.
        "ne_pad": answer_ids.ne(tok.pad_token_id),
        # What it computes on a tokenizer where pad and eos coincide.
        "ne_pad_and_eos": answer_ids.ne(tok.pad_token_id) & answer_ids.ne(tok.eos_token_id),
        "all_tokens": torch.ones_like(answer_ids, dtype=torch.bool),
    }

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

    full_mask = torch.ones_like(gen)
    full_mask[:, pw:] = masks["ne_pad"].unsqueeze(0).to(full_mask.dtype)
    model(input_ids=gen, attention_mask=full_mask, use_cache=False)
    for h in handles:
        h.remove()

    out = {}
    for mname, m in masks.items():
        idx = torch.nonzero(m).flatten() + pw
        scores = {}
        for probe in bundle.probes:
            x = cap[(probe.site, probe.layers[0])][0].index_select(0, idx)
            if probe.site == "attn_head":
                x = x.reshape(x.shape[0], n_heads, head_dim)
                x = x[:, probe.heads[0]] if probe.heads is not None else x.reshape(x.shape[0], -1)
            scores[probe.name] = probe_score(probe, x.mean(0).float().cpu().numpy())
        out[mname] = scores
    cap.clear()
    return generated_text, out, int(masks["ne_pad"].sum()), int(masks["ne_pad_and_eos"].sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--detector", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device-map", default="auto")
    args = ap.parse_args()

    rows = [json.loads(l) for l in (Path(args.run_dir) / "generation.jsonl").open()]
    prompts = [str(r["prompt"]) for r in rows][: args.n]

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print(f"pad_token_id={tok.pad_token_id}  eos_token_id={tok.eos_token_id}  "
          f"{'SAME' if tok.pad_token_id == tok.eos_token_id else 'DIFFERENT'}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=getattr(torch, args.dtype), device_map=args.device_map
    ).eval()
    device = next(model.parameters()).device
    bundle = DetectorBundle.load(args.detector)
    names = bundle.score_names

    # Print what the decoding loop will actually stop on and penalise. These are
    # the settings that made the two paths diverge, so showing them makes a
    # stale module obvious instead of leaving identical numbers to be puzzled
    # over.
    gcfg = getattr(model, "generation_config", None)
    print(f"generation_config.eos_token_id = {getattr(gcfg, 'eos_token_id', None)}")
    print(f"generation_config.repetition_penalty = "
          f"{getattr(gcfg, 'repetition_penalty', None)}")
    try:
        from . import streaming_detector as _sd
    except ImportError:
        import streaming_detector as _sd
    procs, unsup = _sd._build_logits_processors(model, None, 0)
    print(f"streaming loop will apply: "
          f"{[type(p).__name__ for p in (procs or [])]}"
          + (f" | UNSUPPORTED {sorted(unsup)}" if unsup else ""))
    fresh = "_as_id_set" in open(_sd.__file__).read()
    print(f"streaming_detector at {_sd.__file__}")
    print(f"  multi-stop-token fix present: {fresh}")
    if not fresh:
        print("  -> this module predates the stop-token fix; the numbers below "
              "will repeat the previous run. Update it before reading them.")
    print(f"{len(bundle.probes)} probes | sites "
          f"{sorted({p.site for p in bundle.probes})}\n")

    # Streaming, both EOS conventions, batch size 1 to match the offline call.
    variants = {}
    for inc in (False, True):
        b = DetectorBundle(probes=bundle.probes, include_eos=inc,
                           score_last_token=bundle.score_last_token)
        det = StreamingDetector(model, b)
        means, counts, responses = [], [], []
        # One prompt per call. Passing the whole list would batch them, and a
        # batch is left-padded: the padding changes the reduction order, bf16
        # rounds differently, and greedy decoding can take a different branch.
        # The offline side runs one sequence at a time, so the streaming side
        # has to as well or the comparison measures batching, not the detector.
        for p in prompts:
            res = stream_generate_with_scores(
                model, tok, [p], det, max_new_tokens=args.max_new_tokens,
                do_sample=False, apply_chat_template=True,
                collect_logit_stats=False)
            means.append(res.base_means[0])
            counts.append(res.token_scores[0].shape[0])
            responses.append(res.responses[0])
        det.close()
        variants[f"stream_eos={inc}"] = (np.stack(means), counts, responses)

    off_scores = {k: [] for k in ("ne_pad", "ne_pad_and_eos", "all_tokens")}
    off_counts = []
    texts = []
    for p in prompts:
        text, sc, n_pad, n_pad_eos = offline_variants(
            model, tok, p, bundle, device, args.max_new_tokens)
        texts.append(text)
        off_counts.append((n_pad, n_pad_eos))
        for k in off_scores:
            off_scores[k].append([sc[k][n] for n in names])
    off = {k: np.array(v, dtype=np.float64) for k, v in off_scores.items()}

    # Token counts first: a difference of exactly one is the EOS signature.
    print("token counts per sample (first 8)")
    print(f"  offline ne_pad        : {[c[0] for c in off_counts[:8]]}")
    print(f"  offline ne_pad&eos    : {[c[1] for c in off_counts[:8]]}")
    for vname, (_, counts, _) in variants.items():
        print(f"  {vname:<22}: {counts[:8]}")

    same = [i for i, (t, r) in enumerate(zip(texts, variants['stream_eos=False'][2]))
            if t.strip() == r.strip()]
    print(f"\ntext identical in {len(same)}/{len(prompts)} samples "
          "(both paths ran at batch size 1 here)")
    if not same:
        print("  the two paths still diverge at batch size 1; that is the bug, "
              "not the pooling convention.")
        return

    idx = np.array(same)
    print("\nmean |difference| per combination (lower is the matching pair):")
    header = f"  {'offline mask':<18}" + "".join(f"{v:>20}" for v in variants)
    print(header)
    best = None
    for oname, omat in off.items():
        cells = []
        for vname, (means, _, _) in variants.items():
            d = np.abs(omat[idx] - np.asarray(means)[idx])
            cells.append(d.mean())
            if best is None or d.mean() < best[0]:
                best = (d.mean(), oname, vname, d.max())
        print(f"  {oname:<18}" + "".join(f"{c:>20.3e}" for c in cells))

    scale = np.abs(off["ne_pad"][idx]).mean()
    rel_mean, rel_max = best[0] / scale, best[3] / scale
    print(f"\ntypical |score| = {scale:.3f}")
    print(f"best match: offline '{best[1]}' vs '{best[2]}'")
    print(f"  absolute : mean {best[0]:.3e}  max {best[3]:.3e}")
    print(f"  relative : mean {rel_mean:.2%}  max {rel_max:.2%}")

    # Once the text and the token sets line up, what is left is the activations.
    # The offline path runs the whole sequence in one forward; the streaming
    # path decodes incrementally against a KV cache. Those are the same function
    # on paper but not the same arithmetic, and bfloat16 carries only about
    # three significant digits, so a difference of a percent or so is expected
    # rather than evidence of a bug. Running both in float32 separates the two
    # explanations: numerical noise shrinks by orders of magnitude, a real
    # discrepancy does not.
    if rel_mean < 0.001:
        print("  -> agreement is exact for practical purposes.")
    elif str(args.dtype) != "float32":
        print(f"  -> {rel_mean:.2%} is the size expected from {args.dtype} "
              "rounding between a full-sequence forward and cached incremental "
              "decoding. Re-run with --dtype float32: if the difference drops "
              "by orders of magnitude it is numerics, if it stays it is a bug.")
    else:
        print("  -> float32 still disagrees, so this is not rounding. Look at "
              "the activations themselves (sliding-window attention handling, "
              "or the head reshape).")

    # What actually matters for detection is the ranking, not the exact value.
    try:
        from scipy.stats import spearmanr
        omat, smat = off[best[1]][idx], np.asarray(variants[best[2]][0])[idx]
        rhos = [spearmanr(omat[:, j], smat[:, j]).statistic
                for j in range(omat.shape[1])]
        print(f"\nper-probe Spearman between the two paths: "
              f"min {np.nanmin(rhos):.4f}  mean {np.nanmean(rhos):.4f}")
        print("  (detection depends on the ordering of scores, so a rank "
              "correlation at 1.0 means the difference is invisible to AUROC)")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
