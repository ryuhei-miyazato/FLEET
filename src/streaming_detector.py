#!/usr/bin/env python3
"""Online (per-token) hallucination detection for decoder-only HF models.

Motivation
----------
The offline pipeline keeps every internal state until generation finishes,
then pools over answer tokens and writes tensors of shape
``[num_layers, hidden]`` (or ``[num_layers, num_heads, head_dim]``) per sample.
That is the right thing to do while you are still *choosing* a detector on the
validation split, but it is wasteful at test time: once the detector is fixed
you only need its scalar output.

This module implements the test-time path:

    for each generated token:
        take only the activations the detector needs (a few layers, one site)
        push them through the probe
        keep the scalar logit, throw the activation away

The result per sample is a ``[T, P]`` array (T generated tokens, P probes),
usually ``[T, 1]``.  Peak memory becomes ``O(T * P)`` instead of
``O(T * L * d)`` — for Llama-3.1-8B with 256 tokens that is 256 floats instead
of ~250 MB of bf16 activations.

Exact-equivalence note
----------------------
For a *linear* probe ``f(x) = w . x + b`` the mean over per-token logits equals
the logit of the mean-pooled feature:

    mean_t( w . h_t + b ) = w . mean_t(h_t) + b

So a linear probe trained offline on ``hs_mean`` can be deployed here unchanged,
and ``token_logits.mean()`` reproduces the offline score (up to fp precision and
the token-masking conventions below).  This does **not** hold for MLP probes, or
if you take the sigmoid before averaging — keep logits per token and aggregate
in logit space if you want parity.

Token alignment
---------------
Position ``j`` of the full sequence carries the hidden state computed from
tokens ``<= j``.  The offline code pools over the positions of the generated
tokens themselves.  During incremental decoding, the forward pass whose *input*
is generated token ``y_k`` produces exactly that state — so scoring every decode
step reproduces the offline set of positions.  Two conventions are configurable:

``include_eos``   offline uses ``answer_ids != pad_token_id`` and Llama-style
                  tokenizers set ``pad_token = eos``, which silently drops EOS.
                  Default ``False`` matches that.
``score_last_token``
                  a token that is never fed back (EOS, or the token at
                  ``max_new_tokens``) has no decode step of its own.  With
                  ``True`` one extra one-token forward is run so the last token
                  is scored too; costs one forward per sequence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import numpy as np
import torch

Site = Literal["hs", "attn_block", "ffn", "attn_head"]
VALID_SITES: tuple[str, ...] = ("hs", "attn_block", "ffn", "attn_head")


# -----------------------------------------------------------------------------
# Detector specification
# -----------------------------------------------------------------------------

@dataclass
class ProbeSpec:
    """One trained detector head.

    Parameters
    ----------
    name
        Free-form identifier; becomes the column name of the score vector.
    site
        Which activation family to read: ``hs`` (decoder layer output),
        ``attn_block`` (self-attention output), ``ffn`` (MLP output), or
        ``attn_head`` (input of ``o_proj``, reshaped to per-head vectors).
    layers
        Layer indices to concatenate, in this order.  Negative indices count
        from the end.
    heads
        Only for ``site="attn_head"``: which heads to keep per layer.  ``None``
        keeps every head (i.e. the flattened hidden vector).
    weight
        ``[out_dim, feat_dim]``.  ``out_dim == 1`` for a binary probe.
    bias
        ``[out_dim]``.
    mean, scale
        Optional standardization applied before the linear map, matching
        sklearn's ``StandardScaler``: ``x = (x - mean) / scale``.
    hidden_weight, hidden_bias
        Optional single hidden layer (tanh) applied before ``weight`` — set for
        small MLP probes.  Leave ``None`` for a linear probe.
    """

    name: str
    site: Site
    layers: list[int]
    weight: np.ndarray
    bias: np.ndarray
    heads: list[int] | None = None
    # Width of one slice when the feature is read in slices. For attention this
    # is head_dim and `heads` names the head. Setting it on the other sites
    # splits the residual stream into slices of the same width, which puts every
    # site on equal footing: a 4096-dim probe and a 128-dim probe are not
    # comparable candidates when the development set has a few thousand rows,
    # and the wider one loses on sample efficiency rather than on signal.
    group_size: int | None = None
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None
    hidden_weight: np.ndarray | None = None
    hidden_bias: np.ndarray | None = None
    # How the per-token scores are reduced to one: "mean" averages them, "last"
    # takes the final answer token, "first" the first. All three come from the
    # same streamed trace.
    pooling: str = "mean"
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.site not in VALID_SITES:
            raise ValueError(f"Unknown site {self.site!r}; expected one of {VALID_SITES}")
        if not self.layers:
            raise ValueError(f"Probe {self.name!r} has an empty layer list")
        self.weight = np.asarray(self.weight, dtype=np.float32)
        if self.weight.ndim == 1:
            self.weight = self.weight[None, :]
        self.bias = np.atleast_1d(np.asarray(self.bias, dtype=np.float32))
        if self.bias.shape[0] != self.weight.shape[0]:
            raise ValueError(
                f"Probe {self.name!r}: bias {self.bias.shape} does not match "
                f"weight {self.weight.shape}"
            )
        for attr in ("mean", "scale", "hidden_weight", "hidden_bias"):
            v = getattr(self, attr)
            if v is not None:
                setattr(self, attr, np.asarray(v, dtype=np.float32))
        if self.scale is not None and np.any(self.scale == 0):
            raise ValueError(f"Probe {self.name!r}: scale contains zeros")

    @property
    def out_dim(self) -> int:
        return int(self.weight.shape[0])

    @property
    def feat_dim(self) -> int:
        """Input width the probe expects (before the optional hidden layer)."""
        if self.hidden_weight is not None:
            return int(self.hidden_weight.shape[1])
        return int(self.weight.shape[1])


@dataclass
class MetaModel:
    """The stacking layer sitting on top of the base detectors.

    Its input is the vector of *token-averaged* base logits, one entry per base
    probe, in ``base_names`` order.  That is exactly the quantity the offline
    pipeline produces for a mean-pooled feature (see the module docstring), so a
    meta-model fitted on validation-split base scores transfers to the streaming
    path unchanged.

    ``kind="linear"``
        ``weight``/``bias`` applied in torch/numpy; no sklearn needed at test
        time.
    ``kind="sklearn"``
        an arbitrary fitted estimator (gradient boosting, random forest, ...)
        carried as pickled bytes.  It runs once per sample on CPU, so its cost
        is irrelevant next to generation.
    """

    kind: Literal["linear", "sklearn", "vote"]
    base_names: list[str]
    weight: np.ndarray | None = None
    bias: np.ndarray | None = None
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None
    estimator_bytes: bytes | None = None
    extra_feature_names: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in ("linear", "sklearn", "vote"):
            raise ValueError(f"Unknown meta kind {self.kind!r}")
        for attr in ("weight", "bias", "mean", "scale"):
            v = getattr(self, attr)
            if v is not None:
                setattr(self, attr, np.asarray(v, dtype=np.float32))
        if self.kind in ("linear", "vote") and self.weight is None:
            raise ValueError(f"{self.kind} meta-model needs a weight")
        if self.kind == "sklearn" and self.estimator_bytes is None:
            raise ValueError("sklearn meta-model needs estimator_bytes")
        self._estimator: Any = None

    @property
    def input_names(self) -> list[str]:
        return list(self.base_names) + list(self.extra_feature_names)

    def _load_estimator(self) -> Any:
        if self._estimator is None:
            import pickle as _pickle
            self._estimator = _pickle.loads(self.estimator_bytes)
        return self._estimator

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Map ``[N, P]`` averaged base scores to ``[N]`` final logits."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float32))
        expected = len(self.input_names)
        if x.shape[1] != expected:
            raise ValueError(
                f"Meta-model expects {expected} inputs "
                f"({', '.join(self.input_names)}) but got {x.shape[1]}"
            )
        if self.mean is not None:
            x = x - self.mean
        if self.scale is not None:
            x = x / self.scale
        if self.kind == "linear":
            out = x @ self.weight.reshape(-1)
            if self.bias is not None:
                out = out + float(self.bias.reshape(-1)[0])
            return out.astype(np.float32)
        if self.kind == "vote":
            # weight holds one threshold per detector; bias, when present,
            # masks which detectors take part (1 = votes, 0 = abstains). The
            # score is the fraction voting "hallucination", which is what
            # AUROC is then computed on.
            thr = self.weight.reshape(-1)
            mask = (self.bias.reshape(-1) > 0.5 if self.bias is not None
                    and self.bias.size == thr.size else np.ones_like(thr, bool))
            votes = (x[:, mask] > thr[mask]).astype(np.float32)
            return votes.mean(axis=1)
        est = self._load_estimator()
        if hasattr(est, "decision_function"):
            return np.asarray(est.decision_function(x), dtype=np.float32).reshape(-1)
        proba = np.asarray(est.predict_proba(x), dtype=np.float64)[:, 1]
        proba = np.clip(proba, 1e-7, 1 - 1e-7)
        return np.log(proba / (1 - proba)).astype(np.float32)


@dataclass
class DetectorBundle:
    """A set of probes deployed together, plus the decoding conventions.

    With ``meta`` set, the bundle is a full stacking ensemble: every probe is a
    base detector attached to one internal representation, and ``meta`` combines
    their token-averaged outputs into the final score.
    """

    probes: list[ProbeSpec]
    include_eos: bool = False
    score_last_token: bool = True
    model_name: str | None = None
    notes: str = ""
    meta: MetaModel | None = None
    # Alternative combiners over the same selected detectors, so the test set
    # can report stacking, plain averaging and a single probe side by side
    # without any of them being chosen on the test set itself.
    meta_variants: dict[str, MetaModel] = field(default_factory=dict)

    @property
    def score_names(self) -> list[str]:
        names: list[str] = []
        for p in self.probes:
            if p.out_dim == 1:
                names.append(p.name)
            else:
                names.extend(f"{p.name}[{i}]" for i in range(p.out_dim))
        return names

    # -- serialization --------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Write to a single ``.pt`` file (weights + config)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "streaming-detector-v2",
            "include_eos": self.include_eos,
            "score_last_token": self.score_last_token,
            "model_name": self.model_name,
            "notes": self.notes,
            "probes": [asdict(p) for p in self.probes],
            "meta": None if self.meta is None else asdict(self.meta),
            "meta_variants": {k: asdict(v) for k, v in self.meta_variants.items()},
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "DetectorBundle":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("format") not in ("streaming-detector-v1", "streaming-detector-v2"):
            raise ValueError(f"Unrecognised detector file format in {path}")
        probes = [ProbeSpec(**d) for d in payload["probes"]]
        meta_payload = payload.get("meta")
        meta = None
        if meta_payload is not None:
            meta_payload = {k: v for k, v in meta_payload.items() if not k.startswith("_")}
            meta = MetaModel(**meta_payload)
        variants = {}
        for name, d in (payload.get("meta_variants") or {}).items():
            variants[name] = MetaModel(
                **{k: v for k, v in d.items() if not k.startswith("_")})
        return cls(
            probes=probes,
            include_eos=bool(payload.get("include_eos", False)),
            score_last_token=bool(payload.get("score_last_token", True)),
            model_name=payload.get("model_name"),
            notes=payload.get("notes", ""),
            meta=meta,
            meta_variants=variants,
        )

    def apply_meta(self, mean_scores: np.ndarray) -> np.ndarray | None:
        """Stack token-averaged base scores into final logits.

        ``mean_scores`` is ``[N, P]`` (or ``[P]``) in ``score_names`` order.
        """
        if self.meta is None:
            return None
        x = np.atleast_2d(np.asarray(mean_scores, dtype=np.float32))
        if self.meta.base_names != self.score_names:
            raise ValueError(
                "Meta-model base ordering does not match the probe ordering:\n"
                f"  meta : {self.meta.base_names}\n  probes: {self.score_names}"
            )
        return self.meta.predict(x)

    def apply_variants(self, mean_scores: np.ndarray) -> dict[str, np.ndarray]:
        """Score the token-averaged base vector with every stored combiner."""
        out: dict[str, np.ndarray] = {}
        x = np.atleast_2d(np.asarray(mean_scores, dtype=np.float32))
        for name, meta in self.meta_variants.items():
            if meta.base_names != self.score_names:
                continue
            out[name] = meta.predict(x)
        return out

    def describe(self) -> str:
        lines = [f"DetectorBundle ({len(self.probes)} base detector(s))"]
        if self.model_name:
            lines.append(f"  target model : {self.model_name}")
        lines.append(f"  include_eos  : {self.include_eos}")
        lines.append(f"  score_last   : {self.score_last_token}")
        by_site: dict[str, list[str]] = {}
        for p in self.probes:
            by_site.setdefault(p.site, []).append(
                f"L{p.layers[0]}" if len(p.layers) == 1 else f"L{p.layers}"
            )
        for site, entries in by_site.items():
            shown = ", ".join(entries[:12]) + (" ..." if len(entries) > 12 else "")
            # No square brackets here: this string is printed through rich, which
            # would read them as style markup and delete them.
            lines.append(f"  base {site:<11} x{len(entries)}: {shown}")
        if self.meta is None:
            lines.append("  stacking     : none (use the mean of base scores)")
        else:
            auc = self.meta.meta.get("valid_auroc")
            auc_txt = f", valid AUROC {auc:.4f}" if isinstance(auc, float) else ""
            lines.append(
                f"  stacking     : {self.meta.kind} over "
                f"{len(self.meta.input_names)} inputs{auc_txt}"
            )
        return "\n".join(lines)


def probe_from_sklearn(
    name: str,
    site: Site,
    layers: Sequence[int],
    classifier: Any,
    scaler: Any | None = None,
    heads: Sequence[int] | None = None,
    meta: dict[str, Any] | None = None,
) -> ProbeSpec:
    """Convert a fitted sklearn ``LogisticRegression`` (+ ``StandardScaler``).

    The classifier must have been trained on the *same* feature layout used at
    inference: the selected layers concatenated in the same order.
    """
    coef = np.asarray(classifier.coef_, dtype=np.float32)
    intercept = np.asarray(classifier.intercept_, dtype=np.float32)
    mean = scale = None
    if scaler is not None:
        mean = np.asarray(getattr(scaler, "mean_"), dtype=np.float32)
        scale = np.asarray(getattr(scaler, "scale_"), dtype=np.float32)
    return ProbeSpec(
        name=name,
        site=site,
        layers=list(layers),
        weight=coef,
        bias=intercept,
        heads=None if heads is None else list(heads),
        mean=mean,
        scale=scale,
        meta=meta or {},
    )


# -----------------------------------------------------------------------------
# Activation tap
# -----------------------------------------------------------------------------

def find_decoder_layers(model: torch.nn.Module) -> tuple[list[torch.nn.Module], Any]:
    """Locate the decoder layer stack and the text config, across families.

    ``model.model.layers`` covers Llama, Qwen and Mistral. Multimodal
    checkpoints such as Gemma 3 wrap the language model one level deeper, and
    which attribute holds it has changed between transformers versions, so
    several paths are tried rather than assumed.
    """
    candidates = [
        ("model.layers", lambda m: m.model.layers),
        ("model.language_model.layers", lambda m: m.model.language_model.layers),
        ("language_model.model.layers", lambda m: m.language_model.model.layers),
        ("model.decoder.layers", lambda m: m.model.decoder.layers),
        ("layers", lambda m: m.layers),
    ]
    for name, getter in candidates:
        try:
            layers = getter(model)
        except AttributeError:
            continue
        if layers is not None and len(layers) > 0:
            cfg = getattr(model, "config", None)
            # Multimodal configs keep the decoder settings in a sub-config.
            for attr in ("text_config", "llm_config"):
                if hasattr(cfg, attr):
                    cfg = getattr(cfg, attr)
                    break
            return list(layers), cfg
    raise ValueError(
        "Could not locate the decoder layers. Tried: "
        + ", ".join(n for n, _ in candidates)
        + ". Add this architecture to find_decoder_layers()."
    )


class ActivationTap:
    """Hooks only the ``(site, layer)`` pairs the detector actually needs.

    Everything is stored for a single forward step and overwritten on the next
    one, so nothing accumulates across the generation loop.
    """

    def __init__(self, model: torch.nn.Module, needed: Iterable[tuple[str, int]]) -> None:
        self.model = model
        self.layers, cfg = find_decoder_layers(model)
        self.num_layers = len(self.layers)
        self.num_heads = int(cfg.num_attention_heads)
        self.hidden_size = int(cfg.hidden_size)
        # Gemma 2 and 3 set head_dim independently, so num_heads * head_dim is
        # not hidden_size and the o_proj input is a different width from the
        # residual stream. Trust the config, and fall back to the division only
        # when the config does not say.
        head_dim = getattr(cfg, "head_dim", None)
        if head_dim:
            self.head_dim = int(head_dim)
        elif self.hidden_size % self.num_heads == 0:
            self.head_dim = self.hidden_size // self.num_heads
        else:
            raise ValueError(
                f"hidden_size {self.hidden_size} is not divisible by "
                f"{self.num_heads} heads and config has no head_dim"
            )
        # Width of the tensor entering o_proj, which is what attn_head reads.
        self.attn_width = self.num_heads * self.head_dim

        self.enabled = False
        self._buffer: dict[tuple[str, int], torch.Tensor] = {}
        self._handles: list[Any] = []
        self._needed = {(s, self.resolve_layer(i)) for s, i in needed}
        self._register()

    def resolve_layer(self, idx: int) -> int:
        out = idx + self.num_layers if idx < 0 else idx
        if not (0 <= out < self.num_layers):
            raise ValueError(f"Layer index {idx} out of range (num_layers={self.num_layers})")
        return out

    @staticmethod
    def _as_tensor(output: Any) -> torch.Tensor:
        return output[0] if isinstance(output, tuple) else output

    def _register(self) -> None:
        by_layer: dict[int, set[str]] = {}
        for site, layer in self._needed:
            by_layer.setdefault(layer, set()).add(site)

        for layer_idx, sites in by_layer.items():
            layer = self.layers[layer_idx]

            if "hs" in sites:
                def hs_hook(_m, _i, output, li=layer_idx):
                    if self.enabled:
                        self._buffer[("hs", li)] = self._as_tensor(output)
                self._handles.append(layer.register_forward_hook(hs_hook))

            if "attn_block" in sites:
                def attn_hook(_m, _i, output, li=layer_idx):
                    if self.enabled:
                        self._buffer[("attn_block", li)] = self._as_tensor(output)
                self._handles.append(layer.self_attn.register_forward_hook(attn_hook))

            if "ffn" in sites:
                def ffn_hook(_m, _i, output, li=layer_idx):
                    if self.enabled:
                        self._buffer[("ffn", li)] = self._as_tensor(output)
                self._handles.append(layer.mlp.register_forward_hook(ffn_hook))

            if "attn_head" in sites:
                def head_hook(_m, inputs, li=layer_idx):
                    if self.enabled:
                        self._buffer[("attn_head", li)] = inputs[0]
                self._handles.append(
                    layer.self_attn.o_proj.register_forward_pre_hook(head_hook)
                )

    def clear(self) -> None:
        self._buffer.clear()

    def pop_last_position(self) -> dict[tuple[str, int], torch.Tensor]:
        """Return ``[B, D]`` slices at the final sequence position, then clear.

        During incremental decoding the captured tensors already have ``T == 1``;
        taking ``[:, -1]`` also makes the prefill usable if you ever want it.
        """
        out: dict[tuple[str, int], torch.Tensor] = {}
        for key, tensor in self._buffer.items():
            site = key[0]
            x = tensor[:, -1]  # [B, D] (or [B, hidden] for attn_head pre-proj)
            if site == "attn_head":
                if x.shape[-1] != self.attn_width:
                    raise RuntimeError(
                        f"o_proj input dim {x.shape[-1]} != num_heads*head_dim "
                        f"{self.attn_width} ({self.num_heads}x{self.head_dim})"
                    )
                x = x.reshape(x.shape[0], self.num_heads, self.head_dim)
            out[key] = x
        self._buffer.clear()
        return out

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._buffer.clear()


# -----------------------------------------------------------------------------
# Per-token scorer
# -----------------------------------------------------------------------------

class StreamingDetector:
    """Applies the probes to one decoding step and returns ``[B, P]`` logits."""

    def __init__(
        self,
        model: torch.nn.Module,
        bundle: DetectorBundle,
        compute_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.bundle = bundle
        self.compute_dtype = compute_dtype
        needed = [
            (p.site, layer)
            for p in bundle.probes
            for layer in p.layers
        ]
        self.tap = ActivationTap(model, needed)
        self._params: dict[str, dict[str, torch.Tensor]] = {}
        self._group_cache: dict[str, dict[str, torch.Tensor]] = {}
        self._verified = False
        self._build_plan()

    def _build_plan(self) -> None:
        """Split probes into a batched fast path and a general fallback.

        With one base detector per layer per site there can be a hundred-plus
        probes, and running them as separate matvecs would mean a hundred tiny
        kernel launches *per generated token*. Probes that share a site and a
        feature width are stacked into a single ``[P, D]`` weight so each site
        costs one batched op per token instead.
        """
        self._groups: list[dict[str, Any]] = []
        self._singles: list[tuple[ProbeSpec, list[int], list[int]]] = []
        grouped: dict[tuple[str, int], list[tuple[ProbeSpec, int, int]]] = {}

        col = 0
        for p in self.bundle.probes:
            layers = [self.tap.resolve_layer(li) for li in p.layers]
            cols = list(range(col, col + p.out_dim))
            col += p.out_dim
            simple = len(layers) == 1 and p.hidden_weight is None and p.out_dim == 1
            single_head = (
                simple and p.heads is not None and len(p.heads) == 1
                and (p.site == "attn_head" or p.group_size)
            )
            if simple and p.heads is None:
                grouped.setdefault((p.site, p.feat_dim, -1), []).append(
                    (p, layers[0], cols[0], -1))
            elif single_head:
                # One probe per (layer, head) is the useful granularity for
                # attention, but it also means hundreds of probes. They are
                # gathered into one batched op rather than looped, otherwise the
                # per-token cost would scale with the head count.
                width = int(p.group_size or p.feat_dim)
                grouped.setdefault((p.site, p.feat_dim, width), []).append(
                    (p, layers[0], cols[0], int(p.heads[0])))
            else:
                self._singles.append((p, layers, cols))
        self._total_out = col

        for (site, feat_dim, head_mode), members in grouped.items():
            group = {
                "key": f"{site}:{feat_dim}:{head_mode}:{len(members)}",
                "site": site,
                "feat_dim": feat_dim,
                "per_head": head_mode > 0,
                "slice_width": head_mode,
                "layers": [m[1] for m in members],
                "cols": [m[2] for m in members],
                "probes": [m[0] for m in members],
            }
            if group["per_head"]:
                # Unique layers are captured once; each probe then picks its
                # (layer, head) slot out of the stacked tensor by a flat index.
                uniq = sorted({m[1] for m in members})
                pos = {li: i for i, li in enumerate(uniq)}
                group["unique_layers"] = uniq
                # Slices per layer differ by site: attention has num_heads of
                # head_dim, while a sliced residual stream has hidden/width.
                n_slices = (self.tap.num_heads if site == "attn_head"
                            else max(1, self.tap.hidden_size // head_mode))
                group["n_slices"] = n_slices
                group["gather"] = [pos[m[1]] * n_slices + m[3] for m in members]
            self._groups.append(group)

    def _group_tensors(self, group: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
        key = f"{group['key']}@{device}"
        cached = self._group_cache.get(key)
        if cached is not None:
            return cached
        probes: list[ProbeSpec] = group["probes"]
        d = group["feat_dim"]
        stack = lambda arrs: torch.as_tensor(
            np.stack(arrs), dtype=self.compute_dtype, device=device
        )
        tensors = {
            "weight": stack([p.weight.reshape(-1) for p in probes]),            # [P, D]
            "bias": stack([p.bias.reshape(-1)[:1] for p in probes]).reshape(-1),  # [P]
            "cols": torch.as_tensor(group["cols"], dtype=torch.long, device=device),
        }
        if any(p.mean is not None for p in probes):
            tensors["mean"] = stack(
                [p.mean if p.mean is not None else np.zeros(d, np.float32) for p in probes]
            )
        if any(p.scale is not None for p in probes):
            tensors["scale"] = stack(
                [p.scale if p.scale is not None else np.ones(d, np.float32) for p in probes]
            )
        if group.get("per_head"):
            tensors["gather"] = torch.as_tensor(
                group["gather"], dtype=torch.long, device=device)
        self._group_cache[key] = tensors
        return tensors

    # -- parameter placement --------------------------------------------------

    def _get_params(self, probe: ProbeSpec, device: torch.device) -> dict[str, torch.Tensor]:
        key = f"{probe.name}@{device}"
        cached = self._params.get(key)
        if cached is not None:
            return cached
        to = lambda a: (
            None if a is None
            else torch.as_tensor(a, dtype=self.compute_dtype, device=device)
        )
        params = {
            "weight": to(probe.weight),
            "bias": to(probe.bias),
            "mean": to(probe.mean),
            "scale": to(probe.scale),
            "hidden_weight": to(probe.hidden_weight),
            "hidden_bias": to(probe.hidden_bias),
        }
        self._params[key] = params
        return params

    # -- feature assembly -----------------------------------------------------

    @staticmethod
    def _select_heads(x: torch.Tensor, heads: list[int] | None) -> torch.Tensor:
        # x: [B, num_heads, head_dim]
        if heads is not None:
            idx = torch.as_tensor(heads, device=x.device, dtype=torch.long)
            x = x.index_select(1, idx)
        return x.reshape(x.shape[0], -1)

    def _build_feature(
        self,
        probe: ProbeSpec,
        layers: list[int],
        step: dict[tuple[str, int], torch.Tensor],
    ) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for li in layers:
            x = step.get((probe.site, li))
            if x is None:
                raise RuntimeError(
                    f"Probe {probe.name!r} wanted ({probe.site}, layer {li}) but the "
                    "hook produced nothing. Was the tap enabled for this forward pass?"
                )
            if probe.site == "attn_head":
                x = self._select_heads(x, probe.heads)
            parts.append(x.to(self.compute_dtype))
        feat = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        return feat

    # -- public API -----------------------------------------------------------

    def enable(self, flag: bool = True) -> None:
        self.tap.enabled = flag
        if not flag:
            self.tap.clear()

    def score_step(self) -> torch.Tensor:
        """Consume the activations of the last forward, return ``[B, P]`` logits.

        ``P`` is the number of base detectors. Nothing else survives the call:
        the activation dict is cleared before returning.
        """
        step = self.tap.pop_last_position()
        device = next(iter(step.values())).device
        batch = next(iter(step.values())).shape[0]
        out = torch.zeros(
            (batch, self._total_out), dtype=self.compute_dtype, device=device
        )

        for group in self._groups:
            site = group["site"]
            try:
                wanted = group.get("unique_layers", group["layers"])
                acts = [step[(site, li)] for li in wanted]
            except KeyError as exc:
                raise RuntimeError(
                    f"No activation captured for {exc.args[0]}; was the tap enabled?"
                ) from exc
            acts = [a.to(device, non_blocking=True) for a in acts]   # multi-GPU: one device
            if group.get("per_head"):
                # [B, U, slices, width] -> [B, U*slices, width], one gather per
                # probe. attn_head already arrives split by head; the other
                # sites arrive flat and are viewed in slices of the same width.
                width = group["slice_width"]
                if site != "attn_head":
                    acts = [a.reshape(a.shape[0], -1, width) for a in acts]
                stacked = torch.stack(acts, dim=1).to(self.compute_dtype)
                b = stacked.shape[0]
                stacked = stacked.reshape(b, -1, stacked.shape[-1])
                idx = self._group_tensors(group, device)["gather"]
                x = stacked.index_select(1, idx)                  # [B, P, hd]
            elif site == "attn_head":
                # Whole-layer probes use every head, so [B, H, hd] -> [B, H*hd].
                acts = [a.reshape(a.shape[0], -1) for a in acts]
                x = torch.stack(acts, dim=1).to(self.compute_dtype)
            else:
                x = torch.stack(acts, dim=1).to(self.compute_dtype)  # [B, P, D]
            if not self._verified and x.shape[-1] != group["feat_dim"]:
                raise ValueError(
                    f"Site {site!r} produced width {x.shape[-1]} but its probes "
                    f"expect {group['feat_dim']}."
                )
            t = self._group_tensors(group, device)
            if "mean" in t:
                x = x - t["mean"]
            if "scale" in t:
                x = x / t["scale"]
            logits = (x * t["weight"]).sum(dim=-1) + t["bias"]  # [B, P]
            out.index_copy_(1, t["cols"], logits)

        for probe, layers, cols in self._singles:
            feat = self._build_feature(probe, layers, step)
            if not self._verified and feat.shape[-1] != probe.feat_dim:
                raise ValueError(
                    f"Probe {probe.name!r} expects feat_dim={probe.feat_dim} but the "
                    f"model produced {feat.shape[-1]}. Check site/layers/heads."
                )
            params = self._get_params(probe, feat.device)
            if params["mean"] is not None:
                feat = feat - params["mean"]
            if params["scale"] is not None:
                feat = feat / params["scale"]
            if params["hidden_weight"] is not None:
                feat = torch.nn.functional.linear(
                    feat, params["hidden_weight"], params["hidden_bias"]
                ).tanh()
            logits = torch.nn.functional.linear(feat, params["weight"], params["bias"])
            idx = torch.as_tensor(cols, dtype=torch.long, device=logits.device)
            out.index_copy_(1, idx, logits)

        self._verified = True
        step.clear()
        return out

    def close(self) -> None:
        self.tap.close()
        self._params.clear()
        self._group_cache.clear()


# -----------------------------------------------------------------------------
# Streaming generation
# -----------------------------------------------------------------------------

@dataclass
class StreamResult:
    """Everything kept for one batch. No hidden states survive."""

    responses: list[str]
    token_scores: list[np.ndarray]        # per sample: [T, P] base-detector logits
    token_stats: list[np.ndarray] | None  # per sample: [T, 3] logprob/entropy/max_prob
    score_names: list[str]
    base_means: np.ndarray | None = None   # [B, P] token-averaged base logits
    final_scores: np.ndarray | None = None  # [B] stacked logits (None without a meta-model)
    variant_scores: dict[str, np.ndarray] | None = None  # [B] per combiner
    stat_names: tuple[str, ...] = ("token_logprob", "entropy", "max_prob")

    def final_probs(self) -> np.ndarray | None:
        if self.final_scores is None:
            return None
        return _sigmoid(self.final_scores)


def _build_logits_processors(model, generation_config, min_new_tokens: int):
    """Rebuild the logits processors ``generate()`` would apply under greedy decoding.

    Returns ``(processor_list_or_None, names_we_cannot_reproduce)``. Sampling
    knobs (temperature, top_p, top_k) are deliberately not included: greedy
    decoding ignores them, and ``generate()`` only warns about them.
    """
    from transformers.generation.logits_process import LogitsProcessorList

    cfg = generation_config or getattr(model, "generation_config", None)
    if cfg is None:
        return None, set()

    procs = LogitsProcessorList()
    unsupported: set[str] = set()

    penalty = getattr(cfg, "repetition_penalty", None)
    if penalty and penalty != 1.0:
        from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor
        procs.append(RepetitionPenaltyLogitsProcessor(penalty=float(penalty)))

    ngram = getattr(cfg, "no_repeat_ngram_size", None)
    if ngram:
        from transformers.generation.logits_process import NoRepeatNGramLogitsProcessor
        procs.append(NoRepeatNGramLogitsProcessor(int(ngram)))

    if getattr(cfg, "suppress_tokens", None):
        from transformers.generation.logits_process import SuppressTokensLogitsProcessor
        procs.append(SuppressTokensLogitsProcessor(list(cfg.suppress_tokens)))

    # Handled by the loop itself rather than a processor.
    _ = min_new_tokens

    # Anything else that would change greedy output but is not rebuilt here.
    for attr in ("bad_words_ids", "forced_bos_token_id", "forced_eos_token_id",
                 "begin_suppress_tokens", "exponential_decay_length_penalty",
                 "encoder_repetition_penalty", "sequence_bias",
                 "diversity_penalty"):
        value = getattr(cfg, attr, None)
        if value not in (None, 0, 0.0, 1.0, [], ()):
            unsupported.add(attr)

    return (procs if len(procs) else None), unsupported


@torch.inference_mode()
def stream_generate_with_scores(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    detector: StreamingDetector,
    *,
    max_new_tokens: int = 256,
    min_new_tokens: int = 0,
    generation_config: Any = None,
    strict_generation_config: bool = True,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
    apply_chat_template: bool = True,
    collect_logit_stats: bool = True,
    detect: bool = True,
    keep_trace: bool = True,
) -> StreamResult:
    """Greedy/sampling decode that scores every generated token on the fly.

    The loop is explicit rather than ``model.generate(...)`` because the score
    for token ``y_k`` must be taken from the forward pass whose input is ``y_k``,
    and finished sequences must stop contributing to their score vector.  Cost
    is the same as normal decoding plus at most one extra one-token forward per
    sequence (``score_last_token``).
    """
    bundle = detector.bundle
    n_probe_cols = len(bundle.score_names)
    device = next(model.parameters()).device

    # A hand-written argmax loop is not the same thing as greedy `generate()`.
    # `generate` builds a LogitsProcessorList from the model's
    # generation_config and applies it even when do_sample is False, and
    # instruction-tuned checkpoints routinely ship a repetition penalty there
    # (Qwen2.5 sets 1.05). Skipping it makes the model repeat itself, the answer
    # runs longer, and the two paths end up scoring different text. The same
    # processors are rebuilt here from transformers' own classes.
    processors, unsupported = _build_logits_processors(
        model, generation_config, min_new_tokens)
    if unsupported and strict_generation_config:
        raise ValueError(
            "The model's generation_config sets "
            f"{sorted(unsupported)}, which this decoding loop does not "
            "reproduce, so its output would differ from model.generate(). "
            "Pass strict_generation_config=False to ignore them."
        )

    if apply_chat_template and getattr(tokenizer, "chat_template", None):
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in prompts
        ]
    else:
        texts = list(prompts)

    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    batch_size = input_ids.shape[0]

    # Stop tokens come from the generation config as well as the tokenizer, and
    # the config's entry is often a *list*: Qwen2.5 halts on both <|im_end|> and
    # <|endoftext|>, while `tokenizer.eos_token_id` reports only the first.
    # Honouring just the tokenizer lets decoding run straight past a stop token
    # that `generate()` would have stopped on, which shows up as streaming
    # answers markedly longer than the offline ones.
    def _as_id_set(value) -> set[int]:
        if value is None:
            return set()
        if isinstance(value, int):
            return {int(value)}
        try:
            return {int(v) for v in value}
        except TypeError:
            return set()

    _cfg = generation_config or getattr(model, "generation_config", None)
    eos_set: set[int] = _as_id_set(getattr(tokenizer, "eos_token_id", None))
    eos_set |= _as_id_set(getattr(_cfg, "eos_token_id", None))
    eos_tensor = (
        torch.tensor(sorted(eos_set), device=device, dtype=torch.long)
        if eos_set else None
    )
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = next(iter(eos_set), 0)

    def positions_from_mask(mask: torch.Tensor) -> torch.Tensor:
        pos = mask.long().cumsum(-1) - 1
        return pos.masked_fill(mask == 0, 1)

    # --- prefill: activations here belong to the prompt, so keep the tap off --
    detector.enable(False)
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=positions_from_mask(attention_mask),
        use_cache=True,
        return_dict=True,
    )
    past = out.past_key_values
    next_logits = out.logits[:, -1, :].float()
    del out

    def pick(logits: torch.Tensor, produced: int,
             seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if processors is not None:
            logits = processors(seq, logits)
        # Mirrors HF's MinNewTokensLengthLogitsProcessor: suppress EOS until the
        # floor is reached, so every sequence in a batch has the same length.
        # Useful for benchmarking, where ragged lengths otherwise make memory
        # and time depend on which prompts happened to share a batch.
        if produced < min_new_tokens and eos_tensor is not None:
            logits = logits.clone()
            logits[:, eos_tensor] = float("-inf")
        logprobs = torch.log_softmax(logits, dim=-1)
        if do_sample:
            scaled = logits / max(temperature, 1e-6)
            probs = torch.softmax(scaled, dim=-1)
            if top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cdf = sorted_probs.cumsum(dim=-1)
                cutoff = (cdf - sorted_probs) > top_p
                sorted_probs[cutoff] = 0.0
                sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
                choice = torch.multinomial(sorted_probs, num_samples=1)
                token = sorted_idx.gather(-1, choice).squeeze(-1)
            else:
                token = torch.multinomial(probs, num_samples=1).squeeze(-1)
        else:
            token = logits.argmax(dim=-1)
        return token, logprobs

    def stats_for(logits: torch.Tensor, logprobs: torch.Tensor, token: torch.Tensor):
        chosen = logprobs.gather(-1, token[:, None]).squeeze(-1)
        probs = logprobs.exp()
        entropy = -(probs * logprobs).sum(dim=-1)
        max_prob = probs.max(dim=-1).values
        return torch.stack([chosen, entropy, max_prob], dim=-1)  # [B, 3]

    token_ids: list[list[int]] = [[] for _ in range(batch_size)]
    scores: list[list[np.ndarray]] = [[] for _ in range(batch_size)]
    stats: list[list[np.ndarray]] = [[] for _ in range(batch_size)]

    alive = torch.ones(batch_size, dtype=torch.bool, device=device)
    sequences = input_ids
    next_token, next_logprobs = pick(next_logits, 0, sequences)
    pending_stats = (
        stats_for(next_logits, next_logprobs, next_token) if collect_logit_stats else None
    )

    # detect=False runs the identical loop without scoring, so the gap to the
    # detect=True run is the detector's cost alone -- not the difference
    # between this loop and model.generate().
    detector.enable(detect)
    try:
        # keep_trace=False: the final score needs only one running sum (or the
        # last / first value) per probe, so accumulate it on the GPU and never
        # move per-token scores to the host. Keeping the trace costs a device
        # sync and B list appends per step, which is analysis, not detection.
        if not keep_trace:
            collect_logit_stats = False
            acc_sum = torch.zeros(batch_size, n_probe_cols, device=device)
            acc_last = torch.zeros(batch_size, n_probe_cols, device=device)
            acc_first = torch.zeros(batch_size, n_probe_cols, device=device)
            first_set = torch.zeros(batch_size, dtype=torch.bool, device=device)
            counts = torch.zeros(batch_size, device=device)
            # Only the reductions some probe actually uses are updated per
            # token: at batch size 1 a step is short, and every extra small
            # kernel launch shows up in the overhead.
            _pools = {getattr(p, "pooling", "mean") for p in bundle.probes}
            need_mean, need_last, need_first = ("mean" in _pools, "last" in _pools,
                                                "first" in _pools)
        for step in range(max_new_tokens):
            if not bool(alive.any()):
                break

            is_eos = (
                torch.isin(next_token, eos_tensor)
                if eos_tensor is not None
                else torch.zeros_like(alive)
            )
            # A token counts if the row was still alive; EOS itself is optional.
            keep = alive & (~is_eos if not bundle.include_eos else torch.ones_like(alive))

            step_token = torch.where(alive, next_token, torch.full_like(next_token, pad_id))
            # The repetition penalty reads the whole sequence, prompt included,
            # exactly as generate() feeds it.
            sequences = torch.cat([sequences, step_token[:, None]], dim=1)
            for b in range(batch_size):
                if bool(keep[b]):
                    token_ids[b].append(int(step_token[b]))

            alive = alive & ~is_eos

            # The forward pass below serves two purposes: it produces the score
            # for the token we just recorded, and its logits give the next
            # token. When no further token will be generated it is only worth
            # running for the score.
            more_to_generate = bool(alive.any()) and step < max_new_tokens - 1
            need_forward = bool(keep.any()) and (more_to_generate or bundle.score_last_token)
            if not need_forward:
                break

            attention_mask = torch.cat(
                [attention_mask, torch.ones((batch_size, 1), dtype=attention_mask.dtype, device=device)],
                dim=-1,
            )
            out = model(
                input_ids=step_token[:, None],
                attention_mask=attention_mask,
                position_ids=positions_from_mask(attention_mask)[:, -1:],
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
            past = out.past_key_values
            if not keep_trace:
                keepf = keep.float()
                counts += keepf
                if detect:
                    sc = detector.score_step().float()              # [B, P], on GPU
                    if need_mean:                                   # one fused kernel
                        acc_sum.addcmul_(sc, keepf[:, None])
                    if need_last:
                        acc_last = torch.where(keep[:, None], sc, acc_last)
                    if need_first:
                        acc_first = torch.where(keep[:, None] & ~first_set[:, None],
                                                sc, acc_first)
                        first_set |= keep
            else:
                step_scores = (detector.score_step().float().cpu().numpy()  # [B, P]
                               if detect else np.zeros((batch_size, n_probe_cols),
                                                        dtype=np.float32))

                for b in range(batch_size):
                    if bool(keep[b]):
                        scores[b].append(step_scores[b])
                        if pending_stats is not None:
                            stats[b].append(pending_stats[b].float().cpu().numpy())

            if not more_to_generate:
                break

            next_logits = out.logits[:, -1, :].float()
            del out
            next_token, next_logprobs = pick(next_logits, step + 1, sequences)
            pending_stats = (
                stats_for(next_logits, next_logprobs, next_token)
                if collect_logit_stats else None
            )
    finally:
        detector.enable(False)
        del past

    responses = [
        tokenizer.decode(ids, skip_special_tokens=True).strip() for ids in token_ids
    ]
    n_scores = len(bundle.score_names)
    if not keep_trace:
        # One transfer per batch. Token counts survive as zero-width arrays so
        # callers that count tokens from token_scores keep working.
        cnt = counts.clamp(min=1)[:, None]
        pools_t = [getattr(p, "pooling", "mean") for p in bundle.probes for _ in range(p.out_dim)]
        is_last_t = torch.tensor([pl == "last" for pl in pools_t], device=device)
        is_first_t = torch.tensor([pl == "first" for pl in pools_t], device=device)
        bm = acc_sum / cnt
        bm = torch.where(is_last_t[None, :], acc_last, bm)
        bm = torch.where(is_first_t[None, :], acc_first, bm)
        base_means = bm.cpu().numpy().astype(np.float32)
        n_tok = counts.long().cpu().tolist()
        return StreamResult(
            responses=responses,
            token_scores=[np.zeros((n, 0), dtype=np.float32) for n in n_tok],
            token_stats=None,
            score_names=bundle.score_names,
            base_means=base_means,
            final_scores=bundle.apply_meta(base_means) if bundle.meta is not None else None,
            variant_scores=bundle.apply_variants(base_means) or None,
        )
    packed_scores = [
        np.stack(s, axis=0).astype(np.float32) if s
        else np.zeros((0, n_scores), dtype=np.float32)
        for s in scores
    ]
    packed_stats = None
    if collect_logit_stats:
        packed_stats = [
            np.stack(s, axis=0).astype(np.float32) if s
            else np.zeros((0, 3), dtype=np.float32)
            for s in stats
        ]

    # Average over generated tokens, in logit space, then stack. Averaging here
    # rather than in a later pass is what makes the run "real time": the only
    # thing that ever left the GPU is one scalar per detector per token.
    # Reduce each probe's trace the way it was trained: averaged for "mean"
    # probes, the final token for "last" probes.
    pools = np.array([getattr(p, "pooling", "mean") for p in bundle.probes
                      for _ in range(p.out_dim)])
    is_last, is_first = pools == "last", pools == "first"
    def reduce(s):
        if s.shape[0] == 0:
            return np.zeros(n_scores, dtype=np.float32)
        out = s.mean(axis=0)
        if is_last.any():
            out = np.where(is_last, s[-1], out)
        if is_first.any():
            out = np.where(is_first, s[0], out)
        return out
    base_means = np.stack([reduce(s) for s in packed_scores]).astype(np.float32)
    final_scores = bundle.apply_meta(base_means) if bundle.meta is not None else None
    variant_scores = bundle.apply_variants(base_means) or None

    return StreamResult(
        responses=responses,
        token_scores=packed_scores,
        token_stats=packed_stats,
        score_names=bundle.score_names,
        base_means=base_means,
        final_scores=final_scores,
        variant_scores=variant_scores,
    )


# -----------------------------------------------------------------------------
# Aggregation: [T, P] -> fixed-length feature vector
# -----------------------------------------------------------------------------

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def aggregate_token_scores(
    token_scores: np.ndarray,
    names: Sequence[str] | None = None,
    *,
    prefix_k: int = 8,
    quantiles: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9),
) -> dict[str, float]:
    """Summarize a ``[T, P]`` logit trace into a fixed-length feature dict.

    ``mean`` over logits is the direct analogue of the offline mean-pooled score
    (see the module docstring), so ``<name>_mean`` alone already gives you the
    plain detector.  The remaining statistics exist for the stacking model:
    local spikes (``max``), how early the doubt appears (``argmax_frac``,
    ``prefix_mean``), and drift over the answer (``slope``).
    """
    token_scores = np.asarray(token_scores, dtype=np.float32)
    if token_scores.ndim == 1:
        token_scores = token_scores[:, None]
    n_tokens, n_probes = token_scores.shape
    if names is None:
        names = [f"probe{i}" for i in range(n_probes)]
    if len(names) != n_probes:
        raise ValueError(f"names has {len(names)} entries for {n_probes} probes")

    feats: dict[str, float] = {"n_tokens": float(n_tokens)}
    if n_tokens == 0:
        for name in names:
            for suffix in (
                ["mean", "std", "min", "max", "first", "last", "prefix_mean",
                 "slope", "frac_pos", "prob_mean", "prob_max", "argmax_frac"]
                + [f"q{int(q * 100)}" for q in quantiles]
            ):
                feats[f"{name}_{suffix}"] = 0.0
        return feats

    for p, name in enumerate(names):
        v = token_scores[:, p]
        feats[f"{name}_mean"] = float(v.mean())
        feats[f"{name}_std"] = float(v.std())
        feats[f"{name}_min"] = float(v.min())
        feats[f"{name}_max"] = float(v.max())
        feats[f"{name}_first"] = float(v[0])
        feats[f"{name}_last"] = float(v[-1])
        feats[f"{name}_prefix_mean"] = float(v[: max(1, min(prefix_k, n_tokens))].mean())
        for q in quantiles:
            feats[f"{name}_q{int(q * 100)}"] = float(np.quantile(v, q))
        feats[f"{name}_frac_pos"] = float((v > 0).mean())
        probs = _sigmoid(v)
        feats[f"{name}_prob_mean"] = float(probs.mean())
        feats[f"{name}_prob_max"] = float(probs.max())
        feats[f"{name}_argmax_frac"] = float(int(v.argmax()) / max(1, n_tokens - 1))
        if n_tokens >= 2:
            t = np.arange(n_tokens, dtype=np.float32)
            t = (t - t.mean()) / (t.std() + 1e-6)
            feats[f"{name}_slope"] = float((t * (v - v.mean())).mean())
        else:
            feats[f"{name}_slope"] = 0.0
    return feats


def aggregate_token_stats(token_stats: np.ndarray) -> dict[str, float]:
    """Summarize the ``[T, 3]`` logprob/entropy/max_prob trace."""
    token_stats = np.asarray(token_stats, dtype=np.float32)
    names = ("token_logprob", "entropy", "max_prob")
    feats: dict[str, float] = {}
    if token_stats.size == 0:
        for name in names:
            for suffix in ("mean", "min", "max", "std"):
                feats[f"{name}_{suffix}"] = 0.0
        return feats
    for i, name in enumerate(names):
        v = token_stats[:, i]
        feats[f"{name}_mean"] = float(v.mean())
        feats[f"{name}_min"] = float(v.min())
        feats[f"{name}_max"] = float(v.max())
        feats[f"{name}_std"] = float(v.std())
    return feats


def build_stacking_frame(
    records: Iterable[dict[str, Any]],
    score_names: Sequence[str] | None = None,
) -> "Any":
    """Turn ``{sample_id, token_scores, token_stats, detector_label}`` records
    into a pandas DataFrame ready for a stacking model.
    """
    import pandas as pd

    rows = []
    for rec in records:
        row: dict[str, Any] = {"sample_id": rec.get("sample_id")}
        row.update(aggregate_token_scores(rec["token_scores"], score_names))
        if rec.get("token_stats") is not None:
            row.update(aggregate_token_stats(rec["token_stats"]))
        if "detector_label" in rec:
            row["detector_label"] = rec["detector_label"]
        rows.append(row)
    return pd.DataFrame(rows)


__all__ = [
    "find_decoder_layers",
    "ProbeSpec",
    "MetaModel",
    "DetectorBundle",
    "probe_from_sklearn",
    "ActivationTap",
    "StreamingDetector",
    "StreamResult",
    "stream_generate_with_scores",
    "aggregate_token_scores",
    "aggregate_token_stats",
    "build_stacking_frame",
]
