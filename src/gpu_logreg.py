#!/usr/bin/env python3
"""Batched L2 logistic regression in torch, for fitting many probes at once.

Why this exists
---------------
Fitting one probe per internal representation means ~128 independent logistic
regressions (32 layers x 4 sites) on 4096-dim features. Looping
``sklearn.LogisticRegression`` over them is slow for a reason that has nothing
to do with the arithmetic: each fit is a separate single-threaded-ish L-BFGS
that re-walks the same data, and the 128 problems never share a kernel.

The probes attached to one site all read the *same* ``[N, L, D]`` tensor, one
slice each, and their objectives are completely separable. So the whole site can
be one batched optimization: a single ``einsum`` evaluates every layer's logits,
and L-BFGS runs on a ``[P, D+1]`` parameter block with per-probe step sizes and
per-probe convergence. Moving that to CUDA is then just a device flag.

Objective (matches sklearn exactly)
-----------------------------------
    L(w, b) = sum_i sw_i * log(1 + exp(-z_i * (x_i . w + b)))  +  (1/(2C)) ||w||^2

with ``z_i in {-1, +1}``, the intercept unpenalised, and ``sw_i`` the
``class_weight="balanced"`` weights ``n / (2 * n_class)``. Same convention as
``sklearn.linear_model.LogisticRegression(solver="lbfgs")``, so coefficients are
interchangeable with the sklearn path.

Numerical note
--------------
Features may be stored in float16 (that is how the offline pickles were
written), but all accumulation happens in float32. Sample-chunked evaluation
keeps peak memory at ``chunk * P * D`` floats instead of ``N * P * D``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch


@dataclass
class BatchLogregResult:
    """Fitted parameters for ``P`` probes sharing one feature tensor."""

    weight: np.ndarray   # [P, D]
    bias: np.ndarray     # [P]
    mean: np.ndarray | None    # [P, D] standardisation, None if disabled
    scale: np.ndarray | None   # [P, D]
    loss: np.ndarray     # [P] final objective value
    grad_norm: np.ndarray  # [P] final max|grad|
    n_iter: int
    converged: np.ndarray  # [P] bool

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """``X`` is probe-major ``[P, N, D]`` raw features -> ``[P, N]`` logits."""
        X = np.asarray(X, dtype=np.float32)
        if self.mean is not None:
            X = (X - self.mean[:, None, :]) / self.scale[:, None, :]
        return np.einsum("pnd,pd->pn", X, self.weight) + self.bias[:, None]


# -----------------------------------------------------------------------------
# Standardisation
# -----------------------------------------------------------------------------

def _auto_chunk(n_probes: int, dim: int, itemsize: int, budget_bytes: int = 256 << 20) -> int:
    """Largest sample chunk whose temporary cast stays inside a memory budget.

    Without this a "chunk" larger than N silently means "convert the whole
    dataset at once", which is how a 3000 x 32 x 2048 fit turns into a
    multi-gigabyte float64 allocation.
    """
    per_sample = max(1, n_probes * dim * itemsize)
    return max(1, min(1 << 20, budget_bytes // per_sample))


def _standardize_stats(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-(probe, feature) mean and std over samples, matching ``StandardScaler``.

    ``X`` is probe-major ``[P, N, D]``; the reduction is over dim 1 and
    accumulates in float64 because a naive float32 sum of squares over
    thousands of samples loses several digits.
    """
    n_probes, n, dim = X.shape
    chunk = _auto_chunk(n_probes, dim, 8)
    total = torch.zeros((n_probes, dim), dtype=torch.float64, device=X.device)
    total_sq = torch.zeros_like(total)
    for s in range(0, n, chunk):
        block = X[:, s : s + chunk].to(torch.float64)
        total += block.sum(dim=1)
        total_sq += (block * block).sum(dim=1)
        del block
    mean = total / n
    var = torch.clamp(total_sq / n - mean * mean, min=0.0)
    scale = torch.sqrt(var)
    # sklearn replaces zero variance with 1 so constant features pass through.
    scale = torch.where(scale < 1e-12, torch.ones_like(scale), scale)
    return mean.float(), scale.float()


def _apply_standardization(
    X: torch.Tensor,
    mean: torch.Tensor,
    scale: torch.Tensor,
    work_dtype: torch.dtype,
    inplace: bool,
) -> torch.Tensor:
    """Materialise the standardised tensor once, chunked to bound peak memory.

    Doing this up front matters more than it looks: the line search calls the
    objective repeatedly, and normalising inside the objective would re-touch
    the whole dataset on every call. ``inplace=True`` avoids holding two copies
    of a multi-gigabyte tensor, at the cost of modifying the caller's data.
    """
    n_probes, n, dim = X.shape
    chunk = _auto_chunk(n_probes, dim, 4)
    if inplace and X.dtype == work_dtype:
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            X[:, s:e] = (X[:, s:e] - mean[:, None, :]) / scale[:, None, :]
        return X
    out = torch.empty(X.shape, dtype=work_dtype, device=X.device)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        out[:, s:e] = ((X[:, s:e].float() - mean[:, None, :]) / scale[:, None, :]).to(work_dtype)
    return out


# -----------------------------------------------------------------------------
# Objective
# -----------------------------------------------------------------------------

def _make_objective(
    X: torch.Tensor,              # [P, N, D], already standardised, work dtype
    y: torch.Tensor,              # [N] in {0, 1}
    sample_weight: torch.Tensor,  # [N]
    alpha: float,
) -> Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Return ``theta [P, D+1] -> (loss [P], grad [P, D+1])``.

    Both passes are single ``bmm`` calls on a probe-major tensor, so they hit
    BLAS/cuBLAS batched GEMM directly. The last parameter column is the
    intercept and stays out of the penalty.
    """
    n_probes, n, dim = X.shape
    z = (y.float() * 2.0 - 1.0)[None, :]      # [1, N] in {-1, +1}
    sw = sample_weight[None, :]               # [1, N]

    def objective(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = theta[:, :dim]                    # [P, D]
        b = theta[:, dim]                     # [P]

        # Both GEMMs read X in its native contiguous layout. Feeding bmm a
        # transposed view instead would make torch materialise a full [P, D, N]
        # copy on every single objective evaluation, which dominated everything
        # else in the loop.
        margin = torch.bmm(X, w.unsqueeze(-1).to(X.dtype)).squeeze(-1).float()  # [P, N]
        margin = margin + b[:, None]
        zm = z * margin
        loss = (sw * torch.nn.functional.softplus(-zm)).sum(dim=1)
        # d/dmargin of softplus(-z*margin) is -z * sigmoid(-z*margin)
        coef = -sw * z * torch.sigmoid(-zm)                                     # [P, N]
        grad_w = torch.bmm(coef.unsqueeze(1).to(X.dtype), X).squeeze(1).float()  # [P, D]
        grad_b = coef.sum(dim=1)

        loss = loss + 0.5 * alpha * (w * w).sum(dim=1)
        grad_w = grad_w + alpha * w
        return loss, torch.cat([grad_w, grad_b[:, None]], dim=1)

    return objective


# -----------------------------------------------------------------------------
# Batched L-BFGS
# -----------------------------------------------------------------------------

def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-probe inner product: ``[P, K] x [P, K] -> [P]``."""
    return (a * b).sum(dim=1)


def fit_logistic_batch(
    X: torch.Tensor,
    y: np.ndarray | torch.Tensor,
    *,
    C: float = 1.0,
    class_weight: str | None = "balanced",
    standardize: bool = True,
    max_iter: int = 500,
    tol: float = 1e-4,
    history: int = 10,
    work_dtype: torch.dtype = torch.float32,
    inplace: bool = False,
    verbose: bool = False,
) -> BatchLogregResult:
    """Fit ``P`` independent logistic regressions sharing one feature tensor.

    ``X`` is **probe-major** ``[P, N, D]``: probe ``p`` is trained on ``X[p]``.
    That layout is what makes both passes plain batched GEMMs; a sample-major
    ``[N, P, D]`` array should be transposed once by the caller
    (``np.ascontiguousarray(a.transpose(1, 0, 2))``) rather than per iteration.

    Every probe gets its own step size, its own L-BFGS history and its own
    stopping test, so an easy layer converging in 40 iterations does not keep
    paying for a hard one that needs 300 — it simply drops out of the active set.

    ``tol`` is the max-abs-gradient threshold, the same criterion (and the same
    default) sklearn's lbfgs uses.
    """
    if X.ndim != 3:
        raise ValueError(f"X must be probe-major [P, N, D], got {tuple(X.shape)}")
    n_probes, n, dim = X.shape
    device = X.device

    y_t = torch.as_tensor(np.asarray(y).reshape(-1), device=device)
    if y_t.shape[0] != n:
        raise ValueError(
            f"y has {y_t.shape[0]} entries for {n} samples "
            "(is X probe-major [P, N, D]?)"
        )
    y_t = y_t.float()

    if class_weight == "balanced":
        counts = torch.stack([(y_t == 0).sum(), (y_t == 1).sum()]).float()
        if bool((counts == 0).any()):
            raise ValueError("class_weight='balanced' needs both classes present")
        per_class = n / (2.0 * counts)
        sw = torch.where(y_t > 0.5, per_class[1], per_class[0])
    elif class_weight is None:
        sw = torch.ones(n, device=device)
    else:
        raise ValueError(f"Unsupported class_weight {class_weight!r}")

    mean = scale = None
    if standardize:
        mean, scale = _standardize_stats(X)
        Xw = _apply_standardization(X, mean, scale, work_dtype, inplace)
    else:
        Xw = X.to(work_dtype)

    alpha = 1.0 / C
    objective = _make_objective(Xw, y_t, sw, alpha)

    theta = torch.zeros((n_probes, dim + 1), dtype=torch.float32, device=device)
    loss, grad = objective(theta)
    active = grad.abs().amax(dim=1) > tol

    stall_count = torch.zeros(n_probes, dtype=torch.long, device=device)
    s_hist: list[torch.Tensor] = []
    y_hist: list[torch.Tensor] = []
    rho_hist: list[torch.Tensor] = []

    it = 0
    for it in range(1, max_iter + 1):
        if not bool(active.any()):
            break

        # --- two-loop recursion, batched over probes ------------------------
        q = grad.clone()
        alphas: list[torch.Tensor] = []
        for s_k, y_k, rho_k in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a = rho_k * _dot(s_k, q)
            q = q - a[:, None] * y_k
            alphas.append(a)
        if s_hist:
            sy = _dot(s_hist[-1], y_hist[-1])
            yy = _dot(y_hist[-1], y_hist[-1])
            gamma = torch.where(yy > 1e-12, sy / yy.clamp_min(1e-12), torch.ones_like(yy))
            q = q * gamma.clamp(min=1e-8, max=1e8)[:, None]
        for a, s_k, y_k, rho_k in zip(
            reversed(alphas), s_hist, y_hist, rho_hist
        ):
            beta = rho_k * _dot(y_k, q)
            q = q + s_k * (a - beta)[:, None]
        direction = -q

        # A curvature failure can flip the direction uphill; fall back to
        # steepest descent for those probes rather than losing them.
        gd = _dot(grad, direction)
        bad = gd >= 0
        if bool(bad.any()):
            direction = torch.where(bad[:, None], -grad, direction)
            gd = _dot(grad, direction)
        direction = torch.where(active[:, None], direction, torch.zeros_like(direction))

        # --- per-probe weak-Wolfe line search -------------------------------
        # Armijo alone does not guarantee positive curvature (s.y > 0), and a
        # skipped curvature pair silently degrades L-BFGS to steepest descent —
        # which is exactly how a single layer ends up dragging the whole batch
        # through hundreds of iterations. The Wolfe condition costs nothing
        # extra here because the objective already returns the gradient.
        lo = torch.zeros(n_probes, device=device)
        hi = torch.full((n_probes,), float("inf"), device=device)
        step = torch.ones(n_probes, device=device)
        if it == 1:
            step = torch.clamp(1.0 / grad.abs().sum(dim=1).clamp_min(1e-12), max=1.0)
        step = torch.where(active, step, torch.zeros_like(step))

        accepted = ~active
        new_theta = theta.clone()
        new_loss = loss.clone()
        new_grad = grad.clone()

        for _ls in range(25):
            trial = theta + step[:, None] * direction
            trial_loss, trial_grad = objective(trial)
            armijo = trial_loss <= loss + 1e-4 * step * gd
            curvature = _dot(trial_grad, direction) >= 0.9 * gd
            ok = armijo & curvature & ~accepted
            if bool(ok.any()):
                new_theta = torch.where(ok[:, None], trial, new_theta)
                new_loss = torch.where(ok, trial_loss, new_loss)
                new_grad = torch.where(ok[:, None], trial_grad, new_grad)
                accepted = accepted | ok
            if bool(accepted.all()):
                break
            # Step too long -> shrink the bracket; too short -> extend it.
            too_long = ~armijo & ~accepted
            too_short = armijo & ~curvature & ~accepted
            hi = torch.where(too_long, step, hi)
            lo = torch.where(too_short, step, lo)
            bisect = torch.where(
                torch.isinf(hi), step * 2.0, 0.5 * (lo + torch.nan_to_num(hi, posinf=0.0))
            )
            step = torch.where(accepted, step, bisect)

        # A failed line search usually means float32 has run out of resolution
        # near the optimum. Give the probe one retry from a clean history
        # (i.e. a steepest-descent step) before writing it off.
        stalled = ~accepted
        stall_count = torch.where(stalled, stall_count + 1, torch.zeros_like(stall_count))
        give_up = stalled & (stall_count >= 2)
        if bool(give_up.any()):
            active = active & ~give_up
        retry = stalled & ~give_up
        if bool(retry.any()):
            for h in range(len(s_hist)):
                s_hist[h] = torch.where(retry[:, None], torch.zeros_like(s_hist[h]), s_hist[h])
                y_hist[h] = torch.where(retry[:, None], torch.zeros_like(y_hist[h]), y_hist[h])
                rho_hist[h] = torch.where(retry, torch.zeros_like(rho_hist[h]), rho_hist[h])

        s_k = new_theta - theta
        y_k = new_grad - grad

        sy = _dot(s_k, y_k)
        # Skip the curvature pair for probes that did not move usefully.
        rho = torch.where(sy > 1e-10, 1.0 / sy.clamp_min(1e-10), torch.zeros_like(sy))
        s_hist.append(s_k)
        y_hist.append(y_k)
        rho_hist.append(rho)
        if len(s_hist) > history:
            s_hist.pop(0)
            y_hist.pop(0)
            rho_hist.pop(0)

        theta, loss, grad = new_theta, new_loss, new_grad
        gnorm = grad.abs().amax(dim=1)
        active = active & (gnorm > tol)

        if verbose and (it % 25 == 0 or not bool(active.any())):
            print(
                f"    iter {it:>4}: active {int(active.sum()):>3}/{n_probes} "
                f"| max grad {float(gnorm.max()):.3e} | mean loss {float(loss.mean()):.5f}"
            )

    gnorm = grad.abs().amax(dim=1)
    to_np = lambda t: t.detach().cpu().numpy()
    return BatchLogregResult(
        weight=to_np(theta[:, :dim]),
        bias=to_np(theta[:, dim]),
        mean=None if mean is None else to_np(mean),
        scale=None if scale is None else to_np(scale),
        loss=to_np(loss),
        grad_norm=to_np(gnorm),
        n_iter=it,
        converged=to_np(gnorm <= tol),
    )


def pick_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def estimate_memory_gb(
    n: int, n_probes: int, dim: int, itemsize: int = 4, inplace: bool = False
) -> float:
    """Rough peak device memory for a batched fit, in GiB."""
    data = n * n_probes * dim * itemsize            # the caller's tensor
    working = 0 if inplace else n * n_probes * dim * 4   # standardised copy
    scratch = 256 << 20                             # chunked casts
    params = n_probes * (dim + 1) * 4 * 30          # theta, grad, L-BFGS history
    return (data + working + scratch + params) / 1024 ** 3


__all__ = [
    "BatchLogregResult",
    "fit_logistic_batch",
    "pick_device",
    "estimate_memory_gb",
]


# -----------------------------------------------------------------------------
# Self-benchmark
# -----------------------------------------------------------------------------

def _benchmark(n: int, n_probes: int, dim: int, device: str, dtype: str,
               with_sklearn: bool) -> None:
    """Measure this fit on the hardware that will actually run it.

    Worth doing rather than trusting a number from someone else's machine: the
    inner loop is a batched matrix-*vector* product, so it is bound by memory
    bandwidth, not FLOPs. That makes the CPU-vs-GPU gap track the HBM-vs-DRAM
    bandwidth ratio, and it makes a CPU measurement a poor predictor either way
    — a single probe's data often fits in cache, while the batched tensor never
    does.
    """
    import time

    dev = pick_device(device)
    work_dtype = {"float16": torch.float16, "float32": torch.float32,
                  "float64": torch.float64}[dtype]
    rng = np.random.default_rng(0)
    y = (np.arange(n) % 2).astype(np.int64)
    X = rng.normal(size=(n_probes, n, dim)).astype(np.float32)
    for p in range(n_probes):
        X[p] += 0.2 * np.outer(2 * y - 1, rng.normal(size=dim)).astype(np.float32)

    bytes_per_pass = n_probes * n * dim * work_dtype.itemsize
    print(f"device={dev} dtype={dtype} N={n} P={n_probes} D={dim}")
    print(f"feature tensor: {bytes_per_pass / 1024**3:.2f} GiB  "
          f"| est. peak {estimate_memory_gb(n, n_probes, dim, work_dtype.itemsize, True):.2f} GiB")

    Xt = torch.as_tensor(X).to(dev).to(work_dtype)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = fit_logistic_batch(Xt, y, C=1.0, max_iter=500, tol=1e-4,
                             work_dtype=work_dtype, inplace=True)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    # Two passes over the data per objective call, and roughly two calls per
    # iteration once the line search settles on unit steps.
    passes = res.n_iter * 4
    print(f"batched fit : {elapsed:7.2f} s for {n_probes} probes "
          f"({res.n_iter} iters, {int(res.converged.sum())}/{n_probes} converged)")
    print(f"              {elapsed / n_probes * 1000:7.1f} ms per probe | "
          f"effective {passes * bytes_per_pass / elapsed / 1e9:.1f} GB/s")

    if with_sklearn:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        t0 = time.perf_counter()
        for p in range(n_probes):
            sc = StandardScaler().fit(X[p])
            LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(
                sc.transform(X[p]), y
            )
        sk = time.perf_counter() - t0
        print(f"sklearn loop: {sk:7.2f} s  -> batched is {sk / elapsed:.2f}x")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Benchmark the batched logistic fit")
    ap.add_argument("-n", "--samples", type=int, default=3000)
    ap.add_argument("-p", "--probes", type=int, default=32,
                    help="Probes fitted together, i.e. layers per site")
    ap.add_argument("-d", "--dim", type=int, default=4096)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float32",
                    choices=["float16", "float32", "float64"])
    ap.add_argument("--sklearn", action="store_true", help="Also time the sklearn loop")
    a = ap.parse_args()
    _benchmark(a.samples, a.probes, a.dim, a.device, a.dtype, a.sklearn)
