"""Client weighting functions for FedLoRA-Fair.

Aligned with `docs/intern11/day5_weighting_and_combining.md` and `docs/shared/run_log_spec.md`.
Supports `fedavg_lora`, `qffl_lora`, `loss_weighted`, and `ffa_lora`.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple


def validate_losses(losses: Sequence[float], site_ids: Optional[Sequence[str]] = None) -> List[float]:
    """Validate per-site scalar losses (must be finite and >= 0)."""
    if not losses:
        raise ValueError("losses must be non-empty")
    if site_ids is not None and len(site_ids) != len(losses):
        raise ValueError(f"site_ids length ({len(site_ids)}) != losses length ({len(losses)})")

    out: List[float] = []
    for idx, val in enumerate(losses):
        fval = float(val)
        label = site_ids[idx] if site_ids is not None else f"site_{idx}"
        if math.isnan(fval) or math.isinf(fval):
            raise ValueError(f"Invalid loss for {label}: {val!r} (NaN/Inf not allowed)")
        if fval < 0.0:
            raise ValueError(f"Negative loss for {label}: {fval} (must be >= 0)")
        out.append(fval)
    return out


def update_ema_losses(
    current_losses: Sequence[float],
    prev_ema: Optional[Sequence[float]] = None,
    ema_lambda: float = 1.0,
    site_ids: Optional[Sequence[str]] = None,
) -> List[float]:
    """Compute EMA-smoothed validation losses: l_hat_t = (1 - lam)*l_hat_{t-1} + lam*l_t."""
    if not (0.0 < ema_lambda <= 1.0):
        raise ValueError(f"ema_lambda must be in (0, 1], got {ema_lambda}")
    curr = validate_losses(current_losses, site_ids=site_ids)
    if prev_ema is None or ema_lambda == 1.0:
        return list(curr)
    if len(prev_ema) != len(curr):
        raise ValueError(f"prev_ema length ({len(prev_ema)}) != current_losses length ({len(curr)})")
    prev = validate_losses(prev_ema, site_ids=site_ids)
    return [(1.0 - ema_lambda) * p + ema_lambda * c for p, c in zip(prev, curr)]


def apply_water_filling_cap(raw_weights: Sequence[float], w_max: float) -> List[float]:
    """Normalize raw non-negative weights and enforce w_k <= w_max via water-filling."""
    k = len(raw_weights)
    if k == 0:
        raise ValueError("raw_weights must be non-empty")
    if w_max < (1.0 / k) - 1e-12:
        raise ValueError(f"w_max={w_max} is infeasible for K={k} sites (must be >= {1.0 / k:.6f})")
    if any(w < 0.0 or math.isnan(w) or math.isinf(w) for w in raw_weights):
        raise ValueError("raw_weights must be finite and non-negative")

    total = sum(raw_weights)
    if total <= 0.0:
        return [1.0 / k] * k

    locked = [False] * k
    weights = [w / total for w in raw_weights]

    while True:
        over = [i for i in range(k) if not locked[i] and weights[i] > w_max + 1e-12]
        if not over:
            break
        for i in over:
            locked[i] = True
            weights[i] = w_max
        locked_mass = sum(weights[i] for i in range(k) if locked[i])
        rem_mass = max(0.0, 1.0 - locked_mass)
        unlocked = [i for i in range(k) if not locked[i]]
        if not unlocked:
            break
        rem_raw = sum(raw_weights[i] for i in unlocked)
        if rem_raw <= 0.0:
            share = rem_mass / len(unlocked)
            for i in unlocked:
                weights[i] = share
        else:
            for i in unlocked:
                weights[i] = rem_mass * (raw_weights[i] / rem_raw)

    # Final exact normalization guard against floating-point drift
    s = sum(weights)
    if s > 0.0:
        weights = [w / s for w in weights]
    return weights


def compute_fedavg_weights(
    num_sites: int,
    sample_counts: Optional[Sequence[float]] = None,
    scheme: str = "uniform",
) -> List[float]:
    """Compute FedAvg-LoRA weights (`uniform` 1/K or `size` n_k / sum(n_j))."""
    if num_sites <= 0:
        raise ValueError("num_sites must be > 0")
    if scheme == "uniform":
        return [1.0 / num_sites] * num_sites
    if scheme in ("size", "sample_weighted"):
        if sample_counts is None or len(sample_counts) != num_sites:
            raise ValueError("sample_counts matching num_sites is required for size weighting")
        counts = [float(c) for c in sample_counts]
        if any(c < 0.0 or math.isnan(c) or math.isinf(c) for c in counts):
            raise ValueError("sample_counts must be finite and non-negative")
        total = sum(counts)
        if total <= 0.0:
            raise ValueError("sum(sample_counts) must be > 0")
        return [c / total for c in counts]
    raise ValueError(f"Unsupported fedavg scheme: {scheme!r}")


def compute_qffl_power_weights(
    losses: Sequence[float],
    q: float = 2.0,
    eps: float = 1e-6,
    base_weights: Optional[Sequence[float]] = None,
    site_ids: Optional[Sequence[str]] = None,
) -> List[float]:
    """Simplified LoRA-adapted q-FFL weighting: w_k proportional to p_k * max(F_k, eps)^q."""
    if q < 0.0:
        raise ValueError(f"q must be >= 0, got {q}")
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")
    vals = validate_losses(losses, site_ids=site_ids)
    k = len(vals)
    p = list(base_weights) if base_weights is not None else [1.0 / k] * k
    if len(p) != k or any(pi < 0.0 for pi in p) or sum(p) <= 0.0:
        raise ValueError("base_weights must be non-negative with positive sum matching losses")

    if all(v < eps for v in vals):
        warnings.warn("All q-FFL losses < eps; falling back to base_weights.", RuntimeWarning, stacklevel=2)
        s = sum(p)
        return [pi / s for pi in p]

    raw = [pi * (max(v, eps) ** q) for pi, v in zip(p, vals)]
    total = sum(raw)
    return [r / total for r in raw]


def qfedavg_step(
    losses: Sequence[float],
    deltas: Sequence[Sequence[float]],
    q: float = 2.0,
    lipschitz: float = 1.0,
    eps: float = 1e-10,
    site_ids: Optional[Sequence[str]] = None,
) -> List[float]:
    """Exact q-FedAvg vector update (Li et al., ICLR 2020) on flattened parameter vectors.

    Given local updates `theta^(t) - theta_k^(t+1)` in `deltas`, computes:
        Delta_k = L * delta_k
        g_k = F_k^q * Delta_k
        h_k = q * F_k^(q - 1) * ||Delta_k||_2^2 + L * F_k^q
        step = sum(g_k) / sum(h_k)
    """
    if q < 0.0:
        raise ValueError(f"q must be >= 0, got {q}")
    if lipschitz <= 0.0:
        raise ValueError(f"lipschitz must be > 0, got {lipschitz}")
    vals = validate_losses(losses, site_ids=site_ids)
    if len(deltas) != len(vals):
        raise ValueError("deltas length must match losses length")
    dim = len(deltas[0])
    if dim == 0 or any(len(d) != dim for d in deltas):
        raise ValueError("all delta vectors must have identical non-zero length")

    g_sum = [0.0] * dim
    h_sum = 0.0
    for fk, d_vec in zip(vals, deltas):
        f_eff = max(fk, eps)
        scaled = [lipschitz * float(x) for x in d_vec]
        norm_sq = sum(x * x for x in scaled)
        fk_q = f_eff ** q
        fk_qm1 = (f_eff ** (q - 1.0)) if q > 0.0 else 0.0
        for j in range(dim):
            g_sum[j] += fk_q * scaled[j]
        h_sum += q * fk_qm1 * norm_sq + lipschitz * fk_q

    if h_sum <= 0.0:
        raise ValueError("q-FedAvg denominator h_sum <= 0")
    return [g / h_sum for g in g_sum]


def compute_loss_weighted(
    losses: Sequence[float],
    scheme: str = "power",
    gamma: float = 1.0,
    beta: float = 1.0,
    eps: float = 1e-6,
    w_max: float = 0.5,
    ema_lambda: float = 1.0,
    prev_ema: Optional[Sequence[float]] = None,
    site_ids: Optional[Sequence[str]] = None,
) -> Tuple[List[float], List[float]]:
    """Compute validation-loss-weighted aggregation weights and updated EMA losses.

    Supports `scheme="power"` (default) and `scheme="softmax"` (log-sum-exp shifted).
    Returns `(weights, updated_ema_losses)`.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")
    if gamma < 0.0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")
    if beta < 0.0:
        raise ValueError(f"beta must be >= 0, got {beta}")

    smoothed = update_ema_losses(losses, prev_ema=prev_ema, ema_lambda=ema_lambda, site_ids=site_ids)
    k = len(smoothed)

    if all(v < eps for v in smoothed):
        warnings.warn(
            "All validation losses are 0 (< eps); falling back to uniform weights 1/K.",
            RuntimeWarning,
            stacklevel=2,
        )
        return [1.0 / k] * k, smoothed

    if scheme == "power":
        raw = [max(v, eps) ** gamma for v in smoothed]
    elif scheme == "softmax":
        scaled = [beta * v for v in smoothed]
        m = max(scaled)
        raw = [math.exp(x - m) for x in scaled]
    else:
        raise ValueError(f"Unsupported loss_weighted scheme: {scheme!r}")

    weights = apply_water_filling_cap(raw, w_max=w_max)
    return weights, smoothed


def compute_client_weights(
    method: str,
    num_sites: int,
    losses: Optional[Sequence[float]] = None,
    sample_counts: Optional[Sequence[float]] = None,
    weighting_params: Optional[Dict[str, Any]] = None,
    prev_ema: Optional[Sequence[float]] = None,
    site_ids: Optional[Sequence[str]] = None,
) -> Tuple[List[float], Optional[List[float]]]:
    """Unified dispatcher matching `run_log_spec.md` `method` keys."""
    params = dict(weighting_params or {})

    if method == "fedavg_lora":
        scheme = str(params.get("scheme", "uniform"))
        return compute_fedavg_weights(num_sites=num_sites, sample_counts=sample_counts, scheme=scheme), prev_ema

    if method == "ffa_lora":
        return compute_fedavg_weights(num_sites=num_sites, sample_counts=sample_counts, scheme="uniform"), prev_ema

    if method == "qffl_lora":
        if losses is None:
            raise ValueError("losses are required for qffl_lora")
        q = float(params.get("q", 2.0))
        eps = float(params.get("eps", 1e-6))
        base_scheme = str(params.get("base_scheme", "uniform"))
        base = compute_fedavg_weights(num_sites=num_sites, sample_counts=sample_counts, scheme=base_scheme)
        return compute_qffl_power_weights(losses=losses, q=q, eps=eps, base_weights=base, site_ids=site_ids), prev_ema

    if method == "loss_weighted":
        if losses is None:
            raise ValueError("losses are required for loss_weighted")
        return compute_loss_weighted(
            losses=losses,
            scheme=str(params.get("scheme", "power")),
            gamma=float(params.get("gamma", 1.0)),
            beta=float(params.get("beta", 1.0)),
            eps=float(params.get("eps", 1e-6)),
            w_max=float(params.get("w_max", 0.5)),
            ema_lambda=float(params.get("ema_lambda", 1.0)),
            prev_ema=prev_ema,
            site_ids=site_ids,
        )

    raise ValueError(f"Unsupported federation weighting method: {method!r}")
