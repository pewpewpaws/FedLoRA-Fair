"""LoRA adapter and non-LoRA layer combining functions for FedLoRA-Fair.

Supports `ab`, `b_only` (FFA-LoRA), `product`-SVD (FLAP-SAM), and `product`-Residual (FedEx-LoRA)
for both plain Python 2D lists and PyTorch tensors (when `torch` is installed).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch") and hasattr(x, "shape") and hasattr(x, "dtype")


def _to_2d_list(mat: Any) -> List[List[float]]:
    if _is_torch_tensor(mat):
        return [[float(v) for v in row] for row in mat.detach().cpu().tolist()]
    return [[float(v) for v in row] for row in mat]


def _zeros_like_2d(rows: int, cols: int) -> List[List[float]]:
    return [[0.0] * cols for _ in range(rows)]


def matmul_2d(left: Any, right: Any) -> Any:
    """Multiply 2D matrices (`(m, k) @ (k, n)`) for torch.Tensor or Python nested lists."""
    if _is_torch_tensor(left) and _is_torch_tensor(right):
        return left @ right
    a = _to_2d_list(left)
    b = _to_2d_list(right)
    m, k = len(a), len(a[0])
    k2, n = len(b), len(b[0])
    if k != k2:
        raise ValueError(f"Incompatible shapes for matmul: ({m}, {k}) @ ({k2}, {n})")
    out = _zeros_like_2d(m, n)
    for i in range(m):
        for p in range(k):
            aip = a[i][p]
            if aip == 0.0:
                continue
            bp = b[p]
            oi = out[i]
            for j in range(n):
                oi[j] += aip * bp[j]
    return out


def weighted_sum_tensors(tensors: Sequence[Any], weights: Sequence[float]) -> Any:
    """Compute sum_k w_k * T_k for torch.Tensor or nested Python lists."""
    if not tensors or len(tensors) != len(weights):
        raise ValueError("tensors and weights must be non-empty and equal length")
    if _is_torch_tensor(tensors[0]):
        acc = tensors[0].detach().clone() * float(weights[0])
        for t, w in zip(tensors[1:], weights[1:]):
            acc = acc + t.detach() * float(w)
        return acc

    # Recursive nested-list weighted sum (works for 1D, 2D, ND lists)
    def _add(a: Any, b: Any, wb: float) -> Any:
        if isinstance(a, (list, tuple)):
            return [_add(x, y, wb) for x, y in zip(a, b)]
        return float(a) + wb * float(b)

    def _scale(a: Any, wa: float) -> Any:
        if isinstance(a, (list, tuple)):
            return [_scale(x, wa) for x in a]
        return wa * float(a)

    acc = _scale(tensors[0], float(weights[0]))
    for t, w in zip(tensors[1:], weights[1:]):
        acc = _add(acc, t, float(w))
    return acc


def max_abs_diff(a: Any, b: Any) -> float:
    """L-infinity norm ||a - b||_inf."""
    if _is_torch_tensor(a) and _is_torch_tensor(b):
        return float((a.detach() - b.detach()).abs().max().item())
    if isinstance(a, (list, tuple)):
        return max((max_abs_diff(x, y) for x, y in zip(a, b)), default=0.0)
    return abs(float(a) - float(b))


def frobenius_norm_diff(a: Any, b: Any) -> float:
    """Frobenius norm ||a - b||_F."""
    if _is_torch_tensor(a) and _is_torch_tensor(b):
        import torch

        return float(torch.linalg.norm((a.detach() - b.detach()).float()).item())

    def _sq_sum(x: Any, y: Any) -> float:
        if isinstance(x, (list, tuple)):
            return sum(_sq_sum(xi, yi) for xi, yi in zip(x, y))
        d = float(x) - float(y)
        return d * d

    return math.sqrt(_sq_sum(a, b))


def _check_weights(weights: Sequence[float], n: int) -> None:
    if len(weights) != n or n == 0:
        raise ValueError("weights must be non-empty and match client count")
    if any(w < -1e-12 for w in weights) or abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError(f"weights must be non-negative and sum to 1 (got sum={sum(weights)})")


def combine_lora_ab(
    a_list: Sequence[Any],
    b_list: Sequence[Any],
    weights: Sequence[float],
    scaling: float = 1.0,
) -> Tuple[Any, Any, Any]:
    """Option `ab`: average A and B independently -> (A_bar, B_bar, scaling * B_bar @ A_bar)."""
    _check_weights(weights, len(a_list))
    if len(b_list) != len(a_list):
        raise ValueError("a_list and b_list must have equal length")
    a_bar = weighted_sum_tensors(a_list, weights)
    b_bar = weighted_sum_tensors(b_list, weights)
    dw_ab = matmul_2d(b_bar, a_bar)
    if scaling != 1.0:
        dw_ab = weighted_sum_tensors([dw_ab], [scaling])
    return a_bar, b_bar, dw_ab


def combine_lora_b_only(
    a_shared: Any,
    b_list: Sequence[Any],
    weights: Sequence[float],
    scaling: float = 1.0,
) -> Tuple[Any, Any, Any]:
    """Option `b_only` (FFA-LoRA): keep shared frozen A^(0), average B -> zero cross-term error."""
    _check_weights(weights, len(b_list))
    b_bar = weighted_sum_tensors(b_list, weights)
    dw = matmul_2d(b_bar, a_shared)
    if scaling != 1.0:
        dw = weighted_sum_tensors([dw], [scaling])
    return a_shared, b_bar, dw


def true_weighted_delta_w(
    a_list: Sequence[Any],
    b_list: Sequence[Any],
    weights: Sequence[float],
    scaling: float = 1.0,
) -> Any:
    """Compute exact weighted sum DeltaW_bar = scaling * sum_k w_k * B_k @ A_k."""
    _check_weights(weights, len(a_list))
    if len(b_list) != len(a_list):
        raise ValueError("a_list and b_list must have equal length")
    products = [matmul_2d(b, a) for a, b in zip(a_list, b_list)]
    scaled_weights = [float(w) * scaling for w in weights]
    return weighted_sum_tensors(products, scaled_weights)


def combine_lora_product_residual(
    w0: Any,
    a_list: Sequence[Any],
    b_list: Sequence[Any],
    weights: Sequence[float],
    scaling: float = 1.0,
) -> Tuple[Any, Any, Any, Any]:
    """Option `product`-Residual (FedEx-LoRA): exact W_0^(t+1) = W_0 + R with A_bar, B_bar."""
    a_bar, b_bar, dw_ab = combine_lora_ab(a_list, b_list, weights, scaling=scaling)
    dw_true = true_weighted_delta_w(a_list, b_list, weights, scaling=scaling)
    if _is_torch_tensor(w0):
        residual = dw_true - dw_ab
        w0_next = w0 + residual
        return w0_next, a_bar, b_bar, residual
    residual = weighted_sum_tensors([dw_true, dw_ab], [1.0, -1.0])
    w0_next = weighted_sum_tensors([w0, residual], [1.0, 1.0])
    return w0_next, a_bar, b_bar, residual


def combine_lora_product_svd(
    a_list: Sequence[Any],
    b_list: Sequence[Any],
    weights: Sequence[float],
    rank: int,
    scaling: float = 1.0,
) -> Tuple[Any, Any, Any]:
    """Option `product`-SVD (FLAP-SAM): reconstruct DeltaW_bar and factorize to rank r via SVD."""
    if rank <= 0:
        raise ValueError("rank must be > 0")
    dw_true = true_weighted_delta_w(a_list, b_list, weights, scaling=scaling)
    if _is_torch_tensor(dw_true):
        import torch

        u, s, vh = torch.linalg.svd(dw_true.float(), full_matrices=False)
        r_eff = min(rank, s.shape[0])
        sqrt_s = torch.sqrt(s[:r_eff])
        b_new = (u[:, :r_eff] * sqrt_s.unsqueeze(0)).to(dw_true.dtype)
        a_new = (sqrt_s.unsqueeze(1) * vh[:r_eff, :]).to(dw_true.dtype)
        if scaling != 1.0:
            b_new = b_new / math.sqrt(scaling)
            a_new = a_new / math.sqrt(scaling)
        dw_approx = scaling * (b_new @ a_new)
        return a_new, b_new, dw_approx
    raise NotImplementedError("product-SVD without torch requires torch.linalg.svd")


def aggregate_non_lora_state(
    client_states: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
) -> Dict[str, Any]:
    """Weighted average of unfrozen non-LoRA layers (identical across ab/b_only/product)."""
    _check_weights(weights, len(client_states))
    keys = list(client_states[0].keys())
    for st in client_states[1:]:
        if list(st.keys()) != keys:
            raise ValueError("All client non-LoRA state dicts must have identical keys")
    return {k: weighted_sum_tensors([st[k] for st in client_states], weights) for k in keys}


def aggregate_adapters(
    aggregation: str,
    client_lora_states: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    scaling: float = 1.0,
    rank: int = 4,
    base_weights: Mapping[str, Any] | None = None,
    client_non_lora_states: Sequence[Mapping[str, Any]] | None = None,
) -> Dict[str, Any]:
    """High-level server aggregation matching `run_log_spec.md` `aggregation` keys (`ab`, `b_only`, `product`).

    Expects LoRA keys ending in `.lora_A.default.weight` / `.lora_B.default.weight` (or `.lora_A` / `.lora_B`).
    """
    _check_weights(weights, len(client_lora_states))
    keys = list(client_lora_states[0].keys())
    for st in client_lora_states[1:]:
        if list(st.keys()) != keys:
            raise ValueError("All client LoRA state dicts must have identical keys")

    a_keys = [k for k in keys if "lora_A" in k]
    out_lora: Dict[str, Any] = {}
    out_base: Dict[str, Any] = {}

    for ak in a_keys:
        bk = ak.replace("lora_A", "lora_B")
        if bk not in client_lora_states[0]:
            raise ValueError(f"Missing matching B key for {ak}")
        a_list = [st[ak] for st in client_lora_states]
        b_list = [st[bk] for st in client_lora_states]

        if aggregation == "ab":
            a_bar, b_bar, _ = combine_lora_ab(a_list, b_list, weights, scaling=scaling)
            out_lora[ak] = a_bar
            out_lora[bk] = b_bar
        elif aggregation == "b_only":
            a_bar, b_bar, _ = combine_lora_b_only(a_list[0], b_list, weights, scaling=scaling)
            out_lora[ak] = a_bar
            out_lora[bk] = b_bar
        elif aggregation == "product":
            if base_weights is not None:
                prefix = ak.split(".lora_A")[0] + ".weight"
                if prefix not in base_weights:
                    raise ValueError(f"Missing base weight {prefix} for product-Residual")
                w0_next, a_bar, b_bar, _ = combine_lora_product_residual(
                    base_weights[prefix], a_list, b_list, weights, scaling=scaling
                )
                out_base[prefix] = w0_next
                out_lora[ak] = a_bar
                out_lora[bk] = b_bar
            else:
                a_bar, b_bar, _ = combine_lora_product_svd(a_list, b_list, weights, rank=rank, scaling=scaling)
                out_lora[ak] = a_bar
                out_lora[bk] = b_bar
        else:
            raise ValueError(f"Unsupported aggregation mode: {aggregation!r}")

    out_non_lora = (
        aggregate_non_lora_state(client_non_lora_states, weights) if client_non_lora_states is not None else {}
    )
    return {"lora": out_lora, "base": out_base, "non_lora": out_non_lora}
