"""Certified local supports and the H1 lifting Gram."""

from __future__ import annotations

import numpy as np
import torch

from model.bspline import control_count, eval_derivative


def support_intervals(knots: np.ndarray, complement: np.ndarray, tol: float = 1e-8) -> list[tuple[float, float]]:
    if complement.size == 0:
        return []
    rows = np.flatnonzero(np.max(np.abs(complement), axis=1) > tol)
    if rows.size == 0:
        return []
    intervals = sorted((float(knots[index]), float(knots[index + 4])) for index in rows)
    merged = [list(intervals[0])]
    for left, right in intervals[1:]:
        if left <= merged[-1][1] + 1.0:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    return [tuple(item) for item in merged]


def derivative_gram(knots) -> np.ndarray:
    knot_t = knots if torch.is_tensor(knots) else torch.tensor(np.asarray(knots), dtype=torch.float64)
    values = np.unique(np.asarray(knot_t.detach().cpu().numpy() if torch.is_tensor(knot_t) else knot_t, dtype=np.float64))
    nodes, weights = np.polynomial.legendre.leggauss(4)
    sites, wts = [], []
    for left, right in zip(values[:-1], values[1:]):
        if right <= left:
            continue
        half = 0.5 * (right - left)
        sites.append(0.5 * (left + right) + half * nodes)
        wts.append(half * weights)
    count = control_count(knot_t)
    deriv = eval_derivative(
        knot_t, torch.eye(count, dtype=torch.float64), torch.tensor(np.concatenate(sites), dtype=torch.float64),
    ).detach().cpu().numpy()
    wt = np.concatenate(wts)
    gram = (deriv * wt[:, None]).T @ deriv
    return 0.5 * (gram + gram.T)


def minimum_correction(hessian: np.ndarray, operator: np.ndarray, residual: np.ndarray) -> tuple[np.ndarray, float]:
    n = hessian.shape[0]
    m = operator.shape[0]
    kkt = np.zeros((n + m, n + m))
    kkt[:n, :n] = 0.5 * (hessian + hessian.T)
    kkt[:n, n:] = operator.T
    kkt[n:, :n] = operator
    xi = np.zeros((n, residual.shape[1]))
    for axis in range(residual.shape[1]):
        rhs = np.zeros(n + m)
        rhs[n:] = residual[:, axis]
        sol = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
        xi[:, axis] = sol[:n]
    gap = operator @ xi - residual
    return xi, float(np.max(np.abs(gap))) if gap.size else 0.0


def endpoints_identically_zero(knots, complement, left: float, right: float, tol: float = 1e-8) -> bool:
    from model.bspline import eval_bspline
    knot_t = torch.tensor(np.asarray(knots), dtype=torch.float64)
    basis = eval_bspline(
        knot_t, torch.tensor(np.asarray(complement), dtype=torch.float64),
        torch.tensor([left, right], dtype=torch.float64),
    ).detach().cpu().numpy()
    return bool(np.max(np.abs(basis)) <= tol)
