"""First certified step. A direction without a full KKT residual is not a curve."""

from __future__ import annotations

import time

import numpy as np
from scipy import linalg, sparse

from .certificate import certify, screen_tree
from .lp import solve_full_lp
from .spline import design, evaluate, gauss_sites, panels

R0 = 0.05
R_MIN = 1e-4
DEPTH = 0.3
INTEGRAL_GATE = 2.5e-7


def genomic_length(knots: np.ndarray) -> float:
    return float(knots[-4] - knots[3])


def independent_fit_rows(basis: sparse.csr_matrix, target: np.ndarray) -> np.ndarray:
    dense = basis.toarray()
    if dense.shape[0] == 0:
        return np.zeros(0, dtype=int)
    _u, singular, _vt = np.linalg.svd(dense, full_matrices=False)
    if singular.size == 0 or singular[0] == 0.0:
        return np.zeros(0, dtype=int)
    rank = int(np.sum(singular > 1e-9 * singular[0]))
    _q, _r, pivots = linalg.qr(dense.T, mode="economic", pivoting=True)
    rows = np.sort(pivots[:rank].astype(int))
    residual = 0.0
    for column in np.asarray(target, dtype=np.float64).reshape(dense.shape[0], -1).T:
        recovered = np.linalg.lstsq(dense[rows], column[rows], rcond=None)[0]
        residual = max(residual, float(np.max(np.abs(dense @ recovered - column))))
    if residual > 1e-8:
        raise RuntimeError("FIT row reduction does not reproduce the original right-hand side")
    return rows


def penalty(values: np.ndarray) -> np.ndarray:
    return np.maximum(values, 0.0) ** 2 + np.maximum(values - DEPTH, 0.0) ** 2


def integrate(field, knots, coeff, edges, order: int, length: float):
    sites, weights, panel = gauss_sites(edges, order)
    basis = design(knots, sites)
    gamma = basis @ np.asarray(coeff, dtype=np.float64)
    values, grad = field.value_grad(gamma)
    panel_integral = np.bincount(panel, weights * penalty(values), minlength=len(edges) - 1)
    return {"objective": float(panel_integral.sum() / length), "sites": sites, "weights": weights, "panel": panel, "panel_integral": panel_integral, "basis": basis, "u": values, "grad": grad}


def quadrature_gap(field, knots, coeff, edges, length: float) -> dict:
    low = integrate(field, knots, coeff, edges, 4, length)
    high = integrate(field, knots, coeff, edges, 8, length)
    check = integrate(field, knots, coeff, edges, 16, length)
    return {
        "gap_4_8": float(np.sum(np.abs(high["panel_integral"] - low["panel_integral"])) / length),
        "gap_8_16": float(np.sum(np.abs(check["panel_integral"] - high["panel_integral"])) / length),
        "panel_error": np.abs(high["panel_integral"] - low["panel_integral"]) + np.abs(check["panel_integral"] - high["panel_integral"]),
        "state8": high,
    }


def refine_common(field, knots, curves, edges, depth, length, deadline: float, trace=None):
    current = np.asarray(edges, dtype=np.float64)
    current_depth = np.asarray(depth, dtype=int)
    reports = []
    while True:
        if time.perf_counter() > deadline:
            return current, current_depth, reports, "NUCLEAR_INTEGRATION_TIMEOUT"
        reports = [quadrature_gap(field, knots, curve, current, length) for curve in curves]
        if trace:trace({'event':'nuclear_quadrature','panels':len(current)-1,'depth_max':int(current_depth.max(initial=0)), 'gap_4_8':[x['gap_4_8'] for x in reports],'gap_8_16':[x['gap_8_16'] for x in reports], 'worst_panels':[{'left':float(current[j]),'right':float(current[j+1]),'depth':int(current_depth[j]),'error':float(x['panel_error'][j]/length)} for x in reports for j in np.argsort(x['panel_error'])[-3:][::-1]]})
        if time.perf_counter()>=deadline:return current,current_depth,reports,'NUCLEAR_INTEGRATION_TIMEOUT'
        if all(item["gap_4_8"] <= INTEGRAL_GATE and item["gap_8_16"] <= INTEGRAL_GATE for item in reports):
            return current, current_depth, reports, "OK"
        error = reports[0]["panel_error"].copy()
        for item in reports[1:]:
            error = np.maximum(error, item["panel_error"])
        chosen = [int(index) for index in np.argsort(error)[::-1] if error[index] > 0.0 and current_depth[index] < 24][:64]
        if not chosen:
            return current, current_depth, reports, "NUCLEAR_INTEGRATION_DEPTH_EXHAUSTED"
        new_edges = [float(current[0])]
        new_depth = []
        chosen_set = set(chosen)
        for index, (left, right) in enumerate(zip(current[:-1], current[1:])):
            if index in chosen_set:
                new_edges.extend([0.5 * (left + right), float(right)])
                new_depth.extend([int(current_depth[index]) + 1, int(current_depth[index]) + 1])
            else:
                new_edges.append(float(right))
                new_depth.append(int(current_depth[index]))
        current = np.asarray(new_edges, dtype=np.float64)
        current_depth = np.asarray(new_depth, dtype=int)


def _axis_block(basis_rows: sparse.csr_matrix, axis: int) -> sparse.csr_matrix:
    basis_rows = basis_rows.tocsr()
    counts = np.diff(basis_rows.indptr)
    rows = np.repeat(np.arange(basis_rows.shape[0]), counts)
    cols = basis_rows.indices.astype(np.int64) * 3 + axis
    return sparse.csr_matrix((basis_rows.data, (rows, cols)), shape=(basis_rows.shape[0], basis_rows.shape[1] * 3))


def control_major(basis_rows: sparse.csr_matrix) -> sparse.csr_matrix:
    if basis_rows.shape[0] == 0:
        return sparse.csr_matrix((0, basis_rows.shape[1] * 3))
    return sparse.vstack([_axis_block(basis_rows, axis) for axis in range(3)]).tocsr()


def nuclear_rows(basis: sparse.csr_matrix, grad: np.ndarray) -> sparse.csr_matrix:
    basis = basis.tocsr()
    rows, cols, data = [], [], []
    for point in range(basis.shape[0]):
        start, stop = basis.indptr[point], basis.indptr[point + 1]
        for column, weight in zip(basis.indices[start:stop], basis.data[start:stop]):
            for axis in range(3):
                rows.append(point)
                cols.append(int(column) * 3 + axis)
                data.append(float(weight * grad[point, axis]))
    return sparse.csr_matrix((data, (rows, cols)), shape=(basis.shape[0], basis.shape[1] * 3))


def gauss_newton(sample, length: float):
    pieces, residuals = [], []
    for threshold in (0.0, DEPTH):
        active = sample["u"] > threshold
        if not np.any(active):
            continue
        scale = np.sqrt(sample["weights"] / length)
        block = nuclear_rows(sample["basis"][active], sample["grad"][active] * scale[active, None])
        pieces.append(block)
        residuals.append(scale[active] * np.maximum(sample["u"][active] - threshold, 0.0))
    n = sample["basis"].shape[1] * 3
    if not pieces:
        return sparse.eye(n, format="csc") * 1e-8, np.zeros(n), 1e-8
    jacobian = sparse.vstack(pieces).tocsr()
    residual = np.concatenate(residuals)
    gram = (2.0 * (jacobian.T @ jacobian)).tocsc()
    ridge = max(1e-8, 1e-4 * float(np.max(gram.diagonal())))
    return gram + sparse.eye(n, format="csc") * ridge, 2.0 * np.asarray(jacobian.T @ residual).reshape(-1), ridge


def collect_sites(leaves, knots, edges, exchange) -> np.ndarray:
    pieces = [np.asarray(exchange, dtype=np.float64)] if len(exchange) else []
    pieces.append(knots[(knots >= knots[3]) & (knots <= knots[-4])])
    unsafe = [(item["left"], item["right"]) for item in leaves if not item["safe"]]
    if unsafe:
        pieces.append(np.array([value for left, right in unsafe for value in (left, 0.5 * (left + right), right)]))
        gauss, _weights, _panel = gauss_sites(edges, 8)
        keep = np.zeros(len(gauss), dtype=bool)
        for left, right in unsafe:
            keep |= (gauss >= left) & (gauss <= right)
        if np.any(keep):
            pieces.append(gauss[keep])
    return np.unique(np.concatenate(pieces))


def span_ids_for(sites: np.ndarray, spans) -> np.ndarray:
    rights = np.array([span["right"] for span in spans], dtype=np.float64)
    return np.clip(np.searchsorted(rights, sites, side="left"), 0, len(spans) - 1)


def true_gap(field, knots, coeff, history, sites) -> tuple[float, float]:
    if len(sites) == 0:
        return 0.0, float(knots[3])
    basis = design(knots, np.asarray(sites, dtype=np.float64))
    gap = field.value(basis @ coeff) - np.maximum(field.value(basis @ history), 0.0)
    index = int(np.argmax(gap))
    return float(gap[index]), float(sites[index])


def dense_gap(field, knots, coeff, history, count: int = 200001) -> tuple[float, float]:
    sites = np.linspace(float(knots[3]), float(knots[-4]), count)
    return true_gap(field, knots, coeff, history, sites)


