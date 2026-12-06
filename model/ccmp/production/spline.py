"""Sparse cubic B-splines and local Bezier extraction on production knots."""

from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline

from model.bspline import eval_bspline
from model.genome import HG38_CHROMOSOME_LENGTHS
from model.hierarchical_spline import build_hierarchy

DEGREE = 3
PANEL_BP = 250_000.0


def _hierarchy_knots(chromosome: str) -> np.ndarray:
    hierarchy = build_hierarchy(chromosome, int(HG38_CHROMOSOME_LENGTHS[chromosome]))
    return np.asarray(hierarchy.fine_knots.detach().cpu().numpy(), dtype=np.float64)


@lru_cache(maxsize=4)
def production_knots(chromosome: str) -> np.ndarray:
    knots = _hierarchy_knots(chromosome)
    count = int(knots.size - DEGREE - 1)
    expected = {"chr1": 499, "chr2": 487}.get(chromosome)
    if expected is not None and count != expected:
        raise RuntimeError(f"{chromosome} control count {count} != production expectation {expected}")
    return knots


def knot_hash(knots: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(knots).tobytes()).hexdigest()


def design(knots: np.ndarray, sites: np.ndarray) -> sparse.csr_matrix:
    sites = np.asarray(sites, dtype=np.float64).reshape(-1)
    matrix = BSpline.design_matrix(sites, knots, DEGREE, extrapolate=False).tocsr()
    matrix.eliminate_zeros()
    if matrix.nnz and int(np.max(np.diff(matrix.indptr))) > DEGREE + 1:
        raise RuntimeError("basis row has more than 4 nonzeros")
    return matrix


def evaluate(knots: np.ndarray, coeff: np.ndarray, sites: np.ndarray) -> np.ndarray:
    matrix = design(knots, sites)
    return matrix @ np.asarray(coeff, dtype=np.float64)


def bernstein(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    one = 1.0 - t
    return np.column_stack([one ** 3, 3.0 * one ** 2 * t, 3.0 * one * t ** 2, t ** 3])


def span_table(knots: np.ndarray) -> list[dict]:
    table = []
    for index in range(DEGREE, len(knots) - DEGREE - 1):
        left = float(knots[index])
        right = float(knots[index + 1])
        if right <= left:
            continue
        width = right - left
        # Stay inside the open span so the samples belong to this polynomial.
        eps = min(1e-8 * width, 1e-4)
        fractions = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0 - eps / width])
        sites = left + fractions * width
        columns = np.arange(index - DEGREE, index + 1)
        basis = design(knots, sites)[:, columns].toarray()
        transform = np.linalg.solve(bernstein(fractions), basis)
        table.append({
            "left": left,
            "right": right,
            "columns": columns,
            "transform": transform,
            "fractions": fractions,
        })
    if not table:
        raise RuntimeError("spline has no positive span")
    return table


def bezier_controls(coeff: np.ndarray, span: dict) -> np.ndarray:
    local = np.asarray(coeff, dtype=np.float64)[span["columns"]]
    return span["transform"] @ local


def bezier_at(controls: np.ndarray, fraction: np.ndarray) -> np.ndarray:
    return bernstein(np.asarray(fraction, dtype=np.float64)) @ controls


def panels(knots: np.ndarray, extra: np.ndarray | None = None, limit: float = PANEL_BP) -> np.ndarray:
    breaks = [float(knots[DEGREE]), float(knots[-DEGREE - 1])]
    breaks.extend(float(item) for item in np.unique(knots))
    if extra is not None and len(extra):
        domain = (breaks[0], breaks[1])
        values = np.asarray(extra, dtype=np.float64)
        values = values[(values > domain[0]) & (values < domain[1])]
        breaks.extend(float(item) for item in values)
    edges = np.unique(np.asarray(breaks, dtype=np.float64))
    pieces = [edges[0]]
    for left, right in zip(edges[:-1], edges[1:]):
        count = int(np.ceil((right - left) / limit - 1e-12))
        count = max(count, 1)
        pieces.extend(left + (right - left) * np.arange(1, count + 1) / count)
    return np.unique(np.asarray(pieces, dtype=np.float64))


def gauss_sites(edges: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    sites, wts, panel_id = [], [], []
    for index, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        half = 0.5 * (right - left)
        if half <= 0.0:
            continue
        sites.append(0.5 * (left + right) + half * nodes)
        wts.append(half * weights)
        panel_id.append(np.full(order, index, dtype=np.int32))
    return np.concatenate(sites), np.concatenate(wts), np.concatenate(panel_id)


def production_parity(knots: np.ndarray, coeff: np.ndarray, sites: np.ndarray) -> float:
    import torch
    reference = eval_bspline(
        torch.tensor(knots, dtype=torch.float64),
        torch.tensor(np.asarray(coeff, dtype=np.float64), dtype=torch.float64),
        torch.tensor(np.asarray(sites, dtype=np.float64), dtype=torch.float64),
    ).numpy()
    return float(np.max(np.abs(reference - evaluate(knots, coeff, sites))))
