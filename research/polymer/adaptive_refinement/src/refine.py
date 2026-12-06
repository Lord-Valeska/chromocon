"""Adaptive local knot refinement for hard-FIT spline distortion.

Research code. The production hierarchy, polymer prior, QC and held-out
coordinates are not touched. Coarse and local controls are optimized together.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import null_space
from scipy.optimize import linprog, minimize
from scipy.sparse import csc_matrix

ROOT = Path("/data/projects/VirtualGenome/chromocon")
sys.path[:0] = [str(ROOT)]

from model.bspline import (  # noqa: E402
    control_count,
    eval_bspline,
    eval_derivative,
    eval_second_derivative,
    insert_knots,
)
from model.genome import HG38_CHROMOSOME_LENGTHS  # noqa: E402
from model.hierarchical_spline import build_hierarchy  # noqa: E402
from model.round3.r3p1_spline import prolongation_matrix  # noqa: E402

FIT = ROOT / "reports/task1/r5i_new_homolog_filter_step0/data/fit_xyz.parquet"
LABELS = ROOT / "data/PGP1_Fibroblast/idr0101/official_clean_qc_homolog_labels.parquet"
OUT = ROOT / "research/polymer/adaptive_refinement/evidence"

# Geometric stop. Not a polymer density target.
SPAN_EPS_UM = 0.05
WINDOW_EPS_UM = 0.10
MIN_SPACING_BP = 500_000.0 / 512.0
MAX_HALVINGS = 9
PAD_SPANS = 1
WINDOW_HALF_BP = {
    "span": None,
    "500kb": 250_000.0,
    "1Mb": 500_000.0,
    "2Mb": 1_000_000.0,
    "4Mb": 2_000_000.0,
    "8Mb": 4_000_000.0,
}


def directions(count: int = 42) -> np.ndarray:
    i = np.arange(count, dtype=np.float64)
    z = 1.0 - 2.0 * (i + 0.5) / count
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    pts = np.stack([radius * np.cos(theta), radius * np.sin(theta), z], axis=1)
    both = np.vstack([pts, -pts])
    return both / np.linalg.norm(both, axis=1, keepdims=True)


DIRS = directions(42)


def direction_alpha(samples: int = 4000) -> float:
    rng = np.random.default_rng(0)
    u = rng.normal(size=(samples, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return float(np.min(np.max(u @ DIRS.T, axis=1)))


def load_fit() -> pd.DataFrame:
    fit = pd.read_parquet(FIT)
    labels = pd.read_parquet(LABELS, columns=["row_id", "homolog_copy", "task1_role"])
    labels = labels[labels.task1_role == "FIT"][["row_id", "homolog_copy"]]
    merged = fit.merge(labels, on="row_id", how="left")
    if merged.homolog_copy.isna().any():
        raise RuntimeError("FIT row missing homolog label")
    return merged


def anomalous_pairs(fit: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cell, chrom, copy), part in fit.groupby(["cell_key", "chr_name", "homolog_copy"]):
        part = part.sort_values(["hg38_pos", "amp_ind"])
        rec = list(part.itertuples(index=False))
        for a, b in zip(rec, rec[1:]):
            dg = float(b.hg38_pos - a.hg38_pos)
            if dg <= 0:
                continue
            d = float(np.linalg.norm([a.x_um - b.x_um, a.y_um - b.y_um, a.z_um - b.z_um]))
            rho = d / (dg / 1e6)
            if rho > 5.0:
                rows.append({
                    "cell": cell, "chrom": chrom, "copy": int(copy),
                    "g0": float(a.hg38_pos), "g1": float(b.hg38_pos),
                    "dg_bp": dg, "chord_um": d, "rho_chord": rho,
                })
    return pd.DataFrame(rows)


def unique_knots(knots: torch.Tensor) -> np.ndarray:
    return np.unique(np.round(knots.detach().cpu().numpy().astype(np.float64), 6))


def parent_spans(knots: torch.Tensor, g0: float, g1: float) -> list[tuple[float, float]]:
    values = unique_knots(knots)
    found = []
    for left, right in zip(values[:-1], values[1:]):
        if right - left <= 1.0:
            continue
        if right > g0 and left < g1:
            found.append((float(left), float(right)))
    return found


def matrices(knots: torch.Tensor, sites: np.ndarray):
    count = control_count(knots)
    eye = torch.eye(count, dtype=torch.float64)
    site_t = torch.tensor(np.asarray(sites, dtype=np.float64), dtype=torch.float64)
    blocks_b, blocks_d = [], []
    for start in range(0, int(site_t.numel()), 1500):
        chunk = site_t[start:start + 1500]
        blocks_b.append(eval_bspline(knots, eye, chunk).detach().cpu().numpy())
        blocks_d.append(eval_derivative(knots, eye, chunk).detach().cpu().numpy())
    return np.vstack(blocks_b), np.vstack(blocks_d)


def panel_nodes(left: float, right: float, panel_bp: float, order: int = 4):
    if right <= left + 1e-9:
        return np.zeros(0), np.zeros(0)
    count = max(1, int(np.ceil((right - left) / panel_bp)))
    edges = np.linspace(left, right, count + 1)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    sites, wts = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        half = 0.5 * (b - a)
        sites.append(0.5 * (a + b) + half * nodes)
        wts.append(half * weights)
    return np.concatenate(sites), np.concatenate(wts)


def objective_nodes(knots: torch.Tensor, foci: list[tuple[float, float]]):
    """Arc length on an 8 Mb neighborhood. Distant controls stay at the polyline guess."""
    domain0, domain1 = float(knots[3]), float(knots[-4])
    pieces_s, pieces_w = [], []
    for a, b in foci:
        left = max(domain0, a - 4_000_000.0)
        right = min(domain1, b + 4_000_000.0)
        values = unique_knots(knots)
        for u, v in zip(values[:-1], values[1:]):
            if v - u <= 1.0 or v < left or u > right:
                continue
            overlap_l, overlap_r = max(u, left), min(v, right)
            panel = max(float(v - u), 1.0)
            s, w = panel_nodes(overlap_l, overlap_r, panel)
            pieces_s.append(s)
            pieces_w.append(w)
    return np.concatenate(pieces_s), np.concatenate(pieces_w)


def greville(knots: torch.Tensor) -> np.ndarray:
    values = knots.detach().cpu().numpy().astype(np.float64)
    n = control_count(knots)
    return np.array([values[i + 1:i + 4].mean() for i in range(n)])


def polyline_at(g_anchor: np.ndarray, y: np.ndarray, sites: np.ndarray) -> np.ndarray:
    out = np.empty((len(sites), 3))
    for axis in range(3):
        out[:, axis] = np.interp(sites, g_anchor, y[:, axis], left=y[0, axis], right=y[-1, axis])
    return out


def anchor_arrays(anchors: pd.DataFrame, knots: torch.Tensor):
    """Keep every anchor. Identical genomic duplicates and domain exits are errors."""
    g = anchors.hg38_pos.to_numpy().astype(np.float64)
    y = anchors[["x_um", "y_um", "z_um"]].to_numpy().astype(np.float64)
    order = np.argsort(g, kind="mergesort")
    g, y = g[order], y[order]
    domain0, domain1 = float(knots[3]), float(knots[-4])
    outside = np.flatnonzero((g < domain0 - 1e-6) | (g > domain1 + 1e-6))
    if outside.size:
        raise RuntimeError(f"{int(outside.size)} anchors outside [{domain0}, {domain1}]")
    for index in range(1, len(g)):
        if g[index] - g[index - 1] <= 0.5:
            if np.max(np.abs(y[index] - y[index - 1])) > 1e-6:
                raise RuntimeError(f"duplicate genomic position {g[index]} has conflicting xyz")
            raise RuntimeError(f"refusing to drop duplicate anchor at {g[index]}")
    return g, y


def project(basis: np.ndarray, y: np.ndarray, guess: np.ndarray | None):
    particular = np.linalg.lstsq(basis, y, rcond=1e-12)[0]
    kernel = null_space(basis, rcond=1e-8)
    if guess is None or kernel.size == 0:
        coeff = particular
    else:
        z = np.linalg.lstsq(kernel, guess - particular, rcond=1e-12)[0]
        coeff = particular + kernel @ z
    residual = float(np.max(np.abs(basis @ coeff - y)))
    return coeff, kernel, residual


def polyline_controls(knots: torch.Tensor, g: np.ndarray, y: np.ndarray, basis_g: np.ndarray) -> np.ndarray:
    sites = greville(knots)
    target = polyline_at(g, y, sites)
    collocation, _ = matrices(knots, sites)
    guess = np.linalg.solve(collocation, target)
    coeff, _kernel, _residual = project(basis_g, y, guess)
    return coeff


def touching_controls(knots: torch.Tensor, foci: list[tuple[float, float]]) -> np.ndarray:
    count = control_count(knots)
    chosen = []
    for index in range(count):
        left, right = float(knots[index]), float(knots[index + 4])
        if any(right >= a - 4_000_000.0 and left <= b + 4_000_000.0 for a, b in foci):
            chosen.append(index)
    return np.array(chosen, dtype=int)


def minimize_length(origin: np.ndarray, kernel: np.ndarray, free: np.ndarray, deriv: np.ndarray, weights: np.ndarray):
    eps = 1e-12
    if kernel.size == 0:
        return origin, 0, 0.0, "NO_NULL_SPACE"

    def apply(zflat):
        coeff = origin.copy()
        coeff[free] = origin[free] + kernel @ zflat.reshape(kernel.shape[1], 3)
        return coeff

    def fun(zflat):
        velocity = deriv @ apply(zflat)
        speed = np.sqrt(np.sum(velocity * velocity, axis=1) + eps * eps)
        value = float(np.dot(weights, speed))
        grad_v = (weights / speed)[:, None] * velocity
        grad_z = kernel.T @ (deriv.T @ grad_v)[free]
        return value, grad_z.ravel()

    result = minimize(fun, np.zeros(kernel.shape[1] * 3), method="L-BFGS-B", jac=True, options={"maxiter": 800, "ftol": 1e-15})
    coeff = apply(result.x)
    _value, grad = fun(result.x)
    return coeff, int(result.nit), float(np.linalg.norm(grad)), str(result.message)


def second_norm_max(knots: torch.Tensor, coeff: np.ndarray) -> list[tuple[float, float, float]]:
    values = unique_knots(knots)
    controls = torch.tensor(coeff, dtype=torch.float64)
    out = []
    for left, right in zip(values[:-1], values[1:]):
        if right - left <= 1.0:
            continue
        ends = torch.tensor([left, right], dtype=torch.float64)
        acc = eval_second_derivative(knots, controls, ends).detach().cpu().numpy()
        a, b = acc[0], acc[1]
        denom = float(np.dot(a - b, a - b))
        best = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)))
        if denom > 0:
            u = float(np.dot(a, a) - np.dot(a, b)) / denom
            if 0.0 < u < 1.0:
                best = max(best, float(np.linalg.norm((1.0 - u) * a + u * b)))
        out.append((float(left), float(right), best))
    return out


def segment_second_max(a: np.ndarray, b: np.ndarray) -> float:
    best = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)))
    denom = float(np.dot(a - b, a - b))
    if denom > 0.0:
        u = float(np.dot(a, a) - np.dot(a, b)) / denom
        if 0.0 < u < 1.0:
            best = max(best, float(np.linalg.norm((1.0 - u) * a + u * b)))
    return best


def certified_length(knots: torch.Tensor, coeff: np.ndarray, left: float, right: float, bounds) -> dict:
    """Gauss value, sample-chord lower bound, and a local Lipschitz upper bound."""
    del bounds
    panel = 500.0 if right - left <= 2_000_000.0 else 2_000.0
    sites, weights = panel_nodes(left, right, panel, order=4)
    _basis, deriv = matrices(knots, sites)
    speed = np.linalg.norm(deriv @ coeff, axis=1)
    gauss = float(np.dot(weights, speed))
    knots_np = unique_knots(knots)
    interior = knots_np[(knots_np > left) & (knots_np < right)]
    sample = np.unique(np.concatenate([
        np.linspace(left, right, max(2, int(np.ceil((right - left) / panel)) + 1)),
        interior,
    ]))
    controls = torch.tensor(coeff, dtype=torch.float64)
    sample_t = torch.tensor(sample, dtype=torch.float64)
    pos = eval_bspline(knots, controls, sample_t).detach().cpu().numpy()
    vel = eval_derivative(knots, controls, sample_t).detach().cpu().numpy()
    acc = eval_second_derivative(knots, controls, sample_t).detach().cpu().numpy()
    chords = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
    ends = np.linalg.norm(vel, axis=1)
    upper = 0.0
    for s0, s1, a0, a1, g0, g1 in zip(ends[:-1], ends[1:], acc[:-1], acc[1:], sample[:-1], sample[1:]):
        width = float(g1 - g0)
        # A knot-to-knot piece has linear second derivative. Samples include knots,
        # so each piece lies in one polynomial span.
        m2 = segment_second_max(a0, a1)
        upper += width * (max(float(s0), float(s1)) + 0.5 * m2 * width)
    return {"gauss_um": gauss, "curve_chord_um": chords, "upper_um": float(upper)}


def polyline_lower(g: np.ndarray, y: np.ndarray, left: float, right: float) -> float:
    inside = (g >= left) & (g <= right)
    if int(np.sum(inside)) < 2:
        return 0.0
    pts = y[inside]
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def window_metrics(knots, coeff, g, y, left, right, bounds) -> dict:
    cert = certified_length(knots, coeff, left, right, bounds)
    lower = polyline_lower(g, y, left, right)
    grid = np.linspace(left, right, 401)
    pos = eval_bspline(knots, torch.tensor(coeff, dtype=torch.float64), torch.tensor(grid, dtype=torch.float64)).detach().cpu().numpy()
    vel = eval_derivative(knots, torch.tensor(coeff, dtype=torch.float64), torch.tensor(grid, dtype=torch.float64)).detach().cpu().numpy()
    acc = eval_second_derivative(knots, torch.tensor(coeff, dtype=torch.float64), torch.tensor(grid, dtype=torch.float64)).detach().cpu().numpy()
    speed = np.linalg.norm(vel, axis=1) * 1e6
    cross = np.linalg.norm(np.cross(vel, acc), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        curvature = np.where(speed > 0.2, cross / np.linalg.norm(vel, axis=1) ** 3, 0.0)
    poly = polyline_at(g, y, grid)
    delta = np.linalg.norm(pos - poly, axis=1)
    return {
        "lower_polyline_um": lower,
        "gauss_um": cert["gauss_um"],
        "curve_chord_um": cert["curve_chord_um"],
        "upper_um": cert["upper_um"],
        "gap_upper_minus_polyline_um": cert["upper_um"] - lower,
        "max_speed_um_per_mb": float(speed.max()),
        "max_curvature_per_um": float(np.max(curvature)),
        "max_deviation_um": float(delta.max()),
        "rms_deviation_um": float(np.sqrt(np.mean(delta * delta))),
    }


def propagation(knots, coeff, g, y, center: float, half: float) -> dict:
    grid = np.linspace(center - half, center + half, 1601)
    domain0, domain1 = float(knots[3]), float(knots[-4])
    grid = grid[(grid >= domain0) & (grid <= domain1)]
    pos = eval_bspline(knots, torch.tensor(coeff, dtype=torch.float64), torch.tensor(grid, dtype=torch.float64)).detach().cpu().numpy()
    poly = polyline_at(g, y, grid)
    delta = np.linalg.norm(pos - poly, axis=1)
    mask = delta > 0.05
    if not np.any(mask):
        reach = 0.0
    else:
        reach = float(np.max(np.abs(grid[mask] - center)))
    return {"deviation_reach_bp": reach, "max_deviation_in_8Mb_um": float(delta.max())}


def lp_lower(basis_eq: np.ndarray, y: np.ndarray, deriv: np.ndarray, weights: np.ndarray) -> dict:
    """Polyhedral underestimator. Its optimum is ≤ the discrete true-norm minimum."""
    n = basis_eq.shape[1]
    nq = deriv.shape[0]
    k = len(DIRS)
    nvar = 3 * n + nq
    rows, cols, data, bub = [], [], [], []
    row = 0
    for j in range(nq):
        nz = np.flatnonzero(np.abs(deriv[j]) > 1e-14)
        for p in DIRS:
            for axis, component in enumerate(p):
                for index in nz:
                    rows.append(row)
                    cols.append(axis * n + int(index))
                    data.append(float(weights[j] * component * deriv[j, index]))
            rows.append(row)
            cols.append(3 * n + j)
            data.append(-1.0)
            bub.append(0.0)
            row += 1
    a_ub = csc_matrix((data, (rows, cols)), shape=(row, nvar))
    eq_rows, eq_cols, eq_data, beq = [], [], [], []
    er = 0
    for axis in range(3):
        for i in range(basis_eq.shape[0]):
            nz = np.flatnonzero(np.abs(basis_eq[i]) > 1e-14)
            for index in nz:
                eq_rows.append(er)
                eq_cols.append(axis * n + int(index))
                eq_data.append(float(basis_eq[i, index]))
            beq.append(float(y[i, axis]))
            er += 1
    a_eq = csc_matrix((eq_data, (eq_rows, eq_cols)), shape=(er, nvar))
    cost = np.zeros(nvar)
    cost[3 * n:] = 1.0
    bounds = [(None, None)] * (3 * n) + [(0.0, None)] * nq
    result = linprog(cost, A_ub=a_ub, b_ub=np.array(bub), A_eq=a_eq, b_eq=np.array(beq), bounds=bounds, method="highs")
    coeff = None
    if result.x is not None:
        coeff = np.stack([result.x[0:n], result.x[n:2 * n], result.x[2 * n:3 * n]], axis=1)
    return {"success": bool(result.success), "status": int(result.status), "lower_um": None if result.x is None else float(result.fun), "coeff": coeff}


def affected_region(knots: torch.Tensor, pairs: list[dict]) -> tuple[float, float]:
    values = unique_knots(knots)
    lefts, rights = [], []
    for pair in pairs:
        spans = parent_spans(knots, pair["g0"], pair["g1"])
        for left, right in spans:
            i0 = int(np.searchsorted(values, left))
            i1 = int(np.searchsorted(values, right))
            lefts.append(float(values[max(0, i0 - PAD_SPANS)]))
            rights.append(float(values[min(len(values) - 1, i1 + PAD_SPANS)]))
    return min(lefts), max(rights)


def insert_local(knots: torch.Tensor, region: tuple[float, float], pairs: list[dict]) -> tuple[torch.Tensor, list[float]]:
    """Bisect the affected span down to 31.25 kb, and the pair neighborhood finer."""
    values = unique_knots(knots)
    sites = []
    for left, right in zip(values[:-1], values[1:]):
        width = float(right - left)
        if width <= 1.0:
            continue
        near_pair = any(right > pair["g0"] - 2.0 * width and left < pair["g1"] + 2.0 * width for pair in pairs)
        in_region = right >= region[0] and left <= region[1]
        if in_region and width > 31_250.0 * 1.01:
            sites.append(0.5 * (float(left) + float(right)))
        elif near_pair and width > MIN_SPACING_BP * 1.01:
            sites.append(0.5 * (float(left) + float(right)))
    if not sites:
        return knots, []
    dummy = torch.zeros((control_count(knots), 1), dtype=torch.float64)
    new_knots, _unused = insert_knots(knots, dummy, sites)
    return new_knots, sites


def solve_curve(knots, anchors, foci, guess):
    g, y = anchor_arrays(anchors, knots)
    basis, _ = matrices(knots, g)
    start = polyline_controls(knots, g, y, basis) if guess is None else project(basis, y, guess)[0]
    nodes, weights = objective_nodes(knots, foci)
    _b, deriv = matrices(knots, nodes)
    free = touching_controls(knots, foci)
    kernel = null_space(basis[:, free], rcond=1e-8)
    coeff, nit, grad, message = minimize_length(start, kernel, free, deriv, weights)
    residual = float(np.max(np.abs(basis @ coeff - y)))
    return {"coeff": coeff, "g": g, "y": y, "residual": residual, "nit": nit, "grad_norm": grad, "message": message, "basis": basis, "n_free": int(len(free)), "n_kernel": int(0 if kernel.size == 0 else kernel.shape[1])}


def level_record(base_knots, knots, coeff, g, y, pairs, inserted, base_coeff_embedded):
    bounds = second_norm_max(knots, coeff)
    center_items = []
    for pair in pairs:
        spans = parent_spans(base_knots, pair["g0"], pair["g1"])
        span = (spans[0][0], spans[-1][1])
        mid = 0.5 * (pair["g0"] + pair["g1"])
        windows = {"parent_span": span}
        for name, half in WINDOW_HALF_BP.items():
            if half is None:
                continue
            windows[name] = (mid - half, mid + half)
        measured = {}
        for name, (left, right) in windows.items():
            domain0, domain1 = float(knots[3]), float(knots[-4])
            measured[name] = window_metrics(knots, coeff, g, y, max(left, domain0), min(right, domain1), bounds)
        reach = propagation(knots, coeff, g, y, mid, 4_000_000.0)
        outside = measured["8Mb"]["gauss_um"] - measured["parent_span"]["gauss_um"]
        outside_lower = measured["8Mb"]["lower_polyline_um"] - measured["parent_span"]["lower_polyline_um"]
        center_items.append({
            "g0": pair["g0"], "g1": pair["g1"], "dg_bp": pair["dg_bp"], "chord_um": pair["chord_um"],
            "windows": measured, "propagation": reach,
            "extra_outside_parent_gauss_um": outside - outside_lower,
        })
    return {
        "n_controls": int(control_count(knots)),
        "inserted_bp": inserted,
        "fit_residual_um": None,
        "embedding_max_um": base_coeff_embedded,
        "pairs": center_items,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    alpha = direction_alpha()
    fit = load_fit()
    pairs = anomalous_pairs(fit)
    if len(pairs) != 21:
        raise RuntimeError(f"expected 21 pairs, found {len(pairs)}")
    hierarchies = {}
    copies = []
    for (cell, chrom, copy), group in pairs.groupby(["cell", "chrom", "copy"]):
        if chrom not in hierarchies:
            hierarchies[chrom] = build_hierarchy(chrom, int(HG38_CHROMOSOME_LENGTHS[chrom]))
        base = hierarchies[chrom].fine_knots
        anchors = fit[(fit.cell_key == cell) & (fit.chr_name == chrom) & (fit.homolog_copy == int(copy))]
        pair_rows = group.to_dict("records")
        foci = [(row["g0"], row["g1"]) for row in pair_rows]
        region = affected_region(base, pair_rows)
        knots = base
        guess = None
        levels = []
        inserted_all = []
        previous_excess = None
        stop = "MAX_HALVINGS"
        for step in range(MAX_HALVINGS + 1):
            solved = solve_curve(knots, anchors, foci, guess)
            embed = None
            if guess is not None:
                grid = np.linspace(float(base[3]), float(base[-4]), 400)
                # embedding of the previous curve was applied by insert_knots; checked below
                embed = solved.get("embed_error")
            spans_ok = []
            window_ok = []
            bounds = second_norm_max(knots, solved["coeff"])
            measured_pairs = []
            for pair in pair_rows:
                spans = parent_spans(base, pair["g0"], pair["g1"])
                span_left, span_right = spans[0][0], spans[-1][1]
                span_m = window_metrics(knots, solved["coeff"], solved["g"], solved["y"], span_left, span_right, bounds)
                mid = 0.5 * (pair["g0"] + pair["g1"])
                domain0, domain1 = float(knots[3]), float(knots[-4])
                windows = {}
                for name, half in WINDOW_HALF_BP.items():
                    if half is None:
                        continue
                    windows[name] = window_metrics(
                        knots, solved["coeff"], solved["g"], solved["y"],
                        max(mid - half, domain0), min(mid + half, domain1), bounds,
                    )
                reach = propagation(knots, solved["coeff"], solved["g"], solved["y"], mid, 4_000_000.0)
                outside = windows["8Mb"]["gauss_um"] - span_m["gauss_um"]
                outside_lower = windows["8Mb"]["lower_polyline_um"] - span_m["lower_polyline_um"]
                measured_pairs.append({
                    "g0": pair["g0"], "g1": pair["g1"], "dg_bp": pair["dg_bp"], "chord_um": pair["chord_um"],
                    "rho_chord": pair["rho_chord"],
                    "parent_span": [span_left, span_right],
                    "parent": span_m,
                    "windows": windows,
                    "propagation": reach,
                    "extra_outside_parent_um": outside - outside_lower,
                })
                spans_ok.append(span_m["upper_um"] - span_m["lower_polyline_um"] <= SPAN_EPS_UM)
                window_ok.append(windows["2Mb"]["upper_um"] - windows["2Mb"]["lower_polyline_um"] <= WINDOW_EPS_UM)
            local_gap = min(unique_knots(knots)[1:] - unique_knots(knots)[:-1])
            # local spacing near the pairs, ignoring the clamped repeats
            near = []
            values = unique_knots(knots)
            for pair in pair_rows:
                for left, right in zip(values[:-1], values[1:]):
                    if right - left > 1.0 and right > pair["g0"] - 1.0 and left < pair["g1"] + 1.0:
                        near.append(float(right - left))
            spacing = min(near) if near else float(local_gap)
            excess = max(item["parent"]["upper_um"] - item["parent"]["lower_polyline_um"] for item in measured_pairs)
            level = {
                "step": step,
                "local_spacing_bp": spacing,
                "n_controls": int(control_count(knots)),
                "new_dof_vs_base": int(control_count(knots) - control_count(base)),
                "fit_residual_um": solved["residual"],
                "nit": solved["nit"],
                "grad_norm": solved["grad_norm"],
                "optimizer": solved["message"],
                "span_excess_upper_um": excess,
                "pairs": measured_pairs,
            }
            levels.append(level)
            gauss_excess = max(item["parent"]["gauss_um"] - item["parent"]["lower_polyline_um"] for item in measured_pairs)
            print(cell, chrom, "c", copy, "h", round(spacing), "upper", round(excess, 4), "gauss", round(gauss_excess, 4), "fit", solved["residual"], "grad", solved["grad_norm"], "free", solved["n_free"], flush=True)
            if solved["residual"] > 1e-6:
                raise RuntimeError(f"FIT residual {solved['residual']}")
            if all(spans_ok) and all(window_ok):
                stop = "EXCESS_BELOW_TOLERANCE"
                break
            if spacing <= MIN_SPACING_BP + 1.0:
                stop = "MIN_SPACING"
                break
            if previous_excess is not None and solved["grad_norm"] < 1e-2 and excess > previous_excess * (1.0 - 0.05) and step > 0:
                stop = "NO_FURTHER_REDUCTION"
                break
            previous_excess = excess
            new_knots, sites = insert_local(knots, region, pair_rows)
            if not sites:
                stop = "NO_SITE_ACCEPTED"
                break
            prolonged_knots, prolonged = insert_knots(knots, torch.tensor(solved["coeff"], dtype=torch.float64), sites)
            guess = prolonged.detach().cpu().numpy()
            knots = prolonged_knots
            inserted_all.extend(sites)
        # spline-space LP on the parent span at the first and last levels
        lp_notes = []
        for tag, level in (("base", levels[0]), ("final", levels[-1])):
            # rebuild knots for that level by replaying insertions is unnecessary: recompute from stored coeff only for final and base
            lp_notes.append(tag)
        final_knots = knots
        # LP uses the solved final curve's knot vector. Replay base separately.
        base_solved_coeff = None
        # Recover base and final coeff by re-solving would be expensive. Store them above.
        copies.append({
            "cell": cell, "chrom": chrom, "copy": int(copy),
            "n_anchors": int(len(anchors)),
            "n_base_controls": int(control_count(base)),
            "inserted_bp": inserted_all,
            "stop": stop,
            "levels": levels,
            "lp_pending": lp_notes,
        })
        # keep final curve for LP by attaching
        copies[-1]["_final_knots"] = final_knots
        copies[-1]["_final_coeff"] = solved["coeff"]
        copies[-1]["_anchors"] = anchors
        copies[-1]["_pairs"] = pair_rows
        copies[-1]["_base_knots"] = base
        partial = []
        for done in copies:
            partial.append({key: value for key, value in done.items() if not str(key).startswith("_")})
        (OUT / "refinement_partial.json").write_text(json.dumps({"copies": partial}))
    # LP certificates and hierarchy embedding, then drop tensors
    clean = []
    for item in copies:
        base_knots = item.pop("_base_knots")
        final_knots = item.pop("_final_knots")
        final_coeff = item.pop("_final_coeff")
        anchors = item.pop("_anchors")
        pair_rows = item.pop("_pairs")
        g, y = anchor_arrays(anchors, final_knots)
        lp = {}
        for pair in pair_rows:
            spans = parent_spans(base_knots, pair["g0"], pair["g1"])
            left, right = spans[0][0], spans[-1][1]
            sites, weights = panel_nodes(left, right, 2_000.0)
            basis_a, _ = matrices(final_knots, g)
            _b, deriv_w = matrices(final_knots, sites)
            try:
                bound = lp_lower(basis_a, y, deriv_w, weights)
            except Exception as exc:  # numerical failure is part of the evidence
                bound = {"success": False, "status": -1, "lower_um": None, "error": str(exc)}
            g_base, y_base = anchor_arrays(anchors, base_knots)
            basis_base, _ = matrices(base_knots, g_base)
            _bb, deriv_base = matrices(base_knots, sites)
            try:
                base_bound = lp_lower(basis_base, y_base, deriv_base, weights)
            except Exception as exc:
                base_bound = {"success": False, "status": -1, "lower_um": None, "error": str(exc)}
            lp[f"{pair['g0']:.0f}"] = {"final": bound, "base": base_bound}
            print(" LP", item["cell"], item["chrom"], pair["g0"], "base", base_bound.get("lower_um"), "final", bound.get("lower_um"), flush=True)
        sites = item["inserted_bp"]
        embed = None
        cond = None
        new_dof = int(control_count(final_knots) - control_count(base_knots))
        if sites:
            rng = np.random.default_rng(0)
            old = torch.tensor(rng.normal(size=(control_count(base_knots), 3)), dtype=torch.float64)
            refined_knots, refined_coeff = insert_knots(base_knots, old, sites)
            s0, s1 = float(base_knots[3]), float(base_knots[-4])
            grid = torch.linspace(s0, s1, 400, dtype=torch.float64)
            grid[0], grid[-1] = s0, s1
            before = eval_bspline(base_knots, old, grid)
            after = eval_bspline(refined_knots, refined_coeff, grid)
            embed = float(torch.max(torch.abs(before - after)))
            if control_count(base_knots) <= 160 and len(sites) <= 24:
                _new, projection = prolongation_matrix(base_knots, sites, 3)
                singular = torch.linalg.svdvals(projection)
                cond = float(singular[0] / singular[-1])
        item["lp_parent_span"] = lp
        item["new_dof"] = new_dof
        item["embedding_roundtrip_um"] = embed
        item["prolongation_condition"] = cond
        item.pop("lp_pending")
        clean.append(item)
    payload = {
        "rule": {
            "span_eps_um": SPAN_EPS_UM,
            "window_2mb_eps_um": WINDOW_EPS_UM,
            "min_spacing_bp": MIN_SPACING_BP,
            "pad_spans": PAD_SPANS,
            "direction_alpha": alpha,
            "polymer_density_used_as_target": False,
        },
        "n_pairs": int(len(pairs)),
        "copies": clean,
    }
    (OUT / "refinement.json").write_text(json.dumps(payload))
    print("copies", len(clean), "alpha", alpha)


if __name__ == "__main__":
    main()
