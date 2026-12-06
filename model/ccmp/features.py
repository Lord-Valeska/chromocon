"""Window quadrature. Boundaries are merged before Gauss nodes are placed."""

from __future__ import annotations

import numpy as np
import torch

from model.bspline import eval_bspline, eval_derivative
from model.ccmp.polymer import window_edges


def _unique_edges(*groups) -> np.ndarray:
    values = np.concatenate([np.asarray(group, dtype=np.float64).ravel() for group in groups])
    values = np.unique(np.round(values, 6))
    return values[np.diff(values, prepend=values[0] - 1.0) > 1e-6] if False else values


def panel_quadrature(knots, edges: np.ndarray, points: int = 8) -> dict:
    knot_values = np.unique(np.asarray(knots.detach().cpu().numpy() if torch.is_tensor(knots) else knots, dtype=np.float64))
    boundaries = np.unique(np.concatenate([knot_values, np.asarray(edges, dtype=np.float64)]))
    nodes, gauss = np.polynomial.legendre.leggauss(points)
    sites, weights, owners = [], [], []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if right - left <= 1e-6:
            continue
        half = 0.5 * (right - left)
        sites.append(0.5 * (left + right) + half * nodes)
        weights.append(half * gauss)
        owners.append(np.full(points, 0.5 * (left + right)))
    site = np.concatenate(sites)
    weight = np.concatenate(weights)
    knot_t = knots if torch.is_tensor(knots) else torch.tensor(np.asarray(knots), dtype=torch.float64)
    count = int(knot_t.numel() - 4) if torch.is_tensor(knot_t) else int(len(np.unique(knot_t)) - 4)
    from model.bspline import control_count
    count = control_count(knot_t)
    eye = torch.eye(count, dtype=torch.float64)
    site_t = torch.tensor(site, dtype=torch.float64)
    return {
        "site": site,
        "weight": weight,
        "position": eval_bspline(knot_t, eye, site_t).detach().cpu().numpy(),
        "derivative": eval_derivative(knot_t, eye, site_t).detach().cpu().numpy(),
        "edges": np.asarray(edges, dtype=np.float64),
    }


def _mask(site: np.ndarray, left: float, right: float, last: bool) -> np.ndarray:
    if last:
        return (site >= left) & (site <= right + 1e-6)
    return (site >= left) & (site < right)


_QUAD = {}


def _cached_quad(polymer, points: int):
    key = (polymer.chromosome, points)
    if key not in _QUAD:
        edges = polymer.edges_bp
        fold1 = window_edges(float(edges[0]), float(edges[-1]), 1_000_000.0)
        fold2 = window_edges(float(edges[0]), float(edges[-1]), 2_000_000.0)
        _QUAD[key] = panel_quadrature(polymer.knots, np.unique(np.concatenate([edges, fold1, fold2])), points)
    return _QUAD[key]


def feature_vector(coeff: np.ndarray, polymer, points: int = 8, knots=None) -> dict:
    edges = polymer.edges_bp
    fold1 = window_edges(float(edges[0]), float(edges[-1]), 1_000_000.0)
    fold2 = window_edges(float(edges[0]), float(edges[-1]), 2_000_000.0)
    if knots is None:
        quad = _cached_quad(polymer, points)
    else:
        quad = panel_quadrature(knots, np.unique(np.concatenate([np.asarray(edges, dtype=np.float64), fold1, fold2])), points)
    speed = np.linalg.norm(quad["derivative"] @ coeff, axis=1)
    position = quad["position"] @ coeff
    weight = quad["weight"]
    site = quad["site"]

    def lengths(bounds):
        out = []
        for index, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
            mask = _mask(site, left, right, index == len(bounds) - 2)
            out.append(float(weight[mask] @ speed[mask]) if np.any(mask) else 0.0)
        return np.asarray(out, dtype=np.float64)

    genomic = np.diff(edges)
    contour = lengths(edges)
    density = np.full(contour.shape, np.nan)
    positive = (contour > 0) & (genomic > 0)
    density[positive] = np.log(contour[positive] / (genomic[positive] / 1e6))
    folds = {}
    for name, bounds in (("fold_1Mb", fold1), ("fold_2Mb", fold2)):
        arc = lengths(bounds)
        ratios = []
        for index, (left, right, length) in enumerate(zip(bounds[:-1], bounds[1:], arc)):
            if length <= 0:
                ratios.append(np.nan)
                continue
            ends = _ends(polymer, coeff, left, right, knots)
            ratios.append(float(np.linalg.norm(ends[1] - ends[0]) / length))
        ratios = np.asarray(ratios, dtype=np.float64)
        finite = ratios[np.isfinite(ratios)]
        folds[name] = ratios
        folds[name + "_mean"] = float(np.mean(finite)) if finite.size else np.nan
        folds[name + "_variance"] = float(np.var(finite)) if finite.size > 1 else np.nan
    finite_density = density[np.isfinite(density)]
    lag = np.nan
    if finite_density.size > 3:
        a, b = density[:-1], density[1:]
        mask = np.isfinite(a) & np.isfinite(b)
        if np.sum(mask) > 3 and np.std(a[mask]) > 0 and np.std(b[mask]) > 0:
            lag = float(np.corrcoef(a[mask], b[mask])[0, 1])
    total = float(weight.sum())
    if total <= 0:
        rg = np.nan
    else:
        center = (weight[:, None] * position).sum(axis=0) / total
        rg = float(np.sqrt(weight @ np.sum((position - center) ** 2, axis=1) / total))
    scalars = np.array([
        float(np.var(finite_density)) if finite_density.size > 1 else np.nan,
        lag,
        folds["fold_1Mb_mean"],
        folds["fold_1Mb_variance"],
        folds["fold_2Mb_mean"],
        folds["fold_2Mb_variance"],
        rg,
    ], dtype=np.float64)
    vector = np.concatenate([density, folds["fold_1Mb"], folds["fold_2Mb"], scalars])
    return {
        "vector": vector,
        "log_density": density,
        "folds": folds,
        "scalars": scalars,
        "radius_of_gyration": rg,
        "zero_contour_count": int(np.sum(contour <= 0)),
        "n_density": int(density.size),
        "n_fold_1Mb": int(folds["fold_1Mb"].size),
        "n_fold_2Mb": int(folds["fold_2Mb"].size),
    }


def _ends(polymer, coeff, left, right, knots=None):
    source = polymer.knots if knots is None else knots
    knot_t = source if torch.is_tensor(source) else torch.tensor(np.asarray(source), dtype=torch.float64)
    return eval_bspline(
        knot_t, torch.tensor(coeff, dtype=torch.float64), torch.tensor([left, right], dtype=torch.float64),
    ).detach().cpu().numpy()


def feature_sensitivity(coeff: np.ndarray, polymer, points: int = 8, knots=None) -> dict:
    """Feature vector and its derivative with respect to spline controls.

    A zero-length window stays non-finite. It is not replaced by a floor.
    """
    coeff = np.asarray(coeff, dtype=np.float64)
    edges = np.asarray(polymer.edges_bp, dtype=np.float64)
    fold1 = window_edges(float(edges[0]), float(edges[-1]), 1_000_000.0)
    fold2 = window_edges(float(edges[0]), float(edges[-1]), 2_000_000.0)
    if knots is None:
        quad = _cached_quad(polymer, points)
        knot_src = polymer.knots
    else:
        quad = panel_quadrature(knots, np.unique(np.concatenate([edges, fold1, fold2])), points)
        knot_src = knots
    position_basis = quad["position"]
    derivative_basis = quad["derivative"]
    weight = quad["weight"]
    site = quad["site"]
    velocity = derivative_basis @ coeff
    speed = np.linalg.norm(velocity, axis=1)
    unit = np.zeros_like(velocity)
    moving = speed > 0
    unit[moving] = velocity[moving] / speed[moving, None]
    count = coeff.shape[0]

    signal = weight[:, None] * unit
    prefix = np.cumsum(derivative_basis[:, :, None] * signal[:, None, :], axis=0)

    def window_map(bounds):
        lengths, grads = [], []
        last = len(bounds) - 2
        for index, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
            mask = _mask(site, left, right, index == last)
            chosen = np.flatnonzero(mask & moving)
            if chosen.size == 0:
                lengths.append(0.0)
                grads.append(np.full((count, 3), np.nan))
                continue
            selected = np.zeros(site.shape, dtype=np.float64)
            selected[mask] = weight[mask]
            lengths.append(float(selected @ speed))
            end = int(chosen[-1])
            start = int(np.flatnonzero(mask)[0])
            grad = prefix[end] - (prefix[start - 1] if start else 0.0)
            grads.append(grad)
        return np.asarray(lengths, dtype=np.float64), grads

    genomic = np.diff(edges)
    contour, contour_grad = window_map(edges)
    density = np.full(contour.shape, np.nan)
    density_grad = [np.full((count, 3), np.nan) for _ in contour]
    for index, (length, width, grad) in enumerate(zip(contour, genomic, contour_grad)):
        if length > 0 and width > 0:
            density[index] = np.log(length / (width / 1e6))
            density_grad[index] = grad / length

    fold_values, fold_grads = {}, {}
    for name, bounds in (("fold_1Mb", fold1), ("fold_2Mb", fold2)):
        arc, arc_grad = window_map(bounds)
        ratios, grads = [], []
        for index, (left, right, length, grad) in enumerate(zip(bounds[:-1], bounds[1:], arc, arc_grad)):
            if length <= 0:
                ratios.append(np.nan)
                grads.append(np.full((count, 3), np.nan))
                continue
            ends = _ends(polymer, coeff, left, right, knot_src)
            delta = ends[1] - ends[0]
            chord = float(np.linalg.norm(delta))
            rows = _ends_basis(knot_src, left, right)
            direction = delta / chord if chord > 0 else np.zeros(3)
            d_chord = np.outer(rows[1] - rows[0], direction)
            ratios.append(chord / length)
            grads.append((d_chord * length - grad * chord) / length ** 2)
        fold_values[name] = np.asarray(ratios, dtype=np.float64)
        fold_grads[name] = grads

    scalar_grad = _scalar_gradients(density, density_grad, fold_values, fold_grads, position_basis, weight, coeff)
    vector = np.concatenate([
        density,
        fold_values["fold_1Mb"],
        fold_values["fold_2Mb"],
        scalar_grad["values"],
    ])
    grads = density_grad + fold_grads["fold_1Mb"] + fold_grads["fold_2Mb"] + scalar_grad["grads"]
    return {"vector": vector, "gradient": grads}


def _ends_basis(knots, left: float, right: float) -> np.ndarray:
    knot_t = knots if torch.is_tensor(knots) else torch.tensor(np.asarray(knots), dtype=torch.float64)
    count = int(knot_t.numel() - 4)
    from model.bspline import control_count
    count = control_count(knot_t)
    return eval_bspline(
        knot_t, torch.eye(count, dtype=torch.float64), torch.tensor([left, right], dtype=torch.float64),
    ).detach().cpu().numpy()


def _scalar_gradients(density, density_grad, folds, fold_grads, position_basis, weight, coeff) -> dict:
    values = []
    grads = []

    def chain(scalar_wrt_series, series_grad):
        total = np.zeros_like(series_grad[0])
        for weight_i, grad in zip(scalar_wrt_series, series_grad):
            if np.isfinite(weight_i) and np.all(np.isfinite(grad)):
                total = total + weight_i * grad
        return total

    finite = np.isfinite(density)
    if int(np.sum(finite)) > 1:
        series = torch.tensor(density[finite], dtype=torch.float64, requires_grad=True)
        var = torch.var(series, unbiased=False)
        var.backward()
        full = np.zeros(density.shape)
        full[np.flatnonzero(finite)] = series.grad.detach().numpy()
        values.append(float(var))
        grads.append(chain(full, density_grad))
    else:
        values.append(np.nan)
        grads.append(np.full_like(density_grad[0], np.nan))

    dense = torch.tensor(density, dtype=torch.float64, requires_grad=True)
    left, right = dense[:-1], dense[1:]
    pair = torch.isfinite(left) & torch.isfinite(right)
    if int(pair.sum()) > 3:
        aa, bb = left[pair], right[pair]
        if float(aa.std()) > 0 and float(bb.std()) > 0:
            centered_a = aa - aa.mean()
            centered_b = bb - bb.mean()
            lag = (centered_a * centered_b).sum() / torch.sqrt((centered_a * centered_a).sum() * (centered_b * centered_b).sum())
            lag.backward()
            values.append(float(lag))
            grads.append(chain(dense.grad.detach().numpy(), density_grad))
        else:
            values.append(np.nan)
            grads.append(np.full_like(density_grad[0], np.nan))
    else:
        values.append(np.nan)
        grads.append(np.full_like(density_grad[0], np.nan))

    for name in ("fold_1Mb", "fold_2Mb"):
        series = folds[name]
        finite_fold = np.isfinite(series)
        if int(np.sum(finite_fold)) == 1:
            full_mean = np.zeros(series.shape)
            full_mean[np.flatnonzero(finite_fold)] = 1.0
            values.extend([float(series[finite_fold][0]), np.nan])
            grads.extend([chain(full_mean, fold_grads[name]), np.full_like(density_grad[0], np.nan)])
        elif int(np.sum(finite_fold)) > 1:
            raw = torch.tensor(series[finite_fold], dtype=torch.float64, requires_grad=True)
            mean = raw.mean()
            var = torch.var(raw, unbiased=False)
            mean.backward(retain_graph=True)
            mean_grad = raw.grad.detach().numpy().copy()
            raw.grad = None
            var.backward()
            var_grad = raw.grad.detach().numpy()
            full_mean = np.zeros(series.shape)
            full_var = np.zeros(series.shape)
            full_mean[np.flatnonzero(finite_fold)] = mean_grad
            full_var[np.flatnonzero(finite_fold)] = var_grad
            values.extend([float(mean), float(var)])
            grads.extend([chain(full_mean, fold_grads[name]), chain(full_var, fold_grads[name])])
        else:
            values.extend([np.nan, np.nan])
            grads.extend([np.full_like(density_grad[0], np.nan), np.full_like(density_grad[0], np.nan)])

    leaf = torch.tensor(coeff, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(weight, dtype=torch.float64)
    pos = torch.tensor(position_basis, dtype=torch.float64) @ leaf
    total = wt.sum()
    center = (wt[:, None] * pos).sum(0) / total
    rg = torch.sqrt((wt * ((pos - center) ** 2).sum(1)).sum() / total)
    rg.backward()
    values.append(float(rg))
    grads.append(leaf.grad.detach().numpy())
    return {"values": np.asarray(values, dtype=np.float64), "grads": grads}


def scalar_names() -> tuple[str, ...]:
    return (
        "log_density_variance",
        "lag1",
        "fold_1Mb_mean",
        "fold_1Mb_variance",
        "fold_2Mb_mean",
        "fold_2Mb_variance",
        "radius_of_gyration",
    )
