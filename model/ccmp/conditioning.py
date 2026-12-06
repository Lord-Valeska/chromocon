"""Position–Contrast preparation, coarse Matheron sampling, and H1 lifting.

sample_coarse_conditional does not project the draw onto the raw FIT rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from model.bspline import eval_bspline
from model.ccmp.likelihood import isotropic_loglik, prepare_isotropic
from model.ccmp.params import JITTER_KY, JITTER_PRIOR
from model.ccmp.pc_helpers import aggregation_matrix, reduce_rows


def _clusters(g: np.ndarray, threshold: float = 250_000.0) -> list[np.ndarray]:
    if len(g) < 2:
        return []
    groups, current = [], [0]
    for index, gap in enumerate(np.diff(g), start=1):
        if 0 <= gap < threshold:
            current.append(index)
        else:
            if len(current) >= 2:
                groups.append(np.asarray(current))
            current = [index]
    if len(current) >= 2:
        groups.append(np.asarray(current))
    return groups


def _design(knots, sites: np.ndarray) -> np.ndarray:
    from model.bspline import control_count
    knot_t = knots if torch.is_tensor(knots) else torch.tensor(np.asarray(knots), dtype=torch.float64)
    count = control_count(knot_t)
    eye = torch.eye(count, dtype=torch.float64)
    if len(sites) == 0:
        return np.zeros((0, count))
    return eval_bspline(knot_t, eye, torch.tensor(np.asarray(sites), dtype=torch.float64)).detach().cpu().numpy()


def _left_null(matrix: np.ndarray) -> np.ndarray:
    if matrix.shape[1] == 0:
        return np.eye(matrix.shape[0])
    _u, s, vt = np.linalg.svd(matrix, full_matrices=True)
    rank = int(np.sum(s > 1e-8 * s.max())) if s.size else 0
    return _u[:, rank:]


def prepare_conditioning(polymer, g: np.ndarray, y: np.ndarray, local: dict | None = None) -> dict:
    g = np.asarray(g, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(g) == 0:
        return {"kind": "no_anchor", "polymer_n": polymer.n}
    order = np.argsort(g, kind="mergesort")
    g, y = g[order], y[order]
    a0 = _design(polymer.knots, g)
    if local is None:
        projection = np.eye(polymer.n)
        complement = np.zeros((polymer.n, 0))
        knots = np.asarray(polymer.knots.detach().cpu().numpy() if torch.is_tensor(polymer.knots) else polymer.knots)
    else:
        projection = np.asarray(local["P"], dtype=np.float64)
        complement = np.asarray(local["U"], dtype=np.float64)
        knots = np.asarray(local["knots"], dtype=np.float64)
    axi = _design(knots, g) @ complement if complement.shape[1] else np.zeros((len(g), 0))
    q_basis = _left_null(axi)
    stacked = [aggregation_matrix(len(g), _clusters(g))]
    if q_basis.size:
        stacked.append(q_basis.T)
    reduced, target, diagnostics = reduce_rows(np.vstack(stacked), a0, y)
    if float(diagnostics["unrep"]) > 1e-6:
        return {"kind": "unrepresentable", "diagnostics": diagnostics, "g": g, "y": y}
    operator = reduced @ polymer.Ginv
    from model.ccmp.local_geometry import derivative_gram
    hessian = derivative_gram(knots)
    if complement.shape[1]:
        hessian = complement.T @ hessian @ complement
    return {
        "kind": "anchors",
        "g": g,
        "y": y,
        "A0": a0,
        "Axi": axi,
        "P": projection,
        "U": complement,
        "knots": knots,
        "operator": operator,
        "target": target,
        "prepared": prepare_isotropic(operator, target, polymer.w, polymer.mu, polymer.nuclear),
        "diagnostics": diagnostics,
        "hessian": hessian,
    }


def loglik_eta(eta: np.ndarray, case: dict, polymer, jitter: float = JITTER_KY) -> dict:
    return isotropic_loglik(case["prepared"], polymer.scalar_kernel(eta), jitter)


def sample_prior_curve(eta: np.ndarray, polymer, rng: np.random.Generator, jitter: float = JITTER_PRIOR) -> dict:
    kernel = polymer.scalar_kernel(eta) + float(jitter) * np.eye(polymer.n)
    chol = np.linalg.cholesky(0.5 * (kernel + kernel.T))
    lam, rot = np.linalg.eigh(polymer.nuclear)
    axes = []
    for value, mean in zip(lam, rot.T @ polymer.mu):
        latent = chol @ rng.normal(size=polymer.n)
        shift = float(rng.normal(mean, np.sqrt(max(float(value), 0.0))))
        axes.append(latent - polymer.w @ latent + shift)
    values = np.column_stack(axes) @ rot.T
    coeff = polymer.Ginv @ values
    return {"coefficients": coeff, "positions": values, "eta": np.asarray(eta, dtype=np.float64), "kind": "no_anchor"}


def sample_coarse_conditional(eta: np.ndarray, case: dict, polymer, rng: np.random.Generator, jitter: float = JITTER_KY) -> dict:
    """Matheron draw. Does not least-squares the result onto the raw FIT."""
    if case.get("kind") != "anchors":
        raise RuntimeError("coarse conditioning requires representable anchors")
    kernel = polymer.scalar_kernel(eta)
    chol = np.linalg.cholesky(kernel + JITTER_PRIOR * np.eye(polymer.n))
    prepared = case["prepared"]
    axes = []
    compressed = []
    for axis, lam in enumerate(prepared["lam"]):
        cov = prepared["H"] @ kernel @ prepared["H"].T + float(lam) * prepared["vv"]
        cov = 0.5 * (cov + cov.T) + float(jitter) * np.eye(cov.shape[0])
        y = prepared["target_eig"][:, axis]
        z = chol @ rng.normal(size=polymer.n)
        t = float(prepared["mu_eig"][axis] + np.sqrt(max(float(lam), 0.0)) * rng.normal())
        alpha = np.linalg.solve(cov, y - (prepared["H"] @ z + prepared["v"] * t))
        z = z + kernel @ (prepared["H"].T @ alpha)
        t = t + float(lam) * float(prepared["v"] @ alpha)
        compressed.append(float(np.max(np.abs(prepared["H"] @ z + prepared["v"] * t - y))))
        axes.append(z - polymer.w @ z + t)
    values = np.column_stack(axes) @ prepared["rot"].T
    coarse = polymer.Ginv @ values
    return {
        "coarse": coarse,
        "eta": np.asarray(eta, dtype=np.float64),
        "compressed_residual_um": float(max(compressed)),
        "jitter_ky": float(jitter),
        "jitter_prior": JITTER_PRIOR,
        "raw_fit_projected": False,
    }


def lift_full_curve(coarse: np.ndarray, case: dict) -> dict:
    from model.ccmp.local_geometry import minimum_correction
    residual = case["y"] - case["A0"] @ coarse
    if case["U"].shape[1]:
        xi, correction_residual = minimum_correction(case["hessian"], case["Axi"], residual)
    else:
        xi = np.zeros((0, 3))
        correction_residual = float(np.max(np.abs(residual))) if residual.size else 0.0
    curve = case["P"] @ coarse + case["U"] @ xi
    pred = _design(case["knots"], case["g"]) @ curve
    return {
        "curve": curve,
        "coarse": coarse,
        "xi": xi,
        "correction_residual_um": float(correction_residual),
        "hard_fit_residual_um": float(np.max(np.abs(pred - case["y"]))),
    }
