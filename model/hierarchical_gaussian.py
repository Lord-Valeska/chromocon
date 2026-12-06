"""Polymer-compatible Gaussian on one hierarchical spline.

The quadratic form is the Round 4 fluctuation regularity prior. Synthetic
tau values are for numerical checks only. This module does not train and
does not read held-out coordinates.
"""

from __future__ import annotations

import torch

from model.bspline import eval_bspline, eval_derivative, eval_second_derivative, quadrature
from model.hierarchical_spline import apply_levels

SYNTHETIC_TAU = (1.0, 0.05, 0.01)


def basis_matrices(knots, sites):
    count = int(knots.numel() - 4)
    eye = torch.eye(count, dtype=torch.float64)
    return (
        eval_bspline(knots, eye, sites, 3),
        eval_derivative(knots, eye, sites, 3),
        eval_second_derivative(knots, eye, sites, 3),
    )


def gram_matrices(knots: torch.Tensor) -> dict[str, torch.Tensor]:
    """Exact Gauss integration of B-spline Gram blocks on knot spans."""
    sites, weights = quadrature(knots, 4, 3, None)
    value, first, second = basis_matrices(knots, sites)
    def gram(matrix):
        weighted = matrix * weights.unsqueeze(-1)
        return matrix.transpose(0, 1) @ weighted
    return {"G0": gram(value), "G1": gram(first), "G2": gram(second)}


def scalar_precision(grams: dict[str, torch.Tensor], tau) -> torch.Tensor:
    tau0, tau1, tau2 = tau
    return tau0 * grams["G0"] + tau1 * grams["G1"] + tau2 * grams["G2"]


def dense_map(hierarchy) -> torch.Tensor:
    """Square T with theta = T z, z stacked as theta0, xi1, xi2."""
    count = hierarchy.n_fine
    columns = []
    for index in range(hierarchy.n_coarse):
        theta0 = torch.zeros((hierarchy.n_coarse, 1), dtype=torch.float64)
        theta0[index, 0] = 1.0
        columns.append(apply_levels(hierarchy, theta0, [torch.zeros((level.complement.shape[1], 1), dtype=torch.float64) for level in hierarchy.levels]))
    for level_index, level in enumerate(hierarchy.levels):
        for index in range(level.complement.shape[1]):
            theta0 = torch.zeros((hierarchy.n_coarse, 1), dtype=torch.float64)
            xis = [torch.zeros((item.complement.shape[1], 1), dtype=torch.float64) for item in hierarchy.levels]
            xis[level_index][index, 0] = 1.0
            columns.append(apply_levels(hierarchy, theta0, xis))
    return torch.cat(columns, dim=1)


def factor(hierarchy, tau=SYNTHETIC_TAU):
    grams = gram_matrices(hierarchy.fine_knots)
    precision = scalar_precision(grams, tau)
    chol = torch.linalg.cholesky(precision)
    sign, logabsdet = torch.linalg.slogdet(precision)
    if float(sign) <= 0:
        raise RuntimeError("scalar precision is not positive definite")
    mapping = dense_map(hierarchy)
    mapped = mapping.transpose(0, 1) @ precision @ mapping
    mapped_sign, mapped_logdet = torch.linalg.slogdet(mapped)
    jacobian = sum(level.logabsdet for level in hierarchy.levels)
    return {
        "grams": grams,
        "precision": precision,
        "chol": chol,
        "logdet": float(logabsdet),
        "mapping": mapping,
        "mapped_precision": mapped,
        "mapped_logdet": float(mapped_logdet),
        "jacobian_logabsdet": float(jacobian),
        "logdet_identity_error": abs(float(mapped_logdet) - (float(logabsdet) + 2.0 * float(jacobian))),
    }


def kl_same_dimension(mean_q, precision_q, mean_p, precision_p) -> torch.Tensor:
    """KL of N(mean_q, Pq^{-1}) against N(mean_p, Pp^{-1})."""
    dimension = mean_q.numel()
    chol_q = torch.linalg.cholesky(precision_q)
    chol_p = torch.linalg.cholesky(precision_p)
    logdet_q = 2.0 * torch.log(torch.diagonal(chol_q)).sum()
    logdet_p = 2.0 * torch.log(torch.diagonal(chol_p)).sum()
    solved = torch.cholesky_solve(precision_p, chol_q)
    trace = torch.trace(solved)
    delta = (mean_q - mean_p).reshape(-1, 1)
    quad = (delta.transpose(0, 1) @ precision_p @ delta).reshape(())
    return 0.5 * (trace + quad - dimension + logdet_q - logdet_p)


def schur_marginal(precision: torch.Tensor, coarse: int) -> torch.Tensor:
    """Covariance of the first coordinates, from the joint precision."""
    covariance = torch.cholesky_inverse(torch.linalg.cholesky(precision))
    return covariance[:coarse, :coarse]


def energy_restriction(precision: torch.Tensor, coarse: int) -> torch.Tensor:
    return precision[:coarse, :coarse]


def conditional_precision(precision: torch.Tensor, coarse: int) -> torch.Tensor:
    block = precision[coarse:, coarse:]
    cross = precision[coarse:, :coarse]
    parent = precision[:coarse, :coarse]
    return block - cross @ torch.linalg.solve(parent, cross.transpose(0, 1))


def woodbury_covariance_logdet(precision_logdet: float, factor_gram: torch.Tensor) -> float:
    """log|K^{-1}+FF^T| = -log|K| + log|I+F^T K F|.

    `factor_gram` is F^T K F. An empty factor is the rank-0 production case.
    The 36186-dimensional covariance is not assembled.
    """
    if factor_gram.numel() == 0:
        return -float(precision_logdet)
    eye = torch.eye(factor_gram.shape[0], dtype=factor_gram.dtype, device=factor_gram.device)
    sign, extra = torch.linalg.slogdet(eye + factor_gram)
    if float(sign) <= 0:
        raise RuntimeError("low-rank covariance update is not positive definite")
    return -float(precision_logdet) + float(extra)


def dense_covariance_logdet(precision: torch.Tensor, factor: torch.Tensor) -> float:
    """Reference log-determinant for a small matrix. Not used at 36,186 dimensions."""
    chol = torch.linalg.cholesky(precision)
    inverse = torch.cholesky_inverse(chol)
    if factor.numel() == 0:
        covariance = inverse
    else:
        covariance = inverse + factor @ factor.transpose(0, 1)
    sign, logdet = torch.linalg.slogdet(covariance)
    if float(sign) <= 0:
        raise RuntimeError("covariance is not positive definite")
    return float(logdet)


def position_covariance(chol: torch.Tensor, basis_s: torch.Tensor, basis_t: torch.Tensor) -> torch.Tensor:
    """Cov(B(s)θ, B(t)θ) using K^{-1} solves. basis rows are controls."""
    solved = torch.cholesky_solve(basis_t.transpose(0, 1), chol)
    return basis_s @ solved


def spatial_quadratic(scalar_precision: torch.Tensor, controls: torch.Tensor) -> torch.Tensor:
    """Σ_i,j K_ij u_i·u_j. A common rotation of every control leaves this unchanged."""
    return torch.sum(controls * (scalar_precision @ controls))
