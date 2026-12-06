"""Full 3-axis population law on refined spline coefficients.

The density, the sampler, and the contact map all use the same flattened
coefficient vector. Ordering is curve, then control, then Cartesian axis.
This module does not read checkpoints or Hi-C counts.
"""

from __future__ import annotations

import math

import torch

from model.bspline import control_count, domain_quadrature, eval_bspline
from model.round3.r3p1_law import poisson_logp


def coefficient_index(curve: int, control: int, axis: int, n_coeff: int, n_axes: int = 3) -> int:
    return (curve * n_coeff + control) * n_axes + axis


class StructuredGaussian3D(torch.nn.Module):
    """z = mu + s * eps + loading @ g, with g a k-dimensional standard normal.

    Covariance diag(s^2) + loading loading^T is SPD whenever every scale is positive.
    The factor is shared across curves and axes, so cross-axis and cross-curve
    covariance are present when the corresponding loadings are nonzero.
    """

    def __init__(self, n_curves: int, n_coeff: int, n_axes: int = 3, rank: int = 2):
        super().__init__()
        self.n_curves = int(n_curves)
        self.n_coeff = int(n_coeff)
        self.n_axes = int(n_axes)
        self.rank = int(rank)
        self.dimension = self.n_curves * self.n_coeff * self.n_axes
        self.mu = torch.nn.Parameter(torch.zeros(self.dimension, dtype=torch.float64))
        self.log_scale = torch.nn.Parameter(torch.full((self.dimension,), -1.5, dtype=torch.float64))
        self.loading = torch.nn.Parameter(torch.zeros(self.dimension, self.rank, dtype=torch.float64))

    def scale(self, multiplier: torch.Tensor | None = None) -> torch.Tensor:
        value = torch.exp(self.log_scale).clamp_min(1e-6)
        if multiplier is not None:
            value = value * multiplier
        return value

    def sample(self, n: int, generator: torch.Generator | None = None, multiplier: torch.Tensor | None = None) -> torch.Tensor:
        eps = torch.randn(n, self.dimension, dtype=torch.float64, generator=generator)
        latent = torch.randn(n, self.rank, dtype=torch.float64, generator=generator)
        return self.mu + eps * self.scale(multiplier) + latent @ self.loading.T

    def _woodbury(self, residual: torch.Tensor, multiplier: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        variance = self.scale(multiplier) ** 2
        squeezed = residual.ndim == 1
        if squeezed:
            residual = residual.unsqueeze(0)
        inv_residual = residual / variance
        projected = inv_residual @ self.loading
        gram = torch.eye(self.rank, dtype=residual.dtype, device=residual.device)
        gram = gram + (self.loading / variance.unsqueeze(-1)).transpose(0, 1) @ self.loading
        solved = torch.linalg.solve(gram, projected.transpose(0, 1)).transpose(0, 1)
        quad = torch.sum(residual * inv_residual, dim=-1) - torch.sum(projected * solved, dim=-1)
        if squeezed:
            quad = quad.squeeze(0)
        logdet = torch.sum(torch.log(variance)) + torch.linalg.slogdet(gram)[1]
        return quad, logdet

    def log_prob(self, z: torch.Tensor, multiplier: torch.Tensor | None = None) -> torch.Tensor:
        residual = z - self.mu
        quad, logdet = self._woodbury(residual, multiplier)
        return -0.5 * (quad + logdet + self.dimension * math.log(2.0 * math.pi))

    def covariance(self, multiplier: torch.Tensor | None = None) -> torch.Tensor:
        variance = self.scale(multiplier) ** 2
        return torch.diag(variance) + self.loading @ self.loading.T

    def entropy(self, multiplier: torch.Tensor | None = None) -> torch.Tensor:
        variance = self.scale(multiplier) ** 2
        gram = torch.eye(self.rank, dtype=variance.dtype) + (self.loading / variance.unsqueeze(-1)).T @ self.loading
        logdet = torch.sum(torch.log(variance)) + torch.linalg.slogdet(gram)[1]
        return 0.5 * (self.dimension * (1.0 + math.log(2.0 * math.pi)) + logdet)

    def reshape_coeff(self, flat: torch.Tensor) -> torch.Tensor:
        """Return (..., n_curves, n_coeff, 3)."""
        return flat.reshape(flat.shape[:-1] + (self.n_curves, self.n_coeff, self.n_axes))


def gaussian_kl(mean_q, cov_q, mean_p, cov_p) -> torch.Tensor:
    """KL of two nondegenerate Gaussians. Uses solves and log-determinants."""
    dim = mean_q.shape[-1]
    chol_p = torch.linalg.cholesky(cov_p)
    chol_q = torch.linalg.cholesky(cov_q)
    solved = torch.cholesky_solve(cov_q, chol_p)
    logdet = 2.0 * (torch.sum(torch.log(torch.diagonal(chol_p))) - torch.sum(torch.log(torch.diagonal(chol_q))))
    delta = (mean_p - mean_q).unsqueeze(-1)
    quad = torch.cholesky_solve(delta, chol_p).squeeze(-1) @ (mean_p - mean_q)
    return 0.5 * (torch.trace(solved) + quad - dim + logdet)


def expected_gaussian_kernel(mean: torch.Tensor, covariance: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """E[exp(-||D||^2 / (2 sigma^2))] for D ~ N(mean, covariance) in R^3.

    mean has shape (..., 3) and covariance has shape (..., 3, 3).
    The determinant and the quadratic form use slogdet and solve.
    """
    eye = torch.eye(3, dtype=mean.dtype, device=mean.device)
    sigma2 = sigma ** 2
    scale = eye + covariance / sigma2
    _, logdet = torch.linalg.slogdet(scale)
    solved = torch.linalg.solve(sigma2 * eye + covariance, mean.unsqueeze(-1)).squeeze(-1)
    quad = torch.sum(mean * solved, dim=-1)
    return torch.exp(-0.5 * logdet - 0.5 * quad)


def isotropic_kernel(distance_sq: torch.Tensor, variance: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    sigma2 = sigma ** 2
    scale = 1.0 + variance / sigma2
    return scale ** (-1.5) * torch.exp(-distance_sq / (2.0 * (sigma2 + variance)))


def basis_matrix(knots: torch.Tensor, sites: torch.Tensor) -> torch.Tensor:
    """Rows are sites, columns are cubic basis functions. Shape (n_sites, n_coeff)."""
    n_coeff = control_count(knots, 3)
    eye = torch.eye(n_coeff, dtype=knots.dtype, device=knots.device)
    return eval_bspline(knots, eye, sites, 3)


def quadrature_sites(start: float, stop: float, panel: float, order: int) -> tuple[torch.Tensor, torch.Tensor]:
    nodes, weights = domain_quadrature(start, stop, panel, order, torch.float64, "cpu")
    return nodes, weights


def _factor_fields(law: StructuredGaussian3D, multiplier: torch.Tensor | None = None):
    scale = law.scale(multiplier).reshape(law.n_curves, law.n_coeff, law.n_axes)
    loading = law.loading.reshape(law.n_curves, law.n_coeff, law.n_axes, law.rank)
    mean = law.mu.reshape(law.n_curves, law.n_coeff, law.n_axes)
    return mean, scale, loading


def _locus_features(basis: torch.Tensor, mean, scale, loading):
    """basis is (n_sites, n_coeff). Returns mean (curve, site, 3), diag var, low-rank factors."""
    loc_mean = torch.einsum("sj,cja->csa", basis, mean)
    loc_var = torch.einsum("sj,cja,sj->csa", basis, scale ** 2, basis)
    loc_factor = torch.einsum("sj,cjar->csar", basis, loading)
    return loc_mean, loc_var, loc_factor


def displacement_grid(law: StructuredGaussian3D, basis_s, basis_t, curve_h: int, curve_k: int, basis_transform: torch.Tensor | None = None, multiplier: torch.Tensor | None = None):
    """Mean and 3x3 covariance of Γ_h(s)-Γ_k(t) on a site grid.

    basis_transform maps original coefficients to the coordinates in which
    `law` is parameterized. It is the identity when the fine-scale gauge is 1.
    """
    if basis_transform is not None:
        # Γ = b · (M a) = (b M) · a, with a the coefficient vector of `law`.
        basis_s = basis_s @ basis_transform
        basis_t = basis_t @ basis_transform
    mean, scale, loading = _factor_fields(law, multiplier)
    mean_s, var_s, factor_s = _locus_features(basis_s, mean, scale, loading)
    mean_t, var_t, factor_t = _locus_features(basis_t, mean, scale, loading)
    dmean = mean_s[curve_h, :, None, :] - mean_t[curve_k, None, :, :]
    var = torch.zeros(basis_s.shape[0], basis_t.shape[0], 3, 3, dtype=basis_s.dtype)
    for axis in range(3):
        var[:, :, axis, axis] = var_s[curve_h, :, axis, None] + var_t[curve_k, None, :, axis]
        if curve_h == curve_k:
            cross = torch.einsum("sj,j,tj->st", basis_s, scale[curve_h, :, axis] ** 2, basis_t)
            var[:, :, axis, axis] = var[:, :, axis, axis] - 2.0 * cross
    rank_s = factor_s[curve_h]
    rank_t = factor_t[curve_k]
    self_s = torch.einsum("sar,scr->sac", rank_s, rank_s)[:, None, :, :]
    self_t = torch.einsum("tar,tcr->tac", rank_t, rank_t)[None, :, :, :]
    cross_st = torch.einsum("sar,tcr->stac", rank_s, rank_t)
    low = self_s + self_t - cross_st - cross_st.transpose(-1, -2)
    covariance = var + low
    covariance = 0.5 * (covariance + covariance.transpose(-1, -2))
    return dmean, covariance


def integrate_pair(law, basis_s, weight_s, basis_t, weight_t, curve_h, curve_k, sigma, basis_transform=None, multiplier=None) -> torch.Tensor:
    dmean, covariance = displacement_grid(law, basis_s, basis_t, curve_h, curve_k, basis_transform, multiplier)
    kernel = expected_gaussian_kernel(dmean, covariance, sigma)
    return torch.sum(kernel * weight_s[:, None] * weight_t[None, :])


def pair_integral(law, knots, interval_a, interval_b, pairs, sigma, panel, order, basis_transform=None, multiplier=None) -> torch.Tensor:
    nodes_a, weights_a = quadrature_sites(*interval_a, panel, order)
    nodes_b, weights_b = quadrature_sites(*interval_b, panel, order)
    basis_a = basis_matrix(knots, nodes_a)
    basis_b = basis_matrix(knots, nodes_b)
    total = torch.zeros((), dtype=torch.float64)
    for left, right in pairs:
        total = total + integrate_pair(
            law, basis_a, weights_a, basis_b, weights_b, left, right, sigma, basis_transform, multiplier
        )
    return total


def monte_carlo_pair(law, knots, interval_a, interval_b, pairs, sigma, panel, order, n_samples: int, generator, basis_transform=None, multiplier=None):
    nodes_a, weights_a = quadrature_sites(*interval_a, panel, order)
    nodes_b, weights_b = quadrature_sites(*interval_b, panel, order)
    basis_a = basis_matrix(knots, nodes_a)
    basis_b = basis_matrix(knots, nodes_b)
    if basis_transform is not None:
        basis_a = basis_a @ basis_transform
        basis_b = basis_b @ basis_transform
    draws = law.sample(n_samples, generator, multiplier)
    totals = []
    sig2 = sigma.detach() ** 2
    for draw in draws:
        coeff = draw.reshape(law.n_curves, law.n_coeff, law.n_axes)
        gamma_a = torch.einsum("sj,cja->csa", basis_a, coeff)
        gamma_b = torch.einsum("tj,cja->cta", basis_b, coeff)
        total = torch.zeros((), dtype=torch.float64)
        for left, right in pairs:
            delta = gamma_a[left, :, None, :] - gamma_b[right, None, :, :]
            kernel = torch.exp(-torch.sum(delta ** 2, dim=-1) / (2.0 * sig2))
            total = total + torch.sum(kernel * weights_a[:, None] * weights_b[None, :])
        totals.append(total)
    stacked = torch.stack(totals)
    stderr = stacked.std(unbiased=True) / math.sqrt(stacked.numel())
    return stacked.mean(), stderr, stacked


def audit_p1_shapes() -> dict:
    """Runtime shapes of the frozen P1 objects. Does not refit them."""
    from model.round3.r3p1_joint import _controls_from
    from model.round3.r3p1_law import DiagRank1Gaussian

    law = DiagRank1Gaussian(63)
    draw = law.sample(4)
    controls = _controls_from(law.mu[:21])
    return {
        "status": "INCONSISTENT_WITH_FULL_3D",
        "law_class": "DiagRank1Gaussian",
        "configured_dimension": 63,
        "sample_shape": list(draw.shape),
        "log_prob_shape": list(law.log_prob(draw).shape),
        "covariance_shape": list(law.covariance().shape),
        "axes_carried_by_density": 1,
        "controls_from_mu_shape": list(controls.shape),
        "controls_y_abs_sum": float(controls[:, 1].abs().sum()),
        "controls_z_abs_sum": float(controls[:, 2].abs().sum()),
        "contact_formula": "isotropic scalar variance; y and z are not coordinates of this density",
        "fish_and_image_use_controls_from": True,
        "same_189d_random_variable": False,
    }


def poisson_nll(counts: torch.Tensor, rates: torch.Tensor) -> torch.Tensor:
    return -torch.sum(poisson_logp(counts, rates))
