"""Normalized structured Gaussian on refined spline coefficients. Not a real-data fit."""

from __future__ import annotations

import math

import torch

from model.bspline import control_count, domain_quadrature, eval_bspline
from model.genome import HG38_CHROMOSOME_LENGTHS, copy_count
from model.hic_forward import diploid_copy_pairs
from model.round2.unified.gaussian_hic import expected_kernel_isotropic


class DiagRank1Gaussian(torch.nn.Module):
    """z = mu + s * eps + w * g, with one shared standard normal g.

    Covariance is diagonal plus a rank-one spike. The spike is the cross-curve coupling.
    """

    def __init__(self, dimension: int):
        super().__init__()
        self.dimension = int(dimension)
        self.mu = torch.nn.Parameter(torch.zeros(dimension, dtype=torch.float64))
        self.log_scale = torch.nn.Parameter(torch.full((dimension,), -1.0, dtype=torch.float64))
        self.loading = torch.nn.Parameter(torch.zeros(dimension, dtype=torch.float64))

    def scale(self) -> torch.Tensor:
        return torch.exp(self.log_scale).clamp_min(1e-6)

    def sample(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        eps = torch.randn(n, self.dimension, dtype=torch.float64, generator=generator)
        shared = torch.randn(n, 1, dtype=torch.float64, generator=generator)
        return self.mu + eps * self.scale() + shared * self.loading

    def _precision_quadratic(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        variance = self.scale() ** 2
        inv = residual / variance
        spike = torch.sum(self.loading * inv, dim=-1, keepdim=True)
        denom = 1.0 + torch.sum(self.loading ** 2 / variance)
        quad = torch.sum(residual * inv, dim=-1) - (spike.squeeze(-1) ** 2) / denom
        logdet = torch.sum(torch.log(variance)) + torch.log(denom)
        return quad, logdet

    def log_prob(self, z: torch.Tensor) -> torch.Tensor:
        residual = z - self.mu
        quad, logdet = self._precision_quadratic(residual)
        return -0.5 * (quad + logdet + self.dimension * math.log(2.0 * math.pi))

    def covariance(self) -> torch.Tensor:
        scale = self.scale()
        return torch.diag(scale ** 2) + torch.outer(self.loading, self.loading)


def gaussian_kl(mean_q, cov_q, mean_p, cov_p) -> torch.Tensor:
    """KL of two full-rank Gaussians. Singular inputs are refused."""
    dim = mean_q.shape[0]
    sol = torch.linalg.solve(cov_p, cov_q)
    logdet = torch.linalg.slogdet(cov_p)[1] - torch.linalg.slogdet(cov_q)[1]
    delta = mean_p - mean_q
    quad = delta @ torch.linalg.solve(cov_p, delta)
    return 0.5 * (torch.trace(sol) + quad - dim + logdet)


def contact_expectation_isotropic(distance_sq: torch.Tensor, variance: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    sigma2 = sigma ** 2
    scale = 1.0 + variance / sigma2
    return scale ** (-1.5) * torch.exp(-distance_sq / (2.0 * (sigma2 + variance)))


def basis_at(knots: torch.Tensor, sites: torch.Tensor) -> torch.Tensor:
    n_controls = control_count(knots, 3)
    # control_count for degree 3 is n_knots - degree - 1 = n_knots - 4
    rows = []
    for index in range(n_controls):
        controls = torch.zeros((n_controls, 1), dtype=knots.dtype)
        controls[index, 0] = 1.0
        rows.append(eval_bspline(knots, controls, sites, 3).reshape(-1))
    return torch.stack(rows, dim=0)


def copy_layout() -> dict:
    return {
        "n_curves": sum(copy_count(name) for name in HG38_CHROMOSOME_LENGTHS),
        "chr21_same_interval": diploid_copy_pairs("chr21", "chr21", same_interval=True),
        "chr21_different_intervals": diploid_copy_pairs("chr21", "chr21", same_interval=False),
        "chr21_chr22": diploid_copy_pairs("chr21", "chr22", same_interval=False),
        "chrX_chrY": diploid_copy_pairs("chrX", "chrY", same_interval=False),
        "mass_bp": sum(copy_count(name) * (length - 1) for name, length in HG38_CHROMOSOME_LENGTHS.items()),
    }


def quadrature_pair(start_a, stop_a, start_b, stop_b, panel=500_000.0, order=2):
    nodes_a, weights_a = domain_quadrature(start_a, stop_a, panel, order, torch.float64, "cpu")
    nodes_b, weights_b = domain_quadrature(start_b, stop_b, panel, order, torch.float64, "cpu")
    return nodes_a, weights_a, nodes_b, weights_b


def scalar_displacement_moments(basis_s, basis_t, mean, covariance) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and variance of one Cartesian component of Γ(s)-Γ(t)."""
    delta_basis = basis_s - basis_t
    # For a row basis vector b, var(b·A) = b^T Σ b.
    mean_d = delta_basis @ mean
    variance = torch.einsum("si,ij,sj->s", delta_basis, covariance, delta_basis)
    return mean_d, variance


def poisson_logp(count: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
    return count * torch.log(rate) - rate - torch.lgamma(count + 1.0)


def gamma_poisson_covariance(shape: float, rate: float, lambda_1: float, lambda_2: float) -> float:
    """Two Poisson counts sharing u ~ Gamma(shape, rate). Covariance is Var(u) λ1 λ2."""
    variance_u = shape / rate ** 2
    return variance_u * lambda_1 * lambda_2


def complement_scaled_covariance(covariance, n_curves: int, n_coeff: int, complement, scale: torch.Tensor) -> torch.Tensor:
    """Map A = P a + R ξ to A' = P a + R (scale ξ). scale=1 leaves covariance unchanged.

    R is orthonormal, so the Euclidean projector onto the complement is R R^T.
    """
    eye = torch.eye(n_coeff, dtype=covariance.dtype, device=covariance.device)
    transport = eye + (scale - 1.0) * (complement @ complement.T)
    blocks = []
    for left in range(n_curves):
        row = []
        for right in range(n_curves):
            sl = slice(left * n_coeff, (left + 1) * n_coeff)
            sr = slice(right * n_coeff, (right + 1) * n_coeff)
            row.append(transport @ covariance[sl, sr] @ transport.T)
        blocks.append(torch.cat(row, dim=1))
    return torch.cat(blocks, dim=0)


def negative_binomial_pmf(count: int, shape: float, rate: float, lam: float) -> float:
    """Marginal PMF of Poisson(u λ) with u ~ Gamma(shape, rate)."""
    logp = (
        math.lgamma(count + shape)
        - math.lgamma(count + 1)
        - math.lgamma(shape)
        + shape * math.log(rate / (rate + lam))
        + count * math.log(lam / (rate + lam))
    )
    return math.exp(logp)


def _shared_joint_pmf(k: int, m: int, shape: float, rate: float, lam_1: float, lam_2: float) -> float:
    total = k + m
    lam = lam_1 + lam_2
    logp = (
        math.lgamma(total + shape)
        - math.lgamma(k + 1)
        - math.lgamma(m + 1)
        - math.lgamma(shape)
        + shape * math.log(rate / (rate + lam))
        + k * math.log(lam_1 / (rate + lam))
        + m * math.log(lam_2 / (rate + lam))
    )
    return math.exp(logp)


def shared_gamma_contracts(shape: float = 2.0, rate: float = 1.0, n: int = 4) -> dict:
    """Exact shared-u identities, plus the independent-gamma counterexample.

    One shared gamma inside a group keeps the conditional allocation multinomial.
    Independent gammas do not. Two groups that share one gamma have correlated totals,
    so the product of their marginal negative-binomial PMFs is not the joint.
    """
    lam_1, lam_2 = 3.0, 4.0
    shared = []
    independent = []
    total_shared = 0.0
    total_independent = 0.0
    proportion = lam_1 / (lam_1 + lam_2)
    for k in range(n + 1):
        shared_mass = _shared_joint_pmf(k, n - k, shape, rate, lam_1, lam_2)
        indep_mass = negative_binomial_pmf(k, shape, rate, lam_1) * negative_binomial_pmf(n - k, shape, rate, lam_2)
        shared.append(shared_mass)
        independent.append(indep_mass)
        total_shared += shared_mass
        total_independent += indep_mass
    shared_gap = 0.0
    independent_gap = 0.0
    for k in range(n + 1):
        binomial = math.comb(n, k) * proportion ** k * (1.0 - proportion) ** (n - k)
        shared_gap = max(shared_gap, abs(shared[k] / total_shared - binomial))
        independent_gap = max(independent_gap, abs(independent[k] / total_independent - binomial))
    group_a, group_b = lam_1 + lam_2, 5.0
    joint = _shared_joint_pmf(1, 1, shape, rate, group_a, group_b)
    product = negative_binomial_pmf(1, shape, rate, group_a) * negative_binomial_pmf(1, shape, rate, group_b)
    return {
        "shared_conditional_tv_to_binomial": shared_gap,
        "independent_gamma_conditional_tv_to_binomial": independent_gap,
        "two_group_covariance": gamma_poisson_covariance(shape, rate, group_a, group_b),
        "shared_two_group_joint_pmf_1_1": joint,
        "product_of_marginal_nb_pmf_1_1": product,
        "product_minus_joint": product - joint,
    }


def valid_zero_versus_invalid(rate_valid_zero: float = 1.5, invalid_count: float = 5.0, invalid_rate: float = 9.0) -> dict:
    """A stored zero on a legal pair stays in the Poisson likelihood. An illegal pair is omitted."""
    valid_counts = torch.tensor([0.0, 2.0], dtype=torch.float64)
    valid_rates = torch.tensor([rate_valid_zero, 0.4], dtype=torch.float64)
    kept = torch.sum(poisson_logp(valid_counts, valid_rates))
    leaked = kept + poisson_logp(torch.tensor(invalid_count, dtype=torch.float64), torch.tensor(invalid_rate, dtype=torch.float64))
    return {
        "valid_zero_logp": float(poisson_logp(torch.tensor(0.0, dtype=torch.float64), torch.tensor(rate_valid_zero, dtype=torch.float64))),
        "masked_logp": float(kept),
        "logp_if_invalid_pair_were_included": float(leaked),
    }
