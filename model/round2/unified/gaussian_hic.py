"""Analytic Gaussian-contact expectation for a continuous Matérn reference.

If D ~ N(d, Σ) in R^3 and K_σ(D) = exp(-||D||^2 / (2σ^2)), then

    E[K_σ(D)] = det(I + Σ/σ^2)^{-1/2} exp(-1/2 d^T (σ^2 I + Σ)^{-1} d).

Same-copy covariance uses k(s,s)+k(t,t)-2k(s,t). Independent copies use
k(s,s)+k(t,t) and zero cross-covariance. This is the Gaussian baseline.
A non-Gaussian tilt from SDF, steric, or DAPI is not covered by the identity.
"""

from __future__ import annotations

import numpy as np
import torch

from model.hic_forward import diploid_copy_pairs
from model.round2.contract import HIC_OPPORTUNITY_FACTOR_BP2
from model.round2.r2l_kernel import matern52
from model.round2.unified.contract import CONTACT_SIGMA_UM


def expected_kernel(mean_um: np.ndarray, covariance_um2: np.ndarray, sigma_um: float) -> float:
    mean = np.asarray(mean_um, dtype=np.float64).reshape(3)
    covariance = np.asarray(covariance_um2, dtype=np.float64).reshape(3, 3)
    eye = np.eye(3, dtype=np.float64)
    scale = eye + covariance / float(sigma_um) ** 2
    _, logdet = np.linalg.slogdet(scale)
    precision = np.linalg.inv(float(sigma_um) ** 2 * eye + covariance)
    quadratic = float(mean @ precision @ mean)
    return float(np.exp(-0.5 * logdet) * np.exp(-0.5 * quadratic))


def expected_kernel_isotropic(distance_sq: float, tau2: float, sigma_um: float) -> float:
    sigma2 = float(sigma_um) ** 2
    scale = 1.0 + float(tau2) / sigma2
    amplitude = scale ** (-1.5)
    return float(amplitude * np.exp(-float(distance_sq) / (2.0 * (sigma2 + float(tau2)))))


def same_copy_variance(s_bp: float, t_bp: float) -> float:
    """Variance of one coordinate of Γ(s)-Γ(t) for one Matérn-5/2 draw."""
    left = float(matern52([s_bp], [s_bp])[0, 0])
    right = float(matern52([t_bp], [t_bp])[0, 0])
    cross = float(matern52([s_bp], [t_bp])[0, 0])
    return left + right - 2.0 * cross


def independent_copy_variance(s_bp: float, t_bp: float) -> float:
    """Two independent draws. Cross-covariance is zero by this baseline."""
    return float(matern52([s_bp], [s_bp])[0, 0] + matern52([t_bp], [t_bp])[0, 0])


def expected_kernel_torch(distance_sq: torch.Tensor, tau2: torch.Tensor, sigma_um: float) -> torch.Tensor:
    sigma2 = float(sigma_um) ** 2
    scale = 1.0 + tau2 / sigma2
    return scale ** (-1.5) * torch.exp(-distance_sq / (2.0 * (sigma2 + tau2)))


def pair_expectation(mean_a: torch.Tensor, mean_b: torch.Tensor, sites_a, sites_b, same_copy: bool, sigma_um: float = CONTACT_SIGMA_UM) -> torch.Tensor:
    """Quadrature-ready tensor of E[K] on a genomic grid. Differentiable in the means."""
    sites_a = np.asarray(sites_a, dtype=np.float64).reshape(-1)
    sites_b = np.asarray(sites_b, dtype=np.float64).reshape(-1)
    variance = np.empty((sites_a.size, sites_b.size), dtype=np.float64)
    for i, s in enumerate(sites_a):
        for j, t in enumerate(sites_b):
            variance[i, j] = same_copy_variance(s, t) if same_copy else independent_copy_variance(s, t)
    tau2 = torch.as_tensor(variance, dtype=mean_a.dtype, device=mean_a.device)
    distance_sq = torch.sum((mean_a[:, None, :] - mean_b[None, :, :]) ** 2, dim=-1)
    return expected_kernel_torch(distance_sq, tau2, sigma_um)


def integrate_expectation(mean_a, mean_b, sites_a, weights_a, sites_b, weights_b, same_copy: bool, sigma_um: float = CONTACT_SIGMA_UM) -> torch.Tensor:
    kernel = pair_expectation(mean_a, mean_b, sites_a, sites_b, same_copy, sigma_um)
    wa = torch.as_tensor(weights_a, dtype=mean_a.dtype, device=mean_a.device)
    wb = torch.as_tensor(weights_b, dtype=mean_b.dtype, device=mean_b.device)
    return torch.sum(kernel * wa[:, None] * wb[None, :])


def unphased_interval_expectation(curves, chromosome_a, chromosome_b, interval_a, interval_b, panel_bp: float, sigma_um: float = CONTACT_SIGMA_UM) -> dict:
    """Sum E[K] over the existing diploid copy rule. Opportunity factor stays outside."""
    from model.bspline import domain_quadrature

    def nodes(curve, interval):
        start = max(float(interval[0]), curve.s_min)
        stop = min(float(interval[1]), curve.s_max)
        sites, weights = domain_quadrature(start, stop, panel_bp, 2, curve.controls.dtype, curve.controls.device)
        return sites, weights, curve.evaluate(sites)

    same_chromosome = chromosome_a == chromosome_b
    same_interval = same_chromosome and abs(interval_a[0] - interval_b[0]) < 1.0 and abs(interval_a[1] - interval_b[1]) < 1.0
    pairs = diploid_copy_pairs(chromosome_a, chromosome_b, same_interval=same_interval)
    total = None
    for copy_a, copy_b in pairs:
        curve_a = curves.curve(chromosome_a, copy_a)
        curve_b = curves.curve(chromosome_b, copy_b)
        sites_a, weights_a, mean_a = nodes(curve_a, interval_a)
        sites_b, weights_b, mean_b = nodes(curve_b, interval_b)
        value = integrate_expectation(mean_a, mean_b, sites_a.detach().cpu().numpy(), weights_a, sites_b.detach().cpu().numpy(), weights_b, copy_a == copy_b and same_chromosome, sigma_um)
        total = value if total is None else total + value
    bare = total
    return {
        "bare_bp2": bare,
        "per_10kb2": bare / HIC_OPPORTUNITY_FACTOR_BP2,
        "n_pairs": len(pairs),
        "pairs": pairs,
        "sigma_um": sigma_um,
        "gaussian_baseline_only": True,
    }


def quadrature_convergence() -> dict:
    """Legacy equal-weight linspace on one 4 Mb square. Not Gauss-Legendre.

    Round 2-N reported the 8-versus-16 relative gap from this rule. The
    spacing is (length-1)/(count-1) while each weight is (length-1)/count,
    and the same-copy ridge sits inside the square. The number is kept so
    the old report stays reproducible. Acceptance uses composite Gauss in
    hic_certificate.py. This is not a biological calibration.
    """
    sigma = CONTACT_SIGMA_UM
    length = 4_000_000.0

    def integrate(count: int) -> float:
        sites = np.linspace(1.0, length, count)
        weights = np.full(count, (length - 1.0) / count)
        mean = torch.zeros((count, 3), dtype=torch.float64)
        mean[:, 0] = torch.linspace(0.0, 1.0, count)
        value = integrate_expectation(mean, mean, sites, weights, sites, weights, True, sigma)
        return float(value.detach())

    coarse = integrate(8)
    fine = integrate(16)
    return {
        "coarse": coarse,
        "fine": fine,
        "relative_gap": abs(fine - coarse) / max(abs(fine), 1e-30),
    }


def variance_grid(sites_a, sites_b, same_copy: bool) -> np.ndarray:
    """Vector form of same_copy_variance / independent_copy_variance.

    Same formula as the scalar helpers. Independent copies set the
    cross-covariance to zero. Units are μm² for one Cartesian coordinate.
    """
    sites_a = np.asarray(sites_a, dtype=np.float64).reshape(-1)
    sites_b = np.asarray(sites_b, dtype=np.float64).reshape(-1)
    left = np.diag(matern52(sites_a, sites_a))
    right = np.diag(matern52(sites_b, sites_b))
    if same_copy:
        cross = matern52(sites_a, sites_b)
        return left[:, None] + right[None, :] - 2.0 * cross
    return left[:, None] + right[None, :]


def kernel_grid(mean_a: np.ndarray, mean_b: np.ndarray, sites_a, sites_b, same_copy: bool, sigma_um: float = CONTACT_SIGMA_UM) -> np.ndarray:
    """E[K_σ] on a genomic product grid. The mean is the only torch-free input."""
    tau2 = variance_grid(sites_a, sites_b, same_copy)
    delta = np.asarray(mean_a, dtype=np.float64)[:, None, :] - np.asarray(mean_b, dtype=np.float64)[None, :, :]
    distance_sq = np.sum(delta * delta, axis=-1)
    sigma2 = float(sigma_um) ** 2
    scale = 1.0 + tau2 / sigma2
    return scale ** (-1.5) * np.exp(-distance_sq / (2.0 * (sigma2 + tau2)))


def gauss_legendre_panel(start: float, stop: float, order: int) -> tuple[np.ndarray, np.ndarray]:
    """One Gauss-Legendre panel. Weights sum to stop-start, in bp."""
    nodes, weights = np.polynomial.legendre.leggauss(int(order))
    half = 0.5 * (float(stop) - float(start))
    mid = 0.5 * (float(start) + float(stop))
    return mid + half * nodes, half * weights


def composite_gauss(start: float, stop: float, panel_bp: float, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre. The last panel is the shorter remainder."""
    if panel_bp <= 0 or order < 1:
        raise ValueError("panel and order must be positive")
    if stop <= start:
        raise ValueError("empty interval")
    edges = [float(start)]
    while edges[-1] + float(panel_bp) < float(stop) - 1e-6:
        edges.append(edges[-1] + float(panel_bp))
    edges.append(float(stop))
    sites = []
    weights = []
    for left, right in zip(edges[:-1], edges[1:]):
        node, weight = gauss_legendre_panel(left, right, order)
        sites.append(node)
        weights.append(weight)
    return np.concatenate(sites), np.concatenate(weights)


def integrate_kernel_grid(mean_a, mean_b, sites_a, weights_a, sites_b, weights_b, same_copy: bool, sigma_um: float = CONTACT_SIGMA_UM) -> float:
    kernel = kernel_grid(mean_a, mean_b, sites_a, sites_b, same_copy, sigma_um)
    return float(np.sum(kernel * np.asarray(weights_a)[:, None] * np.asarray(weights_b)[None, :]))


def legacy_equal_weight_integral(count: int, length: float = 4_000_000.0, sigma_um: float = CONTACT_SIGMA_UM) -> float:
    """The Round 2-N 8-vs-16 rule, kept byte-for-behavior.

    Points are linspace endpoints. Each weight is (length-1)/count, so the
    weights sum to the domain length, but the spacing is (length-1)/(count-1).
    This is neither Gauss-Legendre nor a trapezoid rule. It integrates the
    whole 4 Mb square at once; it is not a per-panel refinement.
    """
    sites = np.linspace(1.0, length, count)
    weights = np.full(count, (length - 1.0) / count)
    mean = np.zeros((count, 3), dtype=np.float64)
    mean[:, 0] = np.linspace(0.0, 1.0, count)
    return integrate_kernel_grid(mean, mean, sites, weights, sites, weights, True, sigma_um)


def monte_carlo_check(n_samples: int = 400, seed: int = 20261018) -> dict:
    """One synthetic pair. Standard error is Monte Carlo error, not a posterior interval."""
    sigma = CONTACT_SIGMA_UM
    s_bp, t_bp = 1_000_000.0, 3_000_000.0
    tau2 = same_copy_variance(s_bp, t_bp)
    mean = np.array([0.4, -0.2, 0.1], dtype=np.float64)
    analytic = expected_kernel_isotropic(float(np.sum(mean * mean)), tau2, sigma)
    general = expected_kernel(mean, tau2 * np.eye(3), sigma)
    covariance = np.array([
        [matern52([s_bp], [s_bp])[0, 0], matern52([s_bp], [t_bp])[0, 0]],
        [matern52([t_bp], [s_bp])[0, 0], matern52([t_bp], [t_bp])[0, 0]],
    ])
    rng = np.random.default_rng(seed)
    draws = []
    eye = np.eye(2)
    factor = np.linalg.cholesky(covariance + 1e-10 * eye)
    for _ in range(n_samples):
        noise = factor @ rng.normal(size=(2, 3))
        delta = mean + noise[0] - noise[1]
        draws.append(np.exp(-np.sum(delta * delta) / (2.0 * sigma ** 2)))
    draws = np.asarray(draws, dtype=np.float64)
    stderr = float(draws.std(ddof=1) / np.sqrt(n_samples))
    return {
        "analytic_isotropic": analytic,
        "analytic_general": general,
        "monte_carlo_mean": float(draws.mean()),
        "monte_carlo_stderr": stderr,
        "n_samples": n_samples,
        "seed": seed,
        "tau2": tau2,
        "within_three_stderr": abs(float(draws.mean()) - analytic) <= 3.0 * stderr,
        "not_a_posterior_interval": True,
    }
