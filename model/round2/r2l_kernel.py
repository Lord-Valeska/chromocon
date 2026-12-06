"""Matérn-5/2 on genomic base pairs, as a roughness model for Γ itself.

Matérn-ν is mean-square differentiable of order m when ν > m.
Matérn-3/2 (ν = 3/2) therefore has a first mean-square derivative and does
not give a finite mother-process bending energy ∫||Γ''||² ds.
Matérn-5/2 (ν = 5/2) has a second mean-square derivative, so that energy
is finite for the mother process. Projecting a draw into a clamped cubic
spline does not create that property: the spline always has a second
derivative. The kernel has to have it first.

The length and amplitude are the existing 2 Mb extension window. They are
a regularity scale, not a chromatin persistence length and not a posterior.
"""

from __future__ import annotations

import numpy as np
import torch

from model.bspline import domain_quadrature
from model.round2.contract import EXTENSION_UM_AT_1MB, EXTENSION_WINDOW_BP, V_STAR_UM_PER_MB

LENGTHSCALE_BP = float(EXTENSION_WINDOW_BP)
VARIANCE_UM2 = float(V_STAR_UM_PER_MB) ** 2 * (LENGTHSCALE_BP / 1_000_000.0)
STATUS = "REGULARITY_CANDIDATE_NOT_A_BIOLOGICAL_PRIOR"


def matern52(left_bp, right_bp, lengthscale_bp: float = LENGTHSCALE_BP, variance: float = VARIANCE_UM2) -> np.ndarray:
    """Stationary Matérn-5/2. Twice mean-square differentiable."""
    left = np.asarray(left_bp, dtype=np.float64).reshape(-1)
    right = np.asarray(right_bp, dtype=np.float64).reshape(-1)
    if lengthscale_bp <= 0 or variance < 0:
        raise ValueError("kernel scale must be positive")
    distance = np.abs(left[:, None] - right[None, :])
    scaled = np.sqrt(5.0) * distance / float(lengthscale_bp)
    factor = 1.0 + scaled + (scaled * scaled) / 3.0
    return float(variance) * factor * np.exp(-scaled)


def matern32(left_bp, right_bp, lengthscale_bp: float = LENGTHSCALE_BP, variance: float = VARIANCE_UM2) -> np.ndarray:
    """Matérn-3/2, retained only to show that its fourth spectral moment diverges."""
    left = np.asarray(left_bp, dtype=np.float64).reshape(-1)
    right = np.asarray(right_bp, dtype=np.float64).reshape(-1)
    distance = np.abs(left[:, None] - right[None, :])
    scaled = np.sqrt(3.0) * distance / float(lengthscale_bp)
    return float(variance) * (1.0 + scaled) * np.exp(-scaled)


def fourth_difference(kernel, step_bp: float, lengthscale_bp: float = LENGTHSCALE_BP, variance: float = 1.0) -> float:
    """Even fourth finite difference of k at 0, divided by h^4. Estimates k''''(0)."""
    step = float(step_bp)
    zero = kernel([0.0], [0.0], lengthscale_bp, variance)[0, 0]
    near = kernel([0.0], [step], lengthscale_bp, variance)[0, 0]
    far = kernel([0.0], [2.0 * step], lengthscale_bp, variance)[0, 0]
    return float((2.0 * far - 8.0 * near + 6.0 * zero) / step ** 4)


def bending_integral(curve) -> float:
    """∫ ||Γ''(s)||² ds. Units are μm² / bp³. Finite for any cubic spline."""
    nodes, weights = domain_quadrature(curve.s_min, curve.s_max, 250_000.0, 2, curve.controls.dtype, curve.controls.device)
    second = curve.second_derivative(nodes)
    density = torch.sum(second * second, dim=-1)
    return float((weights * density).sum().detach())


def sample_matern52(sites_bp, rng: np.random.Generator, lengthscale_bp: float = LENGTHSCALE_BP, variance: float = VARIANCE_UM2) -> np.ndarray:
    """One 3D draw of the mother process on a genomic grid. Not a posterior."""
    sites = np.asarray(sites_bp, dtype=np.float64).reshape(-1)
    covariance = matern52(sites, sites, lengthscale_bp, variance)
    covariance = 0.5 * (covariance + covariance.T)
    jitter = 1e-8 * max(float(variance), 1e-12)
    eye = np.eye(covariance.shape[0], dtype=np.float64)
    factor = None
    for _ in range(4):
        try:
            factor = np.linalg.cholesky(covariance + jitter * eye)
            break
        except np.linalg.LinAlgError:
            jitter *= 100.0
    if factor is None:
        raise np.linalg.LinAlgError("Matérn-5/2 covariance is not positive definite")
    return factor @ rng.normal(size=(sites.size, 3))
