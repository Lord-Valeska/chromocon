"""Differentiable baseline from 46 curves to a DAPI-like fluorescence stack.

The deposition kernel is a numerical antialiasing weight. It is not a
chromatin cross-section and it is not a measured microscope PSF. The PSF
used here is an assumed anisotropic Gaussian. Neither kernel is fit to an
image. Per-bp weight is 1, so a curve contributes its domain length L-1,
not one unit per chromosome or per control point.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from model.bspline import domain_quadrature
from model.genome import chromosome_length_bp

# One imaging voxel. This is only the grid deposition scale.
DEPOSIT_SIGMA_XY_UM = 0.108335
DEPOSIT_SIGMA_Z_UM = 0.3
# Assumed, not measured, and not chosen by matching an image.
ASSUMED_PSF_NARROW_UM = (0.15, 0.15, 0.40)
ASSUMED_PSF_WIDE_UM = (0.30, 0.30, 0.80)
PRIMARY_PSF_NAME = "assumed_narrow"


def genomic_mass(diploid) -> float:
    """Sum of curve domain lengths. Equals Σ (L-1) for the closed hg38 domains."""
    total = 0.0
    for curve in diploid.curves.values():
        total += float(curve.s_max - curve.s_min)
    return total


def sample_curve_mass(diploid, panel_bp: float, samples_per_panel: int = 1):
    """Quadrature nodes. Weights sum to each curve's domain length, with w(s)=1."""
    positions = []
    masses = []
    for (chromosome, copy_id), curve in diploid.curves.items():
        nodes, weights = domain_quadrature(
            curve.s_min,
            curve.s_max,
            float(panel_bp),
            int(samples_per_panel),
            curve.controls.dtype,
            curve.controls.device,
        )
        positions.append(curve.evaluate(nodes))
        masses.append(weights)
        if chromosome_length_bp(chromosome) < copy_id:
            raise RuntimeError("copy id exceeds the male karyotype")
    return torch.cat(positions, dim=0), torch.cat(masses, dim=0)


def _sigma_tuple(sigma_xyz_um) -> tuple[float, float, float]:
    if isinstance(sigma_xyz_um, (int, float)):
        value = float(sigma_xyz_um)
        return value, value, value
    if len(sigma_xyz_um) != 3:
        raise ValueError("sigma must be one value or (sx, sy, sz)")
    return tuple(float(v) for v in sigma_xyz_um)


def deposit_mass(
    positions: torch.Tensor,
    masses: torch.Tensor,
    shape_zyx: tuple[int, int, int],
    spacing_xyz_um: tuple[float, float, float],
    sigma_xyz_um,
    truncate: float = 3.0,
    chunk: int = 2048,
) -> torch.Tensor:
    """Splat genomic mass onto a (z, y, x) density in mass per cubic micrometer.

    A sample whose kernel runs off the grid keeps only the on-grid fraction.
    Interior samples are normalized so their discrete integral equals their mass.
    """
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("positions must be (N, 3) in x, y, z")
    sigma = _sigma_tuple(sigma_xyz_um)
    sx, sy, sz = (float(v) for v in spacing_xyz_um)
    nz, ny, nx = (int(v) for v in shape_zyx)
    device = positions.device
    dtype = positions.dtype
    density = torch.zeros((nz, ny, nx), dtype=dtype, device=device)
    radii = [max(1, int(math.ceil(truncate * sig / step))) for sig, step in zip(sigma, (sx, sy, sz))]
    ox = torch.arange(-radii[0], radii[0] + 1, device=device)
    oy = torch.arange(-radii[1], radii[1] + 1, device=device)
    oz = torch.arange(-radii[2], radii[2] + 1, device=device)
    voxel = sx * sy * sz
    n = int(positions.shape[0])
    for start in range(0, n, int(chunk)):
        stop = min(n, start + int(chunk))
        xyz = positions[start:stop]
        mass = masses[start:stop]
        ix = xyz[:, 0] / sx - 0.5
        iy = xyz[:, 1] / sy - 0.5
        iz = xyz[:, 2] / sz - 0.5
        x0 = torch.floor(ix).long()
        y0 = torch.floor(iy).long()
        z0 = torch.floor(iz).long()
        xx = x0[:, None, None, None] + ox.view(1, 1, 1, -1)
        yy = y0[:, None, None, None] + oy.view(1, 1, -1, 1)
        zz = z0[:, None, None, None] + oz.view(1, -1, 1, 1)
        dx = (ix[:, None, None, None] - xx.to(dtype)) * sx
        dy = (iy[:, None, None, None] - yy.to(dtype)) * sy
        dz = (iz[:, None, None, None] - zz.to(dtype)) * sz
        kernel = torch.exp(-0.5 * ((dx / sigma[0]) ** 2 + (dy / sigma[1]) ** 2 + (dz / sigma[2]) ** 2))
        norm = kernel.sum(dim=(1, 2, 3), keepdim=True) * voxel
        density_kernel = kernel / norm.clamp_min(torch.finfo(dtype).tiny)
        valid = (xx >= 0) & (xx < nx) & (yy >= 0) & (yy < ny) & (zz >= 0) & (zz < nz)
        values = density_kernel * mass[:, None, None, None] * valid.to(dtype)
        flat = (zz.clamp(0, nz - 1) * ny * nx + yy.clamp(0, ny - 1) * nx + xx.clamp(0, nx - 1)).reshape(-1)
        density.view(-1).index_add_(0, flat, values.reshape(-1))
    return density


def gaussian_psf_kernel(sigma_xyz_um, spacing_xyz_um, truncate: float = 3.0, dtype=torch.float64, device="cpu") -> torch.Tensor:
    """Discrete PSF normalized to sum to 1. The integral, not the peak, is one."""
    sigma = _sigma_tuple(sigma_xyz_um)
    sx, sy, sz = (float(v) for v in spacing_xyz_um)
    radii = [max(1, int(math.ceil(truncate * sig / step))) for sig, step in zip(sigma, (sx, sy, sz))]
    ox = torch.arange(-radii[0], radii[0] + 1, dtype=dtype, device=device) * sx
    oy = torch.arange(-radii[1], radii[1] + 1, dtype=dtype, device=device) * sy
    oz = torch.arange(-radii[2], radii[2] + 1, dtype=dtype, device=device) * sz
    zz, yy, xx = torch.meshgrid(oz, oy, ox, indexing="ij")
    kernel = torch.exp(-0.5 * ((xx / sigma[0]) ** 2 + (yy / sigma[1]) ** 2 + (zz / sigma[2]) ** 2))
    return kernel / kernel.sum()


def apply_psf(density: torch.Tensor, sigma_xyz_um, spacing_xyz_um) -> torch.Tensor:
    kernel = gaussian_psf_kernel(sigma_xyz_um, spacing_xyz_um, dtype=density.dtype, device=density.device)
    weight = kernel.view(1, 1, *kernel.shape)
    image = F.conv3d(density.view(1, 1, *density.shape), weight, padding=(kernel.shape[0] // 2, kernel.shape[1] // 2, kernel.shape[2] // 2))
    return image[0, 0]


def render_curves(
    diploid,
    shape_zyx,
    spacing_xyz_um,
    panel_bp: float,
    psf_sigma_xyz_um=ASSUMED_PSF_NARROW_UM,
    deposit_sigma_xyz_um=(DEPOSIT_SIGMA_XY_UM, DEPOSIT_SIGMA_XY_UM, DEPOSIT_SIGMA_Z_UM),
) -> dict:
    """Deposit, then blur. The two kernels stay separate and are not fit."""
    positions, masses = sample_curve_mass(diploid, panel_bp)
    density = deposit_mass(positions, masses, shape_zyx, spacing_xyz_um, deposit_sigma_xyz_um)
    image = apply_psf(density, psf_sigma_xyz_um, spacing_xyz_um)
    voxel = float(spacing_xyz_um[0] * spacing_xyz_um[1] * spacing_xyz_um[2])
    return {
        "positions": positions,
        "masses": masses,
        "density": density,
        "image": image,
        "mass_target": float(masses.detach().sum()),
        "mass_on_grid": float(density.detach().sum()) * voxel,
        "image_mass": float(image.detach().sum()) * voxel,
    }


def uniform_mask_density(mask_zyx: torch.Tensor, total_mass: float, spacing_xyz_um) -> torch.Tensor:
    """Constant density inside the mask, zero outside, with the same total mass."""
    mask = mask_zyx.to(dtype=torch.float64)
    voxel = float(spacing_xyz_um[0] * spacing_xyz_um[1] * spacing_xyz_um[2])
    volume = float(mask.sum()) * voxel
    if volume <= 0:
        raise ValueError("mask has no interior")
    return mask * (float(total_mass) / volume)


def fit_gain_background(prediction: torch.Tensor, observed: torch.Tensor, roi: torch.Tensor) -> dict:
    """In-sample least squares for I ≈ a * prediction + b, a >= 0.

    This uses the same image that is being scored. It is not a held-out calibration.
    """
    pred = prediction[roi].to(dtype=torch.float64)
    target = observed[roi].to(dtype=torch.float64)
    count = float(pred.numel())
    if count < 2:
        raise ValueError("ROI is too small")
    sum_p = float(pred.sum())
    sum_y = float(target.sum())
    sum_pp = float((pred * pred).sum())
    sum_py = float((pred * target).sum())
    determinant = count * sum_pp - sum_p * sum_p
    if abs(determinant) < 1e-18:
        gain = 0.0
        background = sum_y / count
    else:
        gain = (count * sum_py - sum_p * sum_y) / determinant
        background = (sum_pp * sum_y - sum_p * sum_py) / determinant
    clipped = gain < 0
    if clipped:
        gain = 0.0
        background = sum_y / count
    fitted = gain * prediction + background
    residual = fitted - observed
    return {
        "gain": float(gain),
        "background": float(background),
        "gain_clipped_at_zero": bool(clipped),
        "in_sample": True,
        "fitted": fitted,
        "residual": residual,
    }


def pearson(left: torch.Tensor, right: torch.Tensor) -> float:
    a = left.reshape(-1).to(dtype=torch.float64)
    b = right.reshape(-1).to(dtype=torch.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if float(denom) == 0:
        return float("nan")
    return float((a * b).sum() / denom)


def spearman(left: torch.Tensor, right: torch.Tensor) -> float:
    a = left.detach().reshape(-1).cpu().numpy()
    b = right.detach().reshape(-1).cpu().numpy()
    order_a = a.argsort().argsort().astype("float64")
    order_b = b.argsort().argsort().astype("float64")
    return pearson(torch.tensor(order_a), torch.tensor(order_b))
