"""Production boundary and DAPI terms for the v2.0 E objective.

Boundary matches the initialization contract: bp weights divided by 2 Mb.
DAPI accumulates every curve into one field, fits one gain and background
on the whole image, then squares each voxel residual once.
"""

from __future__ import annotations

import math

import torch

BOUNDARY_REFERENCE_BP = 2_000_000.0
BOUNDARY_STIFFNESS = 10.0
BOUNDARY_MARGIN_UM = 0.0
BOUNDARY_SOFTNESS_UM = 0.1


def partitioned_ranges(count: int, chunk: int):
    if chunk < 1:
        raise ValueError("chunk must be positive")
    start = 0
    while start < count:
        stop = min(count, start + chunk)
        yield start, stop
        start = stop


def boundary_density(sdf_um: torch.Tensor) -> torch.Tensor:
    excess = sdf_um - BOUNDARY_MARGIN_UM
    hinge = BOUNDARY_SOFTNESS_UM * torch.nn.functional.softplus(excess / BOUNDARY_SOFTNESS_UM)
    return BOUNDARY_STIFFNESS * hinge ** 2


def boundary_energy(sdf_um: torch.Tensor, weights_bp: torch.Tensor) -> torch.Tensor:
    """Contract energy. The reference length is inside the graph."""
    return torch.sum(weights_bp * boundary_density(sdf_um)) / BOUNDARY_REFERENCE_BP


def normal_equations(field: torch.Tensor, observed: torch.Tensor, weights: torch.Tensor):
    sw = torch.sum(weights)
    sf = torch.sum(weights * field)
    sff = torch.sum(weights * field * field)
    sy = torch.sum(weights * observed)
    sfy = torch.sum(weights * observed * field)
    det = sw * sff - sf * sf
    if not torch.isfinite(det) or abs(float(det)) < 1e-18:
        raise RuntimeError("DAPI normal equation is singular")
    gain = (sw * sfy - sf * sy) / det
    background = (sff * sy - sf * sfy) / det
    return gain, background


def kernel_contribution(centers, positions, masses, sigma2, norm):
    diff = centers[:, None, :] - positions[None, :, :]
    density = torch.exp(-0.5 * torch.sum(diff * diff, dim=-1) / sigma2) * norm
    return density @ masses


def accumulate_field(centers, positions, masses, sigma2, norm, voxel_chunk, spline_chunk):
    field = torch.zeros(centers.shape[0], dtype=centers.dtype, device=centers.device)
    for p0, p1 in partitioned_ranges(int(positions.shape[0]), spline_chunk):
        piece = positions[p0:p1]
        weight = masses[p0:p1]
        for v0, v1 in partitioned_ranges(int(centers.shape[0]), voxel_chunk):
            field[v0:v1] = field[v0:v1] + kernel_contribution(centers[v0:v1], piece, weight, sigma2, norm)
    return field


def dapi_profiled_loss(centers, positions, masses, observed, voxel_weights, camera_tau, intensity_scale, psf, voxel_chunk, spline_chunk):
    """Full-field variable projection. Gradients land on `positions` when it requires grad."""
    sigma2 = psf * psf
    norm = (2.0 * math.pi * sigma2) ** (-1.5)
    with torch.no_grad():
        raw = accumulate_field(centers, positions.detach(), masses, sigma2, norm, voxel_chunk, spline_chunk)
        field = raw / intensity_scale
        gain, background = normal_equations(field, observed, voxel_weights)
        residual = observed - float(gain) * field - float(background)
        loss = 0.5 * torch.sum(voxel_weights * residual * residual) / camera_tau ** 2
        dloss_draw = voxel_weights * (float(gain) * (float(gain) * field + float(background) - observed)) / camera_tau ** 2 / intensity_scale
    if positions.requires_grad:
        spline_parts = list(partitioned_ranges(int(positions.shape[0]), spline_chunk))
        voxel_parts = list(partitioned_ranges(int(centers.shape[0]), voxel_chunk))
        for spline_index, (p0, p1) in enumerate(spline_parts):
            piece = positions[p0:p1]
            weight = masses[p0:p1]
            for voxel_index, (v0, v1) in enumerate(voxel_parts):
                last = spline_index == len(spline_parts) - 1 and voxel_index == len(voxel_parts) - 1
                contrib = kernel_contribution(centers[v0:v1], piece, weight, sigma2, norm)
                (dloss_draw[v0:v1] * contrib).sum().backward(retain_graph=not last)
    return loss.detach(), float(gain), float(background), field.detach()
