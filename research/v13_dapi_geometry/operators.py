"""Continuous genomic line integrals and pixel readouts.

The analytic straight-line formula and the Gauss–Legendre sampler do not
share a loop. Pixel-area averages divide by Δx and Δy, so the response
stays a density in 1/μm³.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from model.bspline import eval_bspline, eval_derivative

L_CAM = 1_000_000.0
XY_UM = 0.108335


def normalizer(sigma: float) -> float:
    return (2.0 * math.pi * sigma * sigma) ** (-1.5)


def standard_phi(z: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def standard_Phi(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))


def point_density(points: torch.Tensor, origins: torch.Tensor, sigma: float) -> torch.Tensor:
    """Isotropic normal density. points (V,3), origins (E,3) -> (V,E)."""
    diff = points[:, None, :] - origins[None, :, :]
    radius = (diff * diff).sum(-1)
    sigma2 = sigma * sigma
    norm = (2.0 * math.pi * sigma2) ** (-1.5)
    return torch.exp(-0.5 * radius / sigma2) * norm


def pixel_response(points: torch.Tensor, origins: torch.Tensor, sigma: float, spacing_xyz, mode: str) -> torch.Tensor:
    """Separable readout. mode is point, xy_average, or xyz_box."""
    if mode == "point":
        return point_density(points, origins, sigma)
    half = torch.tensor(spacing_xyz, dtype=points.dtype, device=points.device) / 2.0
    diff = points[:, None, :] - origins[None, :, :]
    scale = sigma

    def average_axis(delta, half_width):
        upper = (delta + half_width) / scale
        lower = (delta - half_width) / scale
        return (standard_Phi(upper) - standard_Phi(lower)) / (2.0 * half_width)

    def density_axis(delta):
        return torch.exp(-0.5 * (delta / scale) ** 2) / (scale * math.sqrt(2.0 * math.pi))

    axes = []
    for axis, use_box in enumerate((mode in {"xy_average", "xyz_box"}, mode in {"xy_average", "xyz_box"}, mode == "xyz_box")):
        delta = diff[..., axis]
        axes.append(average_axis(delta, half[axis]) if use_box else density_axis(delta))
    return axes[0] * axes[1] * axes[2]


def line_integral_point_density(points: torch.Tensor, start: torch.Tensor, end: torch.Tensor, length_bp: float, sigma: float) -> torch.Tensor:
    """∫ density(x-Γ(t)) L dt for a straight genomic segment, t in [0,1]."""
    direction = end - start
    spatial = torch.linalg.norm(direction)
    norm = normalizer(sigma)
    if float(spatial) < 1e-12:
        radius = ((points - start) ** 2).sum(-1)
        return norm * torch.exp(-0.5 * radius / (sigma * sigma)) * float(length_bp)
    t_star = ((points - start) @ direction) / (spatial * spatial)
    perpendicular = ((points - start) ** 2).sum(-1) - (spatial * spatial) * t_star ** 2
    perpendicular = torch.clamp(perpendicular, min=0.0)
    scale = spatial / sigma
    along = standard_Phi(scale * (1.0 - t_star)) - standard_Phi(scale * (0.0 - t_star))
    kernel = torch.exp(-0.5 * perpendicular / (sigma * sigma)) * (sigma / spatial) * math.sqrt(2.0 * math.pi) * along
    return norm * kernel * float(length_bp)


def gauss_nodes_on_segment(start_bp: float, end_bp: float, order: int, dtype, device):
    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(order))
    half = 0.5 * (end_bp - start_bp)
    mid = 0.5 * (end_bp + start_bp)
    sites = mid + half * torch.tensor(nodes_np, dtype=dtype, device=device)
    weights = half * torch.tensor(weights_np, dtype=dtype, device=device)
    return sites, weights


def straight_line_numeric(points, start, end, length_bp, sigma, order: int):
    """Independent sampler: Gauss–Legendre on the same straight segment."""
    sites, weights = gauss_nodes_on_segment(0.0, 1.0, order, points.dtype, points.device)
    origins = start.reshape(1, 3) + sites.reshape(-1, 1) * (end - start).reshape(1, 3)
    density = point_density(points, origins, sigma)
    return density @ (weights * float(length_bp))


def knot_spans(knots: torch.Tensor):
    spans = []
    last = int(knots.numel()) - 3
    for index in range(3, last - 1):
        left = float(knots[index])
        right = float(knots[index + 1])
        if right > left + 1e-9:
            spans.append((left, right))
    return spans


def adaptive_segments(knots: torch.Tensor, controls: torch.Tensor, step_um: float, tol_fraction: float = 0.25, min_bp: float = 250.0, max_depth: int = 24):
    """Split knot spans until the chord tracks the cubic within a fraction of step_um."""
    frontier = [(left, right, 0) for left, right in knot_spans(knots)]
    leaves = []
    floor_hits = 0
    while frontier:
        batch = frontier
        frontier = []
        sites = []
        for left, right, _depth in batch:
            sites.extend((left, 0.5 * (left + right), right))
        evaluated = eval_bspline(knots, controls, sites)
        cursor = 0
        for left, right, depth in batch:
            start, mid, end = evaluated[cursor], evaluated[cursor + 1], evaluated[cursor + 2]
            cursor += 3
            chord = 0.5 * (start + end)
            deviation = float(torch.linalg.norm(mid - chord))
            spatial = float(torch.linalg.norm(end - start))
            genomic = right - left
            needs_split = deviation > tol_fraction * step_um or spatial > step_um
            if needs_split and genomic > min_bp and depth < max_depth:
                middle = 0.5 * (left + right)
                frontier.append((left, middle, depth + 1))
                frontier.append((middle, right, depth + 1))
            else:
                if needs_split:
                    floor_hits += 1
                leaves.append((left, right))
    return leaves, floor_hits


def speed_panel_segments(knots: torch.Tensor, controls: torch.Tensor, step_um: float, min_bp: float = 250.0):
    """One-pass panels whose spatial length stays under step_um. Independent of the recursive splitter."""
    spans = knot_spans(knots)
    if not spans:
        return []
    samples = []
    for left, right in spans:
        samples.append(torch.linspace(left, right, 9, dtype=controls.dtype, device=controls.device))
    sites = torch.cat(samples)
    speed = torch.linalg.norm(eval_derivative(knots, controls, sites), dim=-1).reshape(len(spans), 9)
    segments = []
    for (left, right), row in zip(spans, speed):
        genomic = right - left
        spatial = float(row.max()) * genomic
        count = max(1, int(math.ceil(spatial / step_um))) if spatial > 0 else 1
        count = min(count, max(1, int(genomic / min_bp)))
        edges = torch.linspace(left, right, count + 1, dtype=controls.dtype, device=controls.device)
        for index in range(count):
            segments.append((float(edges[index]), float(edges[index + 1])))
    return segments


def nodes_from_segments(knots, controls, segments, order: int):
    pieces_s = []
    pieces_w = []
    dtype = controls.dtype
    device = controls.device
    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(order))
    xi = torch.tensor(nodes_np, dtype=dtype, device=device)
    wi = torch.tensor(weights_np, dtype=dtype, device=device)
    for left, right in segments:
        half = 0.5 * (right - left)
        mid = 0.5 * (right + left)
        pieces_s.append(mid + half * xi)
        pieces_w.append(half * wi)
    sites = torch.cat(pieces_s)
    weights = torch.cat(pieces_w)
    positions = eval_bspline(knots, controls, sites)
    return positions, weights


def render_emitters(centers: torch.Tensor, origins: torch.Tensor, weights: torch.Tensor, sigma: float, spacing_xyz, mode: str, chunk: int = 512, max_radius_sigma: float | None = None) -> torch.Tensor:
    """Sum weight * readout. No mask renormalization. Cutoff is optional and off by default."""
    total = torch.zeros(centers.shape[0], dtype=centers.dtype, device=centers.device)
    for start in range(0, origins.shape[0], chunk):
        stop = min(origins.shape[0], start + chunk)
        block = origins[start:stop]
        response = pixel_response(centers, block, sigma, spacing_xyz, mode)
        if max_radius_sigma is not None:
            radius = torch.linalg.norm(centers[:, None, :] - block[None, :, :], dim=-1)
            response = torch.where(radius <= float(max_radius_sigma) * sigma, response, torch.zeros_like(response))
        total = total + response @ weights[start:stop]
    return total


def gaussian_nll(adu: torch.Tensor, mean_density: torch.Tensor, gain: torch.Tensor, background: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    residual = adu - gain * (mean_density / L_CAM) - background
    penalty = 0.5 * residual ** 2 / tau ** 2 + 0.5 * torch.log(2.0 * math.pi * tau ** 2)
    return torch.sum(penalty)
