"""Observation-informed E proposal inside the existing q_B family. Not a new model."""

from __future__ import annotations

import torch


def woodbury_covariance(prior_precision_diag: torch.Tensor, sites: torch.Tensor) -> torch.Tensor:
    """(diag(p) + Z^T Z)^{-1}. sites is Z with shape (rank, dimension)."""
    dim = int(prior_precision_diag.numel())
    inv = 1.0 / prior_precision_diag
    if sites.ndim != 2 or int(sites.shape[0]) == 0:
        return torch.diag(inv)
    gram = torch.eye(sites.shape[0], dtype=sites.dtype) + (sites * inv.reshape(1, -1)) @ sites.transpose(0, 1)
    gain = inv.reshape(-1, 1) * sites.transpose(0, 1)
    return torch.diag(inv) - gain @ torch.linalg.solve(gram, gain.transpose(0, 1))


def conditional_mean(prior_precision_diag: torch.Tensor, prior_mean: torch.Tensor, design: torch.Tensor, noise_var: float, observation: torch.Tensor) -> torch.Tensor:
    """Solve (P + A^T R^{-1} A) m = P μ + A^T R^{-1} y by conjugate gradients."""
    scale = 1.0 / float(noise_var)
    rhs = prior_precision_diag * prior_mean + design.transpose(0, 1) @ (observation * scale)

    def matvec(vector: torch.Tensor) -> torch.Tensor:
        return prior_precision_diag * vector + design.transpose(0, 1) @ ((design @ vector) * scale)

    solution = prior_mean.clone()
    residual = rhs - matvec(solution)
    direction = residual.clone()
    residual_norm = torch.dot(residual, residual)
    for _ in range(design.shape[1] + 2):
        image = matvec(direction)
        step = residual_norm / torch.dot(direction, image)
        solution = solution + step * direction
        residual = residual - step * image
        updated = torch.dot(residual, residual)
        if float(updated.detach()) <= 1e-24 * float(torch.dot(rhs, rhs).detach() + 1.0):
            break
        direction = residual + (updated / residual_norm) * direction
        residual_norm = updated
    return solution


def information_sites(design: torch.Tensor, noise_var: float, rank: int) -> tuple[torch.Tensor, dict]:
    """Top eigenpairs of A^T R^{-1} A, returned as Z with Z^T Z equal to that truncation."""
    dimension = int(design.shape[1])
    scale = 1.0 / float(noise_var)
    gram = design.transpose(0, 1) @ design * scale
    spectrum, vectors = torch.linalg.eigh(gram)
    order = torch.argsort(spectrum, descending=True)
    spectrum = spectrum[order]
    vectors = vectors[:, order]
    keep = min(int(rank), dimension)
    kept = spectrum[:keep]
    basis = vectors[:, :keep]
    positive = kept > 0
    sites = torch.sqrt(torch.clamp(kept[positive], min=0.0)).reshape(-1, 1) * basis[:, positive].transpose(0, 1)
    total = float(torch.clamp(spectrum, min=0.0).sum())
    captured = float(torch.clamp(kept, min=0.0).sum())
    return sites, {
        "rank": int(sites.shape[0]),
        "captured_trace_fraction": 0.0 if total == 0 else captured / total,
        "leading": [float(value) for value in kept[:8]],
        "dropped_tail": float(torch.clamp(spectrum[keep:], min=0.0).sum()) if keep < dimension else 0.0,
    }


def dense_reference(prior_precision_diag: torch.Tensor, prior_mean: torch.Tensor, design: torch.Tensor, noise_var: float, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    precision = torch.diag(prior_precision_diag) + design.transpose(0, 1) @ design / float(noise_var)
    covariance = torch.linalg.inv(precision)
    rhs = prior_precision_diag * prior_mean + design.transpose(0, 1) @ observation / float(noise_var)
    mean = torch.linalg.solve(precision, rhs)
    return mean, covariance
