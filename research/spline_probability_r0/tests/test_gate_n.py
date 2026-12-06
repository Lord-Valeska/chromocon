"""Tolerances locked in section 00. These checks do not read synthetic truths or real held-out."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path("/data/projects/VirtualGenome/chromocon")
sys.path.insert(0, str(ROOT))

from model.bspline import eval_bspline, insert_knots
from research.spline_probability_r0.basis_projection import (
    apply_axis,
    apply_projector,
    basis_matrix,
    build_toy_hierarchy,
    gamma_basis,
    projector_matrices,
    quadrature_grid,
    residual_basis_at,
    residual_design,
    weighted_gram,
)


def test_boehm_and_nesting():
    hierarchy = build_toy_hierarchy()
    sites, weights = quadrature_grid(hierarchy.fine_knots, 50_000.0)
    coarse_controls = torch.randn(hierarchy.widths[0], 1, dtype=torch.float64)
    coarse_curve = eval_bspline(hierarchy.coarse_knots, coarse_controls, sites, 3).reshape(-1)
    packed = torch.zeros(hierarchy.n_z, dtype=torch.float64)
    packed[: hierarchy.widths[0]] = coarse_controls.reshape(-1)
    nested = eval_bspline(hierarchy.fine_knots, apply_axis(hierarchy, packed).reshape(-1, 1), sites, 3).reshape(-1)
    denom = torch.sqrt(torch.sum(weights * coarse_curve ** 2))
    gap = torch.sqrt(torch.sum(weights * (nested - coarse_curve) ** 2)) / denom
    assert float(gap) <= 1e-8
    inserted, controls = insert_knots(hierarchy.coarse_knots, coarse_controls, [1_000_000.0, 3_000_000.0], 3)
    before = eval_bspline(hierarchy.coarse_knots, coarse_controls, sites, 3).reshape(-1)
    after = eval_bspline(inserted, controls, sites, 3).reshape(-1)
    change = torch.sqrt(torch.sum(weights * (before - after) ** 2)) / denom
    assert float(change) <= 1e-10


def test_projector_and_residual_orthogonality():
    hierarchy = build_toy_hierarchy()
    design = residual_design(hierarchy, 125_000.0, 50_000.0, 200_000.0, 0.55)
    weights = design["weights"]
    _gram, matrix = projector_matrices(design["v2_basis"], weights)
    idem = torch.linalg.norm(matrix @ matrix - matrix) / torch.linalg.norm(matrix)
    assert float(idem) <= 1e-8
    left = torch.randn(matrix.shape[0], dtype=torch.float64)
    right = torch.randn(matrix.shape[0], dtype=torch.float64)
    inner_a = torch.dot(apply_projector(matrix, left), weights * right)
    inner_b = torch.dot(left, weights * apply_projector(matrix, right))
    scale = torch.linalg.norm(left) * torch.linalg.norm(right) * torch.sum(weights)
    assert float(torch.abs(inner_a - inner_b) / scale) <= 1e-8
    assert design["coupling_residual"] / max(design["null_rank"], 1) <= 1e-8
    assert design["kept"] > 0
    assert design["min_eigenvalue"] > 0
    sample = torch.randn(design["kept"], dtype=torch.float64)
    values = design["fine_basis"] @ design["coefficients"] @ sample
    mass = design["v2_basis"].transpose(0, 1) @ (weights.reshape(-1, 1) * values.reshape(-1, 1))
    relative = torch.linalg.norm(mass) / (torch.linalg.norm(design["v2_basis"].transpose(0, 1) * weights) * torch.linalg.norm(values))
    assert float(relative) <= 1e-8
    queries = torch.linspace(100_000.0, 7_900_000.0, 12, dtype=torch.float64)
    mapped = residual_basis_at(design, queries)
    assert mapped.shape == (12, design["kept"])
    gamma = gamma_basis(hierarchy, queries)
    assert gamma.shape[1] == hierarchy.n_z


def test_second_grid_and_dense_gaussian():
    hierarchy = build_toy_hierarchy()
    coarse = residual_design(hierarchy, 125_000.0, 100_000.0, 200_000.0, 1.0)
    fine = residual_design(hierarchy, 125_000.0, 50_000.0, 200_000.0, 1.0)
    assert coarse["kept"] > 0 and fine["kept"] > 0
    mean = torch.zeros(6, dtype=torch.float64)
    cov = torch.eye(6, dtype=torch.float64)
    cov[0, 1] = cov[1, 0] = 0.2
    sign, logdet = torch.linalg.slogdet(cov)
    eigsum = torch.sum(torch.log(torch.linalg.eigvalsh(cov)))
    assert sign > 0 and abs(float(logdet - eigsum)) <= 1e-8
    precision = torch.linalg.inv(cov)
    observed = torch.tensor([0.1, -0.2, 0.0, 0.3, -0.1, 0.2], dtype=torch.float64)
    noise = 0.25
    posterior = torch.linalg.inv(precision + torch.eye(6, dtype=torch.float64) / noise)
    gain = posterior @ (observed / noise)
    manual = torch.linalg.solve(precision + torch.eye(6, dtype=torch.float64) / noise, observed / noise)
    assert float(torch.linalg.norm(gain - manual) / torch.linalg.norm(manual)) <= 1e-8
    # KL(N(0, 2I) || N(0, I)) = 3 - 3 log 2.
    wide = 2.0 * torch.eye(6, dtype=torch.float64)
    kl = 0.5 * (torch.trace(wide) - 6 - torch.linalg.slogdet(wide)[1])
    assert abs(float(kl) - (3.0 - 3.0 * torch.log(torch.tensor(2.0)).item())) <= 1e-8
