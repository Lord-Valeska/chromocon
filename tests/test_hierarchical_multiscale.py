"""Synthetic gates for the hierarchical coordinate map. No cell data."""

import numpy as np
import torch

from model.bspline import control_support, eval_bspline
from model.hierarchical_spline import (
    POLICY_ID,
    SCALE_TOLERANCE,
    accept_site,
    apply_levels,
    build_genome,
    build_hierarchy,
    coverage_fraction,
    evaluate,
    local_refinement_sites,
    minimum_gap_bp,
    split_levels,
    subdivision_sites,
    zero_xi,
)


def test_genome_dimensions_and_full_coverage():
    assert POLICY_ID == "full_genome_equal_subdivision_v1"
    genome = build_genome()
    coarse = fine = 0
    shortest = min(minimum_gap_bp(item.fine_knots) for item in genome.values())
    assert shortest >= 200_000.0
    for item in genome.values():
        coarse += item.n_coarse * item.copies
        fine += item.n_fine * item.copies
        assert item.levels[0].domain == (1.0, float(item.length_bp))
        assert coverage_fraction(item.levels[0].knots_out, 1_000_000.0) == 1.0
        assert coverage_fraction(item.fine_knots, 500_000.0) == 1.0
        for level in item.levels:
            assert level.rank == level.mapping.shape[0]
            assert level.condition_number < 1.0e8
            assert level.support == "UNIT_VECTOR"
    assert coarse == 3119
    assert fine == 12062


def test_roundtrip_and_xi_zero_matches_coarse_curve():
    hierarchy = build_hierarchy("chr21", 46_709_983)
    theta0 = torch.linspace(0.0, 3.0, hierarchy.n_coarse, dtype=torch.float64).reshape(-1, 1).repeat(1, 3)
    theta0[:, 1] = torch.linspace(1.0, -1.0, hierarchy.n_coarse, dtype=torch.float64)
    xis = zero_xi(hierarchy, theta0)
    fine = apply_levels(hierarchy, theta0, xis)
    back0, back_xi = split_levels(hierarchy, fine)
    assert torch.max(torch.abs(back0 - theta0)) < 1e-8
    assert all(float(torch.max(torch.abs(xi))) < 1e-8 for xi in back_xi)
    sites = torch.linspace(float(hierarchy.coarse_knots[3]) + 1000.0, float(hierarchy.coarse_knots[-4]) - 1000.0, 1500)
    coarse_curve = eval_bspline(hierarchy.coarse_knots, theta0, sites, 3)
    fine_curve = evaluate(hierarchy, theta0, xis, sites)
    assert float(torch.max(torch.abs(coarse_curve - fine_curve))) < 1e-8


def test_short_span_is_not_bisected_and_local_api_is_inactive():
    knots = torch.tensor([1.0, 1.0, 1.0, 1.0, 80_000.0, 2_008_000.0, 2_008_000.0, 2_008_000.0, 2_008_000.0], dtype=torch.float64)
    sites = subdivision_sites(knots, 1_000_000.0)
    assert all(site > 80_000.0 for site in sites)
    assert min(abs(site - 80_000.0) for site in sites) > 200_000.0
    try:
        local_refinement_sites([(1.0, 100.0)], 125_000.0)
    except RuntimeError as exc:
        assert "not active" in str(exc)
    else:
        raise AssertionError("local refinement must stay inactive")


def test_xi_changes_only_its_basis_support_outside_the_old_windows():
    hierarchy = build_hierarchy("chr1", 248_956_422)
    level = hierarchy.levels[-1]
    index = level.free_rows[0]
    left, right = control_support(hierarchy.fine_knots, index, 3)
    theta0 = torch.zeros((hierarchy.n_coarse, 3), dtype=torch.float64)
    xis = zero_xi(hierarchy, theta0)
    xis[-1] = xis[-1].clone()
    xis[-1][0, 0] = 1.0
    inside = torch.tensor([min(max(0.5 * (left + right), float(hierarchy.fine_knots[3]) + 10.0), float(hierarchy.fine_knots[-4]) - 10.0)], dtype=torch.float64)
    outside_value = left - 50_000.0 if left - 50_000.0 > float(hierarchy.fine_knots[3]) else right + 50_000.0
    outside = torch.tensor([outside_value], dtype=torch.float64)
    base = evaluate(hierarchy, theta0, zero_xi(hierarchy, theta0), torch.cat([inside, outside]))
    moved = evaluate(hierarchy, theta0, xis, torch.cat([inside, outside]))
    assert float(torch.abs(moved[0, 0] - base[0, 0])) > 1e-3
    assert float(torch.max(torch.abs(moved[1] - base[1]))) < 1e-8


def test_near_duplicate_knot_is_rejected():
    knots = torch.tensor([0, 0, 0, 0, 2_000_000.0, 4_000_000.0, 4_000_000.0, 4_000_000.0, 4_000_000.0], dtype=torch.float64)
    assert accept_site(knots, 2_000_086.0, 225_000.0) is False
    assert accept_site(knots, 3_000_000.0, 225_000.0) is True


def test_chain_rule_matches_finite_difference():
    hierarchy = build_hierarchy("chrY", 57_227_415)
    theta0 = torch.zeros((hierarchy.n_coarse, 3), dtype=torch.float64, requires_grad=True)
    xis = [torch.zeros((level.complement.shape[1], 3), dtype=torch.float64, requires_grad=True) for level in hierarchy.levels]
    index = hierarchy.levels[0].free_rows[0]
    left, right = control_support(hierarchy.levels[0].knots_out, index, 3)
    site = torch.tensor([0.5 * (left + right)], dtype=torch.float64)
    curve = evaluate(hierarchy, theta0, xis, site)
    loss = torch.sum(curve[:, 0])
    loss.backward()
    level = hierarchy.levels[0]
    coordinate = 0
    epsilon = 1e-5
    plus = [item.detach().clone() for item in xis]
    minus = [item.detach().clone() for item in xis]
    plus[0][coordinate, 0] += epsilon
    minus[0][coordinate, 0] -= epsilon
    numeric = (float(torch.sum(evaluate(hierarchy, theta0.detach(), plus, site)[:, 0])) - float(torch.sum(evaluate(hierarchy, theta0.detach(), minus, site)[:, 0]))) / (2 * epsilon)
    assert abs(float(xis[0].grad[coordinate, 0]) - numeric) / max(abs(numeric), 1e-12) < 1e-6
    for level_index, level in enumerate(hierarchy.levels):
        theta = torch.zeros((hierarchy.n_coarse, 3), dtype=torch.float64, requires_grad=True)
        leaves = [torch.zeros((item.complement.shape[1], 3), dtype=torch.float64, requires_grad=True) for item in hierarchy.levels]
        row = level.free_rows[0]
        left, right = control_support(level.knots_out, row, 3)
        local = torch.tensor([0.5 * (left + right)], dtype=torch.float64)
        torch.sum(evaluate(hierarchy, theta, leaves, local)[:, 0]).backward()
        assert float(torch.max(torch.abs(leaves[level_index].grad))) > 0


def test_frozen_xi_is_not_a_live_leaf():
    hierarchy = build_hierarchy("chrY", 57_227_415)
    theta0 = torch.zeros((hierarchy.n_coarse, 3), dtype=torch.float64, requires_grad=True)
    frozen = [torch.zeros((level.complement.shape[1], 3), dtype=torch.float64, requires_grad=False) for level in hierarchy.levels]
    site = torch.tensor([10_000_000.0], dtype=torch.float64)
    loss = torch.sum(evaluate(hierarchy, theta0, frozen, site)[:, 0])
    loss.backward()
    assert theta0.grad is not None
    assert all(xi.grad is None for xi in frozen)


def test_gaussian_coordinate_change_and_schur_marginal():
    rng = np.random.default_rng(20261114)
    size = 6
    draw = rng.normal(size=(size, size))
    precision = draw.T @ draw + np.eye(size)
    factor = rng.normal(size=(size, 2))
    covariance = np.linalg.inv(precision) + factor @ factor.T
    raw = rng.normal(size=(size, size))
    transform = np.linalg.qr(raw)[0]
    inverse = np.linalg.inv(transform)
    mean = rng.normal(size=size)
    mean_z = inverse @ mean
    covariance_z = inverse @ covariance @ inverse.T
    precision_z = transform.T @ np.linalg.inv(covariance) @ transform
    assert abs(np.linalg.slogdet(covariance_z)[1] - (np.linalg.slogdet(covariance)[1] - 2 * np.linalg.slogdet(transform)[1])) < 1e-8
    rebuilt = inverse @ (np.linalg.inv(precision) + factor @ factor.T) @ inverse.T
    assert np.max(np.abs(rebuilt - covariance_z)) < 1e-8
    # KL of two zero-mean Gaussians is invariant when both are pushed by the same T.
    other = covariance + np.eye(size) * 0.3
    other_z = inverse @ other @ inverse.T
    def kl(a, b):
        sign_a, loga = np.linalg.slogdet(a)
        sign_b, logb = np.linalg.slogdet(b)
        return 0.5 * (np.trace(np.linalg.solve(b, a)) - size + logb - loga)
    assert abs(kl(covariance, other) - kl(covariance_z, other_z)) < 1e-7
    coarse = covariance_z[:3, :3]
    schur = np.linalg.inv(precision_z)[:3, :3]
    assert np.max(np.abs(coarse - schur)) < 1e-8
    energy_restriction = precision_z[:3, :3]
    assert np.max(np.abs(energy_restriction - np.linalg.inv(coarse))) > 1e-3
    # A proper full-rank toy on a larger space is normalized. No epsilon on a null direction.
    sample = rng.normal(size=size)
    log_density = -0.5 * (size * np.log(2 * np.pi) + np.linalg.slogdet(covariance)[1] + sample @ np.linalg.solve(covariance, sample))
    assert np.isfinite(log_density)
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    block = covariance_z[:3, :3]
    rotated = rotation @ block @ rotation.T
    assert abs(np.linalg.slogdet(rotated)[1] - np.linalg.slogdet(block)[1]) < 1e-8
