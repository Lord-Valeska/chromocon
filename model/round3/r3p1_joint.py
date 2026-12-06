"""Tiny normalized population–cell objective. Synthetic counts only."""

from __future__ import annotations

import math
import resource
import time

import torch

from model.bspline import clamped_knots, control_count, eval_bspline
from model.genome import HG38_CHROMOSOME_LENGTHS, copy_count, iter_diploid_copies
from model.hic_forward import diploid_copy_pairs
from model.round3.r3p1_law import (
    DiagRank1Gaussian,
    basis_at,
    complement_scaled_covariance,
    contact_expectation_isotropic,
    copy_layout,
    gaussian_kl,
    poisson_logp,
    quadrature_pair,
    shared_gamma_contracts,
    valid_zero_versus_invalid,
)
from model.round3.r3p1_spline import apply_curve, fixed_arc, refine_schedule


def expected_contact(knots, mean, covariance, n_curves, interval_a, interval_b, pairs, sigma) -> torch.Tensor:
    """3D isotropic formula. Only the x-coefficients carry a mean; y and z have the same variance."""
    nodes_a, weights_a, nodes_b, weights_b = quadrature_pair(*interval_a, *interval_b)
    basis_a = basis_at(knots, nodes_a)
    basis_b = basis_at(knots, nodes_b)
    n_coeff = basis_a.shape[0]
    total = torch.zeros((), dtype=mean.dtype)
    for left, right in pairs:
        mean_l = mean[left * n_coeff : (left + 1) * n_coeff]
        mean_r = mean[right * n_coeff : (right + 1) * n_coeff]
        mean_s = basis_a.T @ mean_l
        mean_t = basis_b.T @ mean_r
        block_ll = covariance[left * n_coeff : (left + 1) * n_coeff, left * n_coeff : (left + 1) * n_coeff]
        block_rr = covariance[right * n_coeff : (right + 1) * n_coeff, right * n_coeff : (right + 1) * n_coeff]
        block_lr = covariance[left * n_coeff : (left + 1) * n_coeff, right * n_coeff : (right + 1) * n_coeff]
        var_s = torch.einsum("cs,cd,ds->s", basis_a, block_ll, basis_a)
        var_t = torch.einsum("ct,cd,dt->t", basis_b, block_rr, basis_b)
        cross = torch.einsum("cs,cd,dt->st", basis_a, block_lr, basis_b)
        variance = var_s[:, None] + var_t[None, :] - 2.0 * cross
        distance_sq = (mean_s[:, None] - mean_t[None, :]) ** 2
        kernel = contact_expectation_isotropic(distance_sq, variance.clamp_min(0.0), sigma)
        total = total + torch.sum(kernel * weights_a[:, None] * weights_b[None, :])
    return total


def unphased_fish_nll(prediction: torch.Tensor, observation: torch.Tensor, sigma: float = 0.3) -> torch.Tensor:
    """Equal mixture over homolog rows of prediction. prediction is (n_copies, 3)."""
    quad = torch.sum((prediction - observation) ** 2, dim=-1) / (sigma ** 2)
    return -torch.logsumexp(-0.5 * quad, dim=0) + math.log(prediction.shape[0]) + 1.5 * math.log(2.0 * math.pi * sigma ** 2)


def toy_image_nll(knots, controls, observation, sigma: float = 0.2) -> torch.Tensor:
    """Normalized Gaussian likelihood of a 4³ voxel toy camera. Not a calibrated microscope."""
    image = render_toy(knots, controls)
    residual = image - observation
    return 0.5 * torch.sum(residual ** 2) / sigma ** 2 + 0.5 * image.numel() * math.log(2.0 * math.pi * sigma ** 2)


def render_toy(knots, controls) -> torch.Tensor:
    sites = torch.linspace(2_000_000.0, 3_000_000.0, 4, dtype=torch.float64)
    weights = torch.ones(4, dtype=torch.float64)
    point = eval_bspline(knots, controls, sites, 3)
    grid = torch.linspace(0.0, 2.0, 4, dtype=torch.float64)
    zz, yy, xx = torch.meshgrid(grid, grid, grid, indexing="ij")
    centers = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)
    delta = centers[:, None, :] - point[None, :, :]
    deposit = torch.exp(-torch.sum(delta ** 2, dim=-1) / (2.0 * 0.35 ** 2))
    return torch.sum(deposit * weights, dim=-1)


def _controls_from(coeff: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((coeff.shape[0], 3), dtype=torch.float64)
    out[:, 0] = coeff
    return out


def _swap_homolog_blocks(mean, covariance, n_coeff: int):
    order = torch.cat([
        torch.arange(n_coeff, 2 * n_coeff),
        torch.arange(0, n_coeff),
        torch.arange(2 * n_coeff, mean.shape[0]),
    ])
    return mean[order], covariance[order][:, order]


def _curve_errors(spec) -> dict:
    sites = torch.linspace(1_500_000.0, 6_500_000.0, 11, dtype=torch.float64)
    refined = apply_curve("chr21", spec["length_bp"], spec["final_knots"], spec["final_controls_from_P"])
    coarse = apply_curve("chr21", spec["length_bp"], spec["coarse_knots"], spec["coarse_controls"])
    return {
        "position_max_abs": float(torch.max(torch.abs(refined.evaluate(sites) - coarse.evaluate(sites)))),
        "first_derivative_max_abs": float(torch.max(torch.abs(refined.derivative(sites) - coarse.derivative(sites)))),
        "second_derivative_max_abs": float(torch.max(torch.abs(refined.second_derivative(sites) - coarse.second_derivative(sites)))),
    }


def _quadrature_contract(knots, mean, covariance, sigma) -> dict:
    full = (2_000_000.0, 3_000_000.0)
    left = (2_000_000.0, 2_500_000.0)
    right = (2_500_000.0, 3_000_000.0)
    nodes, weights, _, _ = quadrature_pair(*full, *full)
    nodes_l, weights_l, _, _ = quadrature_pair(*left, *left)
    nodes_r, weights_r, _, _ = quadrature_pair(*right, *right)
    one_pair = [(0, 0)]
    # A one-curve mean/covariance is sliced from the first block by expected_contact,
    # so the caller passes the full multi-curve tensors and a self pair on curve 0.
    whole = expected_contact(knots, mean, covariance, 3, full, (4_000_000.0, 5_000_000.0), one_pair, sigma)
    part_a = expected_contact(knots, mean, covariance, 3, left, (4_000_000.0, 5_000_000.0), one_pair, sigma)
    part_b = expected_contact(knots, mean, covariance, 3, right, (4_000_000.0, 5_000_000.0), one_pair, sigma)
    coarse_quad = quadrature_pair(*full, *(4_000_000.0, 5_000_000.0), panel=1_000_000.0, order=2)
    fine_quad = quadrature_pair(*full, *(4_000_000.0, 5_000_000.0), panel=250_000.0, order=4)
    return {
        "weight_sum_bp": float(weights.sum()),
        "split_weight_sum_bp": float(weights_l.sum() + weights_r.sum()),
        "interval_additivity_relative_gap": float(torch.abs(whole - part_a - part_b) / torch.abs(whole)),
        "node_count_order2_panel500kb": int(nodes.numel()),
        "node_count_order4_panel250kb": int(fine_quad[0].numel()),
        "order2_panel1mb_nodes": int(coarse_quad[0].numel()),
    }


def _genome_shape() -> dict:
    curves = list(iter_diploid_copies())
    scalars = 0
    per_curve = {}
    for name, length in HG38_CHROMOSOME_LENGTHS.items():
        knots = clamped_knots(1.0, float(length), 250_000.0, 3)
        count = control_count(knots, 3)
        per_curve[name] = count
        scalars += copy_count(name) * count * 3
    return {
        "n_curves": len(curves),
        "chr21_same_interval_pairs": diploid_copy_pairs("chr21", "chr21", same_interval=True),
        "chr21_different_interval_pairs": diploid_copy_pairs("chr21", "chr21", same_interval=False),
        "chr1_chrX_pairs": diploid_copy_pairs("chr1", "chrX", same_interval=False),
        "chrX_chrY_pairs": diploid_copy_pairs("chrX", "chrY", same_interval=False),
        "controls_per_curve_250kb": per_curve,
        "scalar_coefficients_3_axes": scalars,
        "dense_covariance_entries": scalars * scalars,
    }


def _density_gap(mapping: torch.Tensor) -> float:
    dimension = mapping.shape[0]
    probe = torch.randn(dimension, dtype=torch.float64)
    image = mapping @ probe
    log_base = -0.5 * (torch.dot(probe, probe) + dimension * math.log(2.0 * math.pi))
    from_jacobian = log_base - torch.linalg.slogdet(mapping)[1]
    covariance = mapping @ mapping.T
    solved = torch.linalg.solve(covariance, image)
    from_covariance = -0.5 * (
        torch.dot(image, solved) + torch.linalg.slogdet(covariance)[1] + dimension * math.log(2.0 * math.pi)
    )
    return float(torch.abs(from_jacobian - from_covariance))


def run_demo(seed: int = 20261018, steps_per_block: int = 1) -> dict:
    started = time.perf_counter()
    torch.manual_seed(seed)
    spec = refine_schedule()
    knots = spec["final_knots"]
    complement = spec["complement"]
    n_coeff = spec["n_fine"]
    n_curves = 3  # two homologs plus one single-copy chromosome
    dimension = n_curves * n_coeff
    law = DiagRank1Gaussian(dimension)
    with torch.no_grad():
        law.mu.normal_(0.0, 0.05)
        law.loading.normal_(0.0, 0.02)
    sigma = torch.tensor(0.5, dtype=torch.float64)
    interval_a = (2_000_000.0, 3_000_000.0)
    interval_b = (4_000_000.0, 5_000_000.0)
    cis_pairs = [(0, 0), (0, 1), (1, 0), (1, 1)]
    trans_pairs = [(0, 2), (1, 2)]
    mean = law.mu.detach()
    covariance = law.covariance().detach()
    cis = expected_contact(knots, law.mu, law.covariance(), n_curves, interval_a, interval_b, cis_pairs, sigma)
    trans = expected_contact(knots, law.mu, law.covariance(), n_curves, interval_a, interval_a, trans_pairs, sigma)
    plugin = expected_contact(
        knots, law.mu, torch.zeros_like(law.covariance()), n_curves, interval_a, interval_b, cis_pairs, sigma
    )
    suppressed = complement_scaled_covariance(law.covariance(), n_curves, n_coeff, complement, torch.tensor(1e-8, dtype=torch.float64))
    cis_xi_off = expected_contact(knots, law.mu, suppressed, n_curves, interval_a, interval_b, cis_pairs, sigma)
    block0 = law.covariance()[:n_coeff, :n_coeff]
    xi_covariance = complement.T @ block0 @ complement
    log_xi_scale = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    xi_contact = expected_contact(
        knots,
        law.mu,
        complement_scaled_covariance(law.covariance(), n_curves, n_coeff, complement, torch.exp(log_xi_scale)),
        n_curves,
        interval_a,
        interval_b,
        cis_pairs,
        sigma,
    )
    xi_grad = torch.autograd.grad(xi_contact, log_xi_scale)[0]
    alpha = 1.7
    scaled_cis = expected_contact(
        knots, alpha * law.mu, (alpha ** 2) * law.covariance(), n_curves, interval_a, interval_b, cis_pairs, alpha * sigma
    )
    swapped_mean, swapped_cov = _swap_homolog_blocks(law.mu, law.covariance(), n_coeff)
    swapped = expected_contact(knots, swapped_mean, swapped_cov, n_curves, interval_a, interval_b, cis_pairs, sigma)
    shift = torch.zeros_like(law.mu)
    shift[:n_coeff] = 0.4
    component_a = expected_contact(knots, law.mu, law.covariance(), n_curves, interval_a, interval_b, cis_pairs, sigma)
    component_b = expected_contact(knots, law.mu + shift, law.covariance(), n_curves, interval_a, interval_b, cis_pairs, sigma)
    weight = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    mixture = weight * component_a + (1.0 - weight) * component_b
    weight_grad = torch.autograd.grad(mixture, weight)[0]
    cis = cis.detach()
    trans = trans.detach()
    plugin = plugin.detach()
    cis_xi_off = cis_xi_off.detach()
    scaled_cis = scaled_cis.detach()
    swapped = swapped.detach()
    component_a = component_a.detach()
    component_b = component_b.detach()

    generator = torch.Generator().manual_seed(seed)
    nodes_a, weights_a, nodes_b, weights_b = quadrature_pair(*interval_a, *interval_b)
    nodes_t, weights_t, _, _ = quadrature_pair(*interval_a, *interval_a)
    mc_cis = []
    mc_trans = []
    n_mc = 32
    for _ in range(n_mc):
        draw = law.sample(3, generator)
        cis_total = torch.zeros((), dtype=torch.float64)
        trans_total = torch.zeros((), dtype=torch.float64)
        for left, right in cis_pairs:
            axes = []
            for axis in range(3):
                sample = draw[axis]
                if axis > 0:
                    sample = sample - law.mu.detach()
                ca = sample[left * n_coeff : (left + 1) * n_coeff]
                cb = sample[right * n_coeff : (right + 1) * n_coeff]
                pa = eval_bspline(knots, ca[:, None], nodes_a, 3).reshape(-1)
                pb = eval_bspline(knots, cb[:, None], nodes_b, 3).reshape(-1)
                axes.append(pa[:, None] - pb[None, :])
            distance_sq = axes[0] ** 2 + axes[1] ** 2 + axes[2] ** 2
            kernel = torch.exp(-distance_sq / (2.0 * sigma.detach() ** 2))
            cis_total = cis_total + torch.sum(kernel * weights_a[:, None] * weights_b[None, :])
        for left, right in trans_pairs:
            axes = []
            for axis in range(3):
                sample = draw[axis]
                if axis > 0:
                    sample = sample - law.mu.detach()
                ca = sample[left * n_coeff : (left + 1) * n_coeff]
                cb = sample[right * n_coeff : (right + 1) * n_coeff]
                pa = eval_bspline(knots, ca[:, None], nodes_t, 3).reshape(-1)
                pb = eval_bspline(knots, cb[:, None], nodes_t, 3).reshape(-1)
                axes.append(pa[:, None] - pb[None, :])
            distance_sq = axes[0] ** 2 + axes[1] ** 2 + axes[2] ** 2
            kernel = torch.exp(-distance_sq / (2.0 * sigma.detach() ** 2))
            trans_total = trans_total + torch.sum(kernel * weights_t[:, None] * weights_t[None, :])
        mc_cis.append(cis_total.detach())
        mc_trans.append(trans_total.detach())
    mc_cis = torch.stack(mc_cis)
    mc_trans = torch.stack(mc_trans)
    # Counts from the analytic rate. Not read from the mcool file.
    # This is Poisson(exposure * E_Q[C]), not a draw of K(Γ) and not a real count table.
    exposure = 1e-8
    rate = torch.stack([exposure * cis.detach(), exposure * trans.detach()]).clamp_min(1e-8)
    counts = torch.poisson(rate, generator=generator).detach()
    log_exposure = torch.nn.Parameter(torch.tensor(math.log(exposure), dtype=torch.float64))
    log_sigma = torch.nn.Parameter(torch.tensor(math.log(0.55), dtype=torch.float64))
    vis = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    n_cells = 2
    crn_fish = torch.randn(n_cells, 4, dimension, dtype=torch.float64)
    q_mu = torch.nn.Parameter(torch.stack([law.mu.detach() + 0.05, law.mu.detach() - 0.05]))
    q_log_scale = torch.nn.Parameter(law.log_scale.detach().unsqueeze(0).repeat(n_cells, 1))
    fish_site = torch.tensor([2_500_000.0], dtype=torch.float64)
    with torch.no_grad():
        truth = law.sample(n_cells, generator).detach()
        fish_obs = []
        image_obs = []
        for cell in range(n_cells):
            hidden = cell % 2
            coeff = truth[cell, hidden * n_coeff : (hidden + 1) * n_coeff]
            fish_obs.append(eval_bspline(knots, _controls_from(coeff), fish_site, 3).reshape(3))
            clean = render_toy(knots, _controls_from(truth[cell, :n_coeff]))
            image_obs.append(clean + 0.2 * torch.randn(clean.shape, dtype=torch.float64))
        fish_obs = torch.stack(fish_obs)
        image_obs = torch.stack(image_obs)

    def objective():
        covariance_now = complement_scaled_covariance(
            law.covariance(), n_curves, n_coeff, complement, torch.exp(log_xi_scale)
        )
        sigma_now = torch.exp(log_sigma)
        cis_now = expected_contact(knots, law.mu, covariance_now, n_curves, interval_a, interval_b, cis_pairs, sigma_now)
        trans_now = expected_contact(knots, law.mu, covariance_now, n_curves, interval_a, interval_a, trans_pairs, sigma_now)
        visibility = torch.exp(vis - vis.mean())
        rates = torch.exp(log_exposure) * visibility * torch.stack([cis_now, trans_now])
        hic = -torch.sum(poisson_logp(counts, rates.clamp_min(1e-12)))
        fish = torch.zeros((), dtype=torch.float64)
        image = torch.zeros((), dtype=torch.float64)
        kl = torch.zeros((), dtype=torch.float64)
        for cell in range(n_cells):
            scale = torch.exp(q_log_scale[cell]).clamp_min(1e-6)
            samples = q_mu[cell] + crn_fish[cell] * scale
            fish_terms = []
            image_terms = []
            for sample in samples:
                pred = []
                for copy in (0, 1):
                    coeff = sample[copy * n_coeff : (copy + 1) * n_coeff]
                    pred.append(eval_bspline(knots, _controls_from(coeff), fish_site, 3).reshape(3))
                fish_terms.append(unphased_fish_nll(torch.stack(pred), fish_obs[cell]))
                image_terms.append(toy_image_nll(knots, _controls_from(sample[:n_coeff]), image_obs[cell]))
            fish = fish + torch.stack(fish_terms).mean()
            image = image + torch.stack(image_terms).mean()
            kl = kl + gaussian_kl(q_mu[cell], torch.diag(scale ** 2), law.mu, covariance_now)
        total = hic + fish + image + kl
        parts = {
            "hic": float(hic.detach()),
            "fish": float(fish.detach()),
            "image": float(image.detach()),
            "kl": float(kl.detach()),
        }
        return total, parts

    probe, _ = objective()
    probe.backward()
    grad_mu = law.mu.grad.detach().reshape(n_curves, n_coeff)
    mapping = spec["mapping"]
    coordinate_grad = grad_mu @ mapping
    law.zero_grad()
    ones = torch.ones_like(vis)
    gauge_step = 1e-6
    with torch.no_grad():
        base_value, _ = objective()
        vis += gauge_step * ones
        plus_value, _ = objective()
        vis -= 2.0 * gauge_step * ones
        minus_value, _ = objective()
        vis += gauge_step * ones
    gauge_derivative = float((plus_value - minus_value) / (2.0 * gauge_step))

    cycles = []
    groups = [
        [law.mu, law.log_scale, law.loading, log_xi_scale],
        [log_sigma, log_exposure, vis],
        [q_mu, q_log_scale],
    ]
    optimizer_steps = 0
    for cycle in range(2):
        for block, params in enumerate(groups):
            optimizer = torch.optim.Adam(params, lr=0.02)
            for _ in range(steps_per_block):
                value, parts = objective()
                optimizer.zero_grad()
                value.backward()
                grad_norm = float(sum(torch.linalg.vector_norm(item.grad) for item in params if item.grad is not None))
                optimizer.step()
                optimizer_steps += 1
                cycles.append({
                    "cycle": cycle + 1,
                    "block": block,
                    "loss": float(value.detach()),
                    "grad_norm": grad_norm,
                    **parts,
                })
    value, _ = objective()
    grads = torch.autograd.grad(value, [log_exposure], retain_graph=False)
    step = 1e-5
    with torch.no_grad():
        log_exposure += step
        plus, _ = objective()
        log_exposure -= 2 * step
        minus, _ = objective()
        log_exposure += step
    finite = float((plus - minus) / (2 * step))
    curve = apply_curve("chr21", spec["length_bp"], knots, spec["final_controls_from_P"])
    coarse_curve = apply_curve("chr21", spec["length_bp"], spec["coarse_knots"], spec["coarse_controls"])
    elapsed = time.perf_counter() - started
    layout = copy_layout()
    shape = _genome_shape()
    return {
        "seconds": elapsed,
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "seed": seed,
        "optimizer_steps": optimizer_steps,
        "camera": "TOY_CAMERA",
        "n_cells": n_cells,
        "crn_fish_samples_per_cell": 4,
        "flat_prior": True,
        "spline": {
            "n_coarse": spec["n_coarse"],
            "n_fine": spec["n_fine"],
            "n_inserted": spec["n_inserted"],
            "condition_number": spec["condition_number"],
            "logabsdet": float(spec["logabsdet"].detach()),
            "rounds": spec["rounds"],
            "mass_bp": float(curve.s_max - curve.s_min),
            "arc_refined": float(fixed_arc(curve).detach()),
            "arc_coarse": float(fixed_arc(coarse_curve).detach()),
            "prolongation_max_abs": float(torch.max(torch.abs(spec["final_controls_from_P"] - spec["final_controls_from_curve"]))),
            "curve_errors": _curve_errors(spec),
            "density_change_of_variables_abs": _density_gap(spec["mapping"]),
            "complement_inner_product": "euclidean_coefficient_svd",
            "smallest_eigenvalue_of_coarse_only_pushforward": float(torch.linalg.eigvalsh(
                spec["projection"] @ (torch.eye(spec["n_coarse"], dtype=torch.float64) * 0.2) @ spec["projection"].T
            )[0]),
        },
        "contact": {
            "analytic_cis_bp2": float(cis.detach()),
            "analytic_trans_bp2": float(trans.detach()),
            "plugin_cis_bp2": float(plugin.detach()),
            "mc_mean_ek_bp2": float(mc_cis.mean()),
            "mc_stderr": float(mc_cis.std(unbiased=True) / math.sqrt(mc_cis.numel())),
            "mc_trans_mean_bp2": float(mc_trans.mean()),
            "mc_trans_stderr": float(mc_trans.std(unbiased=True) / math.sqrt(mc_trans.numel())),
            "mc_samples": int(mc_cis.numel()),
            "note": "MC evaluates K at curves drawn from the current Q and estimates E[K]. plugin_cis is K at the mean curve, with coefficient variance set to zero.",
        },
        "fine_scale": {
            "xi_variance_trace": float(torch.trace(xi_covariance).detach()),
            "xi_dimension": int(xi_covariance.shape[0]),
            "analytic_cis_xi_scale_1": float(cis.detach()),
            "analytic_cis_xi_scale_1e-8": float(cis_xi_off.detach()),
            "log_xi_scale_grad_at_0": float(xi_grad.detach()),
            "coarse_mu_grad_norm": float(torch.linalg.vector_norm(coordinate_grad[:, : spec["n_coarse"]])),
            "fine_mu_grad_norm": float(torch.linalg.vector_norm(coordinate_grad[:, spec["n_coarse"] :])),
        },
        "gauges": {
            "scale_relative_gap": float(torch.abs(scaled_cis - cis) / torch.abs(cis)),
            "homolog_swap_relative_gap": float(torch.abs(swapped - cis) / torch.abs(cis)),
            "visibility_ones_directional_derivative": gauge_derivative,
        },
        "mixture": {
            "weight": 0.3,
            "component_gap_bp2": float((component_a - component_b).detach()),
            "weight_autograd": float(weight_grad.detach()),
            "weight_enumeration": float((component_a - component_b).detach()),
        },
        "gamma": shared_gamma_contracts(),
        "mask": valid_zero_versus_invalid(),
        "quadrature": _quadrature_contract(knots, law.mu.detach(), law.covariance().detach(), sigma.detach()),
        "copy_layout": {key: value for key, value in layout.items() if key in ("n_curves", "mass_bp", "chrX_chrY")},
        "genome_shape": {
            "n_curves": shape["n_curves"],
            "pair_counts": {
                "chr21_same_interval": len(shape["chr21_same_interval_pairs"]),
                "chr21_different_intervals": len(shape["chr21_different_interval_pairs"]),
                "chr1_chrX": len(shape["chr1_chrX_pairs"]),
                "chrX_chrY": len(shape["chrX_chrY_pairs"]),
            },
            "scalar_coefficients_250kb": shape["scalar_coefficients_3_axes"],
            "dense_covariance_entries": shape["dense_covariance_entries"],
            "chr21_controls_250kb": shape["controls_per_curve_250kb"]["chr21"],
        },
        "log_prob_at_mean": float(law.log_prob(law.mu.detach()).detach()),
        "joint_cycles": cycles,
        "finite_difference_log_exposure": {"autograd": float(grads[0].detach()), "finite": finite},
        "still_trainable": {
            "mu": bool(law.mu.requires_grad),
            "log_scale": bool(law.log_scale.requires_grad),
            "loading": bool(law.loading.requires_grad),
            "log_xi_scale": bool(log_xi_scale.requires_grad),
            "log_sigma": bool(log_sigma.requires_grad),
            "log_exposure": bool(log_exposure.requires_grad),
            "visibility": bool(vis.requires_grad),
            "q_mu": bool(q_mu.requires_grad),
            "q_log_scale": bool(q_log_scale.requires_grad),
        },
        "synthetic_counts": [float(item) for item in counts],
        "real_hic_fit": False,
        "r2_checkpoint_read": False,
    }
