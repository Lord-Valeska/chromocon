"""G1 linear reference and a small nonlinear check. No real held-out and no W_perp."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from model.joint_inference import dense_posterior_covariance, sample_qb
from model.preem_objective import kl_q_fixed
from reports.round4.gate0_closure.closure_tests import GenomePrecision
from research.spline_probability_r0.basis_projection import build_toy_hierarchy, gamma_basis
from research.spline_probability_r1.oi_e_proposal import (
    conditional_mean,
    dense_reference,
    information_sites,
    woodbury_covariance,
)

TRAIN = torch.tensor((800_000.0, 1_100_000.0, 6_600_000.0, 6_900_000.0), dtype=torch.float64)
NEAR = torch.tensor((950_000.0, 1_250_000.0, 6_450_000.0, 7_050_000.0), dtype=torch.float64)
FAR = torch.tensor((3_400_000.0, 3_900_000.0, 4_300_000.0, 4_600_000.0), dtype=torch.float64)
IGS = torch.tensor((2_000_000.0, 2_600_000.0, 5_400_000.0, 5_800_000.0), dtype=torch.float64)
OUT = Path("/data/projects/VirtualGenome/chromocon/reports/spline_spatial_probability_r1/evidence")


def _law() -> GenomePrecision:
    eye = torch.eye(4, dtype=torch.float64)
    zero = torch.zeros(4, 4, dtype=torch.float64)
    return GenomePrecision([{"n": 4, "copies": 2, "G0": eye, "G1": zero, "G2": zero}], torch.tensor(1.0), torch.tensor(0.0), torch.tensor(0.0))


def sampler_identity() -> dict:
    law = _law()
    dimension = law.dimension
    generator = torch.Generator().manual_seed(2026112201)
    loading = torch.zeros(dimension, dtype=torch.float64)
    sites = 0.2 * torch.randn(3, dimension, dtype=torch.float64, generator=generator)
    precision = torch.zeros(dimension, dimension, dtype=torch.float64)
    for index in range(dimension):
        basis = torch.zeros(dimension, dtype=torch.float64)
        basis[index] = 1.0
        precision[:, index] = law.apply(basis)
    dense = dense_posterior_covariance(precision, loading, sites)
    explicit = torch.linalg.inv(precision + sites.transpose(0, 1) @ sites)
    gap = float(torch.linalg.norm(dense - explicit) / torch.linalg.norm(explicit))
    mean = torch.randn(dimension, dtype=torch.float64, generator=generator)
    draws = []
    for _ in range(512):
        epsilon = torch.randn(dimension, dtype=torch.float64, generator=generator)
        standard = torch.randn(3, dtype=torch.float64, generator=generator)
        factor = torch.randn((), dtype=torch.float64, generator=generator)
        draws.append(sample_qb(law, mean, loading, sites, epsilon, standard, factor) - mean)
    sample = torch.stack(draws)
    empirical = (sample.transpose(0, 1) @ sample) / (sample.shape[0] - 1)
    monte_carlo = float(torch.linalg.norm(empirical - dense) / torch.linalg.norm(dense))
    eye = torch.eye(4, dtype=torch.float64)
    zero = torch.zeros(4, 4, dtype=torch.float64)

    def kl_at(tau: float) -> float:
        shifted = GenomePrecision(
            [{"n": 4, "copies": 2, "G0": eye, "G1": zero, "G2": zero}],
            torch.tensor(tau, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64),
        )
        value = kl_q_fixed(mean, law, loading, sites, torch.zeros(dimension, dtype=torch.float64), shifted, loading)
        return float(value.detach())

    step = 1e-4
    finite = (kl_at(1.0 + step) - kl_at(1.0 - step)) / (2 * step)
    return {
        "dimension": dimension,
        "dense_versus_explicit": gap,
        "monte_carlo_512": monte_carlo,
        "kl_value": kl_at(1.0),
        "kl_central_difference": finite,
    }


def _design(hierarchy, sites: torch.Tensor) -> torch.Tensor:
    gamma = gamma_basis(hierarchy, sites)
    blocks = []
    for _homolog in range(2):
        for _axis in range(3):
            blocks.append(gamma)
    # Observations are per homolog and axis, so the design is block-diagonal.
    rows = []
    width = hierarchy.n_z
    for homolog in range(2):
        for axis in range(3):
            for anchor in range(sites.numel()):
                row = torch.zeros(2 * 3 * width, dtype=torch.float64)
                row[(homolog * 3 + axis) * width:(homolog * 3 + axis + 1) * width] = gamma[anchor]
                rows.append(row)
    return torch.stack(rows)


def _predict(hierarchy, sites: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
    gamma = gamma_basis(hierarchy, sites)
    width = hierarchy.n_z
    output = []
    for homolog in range(2):
        axes = []
        for axis in range(3):
            coeff = latent[(homolog * 3 + axis) * width:(homolog * 3 + axis + 1) * width]
            axes.append(gamma @ coeff)
        output.append(torch.stack(axes, dim=-1))
    return torch.stack(output)


def linear_experiment() -> dict:
    hierarchy = build_toy_hierarchy()
    generator = torch.Generator().manual_seed(2026112201)
    dimension = 2 * 3 * hierarchy.n_z
    truth = 0.4 * torch.randn(dimension, dtype=torch.float64, generator=generator)
    design = _design(hierarchy, TRAIN)
    noise = 0.2
    observation = design @ truth + noise * torch.randn(design.shape[0], dtype=torch.float64, generator=generator)
    prior_diag = torch.full((dimension,), 1.0 / (0.4 ** 2), dtype=torch.float64)
    prior_mean = torch.zeros(dimension, dtype=torch.float64)
    reference_mean, reference_cov = dense_reference(prior_diag, prior_mean, design, noise ** 2, observation)
    cg_mean = conditional_mean(prior_diag, prior_mean, design, noise ** 2, observation)
    sites, spectrum = information_sites(design, noise ** 2, 64)
    mean_gap = float(torch.linalg.norm(cg_mean - reference_mean) / torch.linalg.norm(reference_mean))
    family_cov = woodbury_covariance(prior_diag, sites)
    explained = spectrum["captured_trace_fraction"]
    # Legacy Adam on the Gaussian objective.
    mean = torch.zeros(dimension, dtype=torch.float64, requires_grad=True)
    factor = torch.zeros(64, dimension, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([mean, factor], lr=0.05)
    for _ in range(20):
        optimizer.zero_grad()
        loss = _gaussian_objective(mean, factor, design, observation, noise ** 2, prior_diag, prior_mean)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        legacy_mean = mean.detach().clone()
        legacy_cov = woodbury_covariance(prior_diag, factor.detach())
        oi_mean = cg_mean.detach()
        oi_cov = family_cov.detach()
    near = _score(hierarchy, NEAR, truth, reference_mean, legacy_mean, oi_mean, reference_cov, legacy_cov, oi_cov, noise ** 2)
    far = _score(hierarchy, FAR, truth, reference_mean, legacy_mean, oi_mean, reference_cov, legacy_cov, oi_cov, noise ** 2)
    return {
        "dimension": dimension,
        "conditional_mean_relative": mean_gap,
        "rank64_trace_fraction": explained,
        "rank": spectrum["rank"],
        "legacy_mean_error": float(torch.linalg.norm(legacy_mean - reference_mean)),
        "oi_mean_error": float(torch.linalg.norm(oi_mean - reference_mean)),
        "near": near,
        "far": far,
    }


def _gaussian_objective(mean, sites, design, observation, noise_var, prior_diag, prior_mean) -> torch.Tensor:
    residual = observation - design @ mean
    data = 0.5 * torch.sum(residual * residual) / noise_var
    covariance = woodbury_covariance(prior_diag, sites)
    trace = 0.5 * torch.trace(design @ covariance @ design.transpose(0, 1)) / noise_var
    delta = mean - prior_mean
    logdet_prior = -torch.sum(torch.log(prior_diag))
    if int(sites.shape[0]) == 0:
        logdet_post = logdet_prior
    else:
        gram = torch.eye(sites.shape[0], dtype=sites.dtype) + (sites * (1.0 / prior_diag).reshape(1, -1)) @ sites.transpose(0, 1)
        logdet_post = logdet_prior - torch.logdet(gram)
    trace_precision = torch.sum(prior_diag * torch.diagonal(covariance))
    kl = 0.5 * (logdet_prior - logdet_post - mean.numel() + trace_precision + torch.sum(prior_diag * delta * delta))
    return data + trace + kl


def _score(hierarchy, sites, truth, reference, legacy, oi, reference_cov, legacy_cov, oi_cov, noise_var) -> dict:
    def rmse(latent):
        return float(torch.sqrt(torch.mean((_predict(hierarchy, sites, latent) - _predict(hierarchy, sites, truth)) ** 2)))
    def density(latent, covariance):
        predicted = _predict(hierarchy, sites, latent).reshape(-1)
        observed = _predict(hierarchy, sites, truth).reshape(-1)
        # Marginal variance of B latent, using only the diagonal blocks would miss cross terms.
        # Use the pushed covariance of the stacked coordinates.
        design = _design(hierarchy, sites)
        variance = torch.diagonal(design @ covariance @ design.transpose(0, 1)) + noise_var
        return float(-0.5 * torch.mean((observed - predicted) ** 2 / variance + torch.log(2 * torch.pi * variance)))
    return {
        "rmse_reference": rmse(reference),
        "rmse_legacy": rmse(legacy),
        "rmse_oi": rmse(oi),
        "score_reference": density(reference, reference_cov),
        "score_legacy": density(legacy, legacy_cov),
        "score_oi": density(oi, oi_cov),
    }


def nonlinear_check() -> dict:
    hierarchy = build_toy_hierarchy()
    generator = torch.Generator().manual_seed(2026112202)
    dimension = 2 * 3 * hierarchy.n_z
    truth = 0.4 * torch.randn(dimension, dtype=torch.float64, generator=generator)
    fish = _design(hierarchy, TRAIN)
    igs = _design(hierarchy, IGS)
    noise = 0.2
    fish_y = fish @ truth + noise * torch.randn(fish.shape[0], dtype=torch.float64, generator=generator)
    # Unlabeled IGS: each locus is one random homolog, observed in all three axes.
    chosen = torch.randint(0, 2, (IGS.numel(),), generator=generator)
    igs_rows = []
    igs_y = []
    width = hierarchy.n_z
    gamma = gamma_basis(hierarchy, IGS)
    for locus in range(IGS.numel()):
        homolog = int(chosen[locus])
        for axis in range(3):
            row = torch.zeros(dimension, dtype=torch.float64)
            row[(homolog * 3 + axis) * width:(homolog * 3 + axis + 1) * width] = gamma[locus]
            igs_rows.append(row)
            igs_y.append(torch.dot(row, truth))
    igs_y = torch.stack(igs_y) + 0.5 * torch.randn(len(igs_y), dtype=torch.float64, generator=generator)
    prior_diag = torch.full((dimension,), 1.0 / (0.4 ** 2), dtype=torch.float64)
    sites, spectrum = information_sites(fish, noise ** 2, 64)
    oi_mean = conditional_mean(prior_diag, torch.zeros(dimension), fish, noise ** 2, fish_y)
    legacy_mean = torch.zeros(dimension, dtype=torch.float64, requires_grad=True)
    legacy_sites = torch.zeros(64, dimension, dtype=torch.float64, requires_grad=True)
    log_sigma = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([legacy_mean, legacy_sites, log_sigma], lr=0.05)
    losses = []
    for _ in range(20):
        optimizer.zero_grad()
        sigma2 = torch.exp(2 * log_sigma) * (0.2 ** 2)
        loss = _gaussian_objective(legacy_mean, legacy_sites, fish, fish_y, sigma2, prior_diag, torch.zeros(dimension))
        loss = loss + _mixture(hierarchy, legacy_mean, igs_y, sigma2 * 4)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        oi_loss = _gaussian_objective(oi_mean, sites, fish, fish_y, torch.tensor(noise ** 2), prior_diag, torch.zeros(dimension))
        oi_loss = oi_loss + _mixture(hierarchy, oi_mean, igs_y, torch.tensor(0.25))
    return {
        "rank64_trace_fraction": spectrum["captured_trace_fraction"],
        "legacy_final": losses[-1],
        "legacy_start": losses[0],
        "oi_objective": float(oi_loss),
        "sigma_multiplier": float(torch.exp(2 * log_sigma.detach())),
        "legacy_rmse": _score(hierarchy, NEAR, truth, oi_mean, legacy_mean.detach(), oi_mean, woodbury_covariance(prior_diag, sites), woodbury_covariance(prior_diag, legacy_sites.detach()), woodbury_covariance(prior_diag, sites), noise ** 2)["rmse_legacy"],
        "oi_rmse": _score(hierarchy, NEAR, truth, oi_mean, legacy_mean.detach(), oi_mean, woodbury_covariance(prior_diag, sites), woodbury_covariance(prior_diag, legacy_sites.detach()), woodbury_covariance(prior_diag, sites), noise ** 2)["rmse_oi"],
    }


def _mixture(hierarchy, latent, observation, variance) -> torch.Tensor:
    """Unlabeled IGS: each locus-axis is an equal mixture of the two homologs."""
    gamma = gamma_basis(hierarchy, IGS)
    width = hierarchy.n_z
    total = latent.new_zeros(())
    cursor = 0
    normalizer = -0.5 * torch.log(2 * torch.pi * variance)
    for _locus in range(IGS.numel()):
        for axis in range(3):
            logs = []
            for homolog in range(2):
                coeff = latent[(homolog * 3 + axis) * width:(homolog * 3 + axis + 1) * width]
                mean = torch.dot(gamma[cursor // 3], coeff)
                delta = observation[cursor] - mean
                logs.append(normalizer - 0.5 * delta * delta / variance)
            total = total - (torch.logsumexp(torch.stack(logs), 0) - torch.log(latent.new_tensor(2.0)))
            cursor += 1
    return total


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"sampler": sampler_identity(), "linear": linear_experiment(), "nonlinear": nonlinear_check()}
    (OUT / "g1.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"dense": payload["sampler"]["dense_versus_explicit"], "mean": payload["linear"]["conditional_mean_relative"], "fraction": payload["linear"]["rank64_trace_fraction"], "legacy": payload["linear"]["legacy_mean_error"], "oi": payload["linear"]["oi_mean_error"]}), flush=True)


if __name__ == "__main__":
    main()
