"""M0/M1 objective. q is the exact FISH conditional Gaussian and keeps the cross covariance."""

from __future__ import annotations

import math

import torch

from research.spline_probability_r0.basis_projection import (
    RELATIVE_STD,
    basis_matrix,
    build_toy_hierarchy,
    gamma_basis,
    nullspace_workspace,
    quadrature_grid,
    residual_covariance,
)

TRAIN_LOCI = (800_000.0, 1_100_000.0, 6_600_000.0, 6_900_000.0)
HELD_NEAR = (950_000.0, 1_250_000.0, 6_450_000.0, 7_050_000.0)
HELD_FAR = (3_400_000.0, 3_900_000.0, 4_300_000.0, 4_600_000.0)
IGS_LOCI = (2_000_000.0, 2_600_000.0, 5_400_000.0, 5_800_000.0)
BIN_CENTERS = tuple(500_000.0 + index * 1_000_000.0 for index in range(8))
SIGMA_IGS = 0.5
DAPI_NOISE = 0.02
DAPI_BACKGROUND = 0.02
BOUNDS = {
    "tau": (0.05, 2.0),
    "sigma_loc": (0.05, 1.5),
    "psf": (0.15, 2.5),
    "sigma_h": (0.2, 4.0),
    "exposure": (1.0, 300.0),
    "a_w": (0.0, 2.0),
    "ell": (50_000.0, 2_000_000.0),
}


def yaw_matrix(yaw: torch.Tensor) -> torch.Tensor:
    cosine = torch.cos(yaw)
    sine = torch.sin(yaw)
    zero = yaw * 0
    one = cosine * 0 + 1
    return torch.stack([
        torch.stack([cosine, -sine, zero]),
        torch.stack([sine, cosine, zero]),
        torch.stack([zero, zero, one]),
    ])


def _bounded(raw: torch.Tensor, low: float, high: float) -> torch.Tensor:
    return low + (high - low) * torch.sigmoid(raw)


def _raw(value: float, low: float, high: float) -> float:
    fraction = min(0.999, max(0.001, (value - low) / (high - low)))
    return math.log(fraction / (1.0 - fraction))


def render_dapi(points: torch.Tensor, weights: torch.Tensor, psf: torch.Tensor, voxels: torch.Tensor) -> torch.Tensor:
    variance = psf ** 2
    delta = voxels[:, None, :] - points[None, :, :]
    quad = torch.sum(delta * delta, dim=-1) / variance
    density = torch.exp(-0.5 * quad) / ((2.0 * math.pi * variance) ** 1.5)
    return DAPI_BACKGROUND + density @ weights


def hic_rate(hierarchy, workspace, tau, amplitude, ell, sigma_h, exposure) -> torch.Tensor:
    bins = torch.tensor(BIN_CENTERS, dtype=torch.float64)
    gamma = gamma_basis(hierarchy, bins)
    residual = basis_matrix(workspace["fine_knots"], bins) @ workspace["coefficients"]
    relative = torch.cat([gamma.new_full((width,), scale) for width, scale in zip(hierarchy.widths, RELATIVE_STD)])
    coefficient = None if (not torch.is_tensor(amplitude) and float(amplitude) == 0.0) else (amplitude ** 2) * residual_covariance(workspace, ell)
    rates = []
    for left in range(8):
        for right in range(left + 1, 8):
            delta_g = (gamma[left] - gamma[right]) * relative
            variance = torch.sum((delta_g * tau) ** 2)
            if coefficient is not None and residual.shape[1] > 0:
                delta_w = residual[left] - residual[right]
                variance = variance + torch.dot(delta_w, coefficient @ delta_w)
            rates.append(exposure * (1.0 + variance / (sigma_h ** 2)) ** (-1.5))
    return torch.stack(rates)


class ToyModel:
    def __init__(self, use_residual: bool):
        self.use_residual = use_residual
        self.hierarchy = build_toy_hierarchy()
        self.workspace = nullspace_workspace(self.hierarchy, 125_000.0, 50_000.0)
        self.relative = torch.cat([
            torch.full((width,), scale, dtype=torch.float64) for width, scale in zip(self.hierarchy.widths, RELATIVE_STD)
        ])
        train = torch.tensor(TRAIN_LOCI, dtype=torch.float64)
        igs = torch.tensor(IGS_LOCI, dtype=torch.float64)
        near = torch.tensor(HELD_NEAR, dtype=torch.float64)
        far = torch.tensor(HELD_FAR, dtype=torch.float64)
        dapi_sites, dapi_weights = quadrature_grid(self.hierarchy.fine_knots, 100_000.0, 2)
        xs = torch.linspace(-2.0, 2.0, 9, dtype=torch.float64)
        ys = torch.linspace(-2.0, 2.0, 9, dtype=torch.float64)
        zs = torch.linspace(-1.5, 1.5, 7, dtype=torch.float64)
        zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")
        self.voxels = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)
        self.sites = {"train": train, "igs": igs, "dapi": dapi_sites, "near": near, "far": far}
        self.dapi_weights = dapi_weights / 1_000_000.0
        self.gamma = {name: gamma_basis(self.hierarchy, sites) for name, sites in self.sites.items()}
        self.fine = {name: basis_matrix(self.workspace["fine_knots"], sites) for name, sites in self.sites.items()}

    def starts(self) -> list[dict]:
        shared = {"sigma_loc": 0.30, "psf": 0.60, "sigma_h": 1.0, "exposure": 15.0}
        if not self.use_residual:
            return [{"tau": 0.20, **shared}, {"tau": 0.80, **shared}]
        first = {"tau": 0.20, "a_w": 0.08, "ell": 500_000.0, **shared}
        second = {"tau": 0.20, "a_w": 0.90, "ell": 120_000.0, **shared}
        return [first, second]

    def fit(self, observations: dict, steps: int = 200) -> dict:
        runs = [self._one(observations, start, steps) for start in self.starts()]
        valid = [item for item in runs if item["ok"]]
        chosen = max(valid, key=lambda item: item["objective"]) if valid else runs[0]
        return {"chosen": chosen, "starts": runs, "n_failed": sum(not item["ok"] for item in runs)}

    def _one(self, observations: dict, start: dict, steps: int) -> dict:
        names = ["tau", "sigma_loc", "psf", "sigma_h", "exposure"] + (["a_w", "ell"] if self.use_residual else [])
        raw = {
            name: torch.tensor(_raw(start[name], *BOUNDS[name]), dtype=torch.float64, requires_grad=True)
            for name in names
        }
        pose = torch.zeros(observations["fish"].shape[0], 4, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([*raw.values(), pose], lr=0.02)
        last = None
        for _step in range(steps):
            optimizer.zero_grad()
            value = self.objective(observations, raw, pose)
            if not torch.isfinite(value):
                return {"ok": False, "objective": float("-inf"), "reason": "NONFINITE"}
            (-value).backward()
            torch.nn.utils.clip_grad_norm_([*raw.values(), pose], 10.0)
            optimizer.step()
            last = float(value.detach())
        with torch.no_grad():
            decoded = {name: float(_bounded(raw[name], *BOUNDS[name])) for name in names}
            if not self.use_residual:
                decoded["a_w"] = 0.0
                decoded["ell"] = 200_000.0
            decoded.update({
                "ok": True, "objective": last, "reason": "FINISHED",
                "translation": pose.detach()[:, :3].clone(), "yaw": pose.detach()[:, 3].clone(),
            })
        return decoded

    def objective(self, observations: dict, raw, pose) -> torch.Tensor:
        values = {name: _bounded(raw[name], *BOUNDS[name]) for name in raw}
        amplitude = values["a_w"] if self.use_residual else values["tau"] * 0
        ell = values["ell"] if self.use_residual else values["tau"] * 0 + 200_000.0
        coefficient = None if not self.use_residual else (amplitude ** 2) * residual_covariance(self.workspace, ell)
        total = values["tau"] * 0
        for index in range(observations["fish"].shape[0]):
            rotation = yaw_matrix(pose[index, 3])
            translation = pose[index, :3]
            total = total + self._fish(observations["fish"][index], rotation, translation, values["tau"], values["sigma_loc"], coefficient)
            samples = self._conditional_samples(
                observations["fish"][index], rotation, translation, values["tau"], values["sigma_loc"], coefficient, 4, 1000 + index,
            )
            total = total + self._dapi(samples, observations["dapi"][index], rotation, translation, values["psf"])
            total = total + self._igs(samples, observations["igs"][index], rotation, translation)
        total = total + self._poisson(observations["hic_counts"], values["tau"], amplitude, ell, values["sigma_h"], values["exposure"])
        return total

    def _split_factor(self, coefficient):
        if coefficient is None:
            return self.relative, None, self.workspace["coefficients"][:, :0]
        spectrum, vectors = torch.linalg.eigh(0.5 * (coefficient + coefficient.transpose(0, 1)))
        keep = spectrum > 1.0e-8 * spectrum[-1]
        basis = self.workspace["coefficients"] @ vectors[:, keep]
        return self.relative, torch.sqrt(torch.clamp(spectrum[keep], min=0.0)), basis

    def _design(self, kind: str, rotation, z_std, alpha_std, basis):
        gamma = self.gamma[kind] * z_std.reshape(1, -1)
        if basis.shape[1] == 0:
            spatial = gamma
        else:
            residual = (self.fine[kind] @ basis) * alpha_std.reshape(1, -1)
            spatial = torch.cat([gamma, residual], dim=1)
        block = spatial.shape[1]
        rows = []
        for anchor in range(spatial.shape[0]):
            for axis in range(3):
                rows.append(torch.cat([rotation[axis, source] * spatial[anchor] for source in range(3)]))
        return torch.stack(rows), block

    def _fish(self, fish, rotation, translation, tau, sigma_loc, coefficient) -> torch.Tensor:
        z_unit, alpha_std, basis = self._split_factor(coefficient)
        design, _block = self._design("train", rotation, z_unit * tau, alpha_std if alpha_std is not None else fish.new_zeros(0), basis)
        total = tau * 0
        eye = torch.eye(design.shape[0], dtype=torch.float64)
        cov = design @ design.transpose(0, 1) + (sigma_loc ** 2) * eye
        chol = torch.linalg.cholesky(cov)
        logdet = 2 * torch.sum(torch.log(torch.diagonal(chol)))
        for homolog in range(2):
            observed = (fish[homolog] - translation.reshape(1, 3)).reshape(-1, 1)
            solved = torch.cholesky_solve(observed, chol)
            quad = torch.sum(observed * solved)
            total = total - 0.5 * (quad + logdet + observed.numel() * math.log(2 * math.pi))
        return total

    def _conditional_samples(self, fish, rotation, translation, tau, sigma_loc, coefficient, count: int, seed: int):
        z_unit, alpha_std, basis = self._split_factor(coefficient)
        z_std = z_unit * tau
        if alpha_std is None:
            alpha_std = fish.new_zeros(0)
        design, block = self._design("train", rotation, z_std, alpha_std, basis)
        eye_y = torch.eye(design.shape[0], dtype=torch.float64)
        cov = design @ design.transpose(0, 1) + (sigma_loc ** 2) * eye_y
        chol = torch.linalg.cholesky(cov)
        solved = torch.cholesky_solve(design, chol)
        posterior = torch.eye(design.shape[1], dtype=torch.float64) - design.transpose(0, 1) @ solved
        posterior = 0.5 * (posterior + posterior.transpose(0, 1))
        smallest = torch.linalg.eigvalsh(posterior)[0]
        if float(smallest.detach()) < 0:
            posterior = posterior + (-smallest + 1e-12) * torch.eye(posterior.shape[0], dtype=torch.float64)
        shift = torch.linalg.cholesky(posterior)
        generator = torch.Generator().manual_seed(int(seed))
        draws = []
        for homolog in range(2):
            observed = (fish[homolog] - translation.reshape(1, 3)).reshape(-1, 1)
            mean = solved.transpose(0, 1) @ observed
            white = torch.randn(count, design.shape[1], dtype=torch.float64, generator=generator)
            latent = mean.reshape(1, -1) + white @ shift.transpose(0, 1)
            draws.append(self._to_curves(latent, z_std, alpha_std, basis, block))
        return draws

    def _to_curves(self, latent, z_std, alpha_std, basis, block):
        out = {}
        for kind in ("dapi", "igs"):
            axes = []
            for axis in range(3):
                piece = latent[:, axis * block:(axis + 1) * block]
                white_z = piece[:, : self.hierarchy.n_z]
                center = (white_z * z_std.reshape(1, -1)) @ self.gamma[kind].transpose(0, 1)
                if alpha_std.numel() == 0:
                    axes.append(center)
                else:
                    white_b = piece[:, self.hierarchy.n_z:]
                    axes.append(center + (white_b * alpha_std.reshape(1, -1)) @ (self.fine[kind] @ basis).transpose(0, 1))
            out[kind] = torch.stack(axes, dim=-1)
        return out

    def _dapi(self, samples, image, rotation, translation, psf) -> torch.Tensor:
        rendered = []
        for draw in range(samples[0]["dapi"].shape[0]):
            points = []
            for homolog in range(2):
                canonical = samples[homolog]["dapi"][draw]
                points.append(canonical @ rotation.transpose(0, 1) + translation)
            rendered.append(render_dapi(torch.cat(points, dim=0), self.dapi_weights.repeat(2), psf, self.voxels))
        mean = torch.stack(rendered).mean(0)
        return -0.5 * torch.sum(((image - mean) / DAPI_NOISE) ** 2)

    def _igs(self, samples, observed, rotation, translation) -> torch.Tensor:
        total = observed.new_zeros(())
        variance = SIGMA_IGS ** 2
        normalizer = -1.5 * math.log(2 * math.pi * variance)
        for draw in range(samples[0]["igs"].shape[0]):
            positions = []
            for homolog in range(2):
                positions.append(samples[homolog]["igs"][draw] @ rotation.transpose(0, 1) + translation)
            for locus in range(observed.shape[0]):
                logs = []
                for homolog in range(2):
                    delta = observed[locus] - positions[homolog][locus]
                    logs.append(normalizer - 0.5 * torch.sum(delta * delta) / variance)
                total = total + torch.logsumexp(torch.stack(logs), 0) - math.log(2.0)
        return total / samples[0]["igs"].shape[0]

    def predictive(self, fish, rotation, translation, tau, sigma_loc, amplitude, ell, kind: str):
        """Lab-frame Gaussian at held-out loci, conditional on one cell's train FISH."""
        coefficient = None if amplitude == 0 else (amplitude ** 2) * residual_covariance(self.workspace, ell)
        z_unit, alpha_std, basis = self._split_factor(coefficient)
        z_std = z_unit * tau
        if alpha_std is None:
            alpha_std = fish.new_zeros(0)
        design, block = self._design("train", rotation, z_std, alpha_std, basis)
        query, _block = self._design(kind, rotation, z_std, alpha_std, basis)
        eye = torch.eye(design.shape[0], dtype=torch.float64)
        cov = design @ design.transpose(0, 1) + (sigma_loc ** 2) * eye
        chol = torch.linalg.cholesky(cov)
        solved = torch.cholesky_solve(design, chol)
        posterior = torch.eye(design.shape[1], dtype=torch.float64) - design.transpose(0, 1) @ solved
        means = []
        covariances = []
        for homolog in range(fish.shape[0]):
            observed = (fish[homolog] - translation.reshape(1, 3)).reshape(-1, 1)
            mean_u = solved.transpose(0, 1) @ observed
            # Query rows are per anchor; split into the 4 loci.
            n_loci = query.shape[0] // 3
            predicted = []
            variance = []
            for locus in range(n_loci):
                rows = query[3 * locus: 3 * locus + 3]
                mean = translation.reshape(3, 1) + rows @ mean_u
                scatter = rows @ posterior @ rows.transpose(0, 1) + (sigma_loc ** 2) * torch.eye(3, dtype=torch.float64)
                predicted.append(mean.reshape(3))
                variance.append(0.5 * (scatter + scatter.transpose(0, 1)))
            means.append(torch.stack(predicted))
            covariances.append(torch.stack(variance))
        return torch.stack(means), torch.stack(covariances)

    def _poisson(self, counts, tau, amplitude, ell, sigma_h, exposure) -> torch.Tensor:
        rate = hic_rate(self.hierarchy, self.workspace, tau, amplitude, ell, sigma_h, exposure)
        return torch.sum(counts * torch.log(rate) - rate)
