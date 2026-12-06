"""Local sensitivity of the fitting model at the locked parameter values."""

from __future__ import annotations

import torch

from research.spline_probability_r0.basis_projection import basis_matrix, gamma_basis, residual_covariance
from research.spline_probability_r0.joint_toy_inference import BIN_CENTERS, TRAIN_LOCI, ToyModel, hic_rate


def _dapi_center(model: ToyModel, values: dict) -> torch.Tensor:
    generator = torch.Generator().manual_seed(2026112101)
    relative = model.relative
    images = []
    coefficient = None if values["a_w"] == 0 else (values["a_w"] ** 2) * residual_covariance(model.workspace, values["ell"])
    factor = None if coefficient is None else torch.linalg.cholesky(0.5 * (coefficient + coefficient.transpose(0, 1)))
    from research.spline_probability_r0.joint_toy_inference import render_dapi
    for _draw in range(4):
        points = []
        for _homolog in range(2):
            axes = []
            for _axis in range(3):
                z = torch.randn(model.hierarchy.n_z, dtype=torch.float64, generator=generator) * relative * values["tau"]
                center = model.gamma["dapi"] @ z
                if factor is not None:
                    beta = factor @ torch.randn(factor.shape[0], dtype=torch.float64, generator=generator)
                    center = center + (model.fine["dapi"] @ model.workspace["coefficients"]) @ beta
                axes.append(center)
            points.append(torch.stack(axes, dim=-1))
        images.append(render_dapi(torch.cat(points, 0), model.dapi_weights.repeat(2), torch.tensor(values["psf"], dtype=torch.float64), model.voxels))
    return torch.stack(images).mean(0)[model.voxels.shape[0] // 2]


def _moments(model: ToyModel, values: dict) -> torch.Tensor:
    sites = torch.tensor(TRAIN_LOCI, dtype=torch.float64)
    gamma = gamma_basis(model.hierarchy, sites)
    relative = model.relative
    amplitude = values["a_w"]
    coefficient = (amplitude ** 2) * residual_covariance(model.workspace, values["ell"]) if amplitude > 0 else None
    residual = basis_matrix(model.workspace["fine_knots"], sites) @ model.workspace["coefficients"]
    def variance(index):
        center = torch.sum((gamma[index] * relative * values["tau"]) ** 2)
        extra = 0.0 if coefficient is None else torch.dot(residual[index], coefficient @ residual[index])
        return center + extra + values["sigma_loc"] ** 2
    def cross():
        center = torch.sum((gamma[0] * gamma[1]) * (relative * values["tau"]) ** 2)
        if coefficient is None:
            return center
        return center + torch.dot(residual[0], coefficient @ residual[1])
    rate = hic_rate(
        model.hierarchy, model.workspace, values["tau"], values["a_w"], values["ell"],
        values["sigma_h"], values["exposure"],
    )
    center_voxel = _dapi_center(model, values)
    return torch.cat([torch.stack([variance(0), variance(1), cross(), center_voxel]), rate])


def jacobian(model: ToyModel, base: dict) -> dict:
    names = ["a_w", "ell", "tau", "sigma_loc", "psf", "sigma_h", "exposure"]
    center = _moments(model, base)
    columns = []
    for name in names:
        step = 0.01 * max(abs(base[name]), 1.0)
        plus = dict(base)
        minus = dict(base)
        if name == "a_w" and base["a_w"] == 0.0:
            plus["a_w"] = step
            columns.append((_moments(model, plus) - center) / step)
            continue
        plus[name] = base[name] + step
        minus[name] = max(base[name] - step, 0.0) if name == "a_w" else base[name] - step
        columns.append((_moments(model, plus) - _moments(model, minus)) / (plus[name] - minus[name]))
    matrix = torch.stack(columns, dim=1)
    interest = matrix[:, :2]
    nuisance = matrix[:, 2:]
    gram_n = nuisance.transpose(0, 1) @ nuisance
    gram_i = interest.transpose(0, 1) @ interest
    cross = interest.transpose(0, 1) @ nuisance
    profile = gram_i - cross @ torch.linalg.pinv(gram_n) @ cross.transpose(0, 1)
    spectrum = torch.linalg.eigvalsh(0.5 * (profile + profile.transpose(0, 1)))
    return {
        "names": names,
        "jacobian_norm": float(torch.linalg.norm(matrix)),
        "profile_eigenvalues": [float(value) for value in spectrum],
        "raw_interest_eigenvalues": [float(value) for value in torch.linalg.eigvalsh(gram_i)],
        "nuisance_rank": int(torch.linalg.matrix_rank(gram_n)),
    }
