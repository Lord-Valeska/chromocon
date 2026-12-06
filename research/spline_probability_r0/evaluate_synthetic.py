"""Held-out scores. This module is the only one that opens held-out synthetic observations."""

from __future__ import annotations

import math

import torch

from research.spline_probability_r0.joint_toy_inference import BOUNDS, SIGMA_IGS, ToyModel, _bounded, _raw, yaw_matrix

CHI50 = 2.365973884375338
CHI90 = 6.251388631170325


def log_density(observed: torch.Tensor, mean: torch.Tensor, covariance: torch.Tensor) -> float:
    delta = (observed - mean).reshape(-1, 1)
    chol = torch.linalg.cholesky(covariance)
    solved = torch.cholesky_solve(delta, chol)
    logdet = 2 * torch.sum(torch.log(torch.diagonal(chol)))
    return float(-0.5 * (torch.sum(delta * solved) + logdet + 3 * math.log(2 * math.pi)))


def mahalanobis(observed, mean, covariance) -> float:
    delta = (observed - mean).reshape(-1, 1)
    solved = torch.cholesky_solve(delta, torch.linalg.cholesky(covariance))
    return float(torch.sum(delta * solved))


def condition_pose(model: ToyModel, fish, dapi, igs, hypers: dict, steps: int = 40) -> torch.Tensor:
    names = ["tau", "sigma_loc", "psf", "sigma_h", "exposure"] + (["a_w", "ell"] if model.use_residual else [])
    raw = {}
    for name in names:
        if name not in hypers:
            continue
        raw[name] = torch.tensor(_raw(float(hypers[name]), *BOUNDS[name]), dtype=torch.float64)
    observations = {"fish": fish.unsqueeze(0), "dapi": dapi.unsqueeze(0), "igs": igs.unsqueeze(0), "hic_counts": torch.ones(28, dtype=torch.float64)}
    pose = torch.zeros(1, 4, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([pose], lr=0.02)
    for _step in range(steps):
        optimizer.zero_grad()
        value = model.objective(observations, raw, pose) - model._poisson(
            observations["hic_counts"], _bounded(raw["tau"], *BOUNDS["tau"]),
            _bounded(raw["a_w"], *BOUNDS["a_w"]) if model.use_residual else raw["tau"] * 0,
            _bounded(raw["ell"], *BOUNDS["ell"]) if model.use_residual else raw["tau"] * 0 + 200_000.0,
            _bounded(raw["sigma_h"], *BOUNDS["sigma_h"]), _bounded(raw["exposure"], *BOUNDS["exposure"]),
        )
        if not torch.isfinite(value):
            break
        (-value).backward()
        optimizer.step()
    return pose.detach()[0]


def score_split(model: ToyModel, fish, pose_row, hypers: dict, observed: torch.Tensor, kind: str) -> dict:
    rotation = yaw_matrix(pose_row[3])
    translation = pose_row[:3]
    means, covariances = model.predictive(
        fish, rotation, translation, hypers["tau"], hypers["sigma_loc"], hypers["a_w"], hypers["ell"], kind,
    )
    logs, errors, covered50, covered90, widths = [], [], [], [], []
    for homolog in range(2):
        for locus in range(observed.shape[1]):
            cov = covariances[homolog, locus]
            mean = means[homolog, locus]
            point = observed[homolog, locus]
            logs.append(log_density(point, mean, cov))
            errors.append(float(torch.linalg.norm(point - mean)))
            stat = mahalanobis(point, mean, cov)
            covered50.append(stat <= CHI50)
            covered90.append(stat <= CHI90)
            widths.append(float(torch.sqrt(torch.trace(cov) / 3)))
    return {
        "log_density": float(sum(logs) / len(logs)),
        "rmse": float(torch.tensor(errors).mean()),
        "cover50": float(sum(covered50) / len(covered50)),
        "cover90": float(sum(covered90) / len(covered90)),
        "width": float(sum(widths) / len(widths)),
    }
