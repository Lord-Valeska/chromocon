"""Exact isotropic marginal likelihood. Quadratic term is r^T K^{-1} r."""

from __future__ import annotations

import numpy as np

from model.ccmp.params import JITTER_KY


def gaussian_loglik(target: np.ndarray, mean: np.ndarray, covariance: np.ndarray, jitter: float = JITTER_KY) -> dict:
    residual = np.asarray(target, dtype=np.float64) - np.asarray(mean, dtype=np.float64)
    base = 0.5 * (covariance + covariance.T)
    eig = np.linalg.eigvalsh(base)
    cond = float(eig[-1] / eig[0]) if eig[0] > 0 else float("inf")
    used = base if jitter == 0.0 else base + float(jitter) * np.eye(base.shape[0])
    sign, logdet = np.linalg.slogdet(used)
    if sign <= 0:
        return {"loglik": -1e30, "finite": False, "cond_before_jitter": cond, "jitter": float(jitter), "linear_residual": None}
    sol = np.linalg.solve(used, residual)
    quad = float(residual @ sol)
    return {
        "loglik": float(-0.5 * (logdet + quad + len(residual) * np.log(2.0 * np.pi))),
        "quadratic": quad,
        "wrong_target_quadratic": float(np.asarray(target, dtype=np.float64).reshape(-1)[: len(sol)] @ sol) if np.asarray(target).reshape(-1).size == len(sol) else None,
        "finite": True,
        "cond_before_jitter": cond,
        "min_eig_before_jitter": float(eig[0]),
        "jitter": float(jitter),
        "linear_residual": float(np.linalg.norm(used @ sol - residual)),
        "observation_noise": False,
    }


def prepare_isotropic(operator: np.ndarray, target: np.ndarray, weights: np.ndarray, mu: np.ndarray, nuclear: np.ndarray) -> dict:
    ones = np.ones(operator.shape[1])
    v = operator @ ones
    h = operator - np.outer(v, weights)
    lam, rot = np.linalg.eigh(0.5 * (nuclear + nuclear.T))
    target = np.asarray(target, dtype=np.float64)
    if target.ndim == 1:
        target = target.reshape(-1, 3)
    return {
        "H": h,
        "v": v,
        "vv": np.outer(v, v),
        "lam": lam,
        "rot": rot,
        "target_eig": target @ rot,
        "mu_eig": rot.T @ np.asarray(mu, dtype=np.float64),
        "m": int(operator.shape[0]),
    }


def isotropic_loglik(prepared: dict, scalar_kernel: np.ndarray, jitter: float = JITTER_KY) -> dict:
    hk = prepared["H"] @ scalar_kernel @ prepared["H"].T
    hk = 0.5 * (hk + hk.T)
    total = 0.0
    pieces = []
    finite = True
    for axis, lam in enumerate(prepared["lam"]):
        cov = hk + float(lam) * prepared["vv"]
        info = gaussian_loglik(
            prepared["target_eig"][:, axis],
            prepared["v"] * prepared["mu_eig"][axis],
            cov,
            jitter,
        )
        pieces.append(info)
        total += info["loglik"]
        finite = finite and info["finite"]
    return {
        "loglik": float(total),
        "axes": pieces,
        "finite": finite,
        "jitter": float(jitter),
        "cond_max": max(item["cond_before_jitter"] for item in pieces),
        "min_eig_min": min(item["min_eig_before_jitter"] for item in pieces),
        "linear_residual_max": max(item["linear_residual"] for item in pieces),
        "observation_noise": False,
    }


def full_observation_loglik(operator, target, scalar_kernel, weights, mu, nuclear, jitter: float = JITTER_KY) -> dict:
    n = scalar_kernel.shape[0]
    centering = np.eye(n) - np.ones((n, 1)) @ np.asarray(weights).reshape(1, n)
    shape = centering @ scalar_kernel @ centering.T
    cov_x = np.kron(shape, np.eye(3)) + np.kron(np.ones((n, n)), nuclear)
    cov_x = 0.5 * (cov_x + cov_x.T)
    big = np.kron(operator, np.eye(3))
    mean = big @ np.tile(np.asarray(mu, dtype=np.float64), n)
    cov = big @ cov_x @ big.T
    flat = np.asarray(target, dtype=np.float64).reshape(-1)
    return gaussian_loglik(flat, mean, cov, jitter)
