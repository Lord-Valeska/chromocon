"""Isotropic CCMP-v4-N prior on production V2 knots."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from model.bspline import control_count, eval_bspline
from model.ccmp.params import load_v4n_params
from model.genome import HG38_CHROMOSOME_LENGTHS
from model.hierarchical_spline import build_hierarchy


def density_edges_bp(length_bp: int) -> np.ndarray:
    edges = [1.0]
    position = 1.0
    while position + 500_000.0 < float(length_bp) - 1.0:
        position += 500_000.0
        edges.append(position)
    edges.append(float(length_bp))
    return np.asarray(edges, dtype=np.float64)


def window_edges(start: float, end: float, width: float) -> np.ndarray:
    edges = [float(start)]
    position = float(start)
    while position + width < float(end) - 1.0:
        position += width
        edges.append(position)
    edges.append(float(end))
    return np.asarray(edges, dtype=np.float64)


def powexp(distance: np.ndarray, coeff: float, length: float, alpha: float) -> np.ndarray:
    return coeff * np.exp(-(np.abs(distance) / length) ** alpha)


def warp_edges(x, edges, rate) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), edges[0], edges[-1])
    index = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(rate) - 1)
    widths = np.diff(edges)
    cumulative = np.concatenate([[0.0], np.cumsum(rate * widths)])
    return cumulative[index] + rate[index] * (x - edges[index])


def whiten_eta(z_local: np.ndarray, z_global: float, sigma_e: float, phi: float, sigma_a: float) -> np.ndarray:
    """Stationary AR(1). sigma_e is the marginal standard deviation."""
    eta = np.empty(len(z_local), dtype=np.float64)
    eta[0] = sigma_e * z_local[0]
    innovation = sigma_e * np.sqrt(max(1.0 - phi * phi, 0.0))
    for index in range(1, len(z_local)):
        eta[index] = phi * eta[index - 1] + innovation * z_local[index]
    return eta + sigma_a * float(z_global)


def ar_covariance(n: int, sigma_e: float, phi: float, sigma_a: float) -> np.ndarray:
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    return (sigma_e ** 2) * (phi ** lag) + sigma_a ** 2


@lru_cache(maxsize=32)
def production_basis(chromosome: str) -> dict:
    length = int(HG38_CHROMOSOME_LENGTHS[chromosome])
    hierarchy = build_hierarchy(chromosome, length)
    knots = hierarchy.fine_knots.detach().cpu()
    count = control_count(knots)
    greville = torch.tensor(
        [float(knots[index + 1:index + 4].mean()) for index in range(count)],
        dtype=torch.float64,
    )
    eye = torch.eye(count, dtype=torch.float64)
    collocation = eval_bspline(knots, eye, greville).detach().cpu().numpy()
    values = np.unique(np.asarray(knots.numpy(), dtype=np.float64))
    nodes, weights = np.polynomial.legendre.leggauss(8)
    sites, wts = [], []
    for left, right in zip(values[:-1], values[1:]):
        if right <= left:
            continue
        half = 0.5 * (right - left)
        sites.append(0.5 * (left + right) + half * nodes)
        wts.append(half * weights)
    site = torch.tensor(np.concatenate(sites), dtype=torch.float64)
    basis = eval_bspline(knots, eye, site).detach().cpu().numpy()
    raw = basis.T @ np.concatenate(wts)
    lam = raw / float(raw.sum())
    gram_inv = np.linalg.inv(collocation)
    w = gram_inv.T @ lam
    return {
        "knots": knots,
        "length_bp": length,
        "greville": greville.numpy(),
        "G": collocation,
        "Ginv": gram_inv,
        "lambda": lam,
        "w": w,
        "edges_bp": density_edges_bp(length),
        "hierarchy_scalars": int(count),
    }


def kernel_parts(params: dict, edges_mb: np.ndarray, eta: np.ndarray, x_mb: np.ndarray):
    z = np.asarray(eta, dtype=np.float64) - params["eta0"]
    rate_s = np.exp(params["kappa_S"] * z)
    rate_m = params["wM_U"] * np.exp(params["kappa_M"] * z)
    sx = warp_edges(x_mb, edges_mb, rate_s)
    mx = warp_edges(x_mb, edges_mb, rate_m)
    ks = powexp(sx[:, None] - sx[None, :], *params["S"])
    km = powexp(mx[:, None] - mx[None, :], *params["M"])
    kt = powexp(x_mb[:, None] - x_mb[None, :], *params["T"])
    return 0.5 * (ks + ks.T), 0.5 * (km + km.T), 0.5 * (kt + kt.T)


class ChromosomePolymer:
    def __init__(self, chromosome: str, mu: np.ndarray, nuclear: np.ndarray, params: dict | None = None):
        self.chromosome = chromosome
        self.params = params or load_v4n_params()
        self.mu = np.asarray(mu, dtype=np.float64)
        self.nuclear = 0.5 * (np.asarray(nuclear, dtype=np.float64) + np.asarray(nuclear, dtype=np.float64).T)
        basis = production_basis(chromosome)
        self.knots = basis["knots"]
        self.length_bp = basis["length_bp"]
        self.greville = basis["greville"]
        self.G = basis["G"]
        self.Ginv = basis["Ginv"]
        self.w = basis["w"]
        self.edges_bp = basis["edges_bp"]
        self.edges_mb = (self.edges_bp - 1.0) / 1e6
        self.x_mb = (self.greville - 1.0) / 1e6
        self.n = len(self.greville)
        self.nu = len(self.edges_mb) - 1

    def scalar_kernel(self, eta: np.ndarray) -> np.ndarray:
        ks, km, kt = kernel_parts(self.params, self.edges_mb, eta, self.x_mb)
        kernel = ks + km + kt
        return 0.5 * (kernel + kernel.T)

    def whiten(self, z_local: np.ndarray, z_global: float) -> np.ndarray:
        return whiten_eta(z_local, z_global, self.params["sigma_e"], self.params["phi"], self.params["sigma_a"])
