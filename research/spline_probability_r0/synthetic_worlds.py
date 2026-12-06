"""Worlds A, B and C. Truth is written apart from the tensors the fitter may read."""

from __future__ import annotations

from pathlib import Path

import torch

from research.spline_probability_r0.basis_projection import (
    LENGTH_BP,
    RELATIVE_STD,
    build_toy_hierarchy,
    gamma_basis,
    nullspace_workspace,
    residual_covariance,
)
from research.spline_probability_r0.joint_toy_inference import (
    TRAIN_LOCI,
    HELD_NEAR,
    HELD_FAR,
    IGS_LOCI,
    hic_rate,
    render_dapi,
    yaw_matrix,
)

WORLDS = {
    "A": {"a_w": 0.0, "ell": 200_000.0, "sigma_loc": 0.20, "psf": 0.45, "sigma_h": 0.80},
    "B": {"a_w": 0.55, "ell": 200_000.0, "sigma_loc": 0.20, "psf": 0.45, "sigma_h": 0.80},
    "C": {"a_w": 0.0, "ell": 200_000.0, "sigma_loc": 0.45, "psf": 0.90, "sigma_h": 1.60},
}
TAU = 0.40
EXPOSURE = 30.0
SIGMA_IGS = 0.5


def _pack_std(hierarchy, tau: float) -> torch.Tensor:
    parts = [torch.full((width,), scale * tau, dtype=torch.float64) for width, scale in zip(hierarchy.widths, RELATIVE_STD)]
    return torch.cat(parts)


def _sample_latent(hierarchy, workspace, truth: dict, generator: torch.Generator):
    z_std = _pack_std(hierarchy, truth["tau"])
    z = torch.randn(2, 3, hierarchy.n_z, dtype=torch.float64, generator=generator) * z_std.reshape(1, 1, -1)
    cov = residual_covariance(workspace, truth["ell"])
    if truth["a_w"] == 0.0:
        beta = torch.zeros(2, 3, workspace["coefficients"].shape[1], dtype=torch.float64)
        return z, beta
    spectrum, vectors = torch.linalg.eigh(0.5 * (cov + cov.transpose(0, 1)))
    keep = spectrum > 1.0e-8 * spectrum[-1]
    factor = vectors[:, keep] * torch.sqrt(spectrum[keep])
    white = torch.randn(2, 3, int(keep.sum()), dtype=torch.float64, generator=generator)
    beta = truth["a_w"] * torch.einsum("ij,abj->abi", factor, white)
    return z, beta


def _curve(hierarchy, workspace, gamma_map, fine_map, z, beta, sites):
    center = torch.einsum("sk,ahk->ash", gamma_map, z)
    if beta.shape[-1] == 0:
        return center
    residual_map = fine_map @ workspace["coefficients"]
    return center + torch.einsum("sk,ahk->ash", residual_map, beta)


def generate_dataset(world: str, seed: int, directory: Path, hierarchy=None, workspace=None) -> dict:
    truth_par = {"tau": TAU, "exposure": EXPOSURE, "sigma_igs": SIGMA_IGS, **WORLDS[world]}
    hierarchy = hierarchy or build_toy_hierarchy()
    workspace = workspace or nullspace_workspace(hierarchy, 62_500.0, 25_000.0)
    fit_workspace = nullspace_workspace(hierarchy, 125_000.0, 50_000.0)
    generator = torch.Generator().manual_seed(int(seed))
    loci = {
        "train": torch.tensor(TRAIN_LOCI, dtype=torch.float64),
        "near": torch.tensor(HELD_NEAR, dtype=torch.float64),
        "far": torch.tensor(HELD_FAR, dtype=torch.float64),
        "igs": torch.tensor(IGS_LOCI, dtype=torch.float64),
    }
    gamma_train = gamma_basis(hierarchy, loci["train"])
    gamma_near = gamma_basis(hierarchy, loci["near"])
    gamma_far = gamma_basis(hierarchy, loci["far"])
    gamma_igs = gamma_basis(hierarchy, loci["igs"])
    fine_train = _fine_basis(workspace, loci["train"])
    fine_near = _fine_basis(workspace, loci["near"])
    fine_far = _fine_basis(workspace, loci["far"])
    fine_igs = _fine_basis(workspace, loci["igs"])
    dapi_sites, dapi_weights = _dapi_sites(hierarchy)
    gamma_dapi = gamma_basis(hierarchy, dapi_sites)
    fine_dapi = _fine_basis(workspace, dapi_sites)
    cells = []
    for _cell in range(6):
        z, beta = _sample_latent(hierarchy, workspace, truth_par, generator)
        yaw = torch.randn((), dtype=torch.float64, generator=generator) * 0.015
        translation = torch.randn(3, dtype=torch.float64, generator=generator) * 0.25
        rotation = yaw_matrix(yaw)
        def place(gamma_map, fine_map, sites):
            canonical = _curve(hierarchy, workspace, gamma_map, fine_map, z, beta, sites)
            return canonical @ rotation.transpose(0, 1) + translation
        fish = place(gamma_train, fine_train, loci["train"])
        fish = fish +  truth_par["sigma_loc"] * torch.randn(fish.shape, dtype=torch.float64, generator=generator)
        near = place(gamma_near, fine_near, loci["near"])
        near = near + truth_par["sigma_loc"] * torch.randn(near.shape, dtype=torch.float64, generator=generator)
        far = place(gamma_far, fine_far, loci["far"])
        far = far + truth_par["sigma_loc"] * torch.randn(far.shape, dtype=torch.float64, generator=generator)
        homolog = torch.randint(0, 2, (4,), generator=generator)
        igs_clean = place(gamma_igs, fine_igs, loci["igs"])
        igs = torch.stack([igs_clean[int(homolog[index]), index] for index in range(4)])
        igs = igs + SIGMA_IGS * torch.randn(igs.shape, dtype=torch.float64, generator=generator)
        dapi_curve = place(gamma_dapi, fine_dapi, dapi_sites)
        image = render_dapi(
            dapi_curve.reshape(-1, 3), torch.cat([dapi_weights, dapi_weights]) / 1_000_000.0,
            torch.tensor(truth_par["psf"], dtype=torch.float64), _voxels(),
        )
        image = image + 0.02 * torch.randn(image.shape, dtype=torch.float64, generator=generator)
        speed = _speed(hierarchy, workspace, z, beta)
        outside = _outside(dapi_curve)
        cells.append({
            "fish": fish, "near": near, "far": far, "igs": igs, "dapi": image,
            "yaw": yaw, "translation": translation, "speed_max": speed, "outside": outside,
            "z": z, "beta": beta,
        })
    rate = hic_rate(hierarchy, workspace, truth_par["tau"], truth_par["a_w"], truth_par["ell"], truth_par["sigma_h"], truth_par["exposure"])
    counts = torch.poisson(rate, generator=generator)
    train = {
        "world": world,
        "fish": torch.stack([cell["fish"] for cell in cells[:4]]),
        "dapi": torch.stack([cell["dapi"] for cell in cells[:4]]),
        "igs": torch.stack([cell["igs"] for cell in cells[:4]]),
        "hic_counts": counts,
        "loci_train": loci["train"],
        "loci_igs": loci["igs"],
    }
    heldout = {
        "near": torch.stack([cell["near"] for cell in cells]),
        "far": torch.stack([cell["far"] for cell in cells]),
        "test_fish": torch.stack([cell["fish"] for cell in cells[4:]]),
        "test_dapi": torch.stack([cell["dapi"] for cell in cells[4:]]),
        "test_igs": torch.stack([cell["igs"] for cell in cells[4:]]),
        "loci_near": loci["near"],
        "loci_far": loci["far"],
    }
    truth = {
        "parameters": truth_par,
        "poses": [{"yaw": cell["yaw"], "translation": cell["translation"]} for cell in cells],
        "speed_max": [cell["speed_max"] for cell in cells],
        "outside": [cell["outside"] for cell in cells],
        "seed": int(seed),
    }
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(train, directory / "train_observations.pt")
    torch.save(heldout, directory / "heldout_observations.pt")
    torch.save(truth, directory / "truth.pt")
    return {"speed_max": max(truth["speed_max"]), "outside_max": max(truth["outside"]), "hic_sum": float(counts.sum())}


def _fine_basis(workspace, sites):
    from research.spline_probability_r0.basis_projection import basis_matrix
    return basis_matrix(workspace["fine_knots"], sites)


def _voxels() -> torch.Tensor:
    xs = torch.linspace(-2.0, 2.0, 9, dtype=torch.float64)
    ys = torch.linspace(-2.0, 2.0, 9, dtype=torch.float64)
    zs = torch.linspace(-1.5, 1.5, 7, dtype=torch.float64)
    zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")
    return torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)


def _dapi_sites(hierarchy):
    from research.spline_probability_r0.basis_projection import quadrature_grid
    return quadrature_grid(hierarchy.fine_knots, 100_000.0, 2)


def _speed(hierarchy, workspace, z, beta) -> float:
    from model.bspline import eval_derivative
    sites = torch.linspace(0.0, LENGTH_BP, 161, dtype=torch.float64)[1:-1]
    gamma = gamma_basis(hierarchy, sites)
    center = torch.einsum("sk,ahk->ash", gamma, z)
    residual = torch.einsum("sk,ahk->ash", _fine_basis(workspace, sites) @ workspace["coefficients"], beta)
    curve_controls_not_used = center + residual
    # Finite difference in μm/Mb. The field is already in micrometres.
    delta = curve_controls_not_used[:, 1:, :] - curve_controls_not_used[:, :-1, :]
    step_mb = (sites[1] - sites[0]) / 1_000_000.0
    return float(torch.linalg.norm(delta, dim=-1).max() / step_mb)


def _outside(curve: torch.Tensor) -> float:
    xy = curve[..., :2]
    z = curve[..., 2]
    bad = (xy.abs() > 2.0).any(dim=-1) | (z.abs() > 1.5)
    return float(bad.double().mean())


def load_train(path: Path) -> dict:
    if path.name != "train_observations.pt":
        raise RuntimeError("FITTER_TRUTH_PATH")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    forbidden = {"z", "beta", "yaw", "translation", "near", "far", "truth", "a_w"}
    if forbidden & set(blob):
        raise RuntimeError("FITTER_RECEIVED_TRUTH")
    return blob
