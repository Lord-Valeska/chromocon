"""Hierarchical center curve and the L2 residual of a squared-exponential field.

The center curve uses the production Boehm prolongation and pivoted complement.
The residual field is orthogonal to the whole V2 function space. No jitter is added.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from model.bspline import clamped_knots, control_count, eval_bspline, quadrature
from model.hierarchical_spline import subdivision_sites
from model.round3.r3p1_spline import prolongation_matrix
from model.round3.r3p3_local_basis import pivoted_unit_complement

DEGREE = 3
LENGTH_BP = 8_000_000.0
RELATIVE_STD = (1.0, 0.35, 0.15)
EIGEN_KEEP = 1.0e-8


@dataclass
class Level:
    prolongation: torch.Tensor
    complement: torch.Tensor
    mapping: torch.Tensor
    support: str
    condition_number: float


@dataclass
class ToyHierarchy:
    length_bp: float
    coarse_knots: torch.Tensor
    fine_knots: torch.Tensor
    levels: list[Level]
    widths: tuple[int, int, int]

    @property
    def n_z(self) -> int:
        return sum(self.widths)


def build_toy_hierarchy(length_bp: float = LENGTH_BP) -> ToyHierarchy:
    knots = clamped_knots(0.0, float(length_bp), 2_000_000.0, DEGREE)
    coarse = knots.clone()
    levels: list[Level] = []
    widths = [control_count(knots, DEGREE)]
    for spacing in (1_000_000.0, 500_000.0):
        sites = subdivision_sites(knots, spacing)
        if not sites:
            count = control_count(knots, DEGREE)
            eye = torch.eye(count, dtype=torch.float64)
            empty = torch.zeros((count, 0), dtype=torch.float64)
            levels.append(Level(eye, empty, eye, "IDENTITY", 1.0))
            widths.append(0)
            continue
        new_knots, projection = prolongation_matrix(knots, sites, DEGREE)
        chosen = pivoted_unit_complement(projection)
        support = "UNIT_VECTOR"
        if chosen["rank"] != int(chosen["mapping"].shape[0]) or chosen["condition_number"] > 1.0e8:
            left, _values, _right = torch.linalg.svd(projection, full_matrices=True)
            complement = left[:, projection.shape[1]:]
            mapping = torch.cat([projection, complement], dim=1)
            singular = torch.linalg.svdvals(mapping)
            chosen = {
                "complement": complement,
                "mapping": mapping,
                "condition_number": float(singular[0] / singular[-1]),
            }
            support = "SVD_ORTHONORMAL"
        levels.append(Level(
            projection.contiguous(),
            chosen["complement"].contiguous(),
            chosen["mapping"].contiguous(),
            support,
            float(chosen["condition_number"]),
        ))
        widths.append(int(chosen["complement"].shape[1]))
        knots = new_knots
    return ToyHierarchy(float(length_bp), coarse, knots, levels, (widths[0], widths[1], widths[2]))


def apply_axis(hierarchy: ToyHierarchy, packed: torch.Tensor) -> torch.Tensor:
    theta = packed[: hierarchy.widths[0]]
    cursor = hierarchy.widths[0]
    coeff = theta
    for level, width in zip(hierarchy.levels, hierarchy.widths[1:]):
        xi = packed[cursor: cursor + width]
        coeff = level.prolongation @ coeff + level.complement @ xi
        cursor += width
    return coeff


def gamma_basis(hierarchy: ToyHierarchy, sites: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(hierarchy.n_z, dtype=torch.float64)
    columns = []
    for index in range(hierarchy.n_z):
        controls = apply_axis(hierarchy, eye[index]).reshape(-1, 1)
        columns.append(eval_bspline(hierarchy.fine_knots, controls, sites, DEGREE).reshape(-1))
    return torch.stack(columns, dim=1)


def quadrature_grid(knots: torch.Tensor, panel_bp: float, samples: int = 4):
    return quadrature(knots, samples, DEGREE, panel_bp)


def basis_matrix(knots: torch.Tensor, sites: torch.Tensor) -> torch.Tensor:
    count = control_count(knots, DEGREE)
    eye = torch.eye(count, dtype=torch.float64)
    return eval_bspline(knots, eye, sites, DEGREE)


def weighted_gram(basis: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return basis.transpose(0, 1) @ (weights.reshape(-1, 1) * basis)


def projector_matrices(basis: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gram = weighted_gram(basis, weights)
    factor = torch.linalg.cholesky(gram)
    solved = torch.cholesky_solve(basis.transpose(0, 1) * weights.reshape(1, -1), factor)
    # Π = B G^{-1} B^T W, so the matrix is basis @ solved.
    matrix = basis @ solved
    return gram, matrix


def apply_projector(matrix: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    return matrix @ values


def squared_exponential(sites: torch.Tensor, ell_bp) -> torch.Tensor:
    delta = sites.reshape(-1, 1) - sites.reshape(1, -1)
    ell = ell_bp if torch.is_tensor(ell_bp) else sites.new_tensor(float(ell_bp))
    return torch.exp(-0.5 * delta * delta / (ell ** 2))


def residual_design(hierarchy: ToyHierarchy, fine_spacing_bp: float, panel_bp: float, ell_bp: float, amplitude: float):
    """G-orthonormal residual coefficients and their squared-exponential eigenvalues."""
    nodes, weights = quadrature_grid(hierarchy.fine_knots, panel_bp)
    v2 = basis_matrix(hierarchy.fine_knots, nodes)
    fine_knots = clamped_knots(0.0, hierarchy.length_bp, fine_spacing_bp, DEGREE)
    fine = basis_matrix(fine_knots, nodes)
    gram_fine = weighted_gram(fine, weights)
    chol = torch.linalg.cholesky(gram_fine)
    coupling = v2.transpose(0, 1) @ (weights.reshape(-1, 1) * fine)
    whitened = torch.linalg.solve_triangular(chol, coupling.transpose(0, 1), upper=False).transpose(0, 1)
    _left, values, vh = torch.linalg.svd(whitened, full_matrices=True)
    rank = int((values > 1.0e-8 * float(values[0])).sum()) if values.numel() else 0
    null = vh[rank:].transpose(0, 1)
    coefficients = torch.linalg.solve_triangular(chol.transpose(0, 1), null, upper=True)
    kernel = squared_exponential(nodes, ell_bp)
    weighted_kernel = weights.reshape(-1, 1) * kernel * weights.reshape(1, -1)
    middle = fine.transpose(0, 1) @ weighted_kernel @ fine
    solved = torch.cholesky_solve(middle, chol)
    cov_c = torch.cholesky_solve(solved.transpose(0, 1), chol).transpose(0, 1)
    gram_null = gram_fine @ coefficients
    cov_alpha = gram_null.transpose(0, 1) @ cov_c @ gram_null
    cov_alpha = 0.5 * (cov_alpha + cov_alpha.transpose(0, 1))
    spectrum, vectors = torch.linalg.eigh(cov_alpha)
    ceiling = float(spectrum.max()) if spectrum.numel() else 0.0
    keep = spectrum > EIGEN_KEEP * ceiling
    kept = vectors[:, keep]
    eigenvalues = (float(amplitude) ** 2) * spectrum[keep]
    reduced = coefficients @ kept
    return {
        "nodes": nodes,
        "weights": weights,
        "fine_knots": fine_knots,
        "v2_basis": v2,
        "fine_basis": fine,
        "coefficients": reduced,
        "eigenvalues": eigenvalues,
        "spectrum_before_scale": spectrum,
        "dropped": int((~keep).sum()),
        "kept": int(keep.sum()),
        "min_eigenvalue": float(eigenvalues.min()) if int(keep.sum()) else 0.0,
        "max_eigenvalue": float(eigenvalues.max()) if int(keep.sum()) else 0.0,
        "null_rank": int(coefficients.shape[1]),
        "coupling_rank": rank,
        "coupling_residual": float(torch.linalg.norm(coupling @ coefficients)),
    }


def nullspace_workspace(hierarchy: ToyHierarchy, fine_spacing_bp: float, panel_bp: float) -> dict:
    """Residual coefficient basis. It does not depend on the kernel length."""
    nodes, weights = quadrature_grid(hierarchy.fine_knots, panel_bp)
    v2 = basis_matrix(hierarchy.fine_knots, nodes)
    fine_knots = clamped_knots(0.0, hierarchy.length_bp, fine_spacing_bp, DEGREE)
    fine = basis_matrix(fine_knots, nodes)
    gram_fine = weighted_gram(fine, weights)
    chol = torch.linalg.cholesky(gram_fine)
    coupling = v2.transpose(0, 1) @ (weights.reshape(-1, 1) * fine)
    whitened = torch.linalg.solve_triangular(chol, coupling.transpose(0, 1), upper=False).transpose(0, 1)
    _left, values, vh = torch.linalg.svd(whitened, full_matrices=True)
    rank = int((values > 1.0e-8 * float(values[0])).sum()) if values.numel() else 0
    coefficients = torch.linalg.solve_triangular(chol.transpose(0, 1), vh[rank:].transpose(0, 1), upper=True)
    return {
        "nodes": nodes,
        "weights": weights,
        "fine_knots": fine_knots,
        "v2_basis": v2,
        "fine_basis": fine,
        "coefficients": coefficients,
        "gram_fine": gram_fine,
        "chol": chol,
        "coupling_rank": rank,
        "coupling_residual": float(torch.linalg.norm(coupling @ coefficients)),
    }


def residual_covariance(workspace: dict, ell_bp: float) -> torch.Tensor:
    """Covariance of residual coefficients for a unit amplitude."""
    weights = workspace["weights"]
    fine = workspace["fine_basis"]
    kernel = squared_exponential(workspace["nodes"], ell_bp)
    weighted_kernel = weights.reshape(-1, 1) * kernel * weights.reshape(1, -1)
    middle = fine.transpose(0, 1) @ weighted_kernel @ fine
    solved = torch.cholesky_solve(middle, workspace["chol"])
    cov_c = torch.cholesky_solve(solved.transpose(0, 1), workspace["chol"]).transpose(0, 1)
    gram_null = workspace["gram_fine"] @ workspace["coefficients"]
    cov = gram_null.transpose(0, 1) @ cov_c @ gram_null
    return 0.5 * (cov + cov.transpose(0, 1))


def direct_point_covariance(workspace: dict, ell_bp: float, amplitude: float) -> torch.Tensor:
    """C_perp = (I-Π) K (I-Π)^T on the quadrature nodes. Independent implementation of the projector formula."""
    kernel = (float(amplitude) ** 2) * squared_exponential(workspace["nodes"], ell_bp)
    _gram, matrix = projector_matrices(workspace["v2_basis"], workspace["weights"])
    eye = torch.eye(matrix.shape[0], dtype=torch.float64)
    residual = eye - matrix
    return residual @ kernel @ residual.transpose(0, 1)


def residual_basis_at(design: dict, sites: torch.Tensor) -> torch.Tensor:
    fine = basis_matrix(design["fine_knots"], sites)
    return fine @ design["coefficients"]


def point_covariance(gamma_map: torch.Tensor, residual_map: torch.Tensor, tau: float, eigenvalues: torch.Tensor, relative: torch.Tensor) -> torch.Tensor:
    """Prior covariance of one axis of X at the rows of the two maps."""
    center = (gamma_map * (tau * relative).reshape(1, -1)) @ gamma_map.transpose(0, 1)
    if eigenvalues.numel() == 0:
        return center
    width = residual_map * torch.sqrt(eigenvalues).reshape(1, -1)
    return center + width @ width.transpose(0, 1)
