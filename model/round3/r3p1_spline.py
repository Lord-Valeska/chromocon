"""Exact Boehm prolongation plus one complement coordinate. Not THB and not beads."""

from __future__ import annotations

import torch

from model.bspline import clamped_knots, control_count, domain_quadrature, eval_bspline, insert_knots
from model.diploid import ChromosomeCurve


def candidate_sites(start_bp: float, stop_bp: float, spacing_bp: float) -> list[float]:
    """Fixed grid. Existing knots are skipped later; the grid itself is not chosen from a score."""
    sites = []
    value = float(start_bp)
    while value < float(stop_bp) - 1e-6:
        sites.append(value)
        value += float(spacing_bp)
    return sites


def fresh_sites(knots: torch.Tensor, sites: list[float], s_min: float, s_max: float) -> list[float]:
    accepted = []
    for site in sites:
        if not (s_min < site < s_max):
            continue
        if float(torch.min(torch.abs(knots.detach() - site))) <= 1.0:
            continue
        accepted.append(float(site))
    return accepted


def prolongation_matrix(knots: torch.Tensor, sites: list[float], degree: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """Columns of P are the images of the old unit controls. Shape (n_new, n_old)."""
    n_old = control_count(knots, degree)
    columns = []
    new_knots = None
    for index in range(n_old):
        controls = torch.zeros((n_old, 1), dtype=knots.dtype)
        controls[index, 0] = 1.0
        new_knots, image = insert_knots(knots, controls, sites, degree)
        columns.append(image[:, 0])
    return new_knots, torch.stack(columns, dim=1)


def complement(projection: torch.Tensor) -> torch.Tensor:
    """Orthonormal complement of the columns of P in Euclidean coefficient space."""
    left, _, _ = torch.linalg.svd(projection, full_matrices=True)
    rank = projection.shape[1]
    return left[:, rank:]


def factor(projection: torch.Tensor, complement_basis: torch.Tensor) -> torch.Tensor:
    return torch.cat([projection, complement_basis], dim=1)


def apply_curve(chromosome: str, length_bp: int, knots: torch.Tensor, controls: torch.Tensor) -> ChromosomeCurve:
    return ChromosomeCurve(chromosome, length_bp, knots, controls, 3)


def fixed_arc(curve: ChromosomeCurve, spacing_bp: float = 100_000.0) -> torch.Tensor:
    nodes, weights = domain_quadrature(curve.s_min, curve.s_max, spacing_bp, 2, curve.controls.dtype, curve.controls.device)
    speed = torch.linalg.vector_norm(curve.derivative(nodes), dim=-1)
    return (weights * speed).sum()


def refine_schedule(length_bp: int = 8_000_001, start_bp: float = 2_000_000.0, stop_bp: float = 6_000_000.0) -> dict:
    """Pre-specified 2 Mb -> 1 Mb -> 500 kb -> 250 kb insertion on one synthetic domain."""
    knots = clamped_knots(1.0, float(length_bp), 2_000_000.0, 3)
    n_old = control_count(knots, 3)
    coarse = torch.zeros((n_old, 3), dtype=torch.float64)
    coarse[:, 0] = torch.linspace(0.0, 2.0, n_old)
    rounds = []
    current_knots = knots
    current = coarse.clone()
    for spacing in (1_000_000.0, 500_000.0, 250_000.0):
        proposed = candidate_sites(start_bp, stop_bp, spacing)
        accepted = fresh_sites(current_knots, proposed, 1.0, float(length_bp))
        if accepted:
            current_knots, current = insert_knots(current_knots, current, accepted, 3)
        rounds.append({"spacing_bp": spacing, "proposed_bp": proposed, "inserted_bp": accepted})
    final_knots, projection = prolongation_matrix(knots, [site for row in rounds for site in row["inserted_bp"]], 3)
    basis = complement(projection)
    mapping = factor(projection, basis)
    sign, logabsdet = torch.linalg.slogdet(mapping)
    singular = torch.linalg.svdvals(mapping)
    return {
        "length_bp": length_bp,
        "interval_bp": [start_bp, stop_bp],
        "coarse_knots": knots,
        "coarse_controls": coarse,
        "final_knots": final_knots,
        "final_controls_from_curve": current,
        "final_controls_from_P": projection @ coarse,
        "projection": projection,
        "complement": basis,
        "mapping": mapping,
        "logabsdet": logabsdet,
        "sign": sign,
        "condition_number": float(singular[0] / singular[-1]),
        "rounds": rounds,
        "n_inserted": int(sum(len(row["inserted_bp"]) for row in rounds)),
        "n_coarse": int(n_old),
        "n_fine": int(projection.shape[0]),
    }
