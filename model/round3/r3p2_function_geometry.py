"""Function-space Gram matrices and complements for one refined cubic.

The Euclidean complement is the P1 construction. The L2 and H1 complements
are defined here. None of them is a truncated hierarchical B-spline.
"""

from __future__ import annotations

import torch

from model.bspline import derivative_controls, domain_quadrature, eval_bspline
from model.round3.r3p1_spline import complement, factor, refine_schedule
from model.round3.r3p2_3d_law import basis_matrix


def derivative_matrix(knots: torch.Tensor, sites: torch.Tensor, order: int) -> torch.Tensor:
    """Columns are the order-th derivatives of the cubic basis. Shape (n_sites, n_coeff)."""
    n_coeff = basis_matrix(knots, sites[:1]).shape[1]
    controls = torch.eye(n_coeff, dtype=knots.dtype)
    d_knots, d_controls = derivative_controls(knots, controls, 3)
    if order == 1:
        return eval_bspline(d_knots, d_controls, sites, 2)
    dd_knots, dd_controls = derivative_controls(d_knots, d_controls, 2)
    return eval_bspline(dd_knots, dd_controls, sites, 1)


def gram_matrices(knots: torch.Tensor, panel_bp: float = 100_000.0, order: int = 4) -> dict:
    """G0, G1, G2 on the whole spline domain.

    G0_ij = ∫ B_i B_j ds has units bp.
    G1_ij = ∫ B'_i B'_j ds has units bp^-1.
    G2_ij = ∫ B''_i B''_j ds has units bp^-3.
    """
    s_min = float(knots[3])
    s_max = float(knots[-4])
    length = s_max - s_min
    nodes, weights = domain_quadrature(s_min, s_max, panel_bp, order, knots.dtype, knots.device)
    values = basis_matrix(knots, nodes)
    first = derivative_matrix(knots, nodes, 1)
    second = derivative_matrix(knots, nodes, 2)
    g0 = values.T @ (weights[:, None] * values)
    g1 = first.T @ (weights[:, None] * first)
    g2 = second.T @ (weights[:, None] * second)
    g0 = 0.5 * (g0 + g0.T)
    g1 = 0.5 * (g1 + g1.T)
    g2 = 0.5 * (g2 + g2.T)
    return {
        "length_bp": length,
        "nodes": int(nodes.numel()),
        "weight_sum_bp": float(weights.sum()),
        "G0_bp": g0,
        "G0_normalized": g0 / length,
        "G1_per_bp": g1,
        "G2_per_bp3": g2,
        "values": values,
        "nodes_bp": nodes,
        "weights_bp": weights,
    }


def gram_complement(projection: torch.Tensor, gram: torch.Tensor) -> torch.Tensor:
    """G-orthonormal complement of the columns of P: P^T G R = 0 and R^T G R = I."""
    chol = torch.linalg.cholesky(gram)
    whitened = chol.T @ projection
    left, _, _ = torch.linalg.svd(whitened, full_matrices=True)
    null = left[:, projection.shape[1] :]
    return torch.linalg.solve_triangular(chol.T, null, upper=True)


def complement_report(projection: torch.Tensor, gram: torch.Tensor, name: str, euclidean: bool) -> dict:
    if euclidean:
        basis = complement(projection)
    else:
        basis = gram_complement(projection, gram)
    mapping = factor(projection, basis)
    singular = torch.linalg.svdvals(mapping)
    sign, logabsdet = torch.linalg.slogdet(mapping)
    gram_cross = projection.T @ gram @ basis
    euclidean_cross = projection.T @ basis
    return {
        "name": name,
        "basis": basis,
        "mapping": mapping,
        "rank": int(torch.linalg.matrix_rank(mapping)),
        "condition_number": float(singular[0] / singular[-1]),
        "logabsdet": float(logabsdet),
        "sign": float(sign),
        "gram_cross_max_abs": float(torch.max(torch.abs(gram_cross))),
        "euclidean_cross_max_abs": float(torch.max(torch.abs(euclidean_cross))),
        "basis_gram_diag_mean": float(torch.diagonal(basis.T @ gram @ basis).mean()),
    }


def support_profile(knots, complement_basis: torch.Tensor, values: torch.Tensor, nodes: torch.Tensor, weights: torch.Tensor, window) -> dict:
    """Where each complement function exceeds 1% of its maximum, and the L2 mass outside the window."""
    curves = values @ complement_basis
    outside = (nodes < window[0]) | (nodes >= window[1])
    rows = []
    for column in range(curves.shape[1]):
        curve = curves[:, column]
        peak = torch.max(torch.abs(curve))
        active = torch.abs(curve) > 0.01 * peak
        if bool(torch.any(active)):
            span = float(nodes[active][-1] - nodes[active][0])
        else:
            span = 0.0
        energy = torch.sum(weights * curve ** 2)
        leaked = torch.sum(weights[outside] * curve[outside] ** 2)
        rows.append({
            "span_bp": span,
            "outside_l2_fraction": float(leaked / energy) if float(energy) > 0 else 0.0,
            "peak_abs": float(peak),
        })
    return {
        "median_span_bp": float(torch.tensor([row["span_bp"] for row in rows]).median()),
        "max_outside_l2_fraction": max(row["outside_l2_fraction"] for row in rows),
        "columns": rows,
    }


def sobolev_gram(grams: dict, length_ref_bp: float = 1_000_000.0) -> torch.Tensor:
    """Dimensionless H1 mix: G0 / L_ref + L_ref * G1. L_ref is a stated unit, not a fitted length."""
    return grams["G0_bp"] / length_ref_bp + length_ref_bp * grams["G1_per_bp"]


def geometry_bundle() -> dict:
    spec = refine_schedule()
    knots = spec["final_knots"]
    grams = gram_matrices(knots)
    g0 = grams["G0_bp"]
    gh1 = sobolev_gram(grams)
    euclidean = complement_report(spec["projection"], g0, "coefficient_euclidean", True)
    l2 = complement_report(spec["projection"], g0, "L2_gram", False)
    h1 = complement_report(spec["projection"], gh1, "H1_mix", False)
    window = (2_000_000.0, 6_000_000.0)
    g2_eigs = torch.linalg.eigvalsh(grams["G2_per_bp3"])
    return {
        "spec": spec,
        "grams": grams,
        "euclidean": euclidean,
        "l2": l2,
        "h1": h1,
        "support_euclidean": support_profile(knots, euclidean["basis"], grams["values"], grams["nodes_bp"], grams["weights_bp"], window),
        "support_l2": support_profile(knots, l2["basis"], grams["values"], grams["nodes_bp"], grams["weights_bp"], window),
        "support_h1": support_profile(knots, h1["basis"], grams["values"], grams["nodes_bp"], grams["weights_bp"], window),
        "G2_smallest_eigenvalue": float(g2_eigs[0]),
        "G2_eigenvalues_below_1e-8_of_max": int(torch.sum(g2_eigs < 1e-8 * g2_eigs[-1])),
        "length_ref_bp": 1_000_000.0,
        "thb": "RESEARCH_CANDIDATE",
    }


def transport(mapping: torch.Tensor, n_coarse: int, scale: torch.Tensor) -> torch.Tensor:
    """A |-> F diag(I_coarse, scale I_fine) F^{-1} A."""
    dimension = mapping.shape[0]
    gauge = torch.ones(dimension, dtype=mapping.dtype)
    gauge[n_coarse:] = scale
    inverse = torch.linalg.inv(mapping)
    return mapping @ torch.diag(gauge) @ inverse
