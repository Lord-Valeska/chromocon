"""Local final-basis coordinates versus global complements.

Route I uses the refined B-spline basis itself. Route II completes the Boehm
prolongation with selected standard basis vectors. Route III is the global H1
complement from P2, kept as a control. None of these is a THB-spline.
"""

from __future__ import annotations

import torch

from model.bspline import control_support, eval_bspline, insert_knots
from model.round3.r3p1_spline import candidate_sites, fresh_sites, prolongation_matrix, refine_schedule
from model.round3.r3p2_function_geometry import complement_report, gram_matrices, support_profile


def refine_with_predeclared_125kb(length_bp: int = 8_000_001):
    """2 Mb through 250 kb on [2, 6] Mb, then 125 kb on [3, 4] Mb."""
    spec = refine_schedule(length_bp)
    proposed = candidate_sites(3_000_000.0, 4_000_000.0, 125_000.0)
    accepted = fresh_sites(spec["final_knots"], proposed, 1.0, float(length_bp))
    knots, controls = insert_knots(spec["final_knots"], spec["final_controls_from_P"], accepted, 3)
    coarse_knots = spec["coarse_knots"]
    all_sites = [site for row in spec["rounds"] for site in row["inserted_bp"]] + accepted
    prolonged_knots, projection = prolongation_matrix(coarse_knots, all_sites, 3)
    return {
        "base": spec,
        "knots": knots,
        "controls_from_insertion": controls,
        "controls_from_P": projection @ spec["coarse_controls"],
        "projection": projection,
        "prolonged_knots": prolonged_knots,
        "inserted_125kb": accepted,
        "proposed_125kb": proposed,
        "n_coeff": int(projection.shape[0]),
        "n_coarse": int(projection.shape[1]),
    }


def support_rows(knots: torch.Tensor) -> list[dict]:
    n_coeff = int(knots.numel() - 4)
    rows = []
    for index in range(n_coeff):
        left, right = control_support(knots, index, 3)
        center = 0.5 * (left + right)
        rows.append({
            "index": index,
            "left_bp": left,
            "right_bp": right,
            "span_bp": right - left,
            "center_bp": center,
            "outside_window_fraction": _outside_fraction(left, right, 2_000_000.0, 6_000_000.0),
        })
    return rows


def _outside_fraction(left: float, right: float, window_left: float, window_right: float) -> float:
    span = max(right - left, 1e-12)
    inside = max(0.0, min(right, window_right) - max(left, window_left))
    return float(1.0 - inside / span)


def pivoted_unit_complement(projection: torch.Tensor) -> dict:
    """Choose rows of P that span the coarse image, and use the other unit vectors as R."""
    residual = projection.clone()
    chosen = []
    scores = []
    for _ in range(projection.shape[1]):
        weight = torch.sum(residual ** 2, dim=1)
        for index in chosen:
            weight[index] = -1.0
        pick = int(torch.argmax(weight))
        chosen.append(pick)
        scores.append(float(weight[pick]))
        row = residual[pick]
        denom = torch.dot(row, row)
        residual = residual - torch.outer(residual @ row, row) / denom
    free = [index for index in range(projection.shape[0]) if index not in chosen]
    eye = torch.eye(projection.shape[0], dtype=projection.dtype)
    complement = eye[:, free]
    mapping = torch.cat([projection, complement], dim=1)
    singular = torch.linalg.svdvals(mapping)
    sign, logabsdet = torch.linalg.slogdet(mapping)
    return {
        "chosen_rows": chosen,
        "free_rows": free,
        "pivot_scores": scores,
        "complement": complement,
        "mapping": mapping,
        "rank": int(torch.linalg.matrix_rank(mapping)),
        "condition_number": float(singular[0] / singular[-1]),
        "logabsdet": float(logabsdet),
        "sign": float(sign),
    }


def banded_precision_is_not_banded_covariance() -> dict:
    size = 8
    precision = torch.eye(size, dtype=torch.float64) * 2.0
    precision += torch.diag(torch.full((size - 1,), -0.4, dtype=torch.float64), diagonal=1)
    precision += torch.diag(torch.full((size - 1,), -0.4, dtype=torch.float64), diagonal=-1)
    covariance = torch.linalg.inv(precision)
    return {
        "precision_corner": float(precision[0, -1]),
        "covariance_corner": float(covariance[0, -1]),
        "covariance_abs_beyond_band": float(torch.max(torch.abs(torch.triu(covariance, diagonal=2)))),
    }


def local_bundle() -> dict:
    built = refine_with_predeclared_125kb()
    knots = built["knots"]
    supports = support_rows(knots)
    spans = torch.tensor([row["span_bp"] for row in supports])
    window = [row for row in supports if 2_000_000.0 <= row["center_bp"] <= 6_000_000.0]
    window_spans = torch.tensor([row["span_bp"] for row in window]) if window else spans
    pivoted = pivoted_unit_complement(built["projection"])
    grams = gram_matrices(knots, panel_bp=200_000.0, order=2)
    from model.round3.r3p2_function_geometry import sobolev_gram

    h1_gram = sobolev_gram(grams)
    h1 = complement_report(built["projection"], h1_gram, "H1_mix", False)
    h1_support = support_profile(
        knots, h1["basis"], grams["values"], grams["nodes_bp"], grams["weights_bp"], (2_000_000.0, 6_000_000.0)
    )
    free_spans = [supports[index]["span_bp"] for index in pivoted["free_rows"]]
    sites = torch.linspace(1_500_000.0, 6_500_000.0, 9, dtype=torch.float64)
    before = eval_bspline(built["base"]["final_knots"], built["base"]["final_controls_from_P"], sites, 3)
    after = eval_bspline(knots, built["controls_from_P"], sites, 3)
    return {
        "n_coeff": built["n_coeff"],
        "n_coarse": built["n_coarse"],
        "n_inserted_125kb": len(built["inserted_125kb"]),
        "inserted_125kb": built["inserted_125kb"],
        "basis_span_median_bp": float(torch.median(spans)),
        "window_basis_span_median_bp": float(torch.median(window_spans)),
        "window_basis_max_outside_fraction": max(row["outside_span_fraction"] if False else row["outside_window_fraction"] for row in window),
        "pivoted": {key: pivoted[key] for key in ("free_rows", "rank", "condition_number", "logabsdet", "pivot_scores")},
        "pivoted_free_span_median_bp": float(torch.median(torch.tensor(free_spans, dtype=torch.float64))),
        "h1_condition": h1["condition_number"],
        "h1_gram_cross": h1["gram_cross_max_abs"],
        "h1_support_median_span_bp": h1_support["median_span_bp"],
        "h1_support_outside_fraction": h1_support["max_outside_l2_fraction"],
        "prolongation_max_abs": float(torch.max(torch.abs(before - after))),
        "precision_demo": banded_precision_is_not_banded_covariance(),
        "thb": "RESEARCH_CANDIDATE",
        "objects": {
            "knots": knots,
            "projection": built["projection"],
            "mapping": pivoted["mapping"],
            "coarse_controls": built["base"]["coarse_controls"],
            "controls_from_P": built["controls_from_P"],
        },
    }

