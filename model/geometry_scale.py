"""Chromosome geometry summaries that do not use the control polygon.

Arc length and radius of gyration are genomic-length-weighted integrals
of the continuous curve. Inserting knots without changing γ(s) does not
change them. Arc length is not required to be linear in genomic length.
"""

from __future__ import annotations

import torch

from model.bspline import domain_quadrature
from model.diploid import ChromosomeCurve, DiploidCurves
from model.genome import copy_count
from model.nucleus import NuclearSDF


def curve_geometry_row(curve: ChromosomeCurve, copy_id: int, sdf: NuclearSDF | None = None, panel_bp: float = 50_000.0, gauss_order: int = 4) -> dict:
    genomic, weight = domain_quadrature(curve.s_min, curve.s_max, panel_bp, gauss_order, curve.controls.dtype, curve.controls.device)
    with torch.no_grad():
        position = curve.evaluate(genomic)
        speed = torch.linalg.vector_norm(curve.derivative(genomic), dim=-1)
        arc = float((speed * weight).sum().cpu())
        center = (position * weight[:, None]).sum(dim=0) / weight.sum()
        radius = torch.linalg.vector_norm(position - center, dim=-1)
        rg = float(torch.sqrt((radius * radius * weight).sum() / weight.sum()).cpu())
        span = position.max(dim=0).values - position.min(dim=0).values
        occupancy = None
        if sdf is not None:
            distance = sdf.sample(position.to(device=sdf.sdf.device, dtype=sdf.sdf.dtype))
            inside = distance <= 0
            occupancy = float((weight.to(distance.device)[inside]).sum().cpu() / weight.sum().cpu())
    genomic_bp = float(curve.s_max - curve.s_min)
    return {
        "chromosome": curve.chromosome,
        "copy_id": int(copy_id),
        "expected_copies": int(copy_count(curve.chromosome)),
        "genomic_bp": genomic_bp,
        "arc_length_um": arc,
        "arc_um_per_mb": arc / (genomic_bp / 1_000_000.0),
        "radius_of_gyration_um": rg,
        "territory_extent_um": [float(value) for value in span.cpu()],
        "territory_diagonal_um": float(torch.linalg.vector_norm(span).cpu()),
        "inside_genomic_fraction": occupancy,
        "arc_definition": "integral of ||dγ/ds|| ds on a knot-independent genomic Gauss grid",
        "rg_definition": "genomic-mass-weighted RMS distance from the curve centroid",
        "occupancy_definition": "genomic-length fraction with nuclear SDF <= 0",
        "extent_definition": "axis-aligned range of the same genomic quadrature samples, micrometers",
    }


def diploid_geometry_table(diploid: DiploidCurves, sdf: NuclearSDF | None = None) -> list[dict]:
    rows = []
    for key in sorted(diploid.curves):
        rows.append(curve_geometry_row(diploid.curves[key], key[1], sdf))
    return rows
