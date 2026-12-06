"""Genomic DNA mass.

Mass of a continuous genomic interval is proportional to its length in
bp. Quadrature weights are the integration measure, so using more sample
points does not add DNA.
"""

from __future__ import annotations

import torch


def interval_dna_mass(start_bp, end_bp, mass_per_bp: float):
    start = torch.as_tensor(start_bp, dtype=torch.float64)
    end = torch.as_tensor(end_bp, dtype=torch.float64)
    if torch.any(end < start):
        raise ValueError("genomic interval is reversed")
    return (end - start) * float(mass_per_bp)


def quadrature_dna_mass(weights_bp: torch.Tensor, mass_per_bp: float) -> torch.Tensor:
    return weights_bp.sum() * float(mass_per_bp)
