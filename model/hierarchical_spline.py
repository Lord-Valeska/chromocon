"""Independent hierarchical coordinates on the full chromosome.

V0 is the about-2 Mb clamped spline. V1 and V2 subdivide every positive
span that is longer than 1.05 times 1 Mb and 500 kb. Coefficients satisfy

    theta_{ell+1} = P_ell theta_ell + U_ell xi_{ell+1}.

U is the pivoted unit complement. This is not a THB basis, not a two-window
mask, and not a new polymer prior.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch

from model.bspline import clamped_knots, control_count, eval_bspline
from model.genome import HG38_CHROMOSOME_LENGTHS, copy_count
from model.round3.r3p1_spline import prolongation_matrix
from model.round3.r3p3_local_basis import pivoted_unit_complement

DEGREE = 3
COARSE_SPACING_BP = 2_000_000.0
LEVEL_SPACINGS_BP = (1_000_000.0, 500_000.0)
SCALE_TOLERANCE = 0.05
CONDITION_FALLBACK = 1.0e8
ALGORITHM_ID = "pivoted_unit_complement_v1"
POLICY_ID = "full_genome_equal_subdivision_v1"


def subdivision_sites(knots: torch.Tensor, target_bp: float) -> list[float]:
    """Equal subdivision of every span longer than target times 1.05.

    Spans already at or below that limit, including short terminal panels,
    are left unchanged. The sites do not depend on FIT or held-out anchors.
    """
    import numpy as np
    values = np.unique(np.round(knots.detach().cpu().numpy().astype(np.float64), 6))
    limit = float(target_bp) * (1.0 + SCALE_TOLERANCE)
    sites: list[float] = []
    for left, right in zip(values[:-1], values[1:]):
        gap = float(right - left)
        if gap <= 1.0 or gap <= limit:
            continue
        children = int(math.ceil(gap / limit - 1e-12))
        for index in range(1, children):
            sites.append(float(left + index * gap / children))
    return sites


def positive_gaps(knots: torch.Tensor):
    import numpy as np
    values = np.unique(np.round(knots.detach().cpu().numpy().astype(np.float64), 3))
    gaps = np.diff(values)
    return gaps[gaps > 1.0]


def coverage_fraction(knots: torch.Tensor, target_bp: float) -> float:
    gaps = positive_gaps(knots)
    limit = float(target_bp) * (1.0 + SCALE_TOLERANCE)
    return float(gaps[gaps <= limit + 1e-6].sum() / gaps.sum())


def local_refinement_sites(intervals: list[tuple[float, float]], spacing_bp: float) -> list[float]:
    """Unused 250 kb / 125 kb interface. build_genome does not call it."""
    raise RuntimeError("local refinement is not active in the full-genome 500 kb protocol")


def accept_site(knots: torch.Tensor, site: float, min_gap_bp: float) -> bool:
    """Reject near-duplicate knots. The old 1 bp fresh_sites rule is not used."""
    if site <= float(knots[DEGREE]) + min_gap_bp or site >= float(knots[-DEGREE - 1]) - min_gap_bp:
        return False
    return float(torch.min(torch.abs(knots - site))) >= min_gap_bp


def minimum_gap_bp(knots: torch.Tensor) -> float:
    import numpy as np
    unique = np.unique(np.round(knots.detach().cpu().numpy(), 3))
    gaps = np.diff(unique)
    gaps = gaps[gaps > 1.0]
    return float(gaps.min())


def _orthonormal_complement(projection: torch.Tensor) -> dict:
    left, values, _right = torch.linalg.svd(projection, full_matrices=True)
    rank = int(projection.shape[1])
    complement = left[:, rank:]
    mapping = torch.cat([projection, complement], dim=1)
    singular = torch.linalg.svdvals(mapping)
    sign, logabsdet = torch.linalg.slogdet(mapping)
    return {
        "free_rows": [],
        "complement": complement,
        "mapping": mapping,
        "rank": int(torch.linalg.matrix_rank(mapping)),
        "condition_number": float(singular[0] / singular[-1]),
        "logabsdet": float(logabsdet),
        "sign": float(sign),
        "support": "SVD_ORTHONORMAL",
    }


@dataclass
class Level:
    index: int
    spacing_bp: float
    sites_bp: list[float]
    domain: tuple[float, float]
    knots_in: torch.Tensor
    knots_out: torch.Tensor
    prolongation: torch.Tensor
    complement: torch.Tensor
    mapping: torch.Tensor
    rank: int
    condition_number: float
    logabsdet: float
    support: str
    free_rows: list[int]


@dataclass
class CurveHierarchy:
    chromosome: str
    length_bp: int
    copies: int
    degree: int
    coarse_knots: torch.Tensor
    fine_knots: torch.Tensor
    levels: list[Level]
    basis_id: str

    @property
    def n_coarse(self) -> int:
        return control_count(self.coarse_knots, self.degree)

    @property
    def n_fine(self) -> int:
        return control_count(self.fine_knots, self.degree)


def _basis_id(knots: torch.Tensor) -> str:
    import numpy as np
    payload = np.round(knots.detach().cpu().numpy(), 3).tobytes()
    return hashlib.sha256(payload).hexdigest()[:16]


def _identity_level(knots: torch.Tensor, index: int, spacing: float, length_bp: int) -> Level:
    count = control_count(knots, DEGREE)
    eye = torch.eye(count, dtype=torch.float64)
    empty = torch.zeros((count, 0), dtype=torch.float64)
    return Level(
        index=index, spacing_bp=float(spacing), sites_bp=[], domain=(1.0, float(length_bp)),
        knots_in=knots.clone(), knots_out=knots.clone(), prolongation=eye, complement=empty, mapping=eye,
        rank=count, condition_number=1.0, logabsdet=0.0, support="IDENTITY", free_rows=[],
    )


def build_hierarchy(chromosome: str, length_bp: int) -> CurveHierarchy:
    knots = clamped_knots(1.0, float(length_bp), COARSE_SPACING_BP, DEGREE)
    coarse = knots.clone()
    levels: list[Level] = []
    domain = (1.0, float(length_bp))
    for index, spacing in enumerate(LEVEL_SPACINGS_BP, start=1):
        accepted = subdivision_sites(knots, spacing)
        if not accepted:
            levels.append(_identity_level(knots, index, spacing, length_bp))
            continue
        new_knots, projection = prolongation_matrix(knots, accepted, DEGREE)
        pivoted = pivoted_unit_complement(projection)
        support = "UNIT_VECTOR"
        chosen = pivoted
        if pivoted["rank"] != int(pivoted["mapping"].shape[0]) or pivoted["condition_number"] > CONDITION_FALLBACK:
            chosen = _orthonormal_complement(projection)
            support = chosen["support"]
        levels.append(Level(
            index=index,
            spacing_bp=float(spacing),
            sites_bp=accepted,
            domain=domain,
            knots_in=knots.clone(),
            knots_out=new_knots.clone(),
            prolongation=projection.contiguous(),
            complement=chosen["complement"].contiguous(),
            mapping=chosen["mapping"].contiguous(),
            rank=int(chosen["rank"]),
            condition_number=float(chosen["condition_number"]),
            logabsdet=float(chosen["logabsdet"]),
            support=support,
            free_rows=[int(v) for v in chosen["free_rows"]],
        ))
        knots = new_knots
    return CurveHierarchy(chromosome, int(length_bp), copy_count(chromosome), DEGREE, coarse, knots, levels, _basis_id(knots))


def build_genome() -> dict[str, CurveHierarchy]:
    return {name: build_hierarchy(name, int(length)) for name, length in HG38_CHROMOSOME_LENGTHS.items()}


def apply_levels(hierarchy: CurveHierarchy, theta0: torch.Tensor, xis: list[torch.Tensor]) -> torch.Tensor:
    """Map (theta0, xi1, xi2) to fine controls. Each tensor is (n, 3)."""
    if len(xis) != len(hierarchy.levels):
        raise ValueError("one xi tensor is required per level")
    coeff = theta0
    for level, xi in zip(hierarchy.levels, xis):
        prolongation = level.prolongation.to(device=coeff.device, dtype=coeff.dtype)
        complement = level.complement.to(device=coeff.device, dtype=coeff.dtype)
        coeff = prolongation @ coeff + complement @ xi
    return coeff


def split_levels(hierarchy: CurveHierarchy, theta: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Invert T. The last level is undone first."""
    coeff = theta
    recovered = []
    for level in reversed(hierarchy.levels):
        solved = torch.linalg.solve(level.mapping, coeff)
        n_prev = level.prolongation.shape[1]
        recovered.append(solved[n_prev:])
        coeff = solved[:n_prev]
    recovered.reverse()
    return coeff, recovered


def evaluate(hierarchy: CurveHierarchy, theta0: torch.Tensor, xis: list[torch.Tensor], sites: torch.Tensor) -> torch.Tensor:
    return eval_bspline(hierarchy.fine_knots, apply_levels(hierarchy, theta0, xis), sites, hierarchy.degree)


def zero_xi(hierarchy: CurveHierarchy, like: torch.Tensor) -> list[torch.Tensor]:
    return [like.new_zeros((level.complement.shape[1], like.shape[-1])) for level in hierarchy.levels]


def pack_state(hierarchies: dict[str, CurveHierarchy], curves: dict[tuple[str, int], tuple[torch.Tensor, list[torch.Tensor]]]) -> dict:
    """Serializable tensors. P and U are reconstructed from the site lists."""
    blocks = []
    for name in HG38_CHROMOSOME_LENGTHS:
        hierarchy = hierarchies[name]
        for copy in range(hierarchy.copies):
            theta0, xis = curves[(name, copy)]
            blocks.append({
                "chromosome": name,
                "copy": copy,
                "theta0": theta0.detach().cpu(),
                "xi": [xi.detach().cpu() for xi in xis],
                "theta": apply_levels(hierarchy, theta0, xis).detach().cpu(),
            })
    return {"curves": blocks, "algorithm": ALGORITHM_ID, "policy": POLICY_ID}
