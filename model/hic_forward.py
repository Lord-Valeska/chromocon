"""Differentiable diploid Hi-C forward operator.

Genomic coordinates are queried on the continuous curve. Knot spacing is
not an observation bin, and control points are not fragment ends.

The contact kernel and exposure are uncalibrated effective observation
parameters. A kernel value is not a measured read probability, and an
expected intensity is not a published Hi-C count.

Stochastic mode draws independent Poisson counts from those intensities.
It does not simulate exclusive ligation, restriction digestion, or a
rule that each fragment end participates in at most one contact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from model.diploid import ChromosomeCurve, DiploidCurves
from model.genome import SEX_CHROMOSOMES, canonical_chromosome, copy_count


@dataclass(frozen=True)
class HiCObservationConfig:
    """Effective virtual-experiment settings. Not a ligation-chemistry law.

    Stochastic sampling is an independent Poisson read-pair approximation.
    It does not enforce one ligation per fragment end.
    """

    sigma_um: float = 0.5
    exposure: float = 1.0
    reference_bp: float = 10_000.0
    observability: float = 1.0
    min_genomic_separation_bp: float = 1_000.0
    fragment_spacing_bp: float = 50_000.0
    quadrature_panel_bp: float = 50_000.0
    gauss_order: int = 3

    def __post_init__(self):
        if self.sigma_um <= 0 or self.exposure < 0 or self.reference_bp <= 0:
            raise ValueError("observation scales must be positive")
        if self.min_genomic_separation_bp < 0 or self.fragment_spacing_bp <= 0:
            raise ValueError("genomic fragment settings are invalid")
        if self.gauss_order < 1 or self.quadrature_panel_bp <= 0:
            raise ValueError("quadrature settings are invalid")


def contact_kernel(distance_um: torch.Tensor, sigma_um: float) -> torch.Tensor:
    """Smooth capture propensity. Decreases as spatial distance increases."""
    scale = distance_um / float(sigma_um)
    return torch.exp(-0.5 * scale * scale)


@dataclass
class FragmentEnds:
    """Synthetic fragment ends. `s_bp` is not a knot or a control index."""

    chromosome: str
    copy_id: int
    s_bp: torch.Tensor
    weight_bp: torch.Tensor
    xyz_um: torch.Tensor
    end_id: torch.Tensor
    source: str = "synthetic_uniform_panels"

    def __len__(self):
        return int(self.s_bp.shape[0])


def fragment_ends(curve: ChromosomeCurve, copy_id: int, spacing_bp: float, source: str = "synthetic_uniform_panels") -> FragmentEnds:
    """Place ends at centers of genomic panels of about `spacing_bp`.

    Panel edges follow arc-length in genomic coordinate, not the spline knots.
    The last panel keeps the remainder instead of stretching onto a knot.
    """
    if spacing_bp <= 0:
        raise ValueError("spacing_bp must be positive")
    if copy_count(curve.chromosome) < int(copy_id):
        raise ValueError(f"{curve.chromosome} has no copy {copy_id}")
    edges = [float(curve.s_min)]
    while edges[-1] + float(spacing_bp) < float(curve.s_max) - 1e-6:
        edges.append(edges[-1] + float(spacing_bp))
    edges.append(float(curve.s_max))
    edge = torch.tensor(edges, dtype=curve.controls.dtype, device=curve.controls.device)
    left, right = edge[:-1], edge[1:]
    s_bp = 0.5 * (left + right)
    weight = right - left
    return FragmentEnds(
        chromosome=canonical_chromosome(curve.chromosome),
        copy_id=int(copy_id),
        s_bp=s_bp,
        weight_bp=weight,
        xyz_um=curve.evaluate(s_bp),
        end_id=torch.arange(s_bp.shape[0], device=s_bp.device),
        source=source,
    )


def pair_intensity(left: FragmentEnds, right: FragmentEnds, config: HiCObservationConfig, same_molecule: bool | None = None):
    """Expected Poisson intensity of each unordered end pair.

    A repeated appearance of one end across events is a separate molecular
    or statistical opportunity, not a second ligation of one physical end
    in a single exclusive reaction.
    """
    if same_molecule is None:
        same_molecule = left.chromosome == right.chromosome and left.copy_id == right.copy_id and left is right
    if left is right or (
        left.chromosome == right.chromosome and left.copy_id == right.copy_id and torch.equal(left.s_bp, right.s_bp)
    ):
        return _upper_pairs(left, config)
    return _bipartite_pairs(left, right, config)


def _upper_pairs(ends: FragmentEnds, config: HiCObservationConfig):
    n = len(ends)
    if n < 2:
        empty = ends.s_bp.new_zeros((0,))
        return {"intensity": empty, "i": torch.zeros(0, dtype=torch.long, device=ends.s_bp.device), "j": torch.zeros(0, dtype=torch.long, device=ends.s_bp.device), "left": ends, "right": ends}
    ii, jj = torch.triu_indices(n, n, offset=1, device=ends.s_bp.device)
    distance = torch.linalg.vector_norm(ends.xyz_um[ii] - ends.xyz_um[jj], dim=-1)
    genomic = torch.abs(ends.s_bp[ii] - ends.s_bp[jj])
    intensity = (
        config.exposure
        * config.observability
        * config.observability
        * (ends.weight_bp[ii] / config.reference_bp)
        * (ends.weight_bp[jj] / config.reference_bp)
        * contact_kernel(distance, config.sigma_um)
    )
    intensity = torch.where(genomic < config.min_genomic_separation_bp, torch.zeros_like(intensity), intensity)
    return {"intensity": intensity, "i": ii, "j": jj, "left": ends, "right": ends, "pair_class": "cis_same_homolog"}


def _bipartite_pairs(left: FragmentEnds, right: FragmentEnds, config: HiCObservationConfig):
    distance = torch.linalg.vector_norm(left.xyz_um[:, None, :] - right.xyz_um[None, :, :], dim=-1)
    kernel = contact_kernel(distance, config.sigma_um)
    weight = (left.weight_bp[:, None] / config.reference_bp) * (right.weight_bp[None, :] / config.reference_bp)
    intensity = config.exposure * config.observability * config.observability * weight * kernel
    same_chromosome = left.chromosome == right.chromosome
    if same_chromosome and left.copy_id == right.copy_id:
        genomic = torch.abs(left.s_bp[:, None] - right.s_bp[None, :])
        intensity = torch.where(genomic < config.min_genomic_separation_bp, torch.zeros_like(intensity), intensity)
        pair_class = "cis_same_homolog"
    elif same_chromosome:
        pair_class = "cis_inter_homolog"
    else:
        pair_class = "trans"
    ii, jj = torch.meshgrid(
        torch.arange(len(left), device=left.s_bp.device),
        torch.arange(len(right), device=right.s_bp.device),
        indexing="ij",
    )
    return {
        "intensity": intensity.reshape(-1),
        "i": ii.reshape(-1),
        "j": jj.reshape(-1),
        "left": left,
        "right": right,
        "pair_class": pair_class,
    }


def homolog_pair_class(chromosome_a: str, copy_a: int, chromosome_b: str, copy_b: int) -> str:
    if canonical_chromosome(chromosome_a) != canonical_chromosome(chromosome_b):
        return "trans"
    if int(copy_a) == int(copy_b):
        return "cis_same_homolog"
    return "cis_inter_homolog"


def bin_index(s_bp: torch.Tensor, origin_bp: float, bin_size_bp: float) -> torch.Tensor:
    if bin_size_bp <= 0:
        raise ValueError("bin_size_bp must be positive")
    return torch.div(s_bp - float(origin_bp), float(bin_size_bp), rounding_mode="floor").to(torch.long)


def canonical_unphased(chrom_a: str, bin_a: int, chrom_b: str, bin_b: int):
    left = (canonical_chromosome(chrom_a), int(bin_a))
    right = (canonical_chromosome(chrom_b), int(bin_b))
    if right < left:
        return right, left
    return left, right


def unphased_expected(pairs, origin_bp: float, bin_size_bp: float) -> dict[tuple, float]:
    """Sum latent homolog contributions into one unordered observation bin pair."""
    left, right = pairs["left"], pairs["right"]
    bins_i = bin_index(left.s_bp[pairs["i"]], origin_bp, bin_size_bp).detach().cpu().numpy()
    bins_j = bin_index(right.s_bp[pairs["j"]], origin_bp, bin_size_bp).detach().cpu().numpy()
    intensity = pairs["intensity"].detach().cpu().numpy()
    totals: dict[tuple, float] = {}
    for bin_i, bin_j, value in zip(bins_i, bins_j, intensity):
        if value == 0:
            continue
        key_left, key_right = canonical_unphased(left.chromosome, int(bin_i), right.chromosome, int(bin_j))
        key = key_left + key_right
        totals[key] = totals.get(key, 0.0) + float(value)
    return totals


def sample_read_pairs(pairs, seed: int, origin_bp: float, bin_size_bp: float):
    """Poisson read counts from the same intensities as expected mode.

    `count` > 1 means repeated statistical opportunities, not exclusive
    re-ligation of one physical fragment end.
    """
    rng = np.random.default_rng(int(seed))
    intensity = pairs["intensity"].detach().cpu().numpy()
    counts = rng.poisson(intensity)
    left, right = pairs["left"], pairs["right"]
    s_i = left.s_bp[pairs["i"]].detach().cpu().numpy()
    s_j = right.s_bp[pairs["j"]].detach().cpu().numpy()
    xyz_i = left.xyz_um[pairs["i"]].detach().cpu().numpy()
    xyz_j = right.xyz_um[pairs["j"]].detach().cpu().numpy()
    bins_i = bin_index(left.s_bp[pairs["i"]], origin_bp, bin_size_bp).detach().cpu().numpy()
    bins_j = bin_index(right.s_bp[pairs["j"]], origin_bp, bin_size_bp).detach().cpu().numpy()
    events = []
    for index, count in enumerate(counts):
        if int(count) <= 0:
            continue
        observed_left, observed_right = canonical_unphased(left.chromosome, int(bins_i[index]), right.chromosome, int(bins_j[index]))
        identity_a = physical_end_identity(left, int(pairs["i"][index]))
        identity_b = physical_end_identity(right, int(pairs["j"][index]))
        ordered = canonical_physical_pair(identity_a, identity_b)
        events.append(
            {
                "event_index": int(index),
                "count": int(count),
                "physical_pair": [list(ordered[0]), list(ordered[1])],
                "chromosome_a": left.chromosome,
                "copy_a": int(left.copy_id),
                "s_a_bp": float(s_i[index]),
                "xyz_a_um": xyz_i[index].tolist(),
                "end_a": int(pairs["i"][index]),
                "chromosome_b": right.chromosome,
                "copy_b": int(right.copy_id),
                "s_b_bp": float(s_j[index]),
                "xyz_b_um": xyz_j[index].tolist(),
                "end_b": int(pairs["j"][index]),
                "pair_class": pairs["pair_class"],
                "unphased_chrom_1": observed_left[0],
                "unphased_bin_1": observed_left[1],
                "unphased_chrom_2": observed_right[0],
                "unphased_bin_2": observed_right[1],
                "source": left.source,
            }
        )
    return events


def rebin_events(events, origin_bp: float, bin_size_bp: float) -> dict[tuple, int]:
    """Assign the same read pairs to a new observation bin size."""
    totals: dict[tuple, int] = {}
    for event in events:
        # Recover genomic positions and bin them again. Counts stay additive.
        bin_a = int(math.floor((event["s_a_bp"] - origin_bp) / bin_size_bp))
        bin_b = int(math.floor((event["s_b_bp"] - origin_bp) / bin_size_bp))
        left, right = canonical_unphased(event["chromosome_a"], bin_a, event["chromosome_b"], bin_b)
        key = left + right
        totals[key] = totals.get(key, 0) + int(event["count"])
    return totals


def interval_intensity(
    curve_a: ChromosomeCurve,
    curve_b: ChromosomeCurve,
    interval_a: tuple[float, float],
    interval_b: tuple[float, float],
    config: HiCObservationConfig,
    same_copy: bool,
) -> torch.Tensor:
    """Tensor-product Gauss integral of the contact kernel over two genomic intervals.

    Panels are uniform in genomic coordinate. They are not spline knot spans.
    """
    nodes_a, weights_a = _interval_nodes(curve_a, interval_a, config)
    nodes_b, weights_b = _interval_nodes(curve_b, interval_b, config)
    xyz_a = curve_a.evaluate(nodes_a)
    xyz_b = curve_b.evaluate(nodes_b)
    distance = torch.linalg.vector_norm(xyz_a[:, None, :] - xyz_b[None, :, :], dim=-1)
    kernel = contact_kernel(distance, config.sigma_um)
    measure = (weights_a[:, None] / config.reference_bp) * (weights_b[None, :] / config.reference_bp)
    density = config.exposure * config.observability * config.observability * measure * kernel
    if same_copy:
        genomic = torch.abs(nodes_a[:, None] - nodes_b[None, :])
        density = torch.where(genomic < config.min_genomic_separation_bp, torch.zeros_like(density), density)
        if interval_a == interval_b:
            upper = torch.triu(torch.ones_like(density), diagonal=1)
            density = density * upper
    return density.sum()


def _interval_nodes(curve: ChromosomeCurve, interval: tuple[float, float], config: HiCObservationConfig):
    start, stop = float(interval[0]), float(interval[1])
    if stop <= start:
        raise ValueError("genomic interval is empty")
    start = max(start, float(curve.s_min))
    stop = min(stop, float(curve.s_max))
    edges = [start]
    while edges[-1] + config.quadrature_panel_bp < stop - 1e-6:
        edges.append(edges[-1] + config.quadrature_panel_bp)
    edges.append(stop)
    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(config.gauss_order))
    nodes = []
    weights = []
    for left, right in zip(edges[:-1], edges[1:]):
        width = right - left
        mid = 0.5 * (left + right)
        nodes.append(mid + 0.5 * width * nodes_np)
        weights.append(0.5 * width * weights_np)
    device = curve.controls.device
    dtype = curve.controls.dtype
    return (
        torch.tensor(np.concatenate(nodes), dtype=dtype, device=device),
        torch.tensor(np.concatenate(weights), dtype=dtype, device=device),
    )


def diploid_copy_pairs(chromosome_a: str, chromosome_b: str, same_interval: bool = False):
    """Homolog assignments for two genomic interval slots.

    The pair `(copy_a, copy_b)` assigns a copy to slot A and a copy to slot B.
    It is not an unordered label pair.

    - Different chromosomes: the Cartesian product of the copies that exist.
      Male chrX/chrY contribute only copy 1.
    - Same autosome, two different intervals: all four of (1,1), (1,2),
      (2,1), (2,2). A2–B1 is not the same contact as A1–B2.
    - Same autosome and the same interval: same-copy pairs (1,1) and (2,2),
      plus cross-homolog (1,2) once. (2,1) would repeat those fragment ends.
    """
    name_a = canonical_chromosome(chromosome_a)
    name_b = canonical_chromosome(chromosome_b)
    pairs = []
    for copy_a in range(1, copy_count(name_a) + 1):
        for copy_b in range(1, copy_count(name_b) + 1):
            if name_a == name_b and same_interval and copy_b < copy_a:
                continue
            pairs.append((copy_a, copy_b))
    return pairs


def physical_end_identity(ends: FragmentEnds, index: int):
    """Identity of one physical fragment end. Copy is not removed here."""
    return (
        ends.chromosome,
        int(ends.copy_id),
        int(ends.end_id[index]),
        round(float(ends.s_bp[index].detach()), 6),
    )


def canonical_physical_pair(identity_a, identity_b):
    """Order an unordered pair by the two physical end identities."""
    if identity_b < identity_a:
        return identity_b, identity_a
    return identity_a, identity_b


def fragment_ends_in_interval(curve: ChromosomeCurve, copy_id: int, interval: tuple[float, float], spacing_bp: float) -> FragmentEnds:
    ends = fragment_ends(curve, copy_id, spacing_bp)
    start, stop = float(interval[0]), float(interval[1])
    mask = (ends.s_bp >= start) & (ends.s_bp < stop)
    index = torch.where(mask)[0]
    return FragmentEnds(
        ends.chromosome,
        ends.copy_id,
        ends.s_bp[index],
        ends.weight_bp[index],
        ends.xyz_um[index],
        ends.end_id[index],
        ends.source,
    )


def diploid_interval_contributions(
    diploid: DiploidCurves,
    chromosome_a: str,
    interval_a: tuple[float, float],
    chromosome_b: str,
    interval_b: tuple[float, float],
    config: HiCObservationConfig,
):
    """Sum every distinct physical copy assignment between two intervals."""
    same_interval = (
        canonical_chromosome(chromosome_a) == canonical_chromosome(chromosome_b) and tuple(interval_a) == tuple(interval_b)
    )
    rows = []
    for copy_a, copy_b in diploid_copy_pairs(chromosome_a, chromosome_b, same_interval=same_interval):
        left = fragment_ends_in_interval(
            diploid.curve(chromosome_a, copy_a), copy_a, interval_a, config.fragment_spacing_bp
        )
        if same_interval and copy_a == copy_b:
            pairs = pair_intensity(left, left, config)
        else:
            right = fragment_ends_in_interval(
                diploid.curve(chromosome_b, copy_b), copy_b, interval_b, config.fragment_spacing_bp
            )
            pairs = pair_intensity(left, right, config)
        rows.append(
            {
                "copy_a": copy_a,
                "copy_b": copy_b,
                "pair_class": pairs["pair_class"],
                "intensity": pairs["intensity"].sum(),
                "pairs": pairs,
            }
        )
    return rows


def sex_has_one_curve(name: str) -> bool:
    return canonical_chromosome(name) in SEX_CHROMOSOMES
