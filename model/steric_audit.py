"""Split the existing steric sum into chain classes.

The pair loop matches `model.physics._steric`: each unordered pair of
quadrature nodes is counted once, and a same-chain pair closer than
`steric_min_genomic_separation_bp` is omitted. This module does not
change that rule.
"""

from __future__ import annotations

import torch

from model.config import PhysicsConfig
from model.diploid import DiploidCurves
from model.physics import _collect_domain_samples

EXCLUDED = "same_homolog_genomic_neighbor"
FAR_SAME = "same_homolog_beyond_exclusion"
INTER_HOMOLOG = "inter_homolog"
TRANS = "different_chromosome"
CLASSES = (EXCLUDED, FAR_SAME, INTER_HOMOLOG, TRANS)


def steric_class_energies(diploid: DiploidCurves, physics: PhysicsConfig) -> dict[str, torch.Tensor]:
    samples = _collect_domain_samples(diploid, physics)
    names = sorted(diploid.curves)
    chromosome_id = {name: index for index, name in enumerate(sorted({key[0] for key in names}))}
    biological = torch.zeros_like(samples["chrom"])
    for packed_index, key in enumerate(names):
        biological = torch.where(samples["chrom"] == packed_index, torch.full_like(biological, chromosome_id[key[0]]), biological)
    return steric_class_energies_from_samples(
        samples["position"],
        samples["genomic"],
        biological,
        samples["copy"],
        samples["weight"],
        physics,
    )


def steric_class_energies_from_samples(position, genomic, chrom, copy, weight_bp, physics: PhysicsConfig) -> dict[str, torch.Tensor]:
    weight_mb = weight_bp / 1_000_000.0
    sigma2 = physics.steric_sigma_um**2
    totals = {name: position.new_zeros(()) for name in CLASSES}
    count = int(position.shape[0])
    for start in range(0, count, physics.steric_pair_chunk):
        stop = min(count, start + physics.steric_pair_chunk)
        delta = position[start:stop, None, :] - position[None, :, :]
        radius2 = torch.sum(delta * delta, dim=-1)
        potential = torch.exp(-0.5 * radius2 / sigma2)
        same_chain = (chrom[start:stop, None] == chrom[None, :]) & (copy[start:stop, None] == copy[None, :])
        same_chromosome = chrom[start:stop, None] == chrom[None, :]
        separation = torch.abs(genomic[start:stop, None] - genomic[None, :])
        excluded = same_chain & (separation < physics.steric_min_genomic_separation_bp)
        far_same = same_chain & ~excluded
        inter = same_chromosome & ~same_chain
        trans = ~same_chromosome
        pair_weight = weight_mb[start:stop, None] * weight_mb[None, :]
        scale = 0.5 * physics.steric_strength * pair_weight
        totals[EXCLUDED] = totals[EXCLUDED] + (scale * potential * excluded).sum()
        totals[FAR_SAME] = totals[FAR_SAME] + (scale * potential * far_same).sum()
        totals[INTER_HOMOLOG] = totals[INTER_HOMOLOG] + (scale * potential * inter).sum()
        totals[TRANS] = totals[TRANS] + (scale * potential * trans).sum()
    totals["sum"] = totals[FAR_SAME] + totals[INTER_HOMOLOG] + totals[TRANS]
    return totals


def steric_class_sum_matches_implementation(diploid: DiploidCurves, physics: PhysicsConfig) -> tuple[torch.Tensor, torch.Tensor]:
    from model.physics import _steric

    samples = _collect_domain_samples(diploid, physics)
    split = steric_class_energies_from_samples(
        samples["position"],
        samples["genomic"],
        samples["chrom"],
        samples["copy"],
        samples["weight"],
        physics,
    )
    return split["sum"], _steric(samples, physics)
