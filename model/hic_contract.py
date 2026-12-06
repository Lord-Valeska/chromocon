"""Raw Hi-C count contract for the local hg38 cooler.

Pixels are read as stored. Balanced `bins/weight` is never treated as a
count. Coarse counts are sums of nested raw pixels only when the bin
edges actually nest.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from model.genome import HG38_CHROMOSOME_LENGTHS, canonical_chromosome

PRIMARY = tuple(f"chr{index}" for index in range(1, 23)) + ("chrX", "chrY")


def primary_name(name: str) -> str | None:
    text = name.decode() if isinstance(name, bytes) else str(name)
    if text in {"chrX", "chrY"}:
        return text
    if text.startswith("chr") and text[3:].isdigit() and 1 <= int(text[3:]) <= 22:
        return text
    return None


def contig_class(name: str) -> str:
    if primary_name(name):
        return "primary"
    text = name.decode() if isinstance(name, bytes) else str(name)
    if text in {"chrM", "chrMT", "M"}:
        return "mitochondrion"
    lowered = text.lower()
    if "decoy" in lowered or lowered.startswith("chrun") or "random" in lowered or "_alt" in lowered or "_fix" in lowered:
        return "alt_random_or_decoy"
    return "other_contig"


def file_sha256(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def curve_domain_semantics(length_bp: int) -> dict:
    """Closed hg38 domain used by DiploidCurves, versus its integral measure.

    Anchors are 1-based and inclusive, so a chromosome of L bases occupies
    positions 1..L. The spline domain is the same closed interval. The
    integral of a density along that interval has measure L-1. That measure
    is what geometry tables call genomic bp. It is not a shifted assembly.
    """
    length = int(length_bp)
    return {
        "assembly": "hg38",
        "coordinate_convention": "1-based inclusive positions on [1, L]",
        "inclusive_base_count_L": length,
        "spline_s_min": 1.0,
        "spline_s_max": float(length),
        "integral_measure_bp": float(length - 1),
        "measure_minus_base_count": -1.0,
    }


def one_based_to_cooler_bin(position_bp: float, bin_size: int) -> int:
    """Map a 1-based inclusive base to a 0-based half-open cooler bin."""
    if position_bp < 1:
        raise ValueError("genomic position is below the 1-based domain")
    return int((float(position_bp) - 1.0) // int(bin_size))


def aggregate_nested_counts(starts: np.ndarray, bin1: np.ndarray, bin2: np.ndarray, counts: np.ndarray, coarse_bp: int) -> dict[tuple[int, int], int]:
    """Sum stored unordered pixels into coarser bins keyed by bin start.

    Off-diagonal pixels are not mirrored before summing. A diagonal pixel
    is added once.
    """
    if len(bin1) == 0:
        return {}
    left = starts[bin1] // int(coarse_bp)
    right = starts[bin2] // int(coarse_bp)
    lo = np.minimum(left, right).astype(np.int64)
    hi = np.maximum(left, right).astype(np.int64)
    totals: dict[tuple[int, int], int] = {}
    for key_lo, key_hi, count in zip(lo.tolist(), hi.tolist(), np.asarray(counts, dtype=np.int64).tolist()):
        key = (int(key_lo), int(key_hi))
        totals[key] = totals.get(key, 0) + int(count)
    return totals


def stored_pair_marginal(bin1: np.ndarray, bin2: np.ndarray, counts: np.ndarray, n_bins: int) -> np.ndarray:
    """Contact marginal from symmetric-upper storage.

    An off-diagonal pair contributes its count to both bins. A diagonal
    pair contributes once.
    """
    marginal = np.zeros(int(n_bins), dtype=np.int64)
    if len(bin1) == 0:
        return marginal
    values = np.asarray(counts, dtype=np.int64)
    np.add.at(marginal, bin1, values)
    off = bin1 != bin2
    np.add.at(marginal, bin2[off], values[off])
    return marginal


def separation_profile(separations: np.ndarray, counts: np.ndarray, n_bins: int) -> list[dict]:
    """Mean stored count per unordered bin pair at each genomic-bin separation."""
    profile = []
    counted = np.bincount(separations.astype(np.int64), weights=np.asarray(counts, dtype=np.float64), minlength=n_bins)
    for distance in range(n_bins):
        possible = n_bins - distance
        observed = float(counted[distance]) if distance < len(counted) else 0.0
        profile.append(
            {
                "separation_bins": distance,
                "n_possible_unordered_pairs": int(possible),
                "raw_count_sum": observed,
                "mean_count_per_possible_pair": observed / possible if possible else None,
            }
        )
    return profile


def stratum_allocation(profile: list[dict], bin_size: int, edges_bp: tuple[float, ...]) -> list[dict]:
    """Allocate a separation profile. The last edge is an open upper tail."""
    rows = []
    total = sum(row["raw_count_sum"] for row in profile)
    for index, (left, right) in enumerate(zip(edges_bp[:-1], edges_bp[1:])):
        last = index == len(edges_bp) - 2
        if last:
            chosen = [row for row in profile if row["separation_bins"] * bin_size >= left]
            label = f">={int(left)}"
        else:
            chosen = [row for row in profile if left <= row["separation_bins"] * bin_size < right]
            label = f"[{int(left)},{int(right)})"
        raw = float(sum(row["raw_count_sum"] for row in chosen))
        possible = int(sum(row["n_possible_unordered_pairs"] for row in chosen))
        rows.append(
            {
                "stratum_bp": label,
                "raw_count_sum": raw,
                "fraction_of_cis_counts": raw / total if total else None,
                "n_possible_unordered_pairs": possible,
                "mean_count_per_possible_pair": raw / possible if possible else None,
            }
        )
    return rows


def compartment_diagnostic(matrix: np.ndarray, min_separation_bins: int) -> dict:
    """First correlation-eigenvector contrast. The sign is numerical only.

    `matrix` is a dense raw-count matrix with each unordered off-diagonal
    pair entered once in each triangle and the diagonal once. Bins with a
    zero marginal are removed. This does not assign A or B.
    """
    marginal = matrix.sum(axis=1)
    keep = marginal > 0
    kept = matrix[np.ix_(keep, keep)]
    if kept.shape[0] < 8:
        return {"status": "too_few_nonzero_bins", "n_bins_kept": int(kept.shape[0])}
    n = kept.shape[0]
    expected = np.zeros_like(kept)
    for shift in range(n):
        diagonal = np.diagonal(kept, offset=shift)
        mean = float(diagonal.mean()) if diagonal.size else 0.0
        if shift == 0:
            idx = np.arange(n)
            expected[idx, idx] = mean
        else:
            idx = np.arange(n - shift)
            expected[idx, idx + shift] = mean
            expected[idx + shift, idx] = mean
    ratio = kept / np.maximum(expected, 1e-12)
    centered = ratio - ratio.mean(axis=0, keepdims=True)
    std = centered.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    standardized = centered / std
    correlation = (standardized.T @ standardized) / max(n - 1, 1)
    eigenvalues, vectors = np.linalg.eigh(correlation)
    order = int(np.argmax(eigenvalues))
    vector = vectors[:, order].copy()
    peak = int(np.argmax(np.abs(vector)))
    if vector[peak] < 0:
        vector = -vector
    full = np.full(matrix.shape[0], np.nan)
    full[np.flatnonzero(keep)] = vector
    same = []
    opposite = []
    kept_index = np.flatnonzero(keep)
    for local_i, global_i in enumerate(kept_index):
        for local_j in range(local_i + min_separation_bins, n):
            value = float(kept[local_i, local_j])
            if vector[local_i] * vector[local_j] >= 0:
                same.append(value)
            else:
                opposite.append(value)
    explained = float(eigenvalues[order] / eigenvalues.sum()) if eigenvalues.sum() else None
    return {
        "status": "numeric_sign_only",
        "sign_convention": "the component with the largest absolute value is positive; this is not an A/B label",
        "n_bins_input": int(matrix.shape[0]),
        "n_bins_kept": int(n),
        "n_bins_zero_marginal_removed": int((~keep).sum()),
        "leading_eigenvalue_fraction": explained,
        "long_range_same_sign_mean_count": float(np.mean(same)) if same else None,
        "long_range_opposite_sign_mean_count": float(np.mean(opposite)) if opposite else None,
        "n_long_range_same_sign_pairs": len(same),
        "n_long_range_opposite_sign_pairs": len(opposite),
        "eigenvector": full.tolist(),
    }


def dense_from_upper(local_bin1: np.ndarray, local_bin2: np.ndarray, counts: np.ndarray, n_bins: int) -> np.ndarray:
    matrix = np.zeros((n_bins, n_bins), dtype=np.float64)
    if len(local_bin1) == 0:
        return matrix
    matrix[local_bin1, local_bin2] = counts
    off = local_bin1 != local_bin2
    matrix[local_bin2[off], local_bin1[off]] = counts[off]
    return matrix


def lengths_match_hg38(names: list[str], lengths: np.ndarray) -> list[dict]:
    rows = []
    for name, length in zip(names, lengths.tolist()):
        primary = primary_name(name)
        if primary is None:
            continue
        expected = int(HG38_CHROMOSOME_LENGTHS[canonical_chromosome(primary)])
        rows.append(
            {
                "chromosome": primary,
                "mcool_length_bp": int(length),
                "curve_table_length_bp": expected,
                "equal": int(length) == expected,
            }
        )
    return rows
