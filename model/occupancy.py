"""Genomic-length-weighted nuclear occupancy of the 46 curves.

Every sample represents a genomic interval. Chromosome count and sample
count do not enter the weights. On that one measure:

- `fraction_gt_*` is P(SDF > threshold).
- `conditional_positive_mean_um` is E[SDF | SDF > 0].
- `positive_part_mean_um` is E[max(SDF, 0)].
- `positive_mean_um` is the conditional mean, kept under the earlier name.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from model.diploid import DiploidCurves
from model.nucleus import NuclearSDF

THRESHOLDS_UM = (0.0, 0.1, 0.3, 0.6, 1.0)


def genomic_occupancy(diploid: DiploidCurves, sdf: NuclearSDF, step_bp: float = 50_000.0) -> dict:
    """SDF occupancy weighted by genomic base pairs.

    Samples are uniform in genomic coordinate at `step_bp` or finer.
    Endpoint weights are half-intervals, so the weights of one curve sum
    to its domain length.
    """
    if step_bp <= 0:
        raise ValueError("step_bp must be positive")
    packed = []
    keys = []
    for key in sorted(diploid.curves):
        distance_t, weight_t = _curve_samples(diploid.curves[key], sdf, step_bp)
        packed.append((distance_t, weight_t))
        keys.append(key)
    if not packed:
        raise ValueError("diploid geometry is empty")
    distance = torch.cat([item[0] for item in packed]).cpu().numpy()
    weight = torch.cat([item[1] for item in packed]).cpu().numpy()
    summary = _summarize(distance, weight)
    rows = []
    cursor = 0
    for key, (distance_t, _weight_t) in zip(keys, packed):
        count = int(distance_t.shape[0])
        row = _summarize(distance[cursor : cursor + count], weight[cursor : cursor + count])
        row["chromosome"] = key[0]
        row["copy"] = int(key[1])
        rows.append(row)
        cursor += count
    summary["step_bp"] = float(step_bp)
    summary["n_curves"] = int(len(rows))
    return {"summary": summary, "chromosomes": rows}


def _curve_samples(curve, sdf: NuclearSDF, step_bp: float):
    length = float(curve.s_max - curve.s_min)
    if length <= 0:
        raise ValueError(f"{curve.chromosome} has an empty domain")
    intervals = max(1, int(math.ceil(length / step_bp)))
    count = intervals + 1
    genomic = torch.linspace(curve.s_min, curve.s_max, count, dtype=curve.controls.dtype, device=curve.controls.device)
    spacing = length / intervals
    weight = torch.full((count,), spacing, dtype=genomic.dtype, device=genomic.device)
    weight[0] *= 0.5
    weight[-1] *= 0.5
    with torch.no_grad():
        points = curve.evaluate(genomic)
        if points.device != sdf.sdf.device or points.dtype != sdf.sdf.dtype:
            points = points.to(device=sdf.sdf.device, dtype=sdf.sdf.dtype)
        distance = sdf.sample(points).detach()
    return distance, weight.detach()


def _summarize(distance: np.ndarray, weight: np.ndarray) -> dict:
    total = float(weight.sum())
    if total <= 0:
        raise ValueError("genomic weights must be positive")
    positive = distance > 0
    positive_weight = weight[positive]
    positive_distance = distance[positive]
    summary = {
        "genomic_bp": total,
        "fraction_inside": float(weight[distance <= 0].sum() / total),
        "fraction_outside": float(positive_weight.sum() / total),
        "sdf_max_um": float(distance.max()) if distance.size else None,
    }
    for threshold in THRESHOLDS_UM:
        if threshold == 0:
            continue
        key = f"fraction_gt_{_threshold_name(threshold)}"
        summary[key] = float(weight[distance > threshold].sum() / total)
    positive_part = distance.copy()
    positive_part[positive_part < 0] = 0.0
    summary["positive_part_mean_um"] = float(np.average(positive_part, weights=weight))
    if positive_distance.size == 0:
        summary["conditional_positive_mean_um"] = None
        summary["positive_mean_um"] = None
        summary["conditional_positive_p90_um"] = None
        summary["conditional_positive_p99_um"] = None
        summary["positive_p90_um"] = None
        summary["positive_p99_um"] = None
    else:
        conditional = float(np.average(positive_distance, weights=positive_weight))
        p90, p99 = _weighted_quantile(positive_distance, positive_weight, (0.9, 0.99))
        # `positive_mean_um` is the conditional mean E[SDF | SDF>0].
        summary["conditional_positive_mean_um"] = conditional
        summary["positive_mean_um"] = conditional
        summary["conditional_positive_p90_um"] = p90
        summary["conditional_positive_p99_um"] = p99
        summary["positive_p90_um"] = p90
        summary["positive_p99_um"] = p99
    assert_occupancy_consistent(summary)
    return summary


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantiles: tuple[float, ...]):
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    cumulative = np.cumsum(weights[order])
    cumulative /= cumulative[-1]
    return [float(np.interp(quantile, cumulative, ordered)) for quantile in quantiles]


def _threshold_name(threshold: float) -> str:
    return {0.1: "0p1", 0.3: "0p3", 0.6: "0p6", 1.0: "1"}[threshold]


def assert_occupancy_consistent(summary: dict, atol: float = 1e-8) -> None:
    """Same genomic weights must satisfy the two SDF mean identities.

    E[SDF | SDF>0] >= t * P(SDF>t) / P(SDF>0)
    E[max(SDF, 0)] <= P(SDF>0) * max(SDF, 0)
    E[max(SDF, 0)] = P(SDF>0) * E[SDF | SDF>0]
    """
    outside = float(summary["fraction_outside"])
    part = float(summary["positive_part_mean_um"])
    maximum = float(summary["sdf_max_um"])
    conditional = summary["conditional_positive_mean_um"]
    if outside <= atol:
        if conditional is not None:
            raise AssertionError("conditional mean should be absent when nothing is outside")
        if part > atol:
            raise AssertionError("positive-part mean should vanish when nothing is outside")
        return
    if conditional is None:
        raise AssertionError("conditional mean missing while contour is outside")
    conditional = float(conditional)
    if abs(part - outside * conditional) > atol * max(1.0, abs(conditional)):
        raise AssertionError("positive-part mean is not P(SDF>0) times the conditional mean")
    if part > outside * max(maximum, 0.0) + atol:
        raise AssertionError("positive-part mean exceeds P(SDF>0) * max(SDF, 0)")
    for threshold, key in ((0.1, "fraction_gt_0p1"), (0.3, "fraction_gt_0p3"), (0.6, "fraction_gt_0p6"), (1.0, "fraction_gt_1")):
        bound = threshold * float(summary[key]) / outside
        if conditional + atol < bound:
            raise AssertionError(f"conditional mean {conditional} is below {bound} from {key}")


def anchor_sdf_summary(distance_um: np.ndarray) -> dict:
    """Count-weighted SDF of training anchor points. Not a genomic integral."""
    values = np.asarray(distance_um, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("anchor SDF sample is empty")
    positive = values[values > 0]
    summary = {
        "n": int(values.size),
        "fraction_inside": float(np.mean(values <= 0)),
        "fraction_outside": float(np.mean(values > 0)),
        "sdf_max_um": float(values.max()),
        "sdf_min_um": float(values.min()),
    }
    for threshold in THRESHOLDS_UM:
        if threshold == 0:
            continue
        summary[f"fraction_gt_{_threshold_name(threshold)}"] = float(np.mean(values > threshold))
    if positive.size == 0:
        summary["positive_mean_um"] = None
        summary["positive_p90_um"] = None
        summary["positive_p99_um"] = None
    else:
        summary["positive_mean_um"] = float(positive.mean())
        summary["positive_p90_um"] = float(np.quantile(positive, 0.9))
        summary["positive_p99_um"] = float(np.quantile(positive, 0.99))
    return summary
