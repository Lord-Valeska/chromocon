"""Batched dyadic certificate. Lipschitz fallback plus a 64-point degree-9 bound."""

from __future__ import annotations

import math

import numpy as np

from .field import XY_STEP, Z_STEP
from .spline import bernstein, bezier_controls

BATCH = 2048
SAMPLE_T = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
SAMPLE_BASIS = bernstein(SAMPLE_T)


def margin_of(*arrays) -> float:
    scale = 1.0
    for array in arrays:
        if array is None:
            continue
        finite = np.asarray(array, dtype=np.float64)
        if finite.size:
            scale = max(scale, float(np.max(np.abs(finite))))
    return 1e-10 * (1.0 + scale)


def physical_to_q(xyz: np.ndarray, field) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    row = xyz[..., 0] / XY_STEP - 1.0 - field.xy_origin
    col = xyz[..., 1] / XY_STEP - 1.0 - field.xy_origin
    zee = xyz[..., 2] / Z_STEP - 1.0 - field.z_origin
    return np.stack([row, col, zee], axis=-1)


def q_to_physical(q: np.ndarray, field) -> np.ndarray:
    row, col, zee = q[..., 0], q[..., 1], q[..., 2]
    x = (row + 1.0 + field.xy_origin) * XY_STEP
    y = (col + 1.0 + field.xy_origin) * XY_STEP
    z = (zee + 1.0 + field.z_origin) * Z_STEP
    return np.stack([x, y, z], axis=-1)


def weight_matrix() -> np.ndarray:
    weights = np.zeros((64, 10), dtype=np.float64)
    index = 0
    for i in range(4):
        for j in range(4):
            for k in range(4):
                degree = i + j + k
                weights[index, degree] = math.comb(3, i) * math.comb(3, j) * math.comb(3, k) / math.comb(9, degree)
                index += 1
    if np.max(np.abs(weights.sum(axis=0) - 1.0)) > 1e-12:
        raise RuntimeError("degree-9 weight columns do not sum to 1")
    return weights


W64 = weight_matrix()


def strict_cell(controls: np.ndarray, field):
    """Return cell indices only when the convex hull is strictly inside one voxel."""
    q = physical_to_q(controls, field)
    lo = np.min(q, axis=1)
    hi = np.max(q, axis=1)
    cell = np.floor(lo).astype(np.int64)
    guard = 1e-10 * (1.0 + np.maximum(np.abs(lo), np.abs(hi)))
    inside = np.all((lo > cell + guard) & (hi < cell + 1.0 - guard), axis=1)
    return q, cell, inside


def bezier_midpoint(controls: np.ndarray) -> np.ndarray:
    return (controls[:, 0] + 3.0 * controls[:, 1] + 3.0 * controls[:, 2] + controls[:, 3]) / 8.0


def split_controls(controls: np.ndarray):
    left_mid = 0.5 * (controls[:, :-1] + controls[:, 1:])
    second = 0.5 * (left_mid[:, :-1] + left_mid[:, 1:])
    third = 0.5 * (second[:, :-1] + second[:, 1:])
    left = np.stack([controls[:, 0], left_mid[:, 0], second[:, 0], third[:, 0]], axis=1)
    right = np.stack([third[:, 0], second[:, 1], left_mid[:, 2], controls[:, 3]], axis=1)
    return left, right


def polynomial_coefficients(controls: np.ndarray, field, inside: np.ndarray, q: np.ndarray, cell: np.ndarray) -> np.ndarray:
    coeff = np.full((len(controls), 10), np.nan, dtype=np.float64)
    chosen = np.flatnonzero(inside)
    for start in range(0, len(chosen), BATCH):
        pick = chosen[start:start + BATCH]
        local = q[pick] - cell[pick][:, None, :]
        mixed = np.empty((len(pick), 64, 3), dtype=np.float64)
        cursor = 0
        for i in range(4):
            for j in range(4):
                for k in range(4):
                    mixed[:, cursor, 0] = local[:, i, 0]
                    mixed[:, cursor, 1] = local[:, j, 1]
                    mixed[:, cursor, 2] = local[:, k, 2]
                    cursor += 1
        absolute = mixed + cell[pick][:, None, :]
        values = field.value(q_to_physical(absolute, field).reshape(-1, 3)).reshape(len(pick), 64)
        coeff[pick] = values @ W64
    return coeff


def lipschitz_pieces(controls: np.ndarray, field):
    centre = bezier_midpoint(controls)
    diameter = np.max(np.linalg.norm(controls - centre[:, None, :], axis=2), axis=1)
    value = field.value(centre)
    pad = margin_of(controls, value)
    return value, diameter, pad


def _empty_certificate(reason: str) -> dict:
    return {
        "status": "CONTINUOUS_CERTIFICATE_UNRESOLVED",
        "reason": reason,
        "f_out": {"lower": 0.0, "upper": 1.0, "width": 1.0},
        "f_deep": {"lower": 0.0, "upper": 1.0, "width": 1.0},
        "witnesses": [],
        "n_witnesses": 0,
        "n_leaves": 0,
        "max_upper": None,
        "max_sample_gap": None,
        "machine_verified_exact": False,
    }


def _fractions(labels: np.ndarray, lengths: np.ndarray) -> dict:
    total = float(lengths.sum()) or 1.0
    included = float(lengths[labels == 1].sum())
    unknown = float(lengths[labels == 0].sum())
    return {"lower": included / total, "upper": (included + unknown) / total, "width": unknown / total}


def certify(spans, coeff, history, field, deadline: float) -> dict:
    import time
    if time.perf_counter() > deadline:
        return _empty_certificate("time")
    new = np.stack([bezier_controls(coeff, span) for span in spans], axis=0)
    old = np.stack([bezier_controls(history[0], span) for span in spans], axis=0)
    left = np.array([span["left"] for span in spans], dtype=np.float64)
    right = np.array([span["right"] for span in spans], dtype=np.float64)
    depth = np.zeros(len(spans), dtype=np.int64)
    inherited = np.full(len(spans), np.inf)
    witnesses = []
    visited_max = -np.inf
    domain = float(right.sum() - left.sum()) if len(spans) else 0.0
    final_left, final_right = [], []
    final_upper, final_class0, final_class3, final_gap = [], [], [], []
    pending = True
    while pending:
        if time.perf_counter() > deadline:
            return _empty_certificate("time")
        count = len(left)
        if count == 0:
            break
        identical = np.max(np.abs(new - old), axis=(1, 2)) == 0.0
        value_new, diam_new, _pad_new = lipschitz_pieces(new, field)
        value_old, diam_old, _pad_old = lipschitz_pieces(old, field)
        move = np.max(np.linalg.norm(new - old, axis=2), axis=1)
        scale = np.maximum(np.max(np.abs(new), axis=(1, 2)), np.max(np.abs(old), axis=(1, 2)))
        scale = np.maximum(scale, np.maximum(np.abs(value_new), np.abs(value_old)))
        pad = 1e-10 * (1.0 + scale)
        upper_new = value_new + field.lipschitz * diam_new + pad
        lower_old = value_old - field.lipschitz * diam_old - pad
        lip = np.minimum(upper_new - np.maximum(lower_old, 0.0), field.lipschitz * move + pad)
        lip = np.where(identical, 0.0, lip)
        q_new, cell_new, inside_new = strict_cell(new, field)
        q_old, cell_old, inside_old = strict_cell(old, field)
        beta_new = polynomial_coefficients(new, field, inside_new, q_new, cell_new)
        beta_old = polynomial_coefficients(old, field, inside_old, q_old, cell_old)
        both = inside_new & inside_old & ~identical
        poly = np.full(count, np.inf)
        if np.any(both):
            poly_pad = 2.0 * pad
            poly[both] = np.minimum(np.max(beta_new[both], axis=1), np.max(beta_new[both] - beta_old[both], axis=1)) + poly_pad[both]
        upper = np.minimum(lip, poly)
        upper = np.minimum(upper, inherited)
        samples_new = np.einsum("tk,nkd->ntd", SAMPLE_BASIS, new)
        samples_old = np.einsum("tk,nkd->ntd", SAMPLE_BASIS, old)
        gap = field.value(samples_new.reshape(-1, 3)).reshape(count, 5) - np.maximum(field.value(samples_old.reshape(-1, 3)).reshape(count, 5), 0.0)
        worst = np.max(gap, axis=1)
        where = np.argmax(gap, axis=1)
        if not np.isfinite(gap).all() or not np.isfinite(upper).all():
            return _empty_certificate("nonfinite")
        visited_max = max(visited_max, float(np.max(worst)))
        if np.any(worst > 1e-6):
            order = np.argsort(worst)[::-1]
            found = []
            for index in order[:8]:
                if worst[index] <= 1e-6:
                    break
                fraction = float(SAMPLE_T[where[index]])
                found.append({
                    "violation_um": float(worst[index]),
                    "genomic": float(left[index] + fraction * (right[index] - left[index])),
                    "left": float(left[index]),
                    "right": float(right[index]),
                })
            return {
                "status": "VIOLATION",
                "f_out": {"lower": 0.0, "upper": 1.0, "width": 1.0},
                "f_deep": {"lower": 0.0, "upper": 1.0, "width": 1.0},
                "witnesses": found,
                "n_witnesses": len(found),
                "n_leaves": int(count),
                "max_upper": float(np.max(upper)),
                "max_sample_gap": float(np.max(worst)),
                "machine_verified_exact": False,
            }
        class0, low0, high0 = _classify(beta_new, inside_new, upper_new, value_new, diam_new, field, pad, 0.0)
        class3, low3, high3 = _classify(beta_new, inside_new, upper_new, value_new, diam_new, field, pad, 0.3)
        lengths = right - left
        uncertain_width = float(lengths[(class0 == 0) | (class3 == 0)].sum())
        total = float(lengths.sum()) or 1.0
        needs = (upper > 1e-3) | (((class0 == 0) | (class3 == 0)) & (uncertain_width / total > 1e-4))
        needs &= depth < 24
        keep = ~needs
        if np.any(keep):
            final_left.append(left[keep])
            final_right.append(right[keep])
            final_upper.append(upper[keep])
            final_class0.append(class0[keep])
            final_class3.append(class3[keep])
            final_gap.append(worst[keep])
        if not np.any(needs):
            pending = False
            break
        if np.any(needs & (depth >= 24)):
            return _empty_certificate("depth")
        left_c, right_c = split_controls(new[needs])
        old_left, old_right = split_controls(old[needs])
        mid = 0.5 * (left[needs] + right[needs])
        child_bound = np.concatenate([upper[needs], upper[needs]])
        new = np.concatenate([left_c, right_c], axis=0)
        old = np.concatenate([old_left, old_right], axis=0)
        left = np.concatenate([left[needs], mid])
        right = np.concatenate([mid, right[needs]])
        depth = np.concatenate([depth[needs] + 1, depth[needs] + 1])
        inherited = child_bound
        if len(left) > 250000:
            return _empty_certificate("leaf_budget")
    if witnesses:
        status = "VIOLATION"
    else:
        status = "PASS"
    if not final_left:
        return _empty_certificate("empty")
    left_all = np.concatenate(final_left)
    right_all = np.concatenate(final_right)
    upper_all = np.concatenate(final_upper)
    class0_all = np.concatenate(final_class0)
    class3_all = np.concatenate(final_class3)
    gap_all = np.concatenate(final_gap)
    lengths = right_all - left_all
    covered = float(lengths.sum())
    order = np.argsort(left_all)
    a, b = left_all[order], right_all[order]
    partition_tol = 1e-5
    if (abs(covered - domain) > partition_tol or abs(a[0] - spans[0]["left"]) > partition_tol or abs(b[-1] - spans[-1]["right"]) > partition_tol or np.any(np.abs(a[1:] - b[:-1]) > partition_tol) or np.any(b <= a)):
        status = "CONTINUOUS_CERTIFICATE_UNRESOLVED"
    f_out = _fractions(class0_all, lengths)
    f_deep = _fractions(class3_all, lengths)
    if status == "PASS" and (float(np.max(upper_all)) > 1e-3 or f_out["width"] > 1e-4 or f_deep["width"] > 1e-4 or visited_max > 1e-6):
        status = "CONTINUOUS_CERTIFICATE_UNRESOLVED"
    if witnesses:
        status = "VIOLATION"
    return {
        "status": status,
        "f_out": f_out,
        "f_deep": f_deep,
        "witnesses": witnesses[:8],
        "n_witnesses": len(witnesses),
        "n_leaves": int(len(left_all)),
        "max_upper": float(np.max(upper_all)),
        "max_sample_gap": float(visited_max),
        "leaves": {"left": left_all, "right": right_all, "upper": upper_all, "class0": class0_all, "class3": class3_all, "sample_gap": gap_all},
        "covered_bp": covered,
        "domain_bp": domain,
        "machine_verified_exact": False,
    }


def _classify(beta, inside, upper_new, value, diameter, field, pad, threshold: float):
    lower = np.where(inside, np.min(np.nan_to_num(beta, nan=0.0), axis=1) - pad, value - field.lipschitz * diameter - pad)
    upper = np.where(inside, np.max(np.nan_to_num(beta, nan=0.0), axis=1) + pad, value + field.lipschitz * diameter + pad)
    # A leaf that is not strictly inside still has a Lipschitz upper from upper_new.
    upper = np.where(inside, upper, upper_new)
    labels = np.zeros(len(value), dtype=np.int8)
    labels[lower > threshold] = 1
    labels[upper <= threshold] = -1
    return labels, lower, upper


def screen_tree(spans, coeff, field, radius: float = 0.05, depth_limit: int = 4) -> list[dict]:
    leaves = []
    for span in spans:
        pending = [{"left": span["left"], "right": span["right"], "depth": 0, "controls": bezier_controls(coeff, span)}]
        while pending:
            item = pending.pop()
            centre = bezier_midpoint(item["controls"][None, :])[0]
            diameter = float(np.max(np.linalg.norm(item["controls"] - centre, axis=1)))
            bound = float(field.value(centre[None, :])[0]) + field.lipschitz * (diameter + radius) + margin_of(item["controls"], centre)
            safe = bound <= 0.0
            if safe or item["depth"] >= depth_limit:
                leaves.append({"left": item["left"], "right": item["right"], "depth": item["depth"], "bound": bound, "safe": safe})
                continue
            left, right = split_controls(item["controls"][None, :])
            mid = 0.5 * (item["left"] + item["right"])
            pending.append({"left": item["left"], "right": mid, "depth": item["depth"] + 1, "controls": left[0]})
            pending.append({"left": mid, "right": item["right"], "depth": item["depth"] + 1, "controls": right[0]})
    return leaves
