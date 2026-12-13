"""Profiled per-cell DAPI discrepancy. Not a calibrated likelihood."""
from __future__ import annotations

import numpy as np

from .kernel import D3AError


def _sse(x, y, alpha, intercept):
    residual = alpha * x + intercept - y
    return float(np.dot(residual, residual)), residual


def profile_discrepancy(image, observation, observed):
    image = np.asarray(image, dtype=np.float64)
    observation = np.asarray(observation, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    if image.shape != observation.shape or image.shape != observed.shape:
        raise D3AError("SHAPE")
    if not np.isfinite(image).all() or np.any(image < 0):
        raise D3AError("F_INVALID")
    signal = image[observed]
    data = observation[observed]
    if not np.isfinite(data).all():
        raise D3AError("Y_INVALID")
    count = int(data.size)
    if count == 0:
        raise D3AError("EMPTY_V")
    mean_y = float(data.mean())
    scale_y = float(np.mean((data - mean_y) ** 2))
    if not np.isfinite(scale_y) or not scale_y > 0:
        raise D3AError("Y_VARIANCE")
    f_scale = float(np.sqrt(np.mean(signal ** 2)))
    base = {
        "N": count,
        "mean_y": mean_y,
        "s_y2": scale_y,
        "f_scale": f_scale,
        "candidates": [],
    }
    if not np.isfinite(f_scale) or f_scale == 0.0:
        intercept = max(mean_y, 0.0)
        sse = float(np.sum((intercept - data) ** 2))
        base.update(status="NONIDENTIFIED_GAIN", active="constant", alpha=0.0, intercept=intercept, gain=0.0, sse=sse,
                    D=sse / (2.0 * count * scale_y), kkt=None, gradient_claimed=False)
        return base
    scaled = signal / f_scale
    mean_x = float(scaled.mean())
    variance = float(np.mean((scaled - mean_x) ** 2))
    if variance <= 1e-14 * float(np.mean(scaled ** 2)):
        intercept = max(mean_y, 0.0)
        sse = float(np.sum((intercept - data) ** 2))
        base.update(status="NONIDENTIFIED_GAIN", active="constant", alpha=0.0, intercept=intercept, gain=0.0, sse=sse,
                    D=sse / (2.0 * count * scale_y), kkt=None, gradient_claimed=False)
        return base
    covariance = float(np.mean((scaled - mean_x) * (data - mean_y)))
    alpha_free = covariance / variance
    intercept_free = mean_y - alpha_free * mean_x
    alpha_floor = 0.0 if float(np.dot(scaled, scaled)) == 0 else max(0.0, float(np.dot(scaled, data) / np.dot(scaled, scaled)))
    options = [
        ("alpha0", 0, 0.0, max(mean_y, 0.0)),
        ("origin", 1, 0.0, 0.0),
        ("b0", 2, alpha_floor, 0.0),
    ]
    if alpha_free >= 0.0 and intercept_free >= 0.0:
        options.append(("interior", 3, float(alpha_free), float(intercept_free)))
    scored = []
    for name, priority, alpha, intercept in options:
        sse, _ = _sse(scaled, data, alpha, intercept)
        scored.append((sse, priority, name, alpha, intercept))
    # Exact minimum SSE. Identical SSE keeps alpha=0, then origin, then b=0, then interior.
    best = min(scored, key=lambda item: (item[0], item[1]))
    _, _, active, alpha, intercept = best
    sse, residual = _sse(scaled, data, alpha, intercept)
    gain = alpha / f_scale
    discrepancy = sse / (2.0 * count * scale_y)
    gradient_alpha = float(np.dot(residual, scaled) / (count * scale_y))
    gradient_b = float(np.sum(residual) / (count * scale_y))
    kkt = max(0.0, -gradient_alpha, -gradient_b, abs(alpha * gradient_alpha), abs(intercept * gradient_b))
    status = "ZERO_GAIN" if alpha == 0.0 else "PROFILED"
    envelope = np.zeros(image.shape, dtype=np.float64)
    envelope[observed] = gain * residual / (count * scale_y)
    base.update(status=status, active=active, alpha=float(alpha), intercept=float(intercept), gain=float(gain),
                sse=sse, D=float(discrepancy), kkt=float(kkt), gradient_alpha=gradient_alpha, gradient_b=gradient_b,
                envelope=envelope, gradient_claimed=status != "NONIDENTIFIED_GAIN", candidates=[
                    {"name": name, "alpha": alpha_i, "b": b_i, "sse": sse_i} for sse_i, _, name, alpha_i, b_i in scored
                ])
    return base
