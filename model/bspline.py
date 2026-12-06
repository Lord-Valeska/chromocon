"""Clamped cubic B-splines on hg38 base coordinates.

Evaluation uses the de Boor algorithm. Knot insertion uses Boehm's
algorithm, which represents the same curve in the refined basis.
"""

from __future__ import annotations

import math

import torch


def clamped_knots(s_min: float, s_max: float, spacing_bp: float, degree: int = 3) -> torch.Tensor:
    """Open clamped knots on `[s_min, s_max]` with nearly equal panel lengths.

    The target panel length is `spacing_bp`. The domain is split into
    `round(length / spacing)` panels of one common length, so the last
    panel is not a short remainder. A remainder of a few tens of kilobases
    makes d²γ/ds², and its gradient, pathologically large.
    """
    if s_max <= s_min:
        raise ValueError("spline domain is empty")
    if spacing_bp <= 0:
        raise ValueError("spacing must be positive")
    length = float(s_max) - float(s_min)
    panels = max(1, int(math.floor(length / float(spacing_bp) + 0.5)))
    span = length / panels
    interiors = [float(s_min) + index * span for index in range(1, panels)]
    values = [float(s_min)] * (degree + 1) + interiors + [float(s_max)] * (degree + 1)
    return torch.tensor(values, dtype=torch.float64)


def control_count(knots: torch.Tensor, degree: int = 3) -> int:
    return int(knots.numel() - degree - 1)


def eval_bspline(knots: torch.Tensor, controls: torch.Tensor, s, degree: int = 3) -> torch.Tensor:
    """Evaluate a clamped B-spline.

    `s` is in the same units as `knots` (hg38 bp). Returned coordinates
    use the units of `controls`.
    """
    if controls.ndim != 2:
        raise ValueError("controls must have shape (n, dim)")
    s_tensor = torch.as_tensor(s, dtype=controls.dtype, device=controls.device)
    flat = s_tensor.reshape(-1)
    if flat.numel() == 0:
        return controls.new_empty((0, controls.shape[-1])).reshape(s_tensor.shape + (controls.shape[-1],))
    s_min = knots[degree]
    s_max = knots[-degree - 1]
    if torch.any(flat < s_min - 1e-6) or torch.any(flat > s_max + 1e-6):
        raise ValueError("genomic coordinate is outside the chromosome domain")
    flat = torch.minimum(torch.maximum(flat, s_min), s_max)
    values = _de_boor(knots.to(dtype=controls.dtype, device=controls.device), controls, flat, degree)
    return values.reshape(s_tensor.shape + (controls.shape[-1],))


def derivative_controls(knots: torch.Tensor, controls: torch.Tensor, degree: int = 3):
    """Return the knot vector and control points of the first derivative."""
    if degree < 1:
        raise ValueError("degree must be positive")
    count = controls.shape[0] - 1
    left = knots[1 : 1 + count]
    right = knots[degree + 1 : degree + 1 + count]
    denom = right - left
    if torch.any(denom == 0):
        raise ValueError("derivative knot spacing is zero")
    velocity = degree * (controls[1:] - controls[:-1]) / denom.to(dtype=controls.dtype).unsqueeze(-1)
    return knots[1:-1].to(dtype=controls.dtype, device=controls.device), velocity


def eval_derivative(knots: torch.Tensor, controls: torch.Tensor, s, degree: int = 3) -> torch.Tensor:
    """First derivative dγ/ds. Units are control-units per bp."""
    d_knots, d_controls = derivative_controls(knots, controls, degree)
    return eval_bspline(d_knots, d_controls, s, degree=degree - 1)


def eval_second_derivative(knots: torch.Tensor, controls: torch.Tensor, s, degree: int = 3) -> torch.Tensor:
    """Second derivative d²γ/ds²."""
    d_knots, d_controls = derivative_controls(knots, controls, degree)
    dd_knots, dd_controls = derivative_controls(d_knots, d_controls, degree - 1)
    return eval_bspline(dd_knots, dd_controls, s, degree=degree - 2)


def insert_knot(knots: torch.Tensor, controls: torch.Tensor, site, degree: int = 3):
    """Insert one knot with Boehm's algorithm.

    The returned spline is the same curve. Existing knot values that are
    far from `site` keep their control points.
    """
    site_tensor = torch.as_tensor(site, dtype=knots.dtype, device=knots.device)
    s_min = knots[degree]
    s_max = knots[-degree - 1]
    if site_tensor <= s_min or site_tensor >= s_max:
        raise ValueError("inserted knot must lie in the open chromosome domain")
    span = int(torch.searchsorted(knots.detach().cpu(), site_tensor.detach().cpu(), right=True).item() - 1)
    if knots[span] == site_tensor or knots[span + 1] == site_tensor:
        return knots, controls
    last = controls.shape[0] - 1
    updated = []
    for index in range(last + 2):
        if index <= span - degree:
            updated.append(controls[index])
        elif index <= span:
            denom = knots[index + degree] - knots[index]
            alpha = (site_tensor - knots[index]) / denom
            alpha = alpha.to(dtype=controls.dtype)
            updated.append((1.0 - alpha) * controls[index - 1] + alpha * controls[index])
        else:
            updated.append(controls[index - 1])
    new_knots = torch.cat([knots[: span + 1], site_tensor.reshape(1).to(dtype=knots.dtype), knots[span + 1 :]])
    return new_knots, torch.stack(updated, dim=0)


def insert_knots(knots: torch.Tensor, controls: torch.Tensor, sites, degree: int = 3):
    """Insert several knots in increasing order."""
    ordered = sorted(float(site) for site in sites)
    for site in ordered:
        knots, controls = insert_knot(knots, controls, site, degree)
    return knots, controls


def control_support(knots: torch.Tensor, index: int, degree: int = 3):
    """Parameter interval where control `index` has nonzero basis support."""
    return float(knots[index]), float(knots[index + degree + 1])


def domain_quadrature(s_min: float, s_max: float, spacing_bp: float, samples_per_interval: int, dtype, device):
    """Gauss nodes on a genomic partition that does not follow spline knots.

    The last interval is the remainder shorter than `spacing_bp`. Weights
    sum to `s_max - s_min`.
    """
    if spacing_bp <= 0:
        raise ValueError("quadrature spacing must be positive")
    if s_max <= s_min:
        raise ValueError("quadrature domain is empty")
    edges = [float(s_min)]
    while edges[-1] + float(spacing_bp) < float(s_max) - 1e-6:
        edges.append(edges[-1] + float(spacing_bp))
    edges.append(float(s_max))
    return quadrature(torch.tensor(edges, dtype=dtype, device=device), samples_per_interval)


def quadrature(knots: torch.Tensor, samples_per_span: int, degree: int = 3, max_panel_bp: float | None = None):
    """Gauss-Legendre nodes on knot spans.

    A positive knot span is one integration panel. `max_panel_bp` splits a
    longer span into equal panels so the numerical grid can be refined
    without moving the knots. Panel length is not a physical window.
    Weights are in the same units as `knots` and sum to the domain length.
    """
    if samples_per_span < 1:
        raise ValueError("samples_per_span must be positive")
    import numpy as np

    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(samples_per_span))
    nodes = torch.tensor(nodes_np, dtype=knots.dtype, device=knots.device)
    weights = torch.tensor(weights_np, dtype=knots.dtype, device=knots.device)
    span_s = []
    span_w = []
    for left, right in _integration_panels(knots, max_panel_bp):
        width = right - left
        span_s.append(0.5 * (left + right) + 0.5 * width * nodes)
        span_w.append(0.5 * width * weights)
    if not span_s:
        raise ValueError("knot vector has no positive span")
    return torch.cat(span_s), torch.cat(span_w)


def _integration_panels(knots: torch.Tensor, max_panel_bp: float | None):
    """Positive knot spans, split when a numerical panel cap is set."""
    import math

    panels = []
    for index in range(int(knots.numel()) - 1):
        left = knots[index]
        right = knots[index + 1]
        width = right - left
        if float(width) <= 0.0:
            continue
        if max_panel_bp is None or float(width) <= float(max_panel_bp) + 1e-6:
            panels.append((left, right))
            continue
        count = max(1, int(math.ceil(float(width) / float(max_panel_bp))))
        edges = torch.linspace(float(left), float(right), count + 1, dtype=knots.dtype, device=knots.device)
        for panel in range(count):
            panels.append((edges[panel], edges[panel + 1]))
    return panels


def local_span_length(knots: torch.Tensor, s: torch.Tensor, degree: int = 3) -> torch.Tensor:
    """Length of the knot span that contains each query."""
    flat = s.reshape(-1)
    span = torch.searchsorted(knots, flat, right=True) - 1
    last = knots.numel() - degree - 2
    span = torch.where(flat >= knots[-1], torch.full_like(span, last), span)
    span = span.clamp(degree, last)
    return (knots[span + 1] - knots[span]).reshape(s.shape)


def _de_boor(knots: torch.Tensor, controls: torch.Tensor, s: torch.Tensor, degree: int) -> torch.Tensor:
    count = controls.shape[0]
    span = torch.searchsorted(knots, s, right=True) - 1
    span = torch.where(s >= knots[-1], torch.full_like(span, count - 1), span)
    span = span.clamp(degree, count - 1)
    offsets = torch.arange(degree + 1, device=controls.device)
    gathered = controls[span.unsqueeze(1) + offsets.unsqueeze(0) - degree]
    for round_index in range(1, degree + 1):
        updated = gathered.clone()
        for column in range(degree, round_index - 1, -1):
            left = knots[column + span - degree]
            right = knots[column + 1 + span - round_index]
            denom = right - left
            alpha = torch.where(denom != 0, (s - left) / denom, torch.zeros_like(s))
            updated[:, column] = (1.0 - alpha).unsqueeze(-1) * gathered[:, column - 1] + alpha.unsqueeze(-1) * gathered[:, column]
        gathered = updated
    return gathered[:, degree]
