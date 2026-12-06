"""46 continuous chromosome curves on one shared physical frame.

Each curve is one clamped cubic B-spline. The only trainable parameters
are its current control points. Knot insertion uses Boehm's algorithm
and replaces that control vector; it does not add a second coefficient
vector in the same spline space. The pre-refinement knots and controls
stay available as a coarse snapshot, and they are not a frozen constraint
on later optimization of the active curve.
"""

from __future__ import annotations

import math

import torch

from model.bspline import (
    clamped_knots,
    control_count,
    control_support,
    eval_bspline,
    eval_derivative,
    eval_second_derivative,
    insert_knots,
    local_span_length,
    quadrature,
)
from model.config import GeometryConfig, default_geometry_config
from model.genome import canonical_chromosome, copy_count, iter_diploid_copies


class ChromosomeCurve:
    """One homolog copy of one chromosome."""

    def __init__(self, chromosome: str, length_bp: int, knots: torch.Tensor, controls: torch.Tensor, degree: int = 3):
        self.chromosome = canonical_chromosome(chromosome)
        self.length_bp = int(length_bp)
        self.degree = int(degree)
        self.knots = knots
        self.controls = controls
        self.coarse_knots: torch.Tensor | None = None
        self.coarse_controls: torch.Tensor | None = None

    @property
    def s_min(self) -> float:
        return float(self.knots[self.degree])

    @property
    def s_max(self) -> float:
        return float(self.knots[-self.degree - 1])

    def parameters(self):
        return [self.controls]

    def parameter_count(self) -> int:
        return int(self.controls.numel())

    def control_point_count(self) -> int:
        return int(self.controls.shape[0])

    def combined_spline(self):
        """Active knots and controls. One vector, no added detail basis."""
        return self.knots, self.controls

    def evaluate(self, s_bp) -> torch.Tensor:
        return eval_bspline(self.knots, self.controls, s_bp, self.degree)

    def coarse_evaluate(self, s_bp) -> torch.Tensor:
        """Curve stored at the most recent refinement, or the active curve."""
        if self.coarse_knots is None or self.coarse_controls is None:
            return self.evaluate(s_bp)
        return eval_bspline(self.coarse_knots, self.coarse_controls, s_bp, self.degree)

    def derivative(self, s_bp) -> torch.Tensor:
        return eval_derivative(self.knots, self.controls, s_bp, self.degree)

    def second_derivative(self, s_bp) -> torch.Tensor:
        return eval_second_derivative(self.knots, self.controls, s_bp, self.degree)

    def quadrature(self, samples_per_span: int):
        return quadrature(self.knots, samples_per_span, self.degree)

    def local_spacing(self, s_bp) -> torch.Tensor:
        s_tensor = torch.as_tensor(s_bp, dtype=self.knots.dtype, device=self.knots.device)
        return local_span_length(self.knots, s_tensor, self.degree)

    def refine(self, start_bp: float, end_bp: float, spacing_bp: float, tolerance_bp: float):
        """Insert knots by Boehm prolongation. Geometry is unchanged.

        The previous control vector is kept as `coarse_controls` for
        inspection. Only the prolonged controls remain trainable.
        """
        if spacing_bp <= 0:
            raise ValueError("refinement spacing must be positive")
        if end_bp <= start_bp:
            raise ValueError("refinement interval is empty")
        sites = _sites_in_interval(self, start_bp, end_bp, spacing_bp, tolerance_bp)
        if not sites:
            return self
        new_knots, new_controls = insert_knots(self.knots, self.controls, sites, self.degree)
        self.coarse_knots = self.knots.detach().clone()
        self.coarse_controls = self.controls.detach().clone()
        self.knots = new_knots.detach()
        self.controls = new_controls.detach().requires_grad_(True)
        return self

    def support_of_detail(self, index: int):
        """Parameter support of active control `index`."""
        if index < 0 or index >= self.controls.shape[0]:
            raise IndexError(index)
        return control_support(self.knots, index, self.degree)


class DiploidCurves:
    """The 46 curves of one male diploid genome, keyed by `(chromosome, copy)`."""

    def __init__(self, curves: dict[tuple[str, int], ChromosomeCurve], geometry: GeometryConfig):
        self.curves = curves
        self.geometry = geometry

    def __len__(self):
        return len(self.curves)

    def curve(self, chromosome, copy_id: int) -> ChromosomeCurve:
        name = canonical_chromosome(chromosome)
        key = (name, int(copy_id))
        if key not in self.curves:
            raise KeyError(f"no curve for {name} copy {copy_id}")
        return self.curves[key]

    def evaluate(self, chromosome, copy_id: int, s_bp) -> torch.Tensor:
        return self.curve(chromosome, copy_id).evaluate(s_bp)

    def derivative(self, chromosome, copy_id: int, s_bp) -> torch.Tensor:
        return self.curve(chromosome, copy_id).derivative(s_bp)

    def exchange_homolog_labels(self, chromosome) -> "DiploidCurves":
        """Swap copy labels. This does not change any physical curve."""
        name = canonical_chromosome(chromosome)
        if copy_count(name) < 2:
            raise ValueError(f"{name} has a single copy; its label cannot be exchanged")
        swapped = dict(self.curves)
        swapped[(name, 1)], swapped[(name, 2)] = swapped[(name, 2)], swapped[(name, 1)]
        return DiploidCurves(swapped, self.geometry)

    def parameters(self):
        tensors = []
        for key in sorted(self.curves):
            tensors.extend(self.curves[key].parameters())
        return tensors

    def parameter_count(self) -> int:
        return int(sum(curve.parameter_count() for curve in self.curves.values()))

    def to(self, device, dtype=None) -> "DiploidCurves":
        moved = {}
        for key, curve in self.curves.items():
            knots = curve.knots.detach().to(device=device, dtype=dtype or curve.knots.dtype)
            controls = curve.controls.detach().to(device=device, dtype=dtype or curve.controls.dtype).requires_grad_(True)
            clone = ChromosomeCurve(curve.chromosome, curve.length_bp, knots, controls, curve.degree)
            if curve.coarse_knots is not None and curve.coarse_controls is not None:
                clone.coarse_knots = curve.coarse_knots.detach().to(device=device, dtype=knots.dtype)
                clone.coarse_controls = curve.coarse_controls.detach().to(device=device, dtype=controls.dtype)
            moved[key] = clone
        return DiploidCurves(moved, self.geometry)


def build_placeholder_diploid(geometry: GeometryConfig | None = None, device="cpu", dtype=torch.float64) -> DiploidCurves:
    """Deterministic curves in micrometers. Not a reconstructed conformation."""
    geometry = geometry or default_geometry_config()
    curves = {}
    for index, (name, copy_id, length) in enumerate(iter_diploid_copies()):
        knots = clamped_knots(1.0, float(length), geometry.knot_spacing_bp, geometry.degree).to(dtype=dtype, device=device)
        controls = _placeholder_controls(
            control_count(knots, geometry.degree),
            index,
            copy_id,
            geometry.placeholder_seed,
            dtype,
            device,
        )
        controls.requires_grad_(True)
        curves[(name, copy_id)] = ChromosomeCurve(name, length, knots, controls, geometry.degree)
    return DiploidCurves(curves, geometry)


def _placeholder_controls(count: int, index: int, copy_id: int, seed: int, dtype, device) -> torch.Tensor:
    del seed  # the formula is already deterministic; the field records the choice
    t = torch.linspace(0.0, 1.0, count, dtype=dtype, device=device)
    phase = 0.17 * index + 0.55 * (copy_id - 1)
    x = 2.0 + 16.0 * t
    y = 3.0 + 4.0 * torch.sin(2.0 * math.pi * (t + phase))
    z = 1.2 + 0.8 * torch.cos(2.0 * math.pi * (2.0 * t + 0.3 * phase))
    return torch.stack((x, y, z), dim=-1)


def _sites_in_interval(curve: ChromosomeCurve, start_bp: float, end_bp: float, spacing_bp: float, tolerance_bp: float):
    existing = curve.knots.detach()
    sites = []
    site = float(start_bp)
    if site <= curve.s_min:
        site = float(start_bp) + float(spacing_bp)
    while site < float(end_bp) and site < curve.s_max:
        if curve.s_min < site < curve.s_max:
            distance = torch.min(torch.abs(existing - site))
            if float(distance) > float(tolerance_bp):
                sites.append(site)
        site += float(spacing_bp)
    return sites
