"""Explicit WP1 configuration.

Physical numbers live here and are passed into the energy functions.
They are the numerical settings used to test the implementation, not a
fit to Hi-C or DAPI.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GeometryConfig:
    """Backbone spline settings.

    `knot_spacing_bp` is the initial whole-genome spacing. The design allows
    1–5 Mb for that backbone. Finer knots are added only by local refinement.
    """

    knot_spacing_bp: int = 2_000_000
    degree: int = 3
    # hg38 positions stored on anchors are 1-based base coordinates.
    # The curve domain is the closed interval [1, chromosome_length].
    coordinate_convention: str = "hg38_1based_inclusive"
    mass_per_bp: float = 1.0
    knot_merge_tolerance_bp: float = 1.0
    placeholder_seed: int = 0

    def __post_init__(self):
        if self.degree != 3:
            raise ValueError("WP1 uses cubic B-splines (degree 3)")
        if not 1_000_000 <= int(self.knot_spacing_bp) <= 5_000_000:
            raise ValueError("initial knot spacing must be between 1 and 5 Mb")
        if self.mass_per_bp <= 0:
            raise ValueError("mass_per_bp must be positive")
        if self.knot_merge_tolerance_bp < 0:
            raise ValueError("knot_merge_tolerance_bp must be non-negative")


@dataclass(frozen=True)
class PhysicsConfig:
    """Curve-energy settings. Every term reads these fields and no others."""

    # Extension compares ||dγ/ds|| * extension_window_bp with
    # extension_um_at_1mb * (window / 1e6) ** extension_exponent.
    # The window is a physical coarse-graining scale. It is not the knot spacing.
    extension_stiffness: float = 1.0
    extension_um_at_1mb: float = 0.5
    extension_exponent: float = 0.5
    extension_window_bp: float = 2_000_000.0
    extension_scale_reference_bp: float = 2_000_000.0
    extension_scale_stiffness_exponent: float = 0.0

    # Bending of d²γ/du² with u = s / bending_window_bp.
    # Stiffness uses bending_window_bp, not the local knot span.
    bending_stiffness: float = 0.1
    bending_window_bp: float = 2_000_000.0
    bending_scale_reference_bp: float = 2_000_000.0
    bending_scale_exponent: float = 1.0

    # Soft Gaussian overlap. Weights are genomic Mb, not sample counts.
    steric_strength: float = 0.1
    steric_sigma_um: float = 0.4
    steric_min_genomic_separation_bp: float = 2_000_000.0
    steric_pair_chunk: int = 512

    # sdf > 0 is outside the mask. Penalty grows beyond `boundary_margin_um`.
    boundary_stiffness: float = 1.0
    boundary_margin_um: float = 0.3
    boundary_softness_um: float = 0.1
    boundary_scale_reference_bp: float = 2_000_000.0

    # Geometric second difference of γ at this genomic step.
    # It does not use the control-polygon spacing.
    regularity_stiffness: float = 0.01
    regularity_window_bp: float = 2_000_000.0
    regularity_scale_reference_bp: float = 2_000_000.0
    regularity_scale_exponent: float = 1.0

    # Numerical integration. Panels break at spline knots. This spacing is the
    # longest panel for extension and bending, not a physical coarse-graining
    # window and not a knot size.
    quadrature_spacing_bp: float = 2_000_000.0
    # Steric domain samples only. The potential, sigma, strength, and the 2 Mb
    # same-chain exclusion stay unchanged. 250 kb is the coarsest Gauss grid
    # that met the pre-registered 2% energy / 5% gradient gate against 125 kb.
    # 500 kb failed that energy gate on the same-chain case.
    steric_quadrature_spacing_bp: float = 250_000.0
    samples_per_span: int = 4
    xy_spacing_um: float = 0.108335
    z_spacing_um: float = 0.3

    def __post_init__(self):
        if self.samples_per_span < 1:
            raise ValueError("samples_per_span must be at least 1")
        if min(self.extension_window_bp, self.bending_window_bp, self.regularity_window_bp, self.quadrature_spacing_bp, self.steric_quadrature_spacing_bp) <= 0:
            raise ValueError("physical evaluation windows must be positive")
        if self.steric_sigma_um <= 0 or self.steric_pair_chunk < 1:
            raise ValueError("steric settings are invalid")
        if self.steric_min_genomic_separation_bp <= 0:
            raise ValueError("steric_min_genomic_separation_bp must be positive")
        if self.boundary_softness_um <= 0:
            raise ValueError("boundary_softness_um must be positive")
        if self.boundary_margin_um < 0:
            raise ValueError("boundary_margin_um must be non-negative")
        if min(self.extension_scale_reference_bp, self.bending_scale_reference_bp, self.boundary_scale_reference_bp, self.regularity_scale_reference_bp) <= 0:
            raise ValueError("scale references must be positive")
        if self.xy_spacing_um <= 0 or self.z_spacing_um <= 0:
            raise ValueError("voxel spacing must be positive")


def default_geometry_config() -> GeometryConfig:
    return GeometryConfig()


def default_physics_config() -> PhysicsConfig:
    return PhysicsConfig()
