"""WP1 continuous diploid chromosome geometry.

Spatial coordinates are micrometers. Genomic coordinates are hg38 base
positions. Homolog copy labels are exchangeable and are not parental ids.
"""

from model.anchors import load_training_anchors, query_curve_positions
from model.config import GeometryConfig, PhysicsConfig, default_geometry_config, default_physics_config
from model.diploid import DiploidCurves, build_placeholder_diploid
from model.genome import HG38_CHROMOSOME_LENGTHS, canonical_chromosome, iter_diploid_copies

__all__ = [
    "DiploidCurves",
    "GeometryConfig",
    "HG38_CHROMOSOME_LENGTHS",
    "PhysicsConfig",
    "build_placeholder_diploid",
    "canonical_chromosome",
    "default_geometry_config",
    "default_physics_config",
    "iter_diploid_copies",
    "load_training_anchors",
    "query_curve_positions",
]
