"""Shared units for Round 2-B. The production domain is left unchanged."""

from __future__ import annotations

import math

# Production curves use the closed 1-based interval [1, N_bp].
# Quadrature weights therefore sum to N_bp - 1, not N_bp.
# A half-base correction is not enabled: changing [1, N] into [0, N]
# would move exact anchor coordinates.
DOMAIN_CONVENTION = "hg38_1based_closed_[1,N_bp]"
HALF_BP_CORRECTION_ENABLED = False

EXTENSION_WINDOW_BP = 2_000_000.0
EXTENSION_UM_AT_1MB = 0.5
EXTENSION_EXPONENT = 0.5
EXTENSION_REFERENCE_UM = EXTENSION_UM_AT_1MB * math.sqrt(EXTENSION_WINDOW_BP / 1_000_000.0)
EXTENSION_TARGET_UM_PER_MB = EXTENSION_REFERENCE_UM / (EXTENSION_WINDOW_BP / 1_000_000.0)

BENDING_WINDOW_BP = 2_000_000.0
BENDING_STIFFNESS = 0.1

# v_* is the legacy extension target. It is not a biological calibration.
V_STAR_UM_PER_MB = EXTENSION_TARGET_UM_PER_MB

# Relative strengths of E_ratio against the extension energy of one 2 Mb
# curve running at twice v_*. Actual lambda is rel * E_ref / log(2)^2.
RATIO_RELATIVE_STRENGTHS = (0.0, 0.1, 1.0)
RATIO_REFERENCE_ENERGY = 0.25  # analytic, L = W = 2 Mb, speed = 2 v_*

HIC_REFERENCE_BP = 10_000.0
HIC_OPPORTUNITY_FACTOR_BP2 = HIC_REFERENCE_BP ** 2  # 1e8

# DAPI kernels are the existing ones. Narrow PSF is the pre-registered
# reference and is not chosen by image score. No third free blur.
DAPI_ANTIALIAS_UM = (0.108335, 0.108335, 0.30)
DAPI_PSF_NARROW_UM = (0.15, 0.15, 0.40)
DAPI_PSF_WIDE_UM = (0.30, 0.30, 0.80)
DAPI_PSF_USED = "assumed_narrow_uncalibrated"
# Fixed observation/prediction lowpass. Not fit, not a chromatin diffusion.
DAPI_LOWPASS_UM = (0.25, 0.25, 0.45)
DAPI_HUBER_DELTA_ADU = 400.0
DAPI_SPACING_UM = (0.108335, 0.108335, 0.3)

SYNTHETIC_SEED = 20261017
SYNTHETIC_ADAM_STEPS = 40
SYNTHETIC_LR = 0.03
SYNTHETIC_CLIP = 50.0


def assert_legacy_extension_numbers() -> dict:
    """Guard the formulas already audited in Round 2-A."""
    if abs(EXTENSION_REFERENCE_UM - 0.5 * math.sqrt(2.0)) > 1e-12:
        raise AssertionError("extension reference R drifted")
    if abs(EXTENSION_TARGET_UM_PER_MB - 0.35355339059327373) > 1e-12:
        raise AssertionError("extension target speed drifted")
    if HIC_OPPORTUNITY_FACTOR_BP2 != 1e8:
        raise AssertionError("Hi-C opportunity factor is not 1e8 bp^2")
    return {
        "R_um": EXTENSION_REFERENCE_UM,
        "target_um_per_mb": EXTENSION_TARGET_UM_PER_MB,
        "bending_is_kappa_squared_dl": False,
        "half_bp_correction_enabled": HALF_BP_CORRECTION_ENABLED,
        "domain": DOMAIN_CONVENTION,
    }


def lambda_from_relative(relative: float) -> float:
    return float(relative) * RATIO_REFERENCE_ENERGY / (math.log(2.0) ** 2)
