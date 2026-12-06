"""Frozen Round 2-N contract. Fractions are not chosen from development NLL.

The cell objective is a MAP working objective. It is not a posterior.
Repair is a numerical warm start, not a second FISH prior.
"""

from __future__ import annotations

FRACTIONS = {
    "fish": 1.0,
    "polymer": 0.5,
    "extension": 0.2,
    "bending": 0.2,
    "confinement": 0.2,
    "dapi": 1.0,
}
TRUST_UM = 0.1
MAX_ACCEPTS = 8
MAX_PROPOSALS = 12
FISH_NLL_INCREASE_MAX = 0.02
SEED = 20261018
CONTACT_SIGMA_UM = 0.5
CONTACT_SIGMA_STATUS = "FIXED_DEMONSTRATION_VALUE_NOT_SCANNED"
# Pre-specified raw-count audit. Not chr1, chr2, or chr17.
COUNT_AUDIT = {
    "resolution_bp": 1_000_000,
    "chromosome": "chr21",
    "start_bp": 10_000_000,
    "stop_bp": 20_000_000,
}
ADAPTERS = {
    "fish_mixture": "model.round2.r2l_homolog.mixture_nll",
    "polymer": "model.round2.r2l_homolog.polymer_loss",
    "assignment": "model.round2.r2l_homolog.joint_responsibilities",
    "extension_bending": "model.round2.r2k_driver._extension_bending",
    "confinement": "model.round2.r2l_driver.confinement_loss",
    "dapi_render": "model.round2.r2j_forward.render_working",
    "dapi_loss": "model.round2.r2i_observation.robust_loss",
    "background": "model.round2.r2i_observation.frozen_background",
    "gain": "model.round2.r2m_common_image_eval.LOCKED_GAIN",
    "weights": "model.round2.r2j_driver._weights",
    "kernel": "model.round2.r2l_kernel.matern52",
    "copy_pairs": "model.hic_forward.diploid_copy_pairs",
}


def frozen_record() -> dict:
    return {
        "config_id": "r2n_frozen_20261018",
        "objective": "MAP_WORKING_OBJECTIVE",
        "not_a_posterior": True,
        "repair_role": "numerical_warm_start_only",
        "fractions": FRACTIONS,
        "weight_rule": "At the warm start, multiply each term so its gradient norm equals fraction times the FISH gradient norm. The multipliers are then frozen.",
        "trust_um": TRUST_UM,
        "max_accepts_per_phase": MAX_ACCEPTS,
        "max_proposals_per_phase": MAX_PROPOSALS,
        "fish_nll_increase_max": FISH_NLL_INCREASE_MAX,
        "global_chromosome_cap_um": None,
        "bending_ratio_gate": None,
        "dapi_forward": "AA 0.108335/0.108335/0.30 then PSF 0.15/0.15/0.40; no K_occ",
        "contact_sigma_um": CONTACT_SIGMA_UM,
        "contact_sigma_status": CONTACT_SIGMA_STATUS,
        "count_audit": COUNT_AUDIT,
        "adapters": ADAPTERS,
        "seed": SEED,
        "development_nll_used_for_choices": False,
    }
