"""Frozen CCMP-v4-N parameters. Rounded table values are not used."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/data/projects/VirtualGenome/chromocon")
PARAMS_PATH = ROOT / "research/polymer/v4/code/ccmp_params_v4_candidate.json"
PARAMS_SHA256 = "54323d278441e5449d3c2697163eb7700be2878dcd87b7f29093cf6ba881c0f8"

FIT_PATH = ROOT / "reports/task1/r5i_new_homolog_filter_step0/data/fit_xyz.parquet"
FIT_SHA256 = "6c2cae6872325f70a73c3c817e7807ed51901f36777e3da798afaee890a18259"
LABEL_PATH = ROOT / "data/PGP1_Fibroblast/idr0101/official_clean_qc_homolog_labels.parquet"
LABEL_SHA256 = "bc5b3e4c0f736f998de75230464cf2ffec17331af08cc6c174e4fa289a87608f"
MANIFEST_PATH = ROOT / "data/PGP1_Fibroblast/idr0101/official_paired_manifest_28cells.csv"
MANIFEST_SHA256 = "732117bcdeef44059155684c8585ca61799015fc5c32496481b9e423b79cd6bc"
CERT_DIR = ROOT / "research/polymer/fixed_space_certificate/evidence/states"
BASE_SEED = 20261127
JITTER_KY = 1e-10
JITTER_PRIOR = 1e-12


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_v4n_params() -> dict:
    digest = file_sha256(PARAMS_PATH)
    if digest != PARAMS_SHA256:
        raise RuntimeError(f"v4 parameter hash {digest} != {PARAMS_SHA256}")
    raw = json.loads(PARAMS_PATH.read_text())
    model = raw["model"]
    return {
        "sha256": digest,
        "S": tuple(float(v) for v in model["S"]),
        "M": tuple(float(v) for v in model["M"]),
        "T": tuple(float(v) for v in model["T"]),
        "kappa_S": float(model["warp"]["kappa_S"]),
        "kappa_M": float(model["warp"]["kappa_M"]),
        "eta0": float(model["warp"]["eta0"]),
        "wM_U": float(model["wM"]["U"]),
        "sigma_e": float(model["eta"]["sigma_e"]),
        "phi": float(model["eta"]["phi"]),
        "sigma_a": float(model["eta"]["sigma_a"]),
        "translation_tau0_sq_not_used": float(model["translation_tau0_sq_um2"]),
        "anisotropy_not_used": True,
        "variant": "CCMP-v4-N",
    }
