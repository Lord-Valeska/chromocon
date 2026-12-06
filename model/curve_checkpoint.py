"""Lossless checkpoints for all 46 continuous curves.

A polyline used for a figure is not a checkpoint. Reloading restores the
knot vector and the active control points, so γ(s) and its derivatives
match and remain differentiable.
"""

from __future__ import annotations

from pathlib import Path

import torch

from model.config import GeometryConfig, PhysicsConfig
from model.diploid import ChromosomeCurve, DiploidCurves

SCHEMA = "chromocon.diploid_curves.v1"


def _config_dict(config) -> dict | None:
    fields = getattr(config, "__dataclass_fields__", None)
    if config is None:
        return None
    if fields is None:
        raise TypeError("checkpoint configs must be dataclasses")
    return {name: getattr(config, name) for name in fields}


def save_diploid_curves(
    path: str | Path,
    diploid: DiploidCurves,
    provenance: dict | None = None,
    physics: PhysicsConfig | None = None,
    observation=None,
    seed: int | None = None,
) -> None:
    """Save the active spline of every curve.

    Knots and control coordinates are stored at full precision. A sampled
    polyline is not a valid substitute. `physics` and `observation` are the
    settings a later optimization or forward evaluation would reread; they
    are not inferred from the control points.
    """
    curves = {}
    for (chromosome, copy_id), curve in diploid.curves.items():
        curves[f"{chromosome}:{int(copy_id)}"] = {
            "assembly": "hg38",
            "chromosome": curve.chromosome,
            "copy_id": int(copy_id),
            "length_bp": int(curve.length_bp),
            "degree": int(curve.degree),
            "s_min": float(curve.s_min),
            "s_max": float(curve.s_max),
            "knots": curve.knots.detach().cpu().contiguous().clone(),
            "controls": curve.controls.detach().cpu().contiguous().clone(),
        }
    payload = {
        "schema": SCHEMA,
        "assembly": "hg38",
        "n_curves": len(curves),
        "coordinate_convention": diploid.geometry.coordinate_convention,
        "knot_spacing_bp": int(diploid.geometry.knot_spacing_bp),
        "degree": int(diploid.geometry.degree),
        "physics": _config_dict(physics),
        "observation": _config_dict(observation),
        "seed": None if seed is None else int(seed),
        "curves": curves,
        "provenance": provenance or {},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_diploid_curves(path: str | Path) -> tuple[DiploidCurves, dict]:
    payload = torch.load(path, weights_only=False)
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"unsupported curve checkpoint schema: {payload.get('schema')}")
    if payload.get("assembly") not in (None, "hg38"):
        raise ValueError(f"checkpoint assembly must be hg38, got {payload.get('assembly')}")
    geometry = GeometryConfig(
        knot_spacing_bp=int(payload["knot_spacing_bp"]),
        degree=int(payload.get("degree", 3)),
    )
    curves = {}
    for record in payload["curves"].values():
        controls = record["controls"].to(dtype=torch.float64).clone().requires_grad_(True)
        knots = record["knots"].to(dtype=torch.float64).clone()
        curve = ChromosomeCurve(record["chromosome"], int(record["length_bp"]), knots, controls, int(record["degree"]))
        if abs(curve.s_min - float(record["s_min"])) > 1e-6 or abs(curve.s_max - float(record["s_max"])) > 1e-6:
            raise ValueError(f"{record['chromosome']} copy {record['copy_id']} domain does not match its knots")
        curves[(curve.chromosome, int(record["copy_id"]))] = curve
    if len(curves) != int(payload["n_curves"]):
        raise ValueError("checkpoint curve count does not match the payload")
    return DiploidCurves(curves, geometry), payload


def physics_from_checkpoint(payload: dict) -> PhysicsConfig | None:
    raw = payload.get("physics")
    if not raw:
        return None
    return PhysicsConfig(**raw)


def observation_from_checkpoint(payload: dict):
    raw = payload.get("observation")
    if not raw:
        return None
    from model.hic_forward import HiCObservationConfig

    return HiCObservationConfig(**raw)
