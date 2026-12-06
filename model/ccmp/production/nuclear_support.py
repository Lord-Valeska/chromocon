"""Author-mask nuclear support. Only frozen mask preprocessing and signed EDT grid."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

XY_STEP = 221.87 / 2048.0
Z_STEP = 0.3
PAD = 2


def round_half_up_index(value: np.ndarray, step: float) -> np.ndarray:
    scaled = np.asarray(value, dtype=np.float64) / float(step)
    return np.floor(scaled + 0.5).astype(np.int64) - 1


def _fill(raw: np.ndarray) -> np.ndarray:
    filled = np.empty(raw.shape, dtype=bool)
    for layer in range(raw.shape[0]):
        filled[layer] = ndimage.binary_fill_holes(raw[layer])
    return filled


@dataclass
class NuclearField:
    raw: np.ndarray
    processed: np.ndarray
    sdf: np.ndarray
    z_origin: int
    xy_origin: int
    spacing: tuple[float, float, float]
    lipschitz: float

def build_field(mask: np.ndarray) -> NuclearField:
    raw = np.asarray(mask) > 0
    if raw.ndim != 3:
        raise ValueError("mask must be (z, row, col)")
    filled = _fill(raw)
    occupied = np.flatnonzero(filled.reshape(filled.shape[0], -1).any(axis=1))
    if occupied.size == 0:
        raise RuntimeError("author mask is empty")
    k0 = int(occupied[0])
    k1 = int(occupied[-1])
    core = np.zeros((k1 - k0 + 3, raw.shape[1], raw.shape[2]), dtype=bool)
    core[0] = filled[k0]
    core[1:-1] = filled[k0:k1 + 1]
    core[-1] = filled[k1]
    padded = np.pad(core, ((PAD, PAD), (PAD, PAD), (PAD, PAD)), constant_values=False)
    inside = ndimage.distance_transform_edt(padded, sampling=(Z_STEP, XY_STEP, XY_STEP))
    outside = ndimage.distance_transform_edt(~padded, sampling=(Z_STEP, XY_STEP, XY_STEP))
    sdf = outside - inside
    slopes = []
    for axis, step in enumerate((Z_STEP, XY_STEP, XY_STEP)):
        delta = np.abs(np.diff(sdf, axis=axis)) / step
        slopes.append(float(delta.max()) if delta.size else 0.0)
    lipschitz = float(np.sqrt(sum(item * item for item in slopes)))
    return NuclearField(
        raw=raw,
        processed=core,
        sdf=sdf,
        z_origin=(k0 - 1) - PAD,
        xy_origin=-PAD,
        spacing=(Z_STEP, XY_STEP, XY_STEP),
        lipschitz=lipschitz,
    )


def mask_sha(mask: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()


