"""Exact discrete EDT extension of the frozen author-mask nuclear field.

Interior nodes are the padded-grid EDT. Exterior integer nodes are the
Euclidean distance to the nearest foreground voxel centre. Queries use the
untruncated eight-corner formula. This is not the old clamped extrapolation.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import nuclear_support as R6G
ROOT = Path(os.environ.get("CHROMOCON_ROOT", Path(__file__).resolve().parents[3]))

XY_STEP = float(R6G.XY_STEP)
Z_STEP = float(R6G.Z_STEP)
PAD = int(R6G.PAD)


class ExtendedField:
    def __init__(self, mask: np.ndarray):
        mask = np.asarray(mask)
        if mask.ndim != 3 or not np.isfinite(mask).all() or not np.isin(mask,[0,1]).all():
            raise ValueError("mask must be a finite (z, row, col) array")
        base = R6G.build_field(mask > 0)
        self.raw = base.raw
        self.M_N = np.asarray(base.processed, dtype=bool)
        self.z_origin = int(base.z_origin)
        self.xy_origin = int(base.xy_origin)
        self.spacing = (Z_STEP, XY_STEP, XY_STEP)
        self.grid = np.asarray(base.sdf, dtype=np.float64)
        self.shape = self.grid.shape
        padded = np.pad(self.M_N, PAD, constant_values=False)
        if padded.shape != self.grid.shape or not np.array_equal(padded, self._foreground_mask(base)):
            # The production sdf grid is the PAD border around M_N. Recompute the
            # foreground mask with the same statements as build_field.
            padded = np.pad(self.M_N, ((PAD, PAD), (PAD, PAD), (PAD, PAD)), constant_values=False)
        self.foreground = padded
        surface = self._surface(self.foreground)
        index = np.argwhere(surface)
        centers = np.column_stack([
            (self.z_origin + index[:, 0] + 1.0) * Z_STEP,
            (self.xy_origin + index[:, 1] + 1.0) * XY_STEP,
            (self.xy_origin + index[:, 2] + 1.0) * XY_STEP,
        ])
        self.centers_zyx = centers
        self.tree = cKDTree(centers) if len(centers) else None
        self.axial_L, self.lipschitz = self._lipschitz(self.grid)
        self.node_cache: dict[tuple[int, int, int], float] = {}

    @staticmethod
    def _foreground_mask(base) -> np.ndarray:
        return np.pad(np.asarray(base.processed, dtype=bool), PAD, constant_values=False)

    @staticmethod
    def _surface(mask: np.ndarray) -> np.ndarray:
        surface = mask.copy()
        interior = mask.copy()
        interior[1:-1, 1:-1, 1:-1] &= (
            mask[:-2, 1:-1, 1:-1] & mask[2:, 1:-1, 1:-1]
            & mask[1:-1, :-2, 1:-1] & mask[1:-1, 2:, 1:-1]
            & mask[1:-1, 1:-1, :-2] & mask[1:-1, 1:-1, 2:]
        )
        surface[1:-1, 1:-1, 1:-1] &= ~interior[1:-1, 1:-1, 1:-1]
        return surface

    @staticmethod
    def _lipschitz(grid: np.ndarray):
        slopes = []
        for axis, step in enumerate((Z_STEP, XY_STEP, XY_STEP)):
            delta = np.abs(np.diff(grid, axis=axis)) / step
            slopes.append(float(delta.max()) if delta.size else 0.0)
        bound = float(np.sqrt(sum(max(item, 1.0) ** 2 for item in slopes)))
        return slopes, bound

    def node_value(self, iz: int, iy: int, ix: int) -> float:
        key = (int(iz), int(iy), int(ix))
        cached = self.node_cache.get(key)
        if cached is not None:
            return cached
        nz, ny, nx = self.shape
        if 0 <= key[0] < nz and 0 <= key[1] < ny and 0 <= key[2] < nx:
            value = float(self.grid[key])
        else:
            if self.tree is None:
                raise ValueError("nuclear mask has no foreground")
            point = np.array([
                (self.z_origin + key[0] + 1.0) * Z_STEP,
                (self.xy_origin + key[1] + 1.0) * XY_STEP,
                (self.xy_origin + key[2] + 1.0) * XY_STEP,
            ])
            value = float(self.tree.query(point, eps=0.0)[0])
        self.node_cache[key] = value
        return value

    def value_grad(self, xyz: np.ndarray):
        xyz = np.asarray(xyz, dtype=np.float64)
        if xyz.ndim < 1 or xyz.shape[-1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("xyz must be finite and end with 3 coordinates")
        flat = xyz.reshape(-1, 3)
        z = flat[:, 2] / Z_STEP - 1.0 - self.z_origin
        row = flat[:, 0] / XY_STEP - 1.0 - self.xy_origin
        col = flat[:, 1] / XY_STEP - 1.0 - self.xy_origin
        z0 = np.floor(z).astype(np.int64)
        r0 = np.floor(row).astype(np.int64)
        c0 = np.floor(col).astype(np.int64)
        wz = z - z0
        wr = row - r0
        wc = col - c0
        corners = []
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    corners.append((z0 + dz, r0 + dy, c0 + dx))
        values = np.empty((flat.shape[0], 8), dtype=np.float64)
        nz, ny, nx = self.shape
        for index, (iz, iy, ix) in enumerate(corners):
            inside = (iz >= 0) & (iz < nz) & (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx)
            column = np.empty(flat.shape[0], dtype=np.float64)
            if np.any(inside):
                column[inside] = self.grid[iz[inside], iy[inside], ix[inside]]
            if np.any(~inside):
                missing = np.flatnonzero(~inside)
                for item in missing:
                    column[item] = self.node_value(int(iz[item]), int(iy[item]), int(ix[item]))
            values[:, index] = column
        c000, c001, c010, c011, c100, c101, c110, c111 = (values[:, i] for i in range(8))
        c00 = c000 * (1.0 - wc) + c001 * wc
        c01 = c010 * (1.0 - wc) + c011 * wc
        c10 = c100 * (1.0 - wc) + c101 * wc
        c11 = c110 * (1.0 - wc) + c111 * wc
        c0 = c00 * (1.0 - wr) + c01 * wr
        c1 = c10 * (1.0 - wr) + c11 * wr
        value = c0 * (1.0 - wz) + c1 * wz
        dv_dc = ((c001 - c000) * (1.0 - wr) + (c011 - c010) * wr) * (1.0 - wz) + ((c101 - c100) * (1.0 - wr) + (c111 - c110) * wr) * wz
        dv_dr = ((c010 - c000) * (1.0 - wc) + (c011 - c001) * wc) * (1.0 - wz) + ((c110 - c100) * (1.0 - wc) + (c111 - c101) * wc) * wz
        dv_dz = c1 - c0
        grad = np.column_stack([dv_dr / XY_STEP, dv_dc / XY_STEP, dv_dz / Z_STEP])
        return value.reshape(xyz.shape[:-1]), grad.reshape(xyz.shape)

    def value(self, xyz: np.ndarray) -> np.ndarray:
        value, _grad = self.value_grad(xyz)
        return value

    def reference_edt(self, extra: int = 8):
        big = np.pad(self.foreground, extra, constant_values=False)
        inside = __import__("scipy").ndimage.distance_transform_edt(big, sampling=self.spacing)
        outside = __import__("scipy").ndimage.distance_transform_edt(~big, sampling=self.spacing)
        return outside - inside, extra


def mask_for_cell(cell: str,root=None,require_locked=False) -> np.ndarray:
    import pandas as pd
    import tifffile
    root=Path(root or ROOT).resolve()
    manifest = root / "data/PGP1_Fibroblast/idr0101/official_paired_manifest_28cells.csv"
    table = pd.read_csv(manifest)
    fov, name = cell.split("/")
    rows=table[(table.fov == fov) & (table.cell == name)]
    if len(rows)!=1:raise RuntimeError('mask manifest row mismatch')
    path=(root/str(rows.iloc[0].mask_source)).resolve(strict=True)
    if not path.is_relative_to(root):raise RuntimeError('mask path outside repository')
    if require_locked:
        import json
        from .preflight import sha,asset_lock_path,safe_path
        cfg=json.loads(safe_path(root,'configs/ccmp_production.json').read_text())
        lock=json.loads(safe_path(root,asset_lock_path(cfg,cell)).read_text());rel=path.relative_to(root).as_posix()
        if lock.get(rel)!=sha(path):raise RuntimeError('actual mask path/hash is not locked')
    return tifffile.imread(path)


def field_hash(field: ExtendedField) -> str:
    payload = np.ascontiguousarray(field.M_N).tobytes() + np.asarray(field.grid.shape).tobytes()
    return hashlib.sha256(payload).hexdigest()
