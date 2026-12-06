"""Signed distance to a DAPI nuclear mask, in micrometers.

The mask array is `(z, y, x)`. Voxel centers are at
`(x+0.5)*xy`, `(y+0.5)*xy`, `(z+0.5)*z`. Distance transforms use those
physical spacings, so one X pixel and one Z plane are not the same
distance. Negative values are inside the mask. The field is queried;
coordinates are not projected back into the mask.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage


class NuclearSDF:
    def __init__(self, sdf_zyx: torch.Tensor, spacing_xyz_um: tuple[float, float, float]):
        if sdf_zyx.ndim != 3:
            raise ValueError("SDF must be (z, y, x)")
        self.sdf = sdf_zyx
        self.spacing_xyz_um = (float(spacing_xyz_um[0]), float(spacing_xyz_um[1]), float(spacing_xyz_um[2]))

    @property
    def shape_zyx(self):
        return tuple(int(v) for v in self.sdf.shape)

    def sample(self, xyz_um: torch.Tensor) -> torch.Tensor:
        """Trilinear SDF at physical points `(..., 3)` in x, y, z order."""
        points = torch.as_tensor(xyz_um, dtype=self.sdf.dtype, device=self.sdf.device)
        if points.shape[-1] != 3:
            raise ValueError("xyz_um must end with 3 coordinates")
        x, y, z = points.unbind(dim=-1)
        sx, sy, sz = self.spacing_xyz_um
        nz, ny, nx = self.sdf.shape
        ix = x / sx - 0.5
        iy = y / sy - 0.5
        iz = z / sz - 0.5
        ix_c = ix.clamp(0, nx - 1)
        iy_c = iy.clamp(0, ny - 1)
        iz_c = iz.clamp(0, nz - 1)
        value = _trilinear(self.sdf, iz_c, iy_c, ix_c)
        x_c = (ix_c + 0.5) * sx
        y_c = (iy_c + 0.5) * sy
        z_c = (iz_c + 0.5) * sz
        # Inside the voxel-center lattice this increment is zero. A plain
        # square root would put a non-finite derivative on that set.
        extra = _zero_safe_length((x - x_c) ** 2 + (y - y_c) ** 2 + (z - z_c) ** 2)
        return value + extra


def signed_distance_from_mask(mask_zyx, spacing_xyz_um, dtype=torch.float64, device="cpu") -> NuclearSDF:
    """Build an SDF. `spacing_xyz_um` is `(x, y, z)`."""
    mask = np.asarray(mask_zyx) > 0
    if mask.ndim != 3:
        raise ValueError("mask must be (z, y, x)")
    sx, sy, sz = (float(v) for v in spacing_xyz_um)
    # scipy axis order is z, y, x.
    inside = ndimage.distance_transform_edt(mask, sampling=(sz, sy, sx))
    outside = ndimage.distance_transform_edt(~mask, sampling=(sz, sy, sx))
    sdf = outside - inside
    tensor = torch.tensor(sdf, dtype=dtype, device=device)
    return NuclearSDF(tensor, (sx, sy, sz))


def _trilinear(grid: torch.Tensor, z: torch.Tensor, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    nz, ny, nx = grid.shape
    x0 = torch.floor(x).long()
    y0 = torch.floor(y).long()
    z0 = torch.floor(z).long()
    x0 = x0.clamp(0, nx - 1)
    y0 = y0.clamp(0, ny - 1)
    z0 = z0.clamp(0, nz - 1)
    x1 = (x0 + 1).clamp(max=nx - 1)
    y1 = (y0 + 1).clamp(max=ny - 1)
    z1 = (z0 + 1).clamp(max=nz - 1)
    wx = torch.where(x1 > x0, x - x0.to(x.dtype), torch.zeros_like(x))
    wy = torch.where(y1 > y0, y - y0.to(y.dtype), torch.zeros_like(y))
    wz = torch.where(z1 > z0, z - z0.to(z.dtype), torch.zeros_like(z))

    def at(zz, yy, xx):
        return grid[zz, yy, xx]

    c000 = at(z0, y0, x0)
    c001 = at(z0, y0, x1)
    c010 = at(z0, y1, x0)
    c011 = at(z0, y1, x1)
    c100 = at(z1, y0, x0)
    c101 = at(z1, y0, x1)
    c110 = at(z1, y1, x0)
    c111 = at(z1, y1, x1)
    c00 = c000 * (1 - wx) + c001 * wx
    c01 = c010 * (1 - wx) + c011 * wx
    c10 = c100 * (1 - wx) + c101 * wx
    c11 = c110 * (1 - wx) + c111 * wx
    c0 = c00 * (1 - wy) + c01 * wy
    c1 = c10 * (1 - wy) + c11 * wy
    return c0 * (1 - wz) + c1 * wz


def _zero_safe_length(squared: torch.Tensor) -> torch.Tensor:
    """Euclidean length whose derivative is 0 at the origin."""
    return _ZeroSafeLength.apply(squared)


class _ZeroSafeLength(torch.autograd.Function):
    @staticmethod
    def forward(ctx, squared):
        ctx.save_for_backward(squared)
        return torch.sqrt(squared)

    @staticmethod
    def backward(ctx, grad_output):
        (squared,) = ctx.saved_tensors
        scale = torch.zeros_like(squared)
        mask = squared > 0
        scale[mask] = 0.5 / torch.sqrt(squared[mask])
        return grad_output * scale
