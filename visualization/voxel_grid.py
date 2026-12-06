"""Build a PyVista image grid from a NumPy volume stored as (Z, Y, X).

VTK stores X as the fastest axis. The input array is not flipped and is not
resampled. Spacing here is the IDR display calibration: 0.108335 µm in X
and Y, 0.4 µm in Z. The PGP1 sphere viewer does not use this Z value.
Its working Z step is the paper acquisition spacing, 0.3 µm, in
visualization/pgp1_calibration.py.
"""

from __future__ import annotations

import numpy as np
import pyvista as pv

SPACING_XY_UM = 0.108335
SPACING_Z_UM = 0.4
SPACING = (SPACING_XY_UM, SPACING_XY_UM, SPACING_Z_UM)


def numpy_zyx_to_image_data(array_zyx, name="intensity"):
    """Return point-sampled ImageData for one intensity volume.

    array_zyx[z, y, x] becomes the point at VTK (x, y, z). That point sits
    at physical coordinate (x * dx, y * dy, z * dz). Origin is the first
    sample. Values are copied in Fortran order, which is VTK's x-fastest
    layout. The source array is not flipped, resampled, or modified.
    """
    array_zyx = np.asarray(array_zyx)
    if array_zyx.ndim != 3:
        raise ValueError(f"expected a 3D array, got shape {array_zyx.shape}")
    nz, ny, nx = array_zyx.shape
    if min(nz, ny, nx) < 2:
        raise ValueError(f"volume rendering needs at least 2 samples per axis, got {array_zyx.shape}")
    volume_xyz = np.transpose(array_zyx, (2, 1, 0))
    grid = pv.ImageData()
    grid.dimensions = (nx, ny, nz)
    grid.spacing = SPACING
    grid.origin = (0.0, 0.0, 0.0)
    grid.point_data[name] = np.ascontiguousarray(volume_xyz).ravel(order="F")
    grid.field_data["shape_zyx"] = np.array([nz, ny, nx], dtype=np.int32)
    return grid


def point_index_of_max(grid, name="intensity"):
    """Return (x, y, z) point index of the maximum scalar."""
    values = np.asarray(grid.point_data[name])
    flat = int(np.argmax(values))
    nx, ny, _nz = grid.dimensions
    x = flat % nx
    y = (flat // nx) % ny
    z = flat // (nx * ny)
    return x, y, z


def assert_axis_mapping():
    """A single bright voxel must keep its (x, y, z) index through VTK."""
    nz, ny, nx = 7, 5, 9
    x0, y0, z0 = nx - 2, 1, nz - 3
    array = np.zeros((nz, ny, nx), dtype=np.uint16)
    array[z0, y0, x0] = 1000
    grid = numpy_zyx_to_image_data(array)
    found = point_index_of_max(grid)
    if found != (x0, y0, z0):
        raise AssertionError(f"axis mapping failed: expected {(x0, y0, z0)}, got {found}")
    bounds = grid.bounds
    expected = ((nx - 1) * SPACING_XY_UM, (ny - 1) * SPACING_XY_UM, (nz - 1) * SPACING_Z_UM)
    actual = (bounds.x_max, bounds.y_max, bounds.z_max)
    if not np.allclose(actual, expected, rtol=0, atol=1e-4):
        raise AssertionError(f"spacing bounds {actual} != {expected}")
    # Z is coarser than X: the same index count must not produce equal lengths.
    if nz == nx and np.isclose(actual[0], actual[2]):
        raise AssertionError("Z spacing collapsed to isotropic")
    return grid
