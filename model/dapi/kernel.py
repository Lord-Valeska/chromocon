"""Sandbox build of the frozen D2B stencil. Does not recompile research/dapi/d2b."""
from __future__ import annotations

import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import adjoint as d2b

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "smooth.cpp"
_TEMP = None
SANDBOX = None
BINARY = None
_LIB = None


class D3AError(RuntimeError):
    pass


def compile_sandbox() -> None:
    global _TEMP, SANDBOX, BINARY
    _TEMP = tempfile.TemporaryDirectory(prefix="chromocon_dapi_cpu_")
    SANDBOX = Path(_TEMP.name)
    BINARY = SANDBOX / "smooth.so"
    subprocess.check_call([
        "g++", "-O3", "-std=c++17", "-fPIC", "-shared", "-fno-fast-math",
        "-o", str(BINARY), str(SOURCE),
    ], cwd=SANDBOX)


def library():
    global _LIB
    if _LIB is None:
        if BINARY is None or not BINARY.exists():
            compile_sandbox()
        lib = ctypes.CDLL(str(BINARY))
        pointer = ctypes.POINTER(ctypes.c_double)
        common = [pointer, pointer, pointer, pointer, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                  ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.smooth_forward.argtypes = common + [pointer]
        lib.smooth_jvp.argtypes = [pointer] * 7 + [ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, pointer]
        lib.smooth_vjp.argtypes = common + [pointer, pointer, pointer, pointer]
        for name in ("smooth_forward", "smooth_jvp", "smooth_vjp"):
            getattr(lib, name).restype = None
        _LIB = lib
    return _LIB


def _pointer(array: np.ndarray):
    return np.ascontiguousarray(array, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def smooth_forward(mz, mr, mc, weight, sigma_xy, sigma_z, origin, shape, grid=None):
    mz = np.ascontiguousarray(mz, np.float64)
    mr = np.ascontiguousarray(mr, np.float64)
    mc = np.ascontiguousarray(mc, np.float64)
    weight = np.ascontiguousarray(weight, np.float64)
    k0, i0, j0 = origin
    nk, ni, nj = shape
    if grid is None:
        grid = np.zeros(shape, dtype=np.float64)
    else:
        grid = np.ascontiguousarray(grid, np.float64)
    if mz.size:
        library().smooth_forward(_pointer(mz), _pointer(mr), _pointer(mc), _pointer(weight), int(mz.size),
                                  float(sigma_xy), float(sigma_z), int(k0), int(i0), int(j0), int(nk), int(ni), int(nj), _pointer(grid))
    return grid


def smooth_jvp(mz, mr, mc, weight, dmz, dmr, dmc, sigma_xy, sigma_z, origin, shape, grid=None):
    arrays = [np.ascontiguousarray(item, np.float64) for item in (mz, mr, mc, weight, dmz, dmr, dmc)]
    k0, i0, j0 = origin
    nk, ni, nj = shape
    if grid is None:
        grid = np.zeros(shape, dtype=np.float64)
    if arrays[0].size:
        library().smooth_jvp(*[_pointer(item) for item in arrays], int(arrays[0].size), float(sigma_xy), float(sigma_z),
                             int(k0), int(i0), int(j0), int(nk), int(ni), int(nj), _pointer(grid))
    return grid


def smooth_vjp(mz, mr, mc, weight, sigma_xy, sigma_z, origin, shape, residual):
    mz = np.ascontiguousarray(mz, np.float64)
    mr = np.ascontiguousarray(mr, np.float64)
    mc = np.ascontiguousarray(mc, np.float64)
    weight = np.ascontiguousarray(weight, np.float64)
    residual = np.ascontiguousarray(residual, np.float64)
    out_z = np.zeros(mz.shape, np.float64)
    out_r = np.zeros(mz.shape, np.float64)
    out_c = np.zeros(mz.shape, np.float64)
    k0, i0, j0 = origin
    nk, ni, nj = shape
    if mz.size:
        library().smooth_vjp(_pointer(mz), _pointer(mr), _pointer(mc), _pointer(weight), int(mz.size),
                             float(sigma_xy), float(sigma_z), int(k0), int(i0), int(j0), int(nk), int(ni), int(nj),
                             _pointer(residual), _pointer(out_z), _pointer(out_r), _pointer(out_c))
    return out_z, out_r, out_c


def effective_sigma(transform: dict, sigma_xy_um: float, sigma_z_um: float, sigma_chr_um: float) -> tuple[float, float]:
    """Raw-index widths. s is the M2 similarity scale, not the slice offset."""
    if d2b.d2a.DX != d2b.d2a.DY:
        raise D3AError("DX_DY")
    scale = float(transform["sv1"])
    az = float(transform["az"])
    if not (scale > 0 and az > 0 and sigma_chr_um >= 0 and sigma_xy_um > 0 and sigma_z_um > 0):
        raise D3AError("SIGMA_OR_TRANSFORM")
    matrix = d2b.geometry_matrix(transform)
    gram = matrix @ matrix.T
    diagonal = np.diag(gram).copy()
    off = gram - np.diag(diagonal)
    limit = 1e-12 * float(np.max(diagonal))
    if float(np.max(np.abs(off))) > limit or abs(float(diagonal[1] - diagonal[2])) > limit:
        raise D3AError("ANISOTROPIC_WARP")
    xy = float(np.hypot(sigma_xy_um / d2b.d2a.DX, scale * sigma_chr_um / d2b.d2a.DX))
    zz = float(np.hypot(sigma_z_um / d2b.d2a.DZ, az * sigma_chr_um / d2b.d2a.DZ))
    return xy, zz

