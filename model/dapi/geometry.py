from __future__ import annotations
import hashlib, math
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
from .config import DX,DY,DZ,RAW_K_MAX,RAW_XY_MAX,COPY_NAMES
PROTECTED=("heldout_xyz","heldout_rows","fit_xyz","igs_discrete","anchors_all","benchmark_splits")
OPENED=[]
class D2AError(RuntimeError):
    pass

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def open_logged(path: Path) -> Path:
    path = Path(path).resolve()
    text = str(path)
    if any(token in text for token in PROTECTED):
        raise D2AError("PROTECTED_PATH " + text)
    OPENED.append(text)
    if not path.is_file():
        raise D2AError("MISSING " + text)
    return path

def processed_index(x, y, z, s: float):
    """p = (s + z/dz - 1, x/dx - 1, y/dy - 1), ordered z, row, col."""
    return (s + np.asarray(z, dtype=np.float64) / DZ - 1.0,
            np.asarray(x, dtype=np.float64) / DX - 1.0,
            np.asarray(y, dtype=np.float64) / DY - 1.0)

def require_transform(transform: dict) -> dict:
    need = ("sv1", "rot_deg", "ty", "tx", "az", "cz")
    if any(key not in transform for key in need):
        raise D2AError("MALFORMED_METADATA")
    out = {key: float(transform[key]) for key in need}
    if not all(math.isfinite(value) for value in out.values()) or out["sv1"] == 0 or out["az"] == 0:
        raise D2AError("MALFORMED_METADATA")
    return out

def raw_from_processed(pz, pr, pc, transform: dict):
    t = require_transform(transform)
    theta = math.radians(t["rot_deg"])
    cosine, sine = math.cos(theta), math.sin(theta)
    scale = t["sv1"]
    pz = np.asarray(pz, dtype=np.float64)
    pr = np.asarray(pr, dtype=np.float64)
    pc = np.asarray(pc, dtype=np.float64)
    mz = t["az"] * pz + t["cz"]
    mr = scale * (cosine * pr - sine * pc) + t["ty"]
    mc = scale * (sine * pr + cosine * pc) + t["tx"]
    return mz, mr, mc

def nodes_from_plan(plan, order: int) -> tuple[np.ndarray, np.ndarray]:
    if order not in (4, 8, 16, 32):
        raise D2AError("INVALID_QUADRATURE_ORDER")
    abscissa, weights = leggauss(order)
    genomes = []
    masses = []
    for left, right, count in plan:
        width = (right - left) / count
        edges = left + np.arange(count, dtype=np.float64) * width
        half = 0.5 * width
        mid = edges + half
        genomes.append((mid[:, None] + half * abscissa).ravel())
        masses.append(np.broadcast_to(half * weights, (count, order)).ravel() / 1e6)
    g = np.concatenate(genomes).astype(np.float64, copy=False)
    w = np.concatenate(masses).astype(np.float64, copy=False)
    if np.any(w <= 0) or not np.isfinite(w).all():
        raise D2AError("NONPOSITIVE_WEIGHTS")
    return g, w

def subgrid_from_targets(mz, mr, mc) -> tuple[int, int, int, int, int, int]:
    k0 = max(0, int(math.floor(float(np.min(mz)))))
    k1 = min(RAW_K_MAX, int(math.ceil(float(np.max(mz)))))
    i0 = max(0, int(math.floor(float(np.min(mr)))))
    i1 = min(RAW_XY_MAX, int(math.ceil(float(np.max(mr)))))
    j0 = max(0, int(math.floor(float(np.min(mc)))))
    j1 = min(RAW_XY_MAX, int(math.ceil(float(np.max(mc)))))
    if k0 > k1 or i0 > i1 or j0 > j1:
        raise D2AError("EMPTY_SUBGRID")
    return k0, i0, j0, k1 - k0 + 1, i1 - i0 + 1, j1 - j0 + 1

def trilinear(grid: np.ndarray, origin, queries: np.ndarray):
    """Sample absolute raw coordinates. Outside valid raw indices are invalid, never clipped."""
    queries = np.asarray(queries, dtype=np.float64)
    z, r, c = queries[:, 0], queries[:, 1], queries[:, 2]
    valid = (z >= 0.0) & (z <= RAW_K_MAX) & (r >= 0.0) & (r <= RAW_XY_MAX) & (c >= 0.0) & (c <= RAW_XY_MAX)
    z0, r0, c0 = np.floor(z), np.floor(r), np.floor(c)
    z1, r1, c1 = np.ceil(z), np.ceil(r), np.ceil(c)
    wz = np.where(z1 > z0, z - z0, 0.0)
    wr = np.where(r1 > r0, r - r0, 0.0)
    wc = np.where(c1 > c0, c - c0, 0.0)
    k0, i0, j0 = origin
    nk, ni, nj = grid.shape
    value = np.zeros(z.shape, dtype=np.float64)
    corners = (
        (z0, r0, c0, (1.0 - wz) * (1.0 - wr) * (1.0 - wc)),
        (z0, r0, c1, (1.0 - wz) * (1.0 - wr) * wc),
        (z0, r1, c0, (1.0 - wz) * wr * (1.0 - wc)),
        (z0, r1, c1, (1.0 - wz) * wr * wc),
        (z1, r0, c0, wz * (1.0 - wr) * (1.0 - wc)),
        (z1, r0, c1, wz * (1.0 - wr) * wc),
        (z1, r1, c0, wz * wr * (1.0 - wc)),
        (z1, r1, c1, wz * wr * wc),
    )
    for zk, rk, ck, weight in corners:
        required = weight > 0
        in_raw = (zk >= 0) & (zk <= RAW_K_MAX) & (rk >= 0) & (rk <= RAW_XY_MAX) & (ck >= 0) & (ck <= RAW_XY_MAX)
        local_k, local_i, local_j = zk - k0, rk - i0, ck - j0
        stored = in_raw & (local_k >= 0) & (local_k < nk) & (local_i >= 0) & (local_i < ni) & (local_j >= 0) & (local_j < nj)
        valid &= ~required | stored
        take = required & stored
        if np.any(take):
            value[take] += weight[take] * grid[local_k[take].astype(np.intp), local_i[take].astype(np.intp), local_j[take].astype(np.intp)]
    value[~valid] = 0.0
    return value, valid

def check_vlocal(coeff: np.ndarray, arrays, prefix: str) -> float:
    present = [name for name in ("base_knots", "P", "U", "C") if prefix + name in arrays]
    if not present:
        return 0.0
    if len(present) != 4:
        raise D2AError("PARTIAL_VLOCAL")
    base, P, U, C = (np.asarray(arrays[prefix + name], dtype=np.float64) for name in ("base_knots", "P", "U", "C"))
    if P.shape[0] != U.shape[0] or P.shape[0] != len(coeff) or C.shape != (P.shape[1], len(coeff)) or len(base) != P.shape[1] + 4:
        raise D2AError("INVALID_VLOCAL")
    coarse = C @ coeff
    solved, *_ = np.linalg.lstsq(U, coeff - P @ coarse, rcond=None)
    error = float(np.max(np.abs(P @ coarse + U @ solved - coeff)))
    if error > 1e-8:
        raise D2AError("VLOCAL_ROUNDTRIP")
    return error

def load_curves(path: Path, expected_sha: str) -> list[dict]:
    path = open_logged(path)
    if sha256(path) != expected_sha:
        raise D2AError("CHANGED_HASH")
    with np.load(path, allow_pickle=False) as arrays:
        files = set(arrays.files)
        copies = []
        for name in COPY_NAMES:
            knot_key, coeff_key = name + "__knots", name + "__coeff"
            if knot_key not in files or coeff_key not in files:
                raise D2AError("MISSING_COPY " + name)
            knots = np.asarray(arrays[knot_key], dtype=np.float64)
            coeff = np.asarray(arrays[coeff_key], dtype=np.float64)
            if knots.ndim != 1 or coeff.shape != (len(knots) - 4, 3) or not np.isfinite(knots).all() or not np.isfinite(coeff).all():
                raise D2AError("AXIS_OR_KNOTS " + name)
            if np.any(np.diff(knots) < 0):
                raise D2AError("UNSORTED_KNOTS " + name)
            error = check_vlocal(coeff, arrays, name + "__")
            copies.append({
                "name": name,
                "knots": knots.copy(),
                "coeff": coeff.copy(),
                "domain_bp": float(knots[-4] - knots[3]),
                "vlocal_roundtrip": error,
                "has_vlocal": name + "__P" in files,
            })
    if len(copies) != 46:
        raise D2AError("MISSING_COPY")
    return copies
