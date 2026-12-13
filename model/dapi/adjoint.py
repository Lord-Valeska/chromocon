import numpy as np
from scipy.interpolate import BSpline
from . import geometry as d2a
def geometry_matrix(transform: dict) -> np.ndarray:
    """Rows are raw (z, row, col); columns are physical (x, y, z)."""
    theta = np.deg2rad(float(transform["rot_deg"]))
    cosine, sine = float(np.cos(theta)), float(np.sin(theta))
    scale = float(transform["sv1"])
    matrix = np.zeros((3, 3), dtype=np.float64)
    matrix[0, 2] = float(transform["az"]) / d2a.DZ
    matrix[1, 0] = scale * cosine / d2a.DX
    matrix[1, 1] = -scale * sine / d2a.DY
    matrix[2, 0] = scale * sine / d2a.DX
    matrix[2, 1] = scale * cosine / d2a.DY
    return matrix

def resample_adjoint(residual, valid, origin, shape, queries):
    """Scatter valid processed residuals through the D2A trilinear weights. Invalid residuals are ignored."""
    residual = np.asarray(residual, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    queries = np.asarray(queries, dtype=np.float64)
    z, r, c = queries[:, 0], queries[:, 1], queries[:, 2]
    z0, r0, c0 = np.floor(z), np.floor(r), np.floor(c)
    z1, r1, c1 = np.ceil(z), np.ceil(r), np.ceil(c)
    wz = np.where(z1 > z0, z - z0, 0.0)
    wr = np.where(r1 > r0, r - r0, 0.0)
    wc = np.where(c1 > c0, c - c0, 0.0)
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
    grid = np.zeros(shape, dtype=np.float64)
    k0, i0, j0 = origin
    chosen = np.flatnonzero(valid)
    if chosen.size == 0:
        return grid
    for zk, rk, ck, weight in corners:
        ww = weight[chosen]
        take = ww > 0.0
        if not np.any(take):
            continue
        sel = chosen[take]
        local_k = (zk[sel] - k0).astype(np.intp)
        local_i = (rk[sel] - i0).astype(np.intp)
        local_j = (ck[sel] - j0).astype(np.intp)
        np.add.at(grid, (local_k, local_i, local_j), residual[sel] * ww[take])
    return grid

def design(knots, genomes):
    return BSpline.design_matrix(np.asarray(genomes, dtype=np.float64), np.asarray(knots, dtype=np.float64), 3, extrapolate=False).tocsr()

def raw_nodes_from_coeff(basis, coeff, transform, s: float):
    xyz = np.asarray(basis @ np.asarray(coeff, dtype=np.float64), dtype=np.float64)
    pz, pr, pc = d2a.processed_index(xyz[:, 0], xyz[:, 1], xyz[:, 2], s)
    return d2a.raw_from_processed(pz, pr, pc, transform)

def apply_A(matrix, vectors):
    return (matrix @ np.asarray(vectors, dtype=np.float64).T).T

def apply_AT(matrix, raw_vectors):
    return (matrix.T @ np.asarray(raw_vectors, dtype=np.float64).T).T
