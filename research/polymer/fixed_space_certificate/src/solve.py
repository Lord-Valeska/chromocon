"""Certified arc length in the fixed refined spline space.

Knots are replayed from the previous adaptive schedule. No new spline
knots are inserted. Chord partitions and Bézier checks are numerical
only. The production model, prior, QC and held-out coordinates are not used.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

ROOT = Path("/data/projects/VirtualGenome/chromocon")
sys.path[:0] = [str(ROOT), str(ROOT / "research/polymer/adaptive_refinement/src")]

from model.bspline import (  # noqa: E402
    control_count,
    eval_bspline,
    eval_derivative,
    insert_knots,
)
from model.coordinate_contract import Z_SHARED_ORIGIN  # noqa: E402
from model.genome import HG38_CHROMOSOME_LENGTHS  # noqa: E402
from model.hierarchical_spline import build_hierarchy, split_levels, apply_levels  # noqa: E402
from model.round3.r3p3_local_basis import pivoted_unit_complement  # noqa: E402
from refine import (  # noqa: E402
    anchor_arrays,
    affected_region,
    insert_local,
    load_fit,
    matrices,
    parent_spans,
    polyline_at,
    polyline_controls,
    unique_knots,
)

PREVIOUS = ROOT / "research/polymer/adaptive_refinement/evidence/refinement.json"
OUT = ROOT / "research/polymer/fixed_space_certificate/evidence"
WINDOWS = {
    "500kb": 250_000.0,
    "1Mb": 500_000.0,
    "2Mb": 1_000_000.0,
    "4Mb": 2_000_000.0,
    "8Mb": 4_000_000.0,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def icosahedron() -> np.ndarray:
    phi = (1.0 + 5.0 ** 0.5) / 2.0
    raw = []
    for i in (-1.0, 1.0):
        for j in (-1.0, 1.0):
            raw.extend([(0.0, i, j * phi), (i, j * phi, 0.0), (j * phi, 0.0, i)])
    pts = np.array(raw, dtype=np.float64)
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return pts


def replay(base: torch.Tensor, pairs: list[dict], n_insertions: int):
    region = affected_region(base, pairs)
    knots = base
    inserted = []
    for _ in range(n_insertions):
        knots, sites = insert_local(knots, region, pairs)
        if not sites:
            break
        inserted.extend(sites)
    return knots, inserted, region


def anchor_audit(frame, knots: torch.Tensor) -> dict:
    """Count anchors without dropping any. Domain exits and duplicates raise."""
    g, y = anchor_arrays(frame, knots)
    return {
        "n_input": int(len(frame)),
        "n_outside_domain": 0,
        "n_duplicate_positions": 0,
        "n_duplicate_xyz_conflict": 0,
        "n_kept": int(len(g)),
        "g": g,
        "y": y,
    }


def touching(knots: torch.Tensor, left: float, right: float) -> np.ndarray:
    chosen = []
    for index in range(control_count(knots)):
        a, b = float(knots[index]), float(knots[index + 4])
        if b >= left and a <= right:
            chosen.append(index)
    return np.array(chosen, dtype=int)


def partition_nodes(knots: torch.Tensor, left: float, right: float, panel_bp: float, extras: np.ndarray | None = None) -> np.ndarray:
    values = unique_knots(knots)
    values = values[(values >= left) & (values <= right)]
    grid = np.arange(left, right + panel_bp * 0.5, panel_bp)
    parts = [values, grid, np.array([left, right])]
    if extras is not None and len(extras):
        parts.append(extras[(extras >= left) & (extras <= right)])
    nodes = np.unique(np.concatenate(parts))
    return nodes[(nodes >= left - 1e-9) & (nodes <= right + 1e-9)]


def assemble(c_fixed: np.ndarray, free: np.ndarray, packed: np.ndarray) -> np.ndarray:
    coeff = c_fixed.copy()
    n_free = len(free)
    coeff[free, 0] = packed[0:n_free]
    coeff[free, 1] = packed[n_free:2 * n_free]
    coeff[free, 2] = packed[2 * n_free:3 * n_free]
    return coeff


def _lp_certificate(result, cost, a_ub, b_ub, a_eq, b_eq, bounds) -> dict:
    """HiGHS inequality marginals equal -λ (λ≥0). Stationarity is c - A^T λ - bound marginals = 0.

    Sparse products are raveled. A column-shaped sparse result would otherwise broadcast
    against c and report a residual of 1 on every optimal segment variable.
    """
    empty = {"optimal": False, "dual_min": None, "dual_objective": None, "stationarity_inf": None, "primal_inequality_inf": None}
    if result.x is None or result.ineqlin is None or result.eqlin is None or result.lower is None or result.upper is None:
        return empty
    lam = np.ravel(np.asarray(result.ineqlin.marginals, dtype=np.float64))
    nu = np.ravel(np.asarray(result.eqlin.marginals, dtype=np.float64))
    lower_marginal = np.ravel(np.asarray(result.lower.marginals, dtype=np.float64))
    upper_marginal = np.ravel(np.asarray(result.upper.marginals, dtype=np.float64))
    cost = np.ravel(np.asarray(cost, dtype=np.float64))
    if lam.size != a_ub.shape[0] or nu.size != a_eq.shape[0] or lower_marginal.size != cost.size or upper_marginal.size != cost.size:
        return empty
    stationarity = cost - np.ravel(a_ub.T @ lam) - np.ravel(a_eq.T @ nu) - lower_marginal - upper_marginal
    primal_ineq = np.ravel(a_ub @ result.x - b_ub)
    lower_bound = np.array([0.0 if item[0] is None else float(item[0]) for item in bounds], dtype=np.float64)
    upper_bound = np.array([0.0 if item[1] is None else float(item[1]) for item in bounds], dtype=np.float64)
    dual_objective = float(lam @ np.ravel(b_ub) + nu @ np.ravel(b_eq) + lower_marginal @ lower_bound + upper_marginal @ upper_bound)
    primal_objective = float(np.dot(cost, result.x))
    gap_tol = max(1e-4, 1e-8 * max(1.0, abs(primal_objective)))
    lam_max = float(np.max(lam)) if lam.size else -np.inf
    lower_min = float(np.min(lower_marginal)) if lower_marginal.size else 0.0
    upper_max = float(np.max(upper_marginal)) if upper_marginal.size else -np.inf
    ineq_max = float(np.max(primal_ineq)) if primal_ineq.size else 0.0
    optimal = bool(
        result.success
        and result.status == 0
        and lam_max <= 1e-5
        and lower_min >= -1e-5
        and upper_max <= 1e-5
        and float(np.linalg.norm(stationarity, ord=np.inf)) <= 1e-4
        and abs(primal_objective - dual_objective) <= gap_tol
        and ineq_max <= 1e-5
    )
    return {
        "optimal": optimal,
        "dual_min": float(np.min(lam)) if lam.size else None,
        "dual_objective": dual_objective,
        "stationarity_inf": float(np.linalg.norm(stationarity, ord=np.inf)),
        "primal_inequality_inf": ineq_max,
    }


def chord_lp(basis_a: np.ndarray, y: np.ndarray, delta: np.ndarray, free: np.ndarray, c_fixed: np.ndarray, dirs: np.ndarray, time_limit: float = 20.0):
    n_free = len(free)
    nseg = delta.shape[0]
    nvar = 3 * n_free + nseg
    fixed = np.setdiff1d(np.arange(c_fixed.shape[0]), free)
    rows, cols, data, bub = [], [], [], []
    row = 0
    for segment in range(nseg):
        rhs0 = delta[segment, fixed] @ c_fixed[fixed]
        for direction in dirs:
            for axis, component in enumerate(direction):
                nz = np.flatnonzero(np.abs(delta[segment, free]) > 1e-14)
                for index in nz:
                    rows.append(row)
                    cols.append(axis * n_free + int(index))
                    data.append(float(component * delta[segment, free[index]]))
            rows.append(row)
            cols.append(3 * n_free + segment)
            data.append(-1.0)
            bub.append(float(-np.dot(direction, rhs0)))
            row += 1
    a_ub = csc_matrix((data, (rows, cols)), shape=(row, nvar))
    eq_r, eq_c, eq_d, beq = [], [], [], []
    er = 0
    for axis in range(3):
        rhs = y[:, axis] - basis_a[:, fixed] @ c_fixed[fixed, axis]
        for anchor in range(basis_a.shape[0]):
            nz = np.flatnonzero(np.abs(basis_a[anchor, free]) > 1e-12)
            if len(nz) == 0:
                continue
            for index in nz:
                eq_r.append(er)
                eq_c.append(axis * n_free + int(index))
                eq_d.append(float(basis_a[anchor, free[index]]))
            beq.append(float(rhs[anchor]))
            er += 1
    cost = np.zeros(nvar)
    cost[3 * n_free:] = 1.0
    bounds = [(None, None)] * (3 * n_free) + [(0.0, None)] * nseg
    a_eq = csc_matrix((eq_d, (eq_r, eq_c)), shape=(er, nvar))
    b_ub = np.asarray(bub, dtype=np.float64)
    b_eq = np.asarray(beq, dtype=np.float64)
    result = linprog(
        cost,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
        options={"time_limit": float(time_limit)},
    )
    coeff = None if result.x is None else assemble(c_fixed, free, result.x[: 3 * n_free])
    certificate = _lp_certificate(result, cost, a_ub, b_ub, a_eq, b_eq, bounds)
    return {
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "lower_um": float(result.fun) if certificate["optimal"] else None,
        "lower_certified": certificate["optimal"],
        "primal_objective": None if result.x is None else float(np.dot(cost, result.x)),
        "coeff": coeff,
        "dual_min": certificate["dual_min"],
        "dual_objective": certificate["dual_objective"],
        "stationarity_inf": certificate["stationarity_inf"],
        "primal_inequality_inf": certificate["primal_inequality_inf"],
        "n_equality": int(er),
        "n_inequality": int(row),
    }


def cutting_plane(knots, g, y, c_fixed, free, left, right, panel_bp: float, time_limit: float = 20.0):
    nodes = partition_nodes(knots, left, right, panel_bp, g)
    basis_n, _ = matrices(knots, nodes)
    delta = basis_n[1:] - basis_n[:-1]
    basis_a, _ = matrices(knots, g)
    dirs = icosahedron()
    rounds = []
    solved = None
    best_feasible = None
    best_certified = None
    for _ in range(3):
        solved = chord_lp(basis_a, y, delta, free, c_fixed, dirs, time_limit=time_limit)
        if solved["coeff"] is None:
            break
        velocity = delta @ solved["coeff"]
        norm = np.linalg.norm(velocity, axis=1)
        support = np.max(velocity @ dirs.T, axis=1)
        gap = np.maximum(0.0, norm - support)
        rounds.append({
            "n_directions": int(len(dirs)),
            "poly_um": solved["primal_objective"],
            "lower_certified": solved["lower_certified"],
            "chord_gap_um": float(gap.sum()),
            "status": solved["status"],
            "stationarity_inf": solved["stationarity_inf"],
            "dual_objective": solved["dual_objective"],
        })
        best_feasible = solved
        if not solved["lower_certified"]:
            break
        best_certified = solved
        if float(gap.sum()) < 0.02:
            break
        order = np.argsort(-gap)
        added = []
        for index in order:
            if gap[index] < 1e-5 or norm[index] < 1e-10:
                continue
            added.append(velocity[index] / norm[index])
            if len(added) == 8:
                break
        if not added:
            break
        dirs = np.vstack([dirs, np.asarray(added)])
    held = best_certified if best_certified is not None else best_feasible
    coeff = None if held is None else held["coeff"]
    true_chord = None if coeff is None else float(np.linalg.norm(delta @ coeff, axis=1).sum())
    residual = None if coeff is None else float(np.max(np.abs(basis_a @ coeff - y)))
    certified = best_certified is not None
    # 1e-5 μm is the anchor equality tolerance. HiGHS can return an optimal
    # basis whose reconstructed anchors miss by about 1e-6 μm.
    if residual is None or residual > 1e-5:
        certified = False
    return {
        "success": bool(held["success"]) if held else False,
        "lower_certified": certified,
        "lower_um": held["lower_um"] if certified else None,
        "primal_objective": None if held is None else held["primal_objective"],
        "dual_objective": None if held is None else held["dual_objective"],
        "stationarity_inf": None if held is None else held["stationarity_inf"],
        "true_chord_um": true_chord,
        "fit_residual_um": residual,
        "dual_min": None if held is None else held["dual_min"],
        "rounds": rounds,
        "n_segments": int(delta.shape[0]),
        "n_free": int(len(free)),
        "coeff": coeff,
    }


def bezier_bounds(knots: torch.Tensor, coeff: np.ndarray, left: float, right: float, tol: float = 1e-4) -> dict:
    controls = torch.tensor(coeff, dtype=torch.float64)
    values = unique_knots(knots)
    cuts = [left]
    cuts.extend(float(v) for v in values if left < v < right)
    cuts.append(right)
    upper = 0.0
    lower = 0.0
    pieces = 0
    deepest = 0

    def piece(a: float, b: float, depth: int):
        nonlocal upper, lower, pieces, deepest
        deepest = max(deepest, depth)
        sample = torch.tensor([a, b], dtype=torch.float64)
        pos = eval_bspline(knots, controls, sample).detach().cpu().numpy()
        vel = eval_derivative(knots, controls, sample).detach().cpu().numpy()
        width = b - a
        p0, p3 = pos[0], pos[1]
        p1 = p0 + vel[0] * (width / 3.0)
        p2 = p3 - vel[1] * (width / 3.0)
        polygon = float(np.linalg.norm(p1 - p0) + np.linalg.norm(p2 - p1) + np.linalg.norm(p3 - p2))
        chord = float(np.linalg.norm(p3 - p0))
        if polygon - chord <= tol or depth >= 10:
            upper += polygon
            lower += chord
            pieces += 1
            return
        mid = 0.5 * (a + b)
        piece(a, mid, depth + 1)
        piece(mid, b, depth + 1)

    for a, b in zip(cuts[:-1], cuts[1:]):
        if b > a:
            piece(float(a), float(b), 0)
    return {"upper_um": upper, "curve_chord_um": lower, "pieces": pieces, "max_depth": deepest, "gap_um": upper - lower}


def window_box(mid: float, half: float, knots: torch.Tensor):
    return max(mid - half, float(knots[3])), min(mid + half, float(knots[-4]))


def summarize(knots, coeff, g, y, left, right) -> dict:
    bounds = bezier_bounds(knots, coeff, left, right)
    grid = np.linspace(left, right, 241)
    pos = eval_bspline(knots, torch.tensor(coeff, dtype=torch.float64), torch.tensor(grid, dtype=torch.float64)).detach().cpu().numpy()
    vel = eval_derivative(knots, torch.tensor(coeff, dtype=torch.float64), torch.tensor(grid, dtype=torch.float64)).detach().cpu().numpy()
    speed = np.linalg.norm(vel, axis=1) * 1e6
    poly = polyline_at(g, y, grid)
    delta = np.linalg.norm(pos - poly, axis=1)
    inside = (g >= left) & (g <= right)
    polyline = 0.0 if int(inside.sum()) < 2 else float(np.linalg.norm(np.diff(y[inside], axis=0), axis=1).sum())
    return {
        "upper_um": bounds["upper_um"],
        "curve_chord_um": bounds["curve_chord_um"],
        "certificate_gap_um": bounds["gap_um"],
        "polyline_um": polyline,
        "excess_upper_um": bounds["upper_um"] - polyline,
        "max_speed_um_per_mb": float(speed.max()) if len(speed) else None,
        "max_deviation_um": float(delta.max()) if len(delta) else None,
        "bezier_pieces": bounds["pieces"],
        "bezier_depth": bounds["max_depth"],
    }


def hierarchy_check(base: torch.Tensor, sites: list[float], g: np.ndarray, y: np.ndarray) -> dict:
    eye = torch.eye(control_count(base), dtype=torch.float64)
    new_knots, projection = insert_knots(base, eye, sites) if sites else (base, eye)
    pivoted = pivoted_unit_complement(projection)
    mapping = pivoted["mapping"]
    rng = np.random.default_rng(2)
    coarse = torch.tensor(rng.normal(size=(projection.shape[1], 3)), dtype=torch.float64)
    local = torch.tensor(rng.normal(size=(pivoted["complement"].shape[1], 3)), dtype=torch.float64)
    built = projection @ coarse + pivoted["complement"] @ local
    solved = torch.linalg.solve(mapping, built)
    n_coarse = projection.shape[1]
    recover = float(torch.max(torch.abs(solved[:n_coarse] - coarse)))
    recover_local = float(torch.max(torch.abs(solved[n_coarse:] - local))) if local.numel() else 0.0
    supports = []
    for index in pivoted["free_rows"]:
        supports.append((float(new_knots[index]), float(new_knots[index + 4])))
    if sites:
        region0, region1 = min(sites) - 2_000_000.0, max(sites) + 2_000_000.0
        local_hit = sum(1 for a, b in supports if b >= region0 and a <= region1)
    else:
        local_hit = 0
    basis, _ = matrices(new_knots, g[: min(4, len(g))])
    row_norm = np.linalg.norm(basis, axis=1)
    # Existing 2 Mb / 1 Mb / 500 kb levels stay invertible on their own knots.
    return {
        "n_old": int(projection.shape[1]),
        "n_new": int(projection.shape[0]),
        "n_local": int(pivoted["complement"].shape[1]),
        "condition": pivoted["condition_number"],
        "logabsdet": pivoted["logabsdet"],
        "rank": pivoted["rank"],
        "square": bool(mapping.shape[0] == mapping.shape[1] == pivoted["rank"]),
        "recover_coarse_max": recover,
        "recover_local_max": recover_local,
        "local_rows_near_insertions": int(local_hit),
        "local_rows": int(len(pivoted["free_rows"])),
        "anchor_row_min_norm": float(row_norm.min()) if len(row_norm) else None,
        "complement_is_unit_columns": bool(torch.allclose(
            pivoted["complement"].T @ pivoted["complement"],
            torch.eye(pivoted["complement"].shape[1], dtype=torch.float64),
            atol=1e-12,
        )),
        "projection": projection.detach().cpu().numpy(),
        "complement": pivoted["complement"].detach().cpu().numpy(),
    }


def save_state(item, knots, coeff, base, sites, hierarchy) -> tuple[str, str]:
    directory = OUT / "states"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{item['cell'].replace('/', '_')}_{item['chrom']}_c{int(item['copy'])}.npz"
    payload = {
        "knots": knots.detach().cpu().numpy(),
        "base_knots": base.detach().cpu().numpy(),
        "sites": np.asarray(sites, dtype=np.float64),
    }
    if coeff is not None:
        payload["coefficients"] = np.asarray(coeff, dtype=np.float64)
    if hierarchy.get("projection") is not None:
        payload["P"] = hierarchy["projection"]
        payload["U"] = hierarchy["complement"]
    np.savez_compressed(path, **payload)
    return str(path.relative_to(ROOT)), sha256_file(path)


def _sample_nuclear(field, xyz: np.ndarray) -> np.ndarray:
    """Contract centers are (index + 1) * step. Exterior distance is not a clamped extrapolation."""
    import sys
    sys.path.insert(0, str(ROOT / "reports/round6/r6g_a_contract_hierarchical_solver_pilot/src"))
    import nuclear_support as ns
    flat = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    z_index = flat[:, 2] / ns.Z_STEP - 1.0 - float(field.z_origin)
    row = flat[:, 0] / ns.XY_STEP - 1.0 - float(field.xy_origin)
    col = flat[:, 1] / ns.XY_STEP - 1.0 - float(field.xy_origin)
    nz, nr, nc = field.sdf.shape
    inside = (z_index >= 0.0) & (z_index <= nz - 1.0) & (row >= 0.0) & (row <= nr - 1.0) & (col >= 0.0) & (col <= nc - 1.0)
    value = np.empty(len(flat), dtype=np.float64)
    if np.any(inside):
        value[inside], _grad = ns._trilinear_value_grad(field.sdf, z_index[inside], row[inside], col[inside])
    if np.any(~inside):
        zc = np.clip(z_index[~inside], 0.0, nz - 1.0)
        rc = np.clip(row[~inside], 0.0, nr - 1.0)
        cc = np.clip(col[~inside], 0.0, nc - 1.0)
        zi = np.rint(zc).astype(np.int64)
        yi = np.rint(rc).astype(np.int64)
        xi = np.rint(cc).astype(np.int64)
        edge = field.sdf[zi, yi, xi]
        z_phys = (field.z_origin + zi + 1.0) * ns.Z_STEP
        x_phys = (field.xy_origin + yi + 1.0) * ns.XY_STEP
        y_phys = (field.xy_origin + xi + 1.0) * ns.XY_STEP
        extra = np.sqrt((flat[~inside, 0] - x_phys) ** 2 + (flat[~inside, 1] - y_phys) ** 2 + (flat[~inside, 2] - z_phys) ** 2)
        value[~inside] = edge + extra
    return value


def nucleus_rates(cell: str, samples: np.ndarray | None, anchors: np.ndarray, manifest) -> dict:
    import sys
    import tifffile
    sys.path.insert(0, str(ROOT / "reports/round6/r6g_a_contract_hierarchical_solver_pilot/src"))
    from nuclear_support import build_field, mask_sha
    row = manifest[(manifest.fov + "/" + manifest.cell) == cell].iloc[0]
    raw = tifffile.imread(row.mask_source) > 0
    field = build_field(raw)

    def pack(xyz):
        if xyz is None:
            return None
        values = _sample_nuclear(field, xyz)
        return {
            "n": int(len(values)),
            "n_excluded": 0,
            "fraction_u_positive": float(np.mean(values > 0.0)),
            "median_u_um": float(np.median(values)),
            "max_u_um": float(np.max(values)),
        }

    return {
        "mask_source": str(row.mask_source),
        "m_obs_sha256": mask_sha(raw),
        "m_n_shape": list(field.processed.shape),
        "z_origin": int(field.z_origin),
        "xy_origin": int(field.xy_origin),
        "anchors": pack(anchors),
        "curve": pack(samples),
    }


def exterior_bezier(knots, coeff, left: float, right: float) -> dict:
    """Continuous Bézier length outside the optimized window. Not a knot-to-knot chord."""
    domain0, domain1 = float(knots[3]), float(knots[-4])
    parts = []
    if left > domain0 + 1.0:
        parts.append(bezier_bounds(knots, coeff, domain0, left))
    if right < domain1 - 1.0:
        parts.append(bezier_bounds(knots, coeff, right, domain1))
    upper = float(sum(part["upper_um"] for part in parts))
    lower = float(sum(part["curve_chord_um"] for part in parts))
    return {"upper_um": upper, "curve_chord_um": lower, "gap_um": upper - lower}


def solve_case(knots, g, y, left, right, panel, boundary: np.ndarray, time_limit: float = 20.0):
    free = touching(knots, left, right)
    solved = cutting_plane(knots, g, y, boundary, free, left, right, panel, time_limit=time_limit)
    record = {key: value for key, value in solved.items() if key != "coeff"}
    if solved["coeff"] is not None:
        record["bezier"] = bezier_bounds(knots, solved["coeff"], left, right)
        if solved["lower_certified"] and solved["lower_um"] is not None:
            record["gap_upper_minus_lower_um"] = record["bezier"]["upper_um"] - solved["lower_um"]
        else:
            record["gap_upper_minus_lower_um"] = None
    return solved["coeff"], record


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    previous = json.loads(PREVIOUS.read_text())
    fit = load_fit()
    manifest = pd.read_csv(ROOT / "data/PGP1_Fibroblast/idr0101/official_paired_manifest_28cells.csv")
    hierarchies = {}
    results = []
    for item in previous["copies"]:
        chrom = item["chrom"]
        if chrom not in hierarchies:
            hierarchies[chrom] = build_hierarchy(chrom, int(HG38_CHROMOSOME_LENGTHS[chrom]))
        base = hierarchies[chrom].fine_knots
        frame = fit[(fit.cell_key == item["cell"]) & (fit.chr_name == chrom) & (fit.homolog_copy == int(item["copy"]))]
        g, y = anchor_arrays(frame, base)
        pair_rows = item["levels"][-1]["pairs"]
        pair_specs = [{"g0": pair["g0"], "g1": pair["g1"]} for pair in pair_rows]
        knots, inserted, region = replay(base, pair_specs, len(item["levels"]) - 1)
        schedule_ok = int(control_count(knots)) == int(item["levels"][-1]["n_controls"])
        stored_sites = np.asarray(item.get("inserted_bp", []), dtype=np.float64)
        got_sites = np.asarray(inserted, dtype=np.float64)
        if stored_sites.size == got_sites.size:
            site_abs = float(np.max(np.abs(np.sort(stored_sites) - np.sort(got_sites)))) if stored_sites.size else 0.0
            sites_ok = site_abs <= 1e-4
        else:
            site_abs = None
            sites_ok = False
        boundary = polyline_controls(knots, g, y, matrices(knots, g)[0])
        base_boundary = polyline_controls(base, g, y, matrices(base, g)[0])
        # One curve per copy. Windows below are reported for every anomalous pair.
        anchor_pair = pair_rows[0]
        mid0 = 0.5 * (anchor_pair["g0"] + anchor_pair["g1"])
        span0 = parent_spans(base, anchor_pair["g0"], anchor_pair["g1"])
        span_box = (span0[0][0], span0[-1][1])
        hard = item["stop"] != "EXCESS_BELOW_TOLERANCE"
        timeout = item["cell"] == "fov016/cell002" and chrom == "chr5" and int(item["copy"]) == 1
        limit = 180.0 if timeout else 25.0
        cases = {"refined_8Mb_polyline_boundary": (knots, window_box(mid0, 4_000_000.0, knots), 8_000.0, boundary, limit)}
        cases["base500_8Mb_polyline_boundary"] = (base, window_box(mid0, 4_000_000.0, base), 10_000.0, base_boundary, 25.0)
        if hard:
            cases["refined_parent_polyline_boundary"] = (knots, span_box, 2_000.0, boundary, limit)
            cases["refined_2Mb_polyline_boundary"] = (knots, window_box(mid0, 1_000_000.0, knots), 8_000.0, boundary, limit)
            prolonged_knots, prolonged = insert_knots(base, torch.tensor(base_boundary, dtype=torch.float64), inserted) if inserted else (knots, torch.tensor(boundary, dtype=torch.float64))
            cases["refined_8Mb_optimized500_boundary"] = (
                prolonged_knots, window_box(mid0, 4_000_000.0, prolonged_knots), 8_000.0, prolonged.detach().cpu().numpy(), limit,
            )
        solved_cases = {}
        coeffs = {}
        knot_of = {}
        for name, (use_knots, box, panel, bound_coeff, this_limit) in cases.items():
            print(item["cell"], chrom, "c", item["copy"], name, flush=True)
            coeff, record = solve_case(use_knots, g, y, box[0], box[1], panel, bound_coeff, time_limit=this_limit)
            record["selected_partition_bp"] = panel
            record["boundary"] = "optimized_500kb_polyline" if "optimized500" in name or name.startswith("base500") else "refined_polyline_projection"
            solved_cases[name] = {key: value for key, value in record.items() if key != "coeff"}
            coeffs[name] = coeff
            knot_of[name] = use_knots
        main_coeff = coeffs["refined_8Mb_polyline_boundary"]
        pair_windows = []
        for pair in pair_rows:
            mid = 0.5 * (pair["g0"] + pair["g1"])
            span = parent_spans(base, pair["g0"], pair["g1"])
            this_span = (span[0][0], span[-1][1])
            block = {"g0": pair["g0"], "g1": pair["g1"], "dg_bp": pair["dg_bp"], "chord_um": pair["chord_um"]}
            if main_coeff is not None:
                block["refined"] = {"parent_span": summarize(knots, main_coeff, g, y, this_span[0], this_span[1])}
                for name, half in WINDOWS.items():
                    left, right = window_box(mid, half, knots)
                    block["refined"][name] = summarize(knots, main_coeff, g, y, left, right)
            else:
                block["refined"] = None
            base_coeff = coeffs["base500_8Mb_polyline_boundary"]
            if base_coeff is not None:
                block["base500"] = {"parent_span": summarize(base, base_coeff, g, y, this_span[0], this_span[1])}
                for name, half in WINDOWS.items():
                    left, right = window_box(mid, half, base)
                    block["base500"][name] = summarize(base, base_coeff, g, y, left, right)
            else:
                block["base500"] = None
            previous = next(row for row in pair_rows if row["g0"] == pair["g0"])
            block["previous_lbfgs"] = {
                "parent_span": previous["parent"]["gap_upper_minus_polyline_um"],
                **{name: previous["windows"][name]["gap_upper_minus_polyline_um"] for name in WINDOWS},
            }
            pair_windows.append(block)
        hierarchy = hierarchy_check(base, inserted, g, y) if inserted else {"n_local": 0, "square": True, "projection": None, "complement": None}
        level_roundtrip = None
        if inserted:
            rng = np.random.default_rng(4)
            theta = torch.tensor(rng.normal(size=(control_count(base), 3)), dtype=torch.float64)
            coarse, xis = split_levels(hierarchies[chrom], theta)
            rebuilt = apply_levels(hierarchies[chrom], coarse, xis)
            level_roundtrip = float(torch.max(torch.abs(rebuilt - theta)))
        samples = None if main_coeff is None else eval_bspline(
            knots, torch.tensor(main_coeff, dtype=torch.float64),
            torch.tensor(partition_nodes(knots, float(knots[3]), float(knots[-4]), 20_000.0), dtype=torch.float64),
        ).detach().cpu().numpy()
        nuclear = nucleus_rates(item["cell"], samples, y, manifest)
        box = window_box(mid0, 4_000_000.0, knots)
        exterior = {"boundary_note": "polyline projection versus the 8 Mb optimum of the 500 kb space"}
        if main_coeff is not None:
            exterior["refined_polyline_boundary_bezier"] = exterior_bezier(knots, main_coeff, box[0], box[1])
        if coeffs["base500_8Mb_polyline_boundary"] is not None:
            exterior["optimized_500kb_bezier"] = exterior_bezier(base, coeffs["base500_8Mb_polyline_boundary"], box[0], box[1])
        if coeffs.get("refined_8Mb_optimized500_boundary") is not None:
            exterior["refined_with_500kb_boundary_bezier"] = exterior_bezier(
                knot_of["refined_8Mb_optimized500_boundary"], coeffs["refined_8Mb_optimized500_boundary"], box[0], box[1],
            )
        state_path = save_state(item, knots, main_coeff, base, inserted, hierarchy)
        results.append({
            "cell": item["cell"],
            "chrom": chrom,
            "copy": int(item["copy"]),
            "n_pairs": len(pair_rows),
            "stop_previous": item["stop"],
            "schedule_controls_match": schedule_ok,
            "schedule_sites_match": bool(sites_ok),
            "site_abs_bp": site_abs,
            "n_controls": int(control_count(knots)),
            "stored_n_controls": int(item["levels"][-1]["n_controls"]),
            "n_anchors": int(len(g)),
            "hierarchy_summary": {key: value for key, value in hierarchy.items() if key not in {"projection", "complement"}},
            "production_level_roundtrip_um": level_roundtrip,
            "state_sha256": state_path[1],
            "state_file": state_path[0],
            "cases": solved_cases,
            "pairs": pair_windows,
            "nuclear": nuclear,
            "exterior": exterior,
            "region_bp": [region[0], region[1]],
        })
        print(item["cell"], chrom, "done", schedule_ok, sites_ok, flush=True)
    payload = {
        "previous_sha256": sha256_file(PREVIOUS),
        "z_shared_origin": Z_SHARED_ORIGIN,
        "copies": results,
    }
    text = json.dumps(payload)
    out = OUT / "certificate.json"
    out.write_text(text)
    print("wrote", out, "sha", hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
