"""Minimum arc length of hard-FIT hierarchical splines at 500, 250 and 125 kb.

Research only. Does not change knots in the production hierarchy, does not
read held-out coordinates, and does not run CCMP or EM.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import null_space
from scipy.optimize import minimize

ROOT = Path("/data/projects/VirtualGenome/chromocon")
sys.path[:0] = [str(ROOT), str(ROOT / "research/polymer/v2/code")]

from model.bspline import (  # noqa: E402
    control_count,
    eval_bspline,
    eval_derivative,
    eval_second_derivative,
    insert_knots,
    quadrature,
)
from model.genome import HG38_CHROMOSOME_LENGTHS  # noqa: E402
from model.hierarchical_spline import build_hierarchy  # noqa: E402
from ccmp_v2_model import SplineGeometry, default_model  # noqa: E402

FIT = ROOT / "reports/task1/r5i_new_homolog_filter_step0/data/fit_xyz.parquet"
LABELS = ROOT / "data/PGP1_Fibroblast/idr0101/official_clean_qc_homolog_labels.parquet"
AUDIT = ROOT / "research/polymer/compatibility_audit/evidence/audit.json"
TASK3 = ROOT / "research/polymer/v2/results/task3_fit_adaptation.json"
OUT = ROOT / "research/polymer/fit_induced_distortion/evidence"

PRIOR_RHO_Q99 = 2.10
SPEED_GATE = PRIOR_RHO_Q99
SPACE_GATE_UM = 0.05


def load_fit() -> pd.DataFrame:
    fit = pd.read_parquet(FIT)
    labels = pd.read_parquet(LABELS, columns=["row_id", "homolog_copy", "task1_role"])
    labels = labels[labels.task1_role == "FIT"][["row_id", "homolog_copy"]]
    merged = fit.merge(labels, on="row_id", how="left")
    if merged.homolog_copy.isna().any():
        raise RuntimeError("FIT row missing homolog label")
    return merged


def anomalous_pairs(fit: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cell, chrom, copy), part in fit.groupby(["cell_key", "chr_name", "homolog_copy"]):
        part = part.sort_values(["hg38_pos", "amp_ind"])
        rec = list(part.itertuples(index=False))
        for a, b in zip(rec, rec[1:]):
            dg = float(b.hg38_pos - a.hg38_pos)
            if dg <= 0:
                continue
            d = float(np.linalg.norm([a.x_um - b.x_um, a.y_um - b.y_um, a.z_um - b.z_um]))
            rho = d / (dg / 1e6)
            if rho > 5.0:
                rows.append({
                    "cell": cell, "chrom": chrom, "copy": int(copy),
                    "g0": float(a.hg38_pos), "g1": float(b.hg38_pos),
                    "dg_bp": dg, "chord_um": d, "rho_chord": rho,
                    "row0": a.row_id, "row1": b.row_id,
                })
    return pd.DataFrame(rows)


def unique_knots(knots: torch.Tensor) -> np.ndarray:
    return np.unique(np.round(knots.detach().cpu().numpy().astype(np.float64), 6))


def parent_spans(knots: torch.Tensor, g0: float, g1: float) -> list[tuple[float, float]]:
    values = unique_knots(knots)
    spans = []
    for left, right in zip(values[:-1], values[1:]):
        if right - left <= 1.0:
            continue
        if right > g0 and left < g1:
            spans.append((float(left), float(right)))
    return spans


def refinement_window(knots: torch.Tensor, pairs: list[dict]) -> tuple[float, float]:
    values = unique_knots(knots)
    lefts, rights = [], []
    for pair in pairs:
        spans = parent_spans(knots, pair["g0"], pair["g1"])
        for left, right in spans:
            i0 = int(np.searchsorted(values, left, side="left"))
            i1 = int(np.searchsorted(values, right, side="left"))
            lefts.append(float(values[max(0, i0 - 1)]))
            rights.append(float(values[min(len(values) - 1, i1 + 1)]))
    return min(lefts), max(rights)


def refinement_sites(knots: torch.Tensor, window: tuple[float, float], target_bp: float) -> list[float]:
    values = unique_knots(knots)
    sites = []
    limit = float(target_bp) * 1.05
    for left, right in zip(values[:-1], values[1:]):
        gap = float(right - left)
        if gap <= 1.0 or gap <= limit:
            continue
        if right < window[0] or left > window[1]:
            continue
        count = int(np.ceil(gap / limit - 1e-12))
        for index in range(1, count):
            sites.append(float(left + index * gap / count))
    return sites


def prolong(knots: torch.Tensor, coeff: np.ndarray, sites: list[float]):
    if not sites:
        return knots, coeff
    new_knots, controls = insert_knots(knots, torch.tensor(coeff, dtype=torch.float64), sites)
    return new_knots, controls.detach().cpu().numpy()


def matrices(knots: torch.Tensor, sites: np.ndarray):
    count = control_count(knots)
    eye = torch.eye(count, dtype=torch.float64)
    site_t = torch.tensor(sites, dtype=torch.float64)
    basis = eval_bspline(knots, eye, site_t).detach().cpu().numpy()
    deriv = eval_derivative(knots, eye, site_t).detach().cpu().numpy()
    return basis, deriv


def panel_nodes(left: float, right: float, panel_bp: float, order: int = 4) -> tuple[np.ndarray, np.ndarray]:
    if right <= left:
        return np.zeros(0), np.zeros(0)
    count = max(1, int(np.ceil((right - left) / panel_bp)))
    edges = np.linspace(left, right, count + 1)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    sites, wts = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sites.append(0.5 * (a + b) + 0.5 * (b - a) * nodes)
        wts.append(0.5 * (b - a) * weights)
    return np.concatenate(sites), np.concatenate(wts)


def objective_nodes(knots: torch.Tensor, windows: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    domain0, domain1 = float(knots[3]), float(knots[-4])
    pieces_s, pieces_w = [], []
    for left, right in windows:
        left, right = max(left, domain0), min(right, domain1)
        sites, weights = panel_nodes(left, right, 2500.0)
        pieces_s.append(sites)
        pieces_w.append(weights)
    return np.concatenate(pieces_s), np.concatenate(pieces_w)


def interpolant(knots: torch.Tensor, anchors: pd.DataFrame, windows: list[tuple[float, float]]):
    g = anchors.hg38_pos.to_numpy().astype(np.float64)
    y = anchors[["x_um", "y_um", "z_um"]].to_numpy().astype(np.float64)
    order = np.argsort(g)
    g, y = g[order], y[order]
    keep = np.concatenate([[True], np.diff(g) > 0.5])
    g, y = g[keep], y[keep]
    domain0 = float(knots[3])
    domain1 = float(knots[-4])
    inside = (g >= domain0 - 1e-6) & (g <= domain1 + 1e-6)
    g, y = np.clip(g[inside], domain0, domain1), y[inside]
    basis, _deriv = matrices(knots, g)
    pack_basis = basis
    coeff = np.linalg.lstsq(basis, y, rcond=1e-12)[0]
    residual = float(np.max(np.abs(basis @ coeff - y)))
    singular = np.linalg.svd(basis, compute_uv=False)
    rank = int(np.sum(singular > 1e-8 * singular[0]))
    kernel = null_space(basis, rcond=1e-8)
    nodes, weights = objective_nodes(knots, windows)
    _basis_n, deriv = matrices(knots, nodes)
    return {
        "g": g, "y": y, "coeff": coeff, "kernel": kernel, "residual": residual,
        "rank": rank, "cond": float(singular[0] / singular[-1]),
        "nodes": nodes, "weights": weights, "deriv": deriv, "knots": knots,
        "basis_anchors": pack_basis,
    }


def arc_length(coeff: np.ndarray, deriv: np.ndarray, weights: np.ndarray, eps: float = 1e-12) -> float:
    speed = np.linalg.norm(deriv @ coeff, axis=1)
    return float(np.dot(weights, np.sqrt(speed * speed + eps * eps)))


def free_controls(knots: torch.Tensor, windows: list[tuple[float, float]], pad_bp: float) -> np.ndarray:
    count = control_count(knots)
    chosen = []
    for index in range(count):
        left, right = float(knots[index]), float(knots[index + 4])
        for a, b in windows:
            if right >= a - pad_bp and left <= b + pad_bp:
                chosen.append(index)
                break
    return np.array(chosen, dtype=int)


def minimize_length(pack: dict, start: np.ndarray | None = None, free: np.ndarray | None = None) -> dict:
    coeff0 = pack["coeff"]
    kernel = pack["kernel"]
    deriv = pack["deriv"]
    weights = pack["weights"]
    eps = 1e-10
    origin = coeff0 if start is None else start
    if free is None:
        kernel_use = kernel
        def apply(zflat):
            return origin + kernel_use @ zflat.reshape(kernel_use.shape[1], 3)
        z0 = np.zeros(kernel_use.shape[1] * 3) if start is None else np.linalg.lstsq(kernel_use, start - coeff0, rcond=1e-12)[0].ravel()
    else:
        basis_free = pack["basis_anchors"][:, free]
        kernel_use = null_space(basis_free, rcond=1e-8)
        def apply(zflat):
            coeff = origin.copy()
            if kernel_use.size:
                coeff[free] = origin[free] + kernel_use @ zflat.reshape(kernel_use.shape[1], 3)
            return coeff
        z0 = np.zeros(0 if kernel_use.size == 0 else kernel_use.shape[1] * 3)
    if kernel_use.size == 0:
        return {"coeff": origin, "length": arc_length(origin, deriv, weights), "start_length": arc_length(origin, deriv, weights), "success": True, "nit": 0, "message": "NO_NULL_SPACE", "grad_norm": 0.0}

    def fun(zflat):
        coeff = apply(zflat)
        velocity = deriv @ coeff
        speed = np.sqrt(np.sum(velocity * velocity, axis=1) + eps * eps)
        value = float(np.dot(weights, speed))
        grad_v = (weights / speed)[:, None] * velocity
        grad_c = deriv.T @ grad_v
        if free is None:
            grad_z = kernel_use.T @ grad_c
        else:
            grad_z = kernel_use.T @ grad_c[free]
        return value, grad_z.ravel()

    result = minimize(fun, z0, method="L-BFGS-B", jac=True, options={"maxiter": 400, "ftol": 1e-14})
    coeff = apply(result.x)
    _value, grad = fun(result.x)
    return {
        "coeff": coeff,
        "length": arc_length(coeff, deriv, weights),
        "start_length": float(fun(z0)[0]),
        "success": bool(result.success),
        "nit": int(result.nit),
        "message": str(result.message),
        "grad_norm": float(np.linalg.norm(grad)),
    }


def sample_curve(knots: torch.Tensor, coeff: np.ndarray, sites: np.ndarray) -> dict:
    site_t = torch.tensor(sites, dtype=torch.float64)
    controls = torch.tensor(coeff, dtype=torch.float64)
    pos = eval_bspline(knots, controls, site_t).detach().cpu().numpy()
    vel = eval_derivative(knots, controls, site_t).detach().cpu().numpy()
    acc = eval_second_derivative(knots, controls, site_t).detach().cpu().numpy()
    speed_bp = np.linalg.norm(vel, axis=1)
    cross = np.linalg.norm(np.cross(vel, acc), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        curvature = np.where(speed_bp > 1e-8, cross / speed_bp ** 3, 0.0)
    return {"pos": pos, "speed_um_per_mb": speed_bp * 1e6, "curvature_per_um": curvature}


def polyline(g_anchor: np.ndarray, y: np.ndarray, sites: np.ndarray) -> np.ndarray:
    out = np.empty((len(sites), 3))
    for axis in range(3):
        out[:, axis] = np.interp(sites, g_anchor, y[:, axis], left=y[0, axis], right=y[-1, axis])
    return out


def interval_length(knots, coeff, g0, g1) -> float:
    panel = max(250.0, (g1 - g0) / 32.0)
    sites, weights = panel_nodes(g0, g1, panel)
    if len(sites) == 0:
        return 0.0
    _basis, deriv = matrices(knots, sites)
    return arc_length(np.asarray(coeff), deriv, weights)


def propagation(sites, speed, pos, poly, g0, g1) -> dict:
    outside = (sites < g0) | (sites > g1)
    fast = outside & (speed > SPEED_GATE)
    if np.any(fast):
        dist = np.where(sites < g0, g0 - sites, sites - g1)
        speed_reach = float(dist[fast].max())
    else:
        speed_reach = 0.0
    delta = np.linalg.norm(pos - poly, axis=1)
    moved = outside & (delta > SPACE_GATE_UM)
    if np.any(moved):
        dist = np.where(sites < g0, g0 - sites, sites - g1)
        space_reach = float(dist[moved].max())
    else:
        space_reach = 0.0
    inside = (sites >= g0) & (sites <= g1)
    return {
        "speed_reach_bp": speed_reach,
        "space_reach_bp": space_reach,
        "max_speed_um_per_mb": float(speed.max()),
        "max_speed_inside": float(speed[inside].max()) if np.any(inside) else None,
        "max_curvature_inside": None,
        "rms_deviation_um": float(np.sqrt(np.mean(delta ** 2))),
        "max_deviation_um": float(delta.max()),
    }


def kappa_index_audit() -> dict:
    stored = json.loads(AUDIT.read_text())["task4"]["synthetic_1um"]
    kappa = np.array(stored["kappa_q50"], dtype=float)
    task3 = json.loads(TASK3.read_text())["pair_chord=1.0"]["v2"]
    edges = 0.5 * np.arange(41)
    model = default_model(edges, variant="N")
    g = np.array([5.0, 5.5, 6.0, 10.0])
    y = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.2, 0.0, 0.0], [1.3, 0.2, 0.0]])
    eta = model.eta_mean()
    weight = model.anchor_rows(g)
    mean = np.column_stack([item[0] for item in model.conditional(eta, weight, y)])
    residual = y - weight @ mean
    mean = mean + weight.T @ np.linalg.lstsq(weight @ weight.T, residual, rcond=None)[0]
    fit_residual = float(np.max(np.abs(weight @ mean - y)))
    lengths = {}
    for order in (4, 32):
        geo = SplineGeometry(model, nq=order)
        lengths[order] = geo.unit_lengths(mean)
    unit = 10
    chord = 1.0
    return {
        "H_Mb": 0.5,
        "chord_interval_Mb": [5.0, 5.5],
        "unit_index_of_chord": unit,
        "unit_edges_Mb": [float(edges[unit]), float(edges[unit + 1])],
        "theoretical_kappa_upper_Mb_per_um": 0.5 / chord,
        "stored_posterior_median_kappa_unit10": float(kappa[unit]),
        "stored_posterior_median_kappa_unit0": float(kappa[0]),
        "stored_unit0_interval_Mb": [0.0, 0.5],
        "stored_L_unit10_um": float(0.5 / kappa[unit]),
        "deterministic_fit_residual_um": fit_residual,
        "deterministic_L_nq4_unit10": float(lengths[4][unit]),
        "deterministic_L_nq32_unit10": float(lengths[32][unit]),
        "deterministic_kappa_nq32_unit10": float(0.5 / lengths[32][unit]),
        "deterministic_kappa_nq32_unit0": float(0.5 / lengths[32][0]),
        "quadrature_L_difference_um": float(abs(lengths[4][unit] - lengths[32][unit])),
        "task3_unit20_kappa_q50": float(task3["band_unit20_kappa_q5_50_95"][1]),
        "task3_unit20_rho_q50": float(task3["rho_unit20_q"][1]),
        "task3_L_um": float(task3["rho_unit20_q"][1] * 0.5),
        "bound_holds_for_chord_unit": bool(kappa[unit] <= 0.5 + 1e-9 and task3["band_unit20_kappa_q5_50_95"][2] <= 0.5 + 1e-6),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fit = load_fit()
    pairs = anomalous_pairs(fit)
    if len(pairs) != 21:
        raise RuntimeError(f"expected 21 pairs, found {len(pairs)}")
    hierarchies = {}
    records = []
    for (cell, chrom, copy), group in pairs.groupby(["cell", "chrom", "copy"]):
        if chrom not in hierarchies:
            hierarchies[chrom] = build_hierarchy(chrom, int(HG38_CHROMOSOME_LENGTHS[chrom]))
        base_knots = hierarchies[chrom].fine_knots
        anchors = fit[(fit.cell_key == cell) & (fit.chr_name == chrom) & (fit.homolog_copy == copy)].sort_values("hg38_pos")
        pair_rows = group.to_dict("records")
        window = refinement_window(base_knots, pair_rows)
        spans = []
        for pair in pair_rows:
            spans.extend(parent_spans(base_knots, pair["g0"], pair["g1"]))
        windows = [(max(span[0] - 5e5, float(base_knots[3])), min(span[1] + 5e5, float(base_knots[-4]))) for span in spans]
        solved = {}
        carried_knots, carried_coeff = None, None
        for name, target in (("500kb", None), ("250kb", 250_000.0), ("125kb", 125_000.0)):
            if target is None:
                knots, start = base_knots, None
            else:
                sites = refinement_sites(carried_knots, window, target)
                knots, start = prolong(carried_knots, carried_coeff, sites)
            pack = interpolant(knots, anchors, windows)
            if start is None:
                best = minimize_length(pack, None, None)
            else:
                free = free_controls(knots, windows, 0.0)
                best = minimize_length(pack, start, free)
            basis, _deriv = matrices(knots, pack["g"])
            residual = float(np.max(np.abs(basis @ best["coeff"] - pack["y"])))
            solved[name] = {"pack": pack, "best": best, "fit_residual": residual, "n_controls": int(control_count(knots)), "knots": knots}
            carried_knots, carried_coeff = knots, best["coeff"]
            print(cell, chrom, copy, name, "Lobj", round(best["length"], 4), "from", round(best["start_length"], 4), "fit", residual, "nit", best["nit"], "grad", best["grad_norm"], flush=True)
        for pair in pair_rows:
            spans = parent_spans(base_knots, pair["g0"], pair["g1"])
            span_left, span_right = spans[0][0], spans[-1][1]
            inside = anchors[(anchors.hg38_pos >= span_left) & (anchors.hg38_pos <= span_right)].sort_values("hg38_pos")
            gy = inside[["x_um", "y_um", "z_um"]].to_numpy()
            gg = inside.hg38_pos.to_numpy()
            unavoidable = float(np.linalg.norm(np.diff(gy, axis=0), axis=1).sum()) if len(gg) > 1 else 0.0
            grid = np.unique(np.concatenate([
                np.linspace(span_left - 2_000_000.0, span_right + 2_000_000.0, 801),
                np.linspace(pair["g0"], pair["g1"], 65),
            ]))
            grid = grid[(grid >= float(base_knots[3])) & (grid <= float(base_knots[-4]))]
            row = {
                "cell": cell, "chrom": chrom, "copy": int(copy),
                "g0": pair["g0"], "g1": pair["g1"], "dg_bp": pair["dg_bp"],
                "chord_um": pair["chord_um"], "rho_chord": pair["rho_chord"],
                "span_left": span_left, "span_right": span_right,
                "span_bp": span_right - span_left,
                "unavoidable_span_chord_um": unavoidable,
                "n_anchors_in_span": int(len(inside)),
                "n_anchors_on_copy": int(len(anchors)),
            }
            for name in ("500kb", "250kb", "125kb"):
                coeff = solved[name]["best"]["coeff"]
                knots = solved[name]["knots"]
                curve = sample_curve(knots, coeff, grid)
                poly = polyline(solved[name]["pack"]["g"], solved[name]["pack"]["y"], grid)
                reach = propagation(grid, curve["speed_um_per_mb"], curve["pos"], poly, pair["g0"], pair["g1"])
                inside_mask = (grid >= pair["g0"]) & (grid <= pair["g1"])
                reach["max_curvature_inside"] = float(curve["curvature_per_um"][inside_mask].max())
                L_pair = interval_length(knots, coeff, pair["g0"], pair["g1"])
                L_span = interval_length(knots, coeff, span_left, span_right)
                row[name] = {
                    "n_controls": solved[name]["n_controls"],
                    "fit_residual_um": solved[name]["fit_residual"],
                    "optimizer_success": solved[name]["best"]["success"],
                    "grad_norm": solved[name]["best"]["grad_norm"],
                    "L_pair_um": L_pair,
                    "extra_pair_um": L_pair - pair["chord_um"],
                    "L_span_um": L_span,
                    "extra_span_um": L_span - unavoidable,
                    "span_rho_um_per_mb": L_span / ((span_right - span_left) / 1e6),
                    "span_kappa_Mb_per_um": ((span_right - span_left) / 1e6) / L_span,
                    **reach,
                }
            records.append(row)
    kappa = kappa_index_audit()
    payload = {"n_pairs": len(records), "pairs": records, "kappa_index": kappa}
    (OUT / "distortion.json").write_text(json.dumps(payload))
    print("KAPPA", json.dumps(kappa, indent=2))
    print("pairs", len(records))


if __name__ == "__main__":
    main()
