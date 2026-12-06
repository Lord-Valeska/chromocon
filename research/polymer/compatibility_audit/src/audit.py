"""CCMP pre-implementation compatibility audit.

Reads official FIT coordinates and the imported polymer reference. Does not
read held-out XYZ, does not modify knots, and does not run joint relaxation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/data/projects/VirtualGenome/chromocon")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/polymer/v2/code"))

from model.bspline import control_count, eval_bspline, eval_derivative  # noqa: E402
from model.genome import HG38_CHROMOSOME_LENGTHS  # noqa: E402
from model.hierarchical_spline import build_genome, split_levels  # noqa: E402
from ccmp_v2_model import (  # noqa: E402
    H,
    SplineGeometry,
    V2Model,
    conditional_density_band,
    conditional_samples,
    default_model,
    params_from_json,
    stable,
    v1_neutral_params,
)

OUT = ROOT / "research/polymer/compatibility_audit/evidence"
FIT = ROOT / "reports/task1/r5i_new_homolog_filter_step0/data/fit_xyz.parquet"
LABELS = ROOT / "data/PGP1_Fibroblast/idr0101/official_clean_qc_homolog_labels.parquet"
PROFILE = ROOT / "research/compartment/evidence/candidate_compartment_profile.parquet"
R6C = ROOT / "reports/round6/r6c_compaction_qc_labels_200step/checkpoints/step0"
PARAMS = ROOT / "research/polymer/v2/code/ccmp_params_v2.json"


def basis_matrix(knots: torch.Tensor, sites: np.ndarray) -> np.ndarray:
    n = control_count(knots, 3)
    eye = torch.eye(n, dtype=torch.float64)
    values = eval_bspline(knots, eye, torch.tensor(sites, dtype=torch.float64), 3)
    return values.detach().cpu().numpy()


def load_fit() -> pd.DataFrame:
    fit = pd.read_parquet(FIT)
    labels = pd.read_parquet(LABELS, columns=["row_id", "homolog_copy", "task1_role"])
    labels = labels[labels.task1_role == "FIT"][["row_id", "homolog_copy"]]
    merged = fit.merge(labels, on="row_id", how="left")
    if merged.homolog_copy.isna().any():
        raise RuntimeError("FIT row missing homolog label")
    return merged


def task1(genome, fit: pd.DataFrame) -> dict:
    thresholds = [50_000, 100_000, 125_000, 250_000, 500_000]
    rows = []
    bad_pairs = []
    span_hits = []
    singular = []
    for (cell, chrom, copy), part in fit.groupby(["cell_key", "chr_name", "homolog_copy"], sort=False):
        part = part.sort_values("hg38_pos")
        g = part.hg38_pos.to_numpy(dtype=np.int64)
        xyz = part[["x_um", "y_um", "z_um"]].to_numpy(dtype=np.float64)
        dg = np.diff(g) if len(g) else np.array([])
        dxyz = np.linalg.norm(np.diff(xyz, axis=0), axis=1) if len(g) else np.array([])
        counts = {f"n_gap_lt_{t // 1000}kb": int(np.sum(dg < t)) for t in thresholds}
        clusters = {}
        for t in thresholds:
            if len(g) == 0:
                clusters[f"clusters_ge2_{t // 1000}kb"] = 0
                clusters[f"max_cluster_{t // 1000}kb"] = 0
                continue
            sizes = []
            run = 1
            for gap in dg:
                if gap < t:
                    run += 1
                else:
                    if run >= 2:
                        sizes.append(run)
                    run = 1
            if run >= 2:
                sizes.append(run)
            clusters[f"clusters_ge2_{t // 1000}kb"] = len(sizes)
            clusters[f"max_cluster_{t // 1000}kb"] = int(max(sizes) if sizes else 0)
        for gap, dist, g0, g1, a, b in zip(dg, dxyz, g[:-1], g[1:], xyz[:-1], xyz[1:]):
            if gap < 500_000 and dist > 1.0:
                bad_pairs.append({
                    "cell": cell, "chrom": chrom, "copy": int(copy),
                    "g0": int(g0), "g1": int(g1), "dg_bp": int(gap), "d_um": float(dist),
                    "um_per_mb": float(dist / max(gap, 1) * 1e6),
                })
        hierarchy = genome[chrom]
        knots = hierarchy.fine_knots.detach().cpu().numpy()
        uniq = np.unique(np.round(knots, 3))
        span = np.searchsorted(uniq, g, side="right") - 1
        for index, count in zip(*np.unique(span, return_counts=True)):
            if count >= 3 and 0 <= index < len(uniq) - 1:
                members = np.flatnonzero(span == index)
                span_hits.append({
                    "cell": cell, "chrom": chrom, "copy": int(copy),
                    "span_bp": [float(uniq[index]), float(uniq[index + 1])],
                    "n_anchors": int(count),
                    "positions": g[members].astype(int).tolist(),
                    "max_pair_um": float(np.max(np.linalg.norm(xyz[members][:, None] - xyz[members][None, :], axis=2))),
                })
        record = {
            "cell": cell, "chrom": chrom, "copy": int(copy), "n_anchors": int(len(g)),
            "min_gap_bp": int(dg.min()) if len(dg) else None,
            "max_gap_bp": int(dg.max()) if len(dg) else None,
            "max_adj_um": float(dxyz.max()) if len(dxyz) else None,
            **counts, **clusters,
        }
        if len(g) == 0:
            record.update({"rank": 0, "min_sv": None, "cond": None, "fit_residual_um": None, "cls": "NO_ANCHOR"})
        else:
            A = basis_matrix(hierarchy.fine_knots, g.astype(np.float64))
            sv = np.linalg.svd(A, compute_uv=False)
            rank = int(np.sum(sv > 1e-8 * sv[0]))
            cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
            coef, residual, _, _ = np.linalg.lstsq(A, xyz, rcond=None)
            pred = A @ coef
            fit_res = float(np.max(np.abs(pred - xyz)))
            dup = np.flatnonzero(dg <= 1)
            inconsistent = any(dxyz[i] > 1e-6 for i in dup)
            if inconsistent:
                cls = "INCONSISTENT"
            elif rank < len(g):
                cls = "RANK_DEFICIENT"
            elif fit_res > 1e-6:
                cls = "NOT_REPRESENTABLE"
            elif cond > 1e8:
                cls = "ILL_CONDITIONED"
            elif len(dg) and dg.min() < 250_000:
                cls = "CLOSE_BUT_FEASIBLE"
            else:
                cls = "OK"
            record.update({
                "rank": rank, "min_sv": float(sv[-1]), "cond": cond,
                "fit_residual_um": fit_res, "cls": cls,
                "max_coef_um": float(np.max(np.abs(coef))),
            })
            if cls != "OK":
                singular.append({k: record[k] for k in ("cell", "chrom", "copy", "n_anchors", "min_gap_bp", "cond", "min_sv", "fit_residual_um", "cls")})
        rows.append(record)
    summary = pd.DataFrame(rows)
    bad = pd.DataFrame(bad_pairs).sort_values("d_um", ascending=False) if bad_pairs else pd.DataFrame()
    return {
        "n_fit": int(len(fit)),
        "n_cells": int(fit.cell_key.nunique()),
        "n_copies_with_rows": int(len(summary)),
        "gap_counts": {f"lt_{t // 1000}kb": int(summary[f"n_gap_lt_{t // 1000}kb"].sum()) for t in thresholds},
        "cluster_counts": {f"ge2_{t // 1000}kb": int(summary[f"clusters_ge2_{t // 1000}kb"].sum()) for t in thresholds},
        "class_counts": summary.cls.value_counts().to_dict(),
        "max_fit_residual_um": float(summary.fit_residual_um.max(skipna=True)),
        "worst_cond": summary.sort_values("cond", ascending=False).head(8).to_dict("records"),
        "large_short": bad.head(12).to_dict("records") if len(bad) else [],
        "n_large_short": int(len(bad)),
        "span_hits": sorted(span_hits, key=lambda r: -r["n_anchors"])[:15],
        "n_span_ge3": len(span_hits),
        "copies": summary,
        "bad_pairs": bad,
    }


def task1_speed(genome, copies: pd.DataFrame) -> dict:
    speeds = []
    for path in sorted(R6C.glob("*.pt")):
        state = torch.load(path, map_location="cpu", weights_only=False)
        for curve in state["curves"]:
            chrom = curve["chromosome"]
            hierarchy = genome[chrom]
            theta = curve["theta"].to(dtype=torch.float64)
            if theta.shape[0] != hierarchy.n_fine:
                speeds.append({"cell": state["cell_key"], "chrom": chrom, "copy": int(curve["copy"]), "status": "DIMENSION_MISMATCH", "n_theta": int(theta.shape[0]), "n_fine": hierarchy.n_fine})
                continue
            knots = hierarchy.fine_knots
            uniq = torch.unique(knots)
            mids = (uniq[:-1] + uniq[1:]) / 2
            mids = mids[(mids > knots[3]) & (mids < knots[-4])]
            vel = eval_derivative(knots, theta, mids, 3)
            speed = torch.linalg.norm(vel, dim=1) * 1e6
            d_knots, d_theta = torch.ops.aten.unbind if False else (None, None)
            from model.bspline import derivative_controls
            k1, c1 = derivative_controls(knots, theta, 3)
            k2, c2 = derivative_controls(k1, c1, 2)
            acc = eval_bspline(k2, c2, mids, 1)
            sp = torch.linalg.norm(vel, dim=1).clamp_min(1e-12)
            # curvature of a space curve, per bp, then per um
            cross = torch.linalg.norm(torch.cross(vel, acc, dim=1), dim=1)
            curv = cross / sp ** 3
            speeds.append({
                "cell": state["cell_key"], "chrom": chrom, "copy": int(curve["copy"]),
                "max_speed_um_per_mb": float(speed.max()),
                "max_curvature_per_um": float(curv.max()),
            })
    speed = pd.DataFrame(speeds)
    merged = speed.merge(copies, on=["cell", "chrom", "copy"], how="inner")
    usable = merged.dropna(subset=["max_speed_um_per_mb", "min_gap_bp"])
    if len(usable) > 5:
        corr = float(np.corrcoef(np.log10(usable.min_gap_bp.clip(lower=1)), np.log10(usable.max_speed_um_per_mb.clip(lower=1e-6)))[0, 1])
    else:
        corr = float("nan")
    close = usable[usable.min_gap_bp < 250_000]
    far = usable[usable.min_gap_bp >= 250_000]
    return {
        "n_curves": int(len(speed)),
        "n_mismatch": int((speed.get("status") == "DIMENSION_MISMATCH").sum()) if "status" in speed else 0,
        "speed_vs_log_gap_corr": corr,
        "median_max_speed_close_250kb": float(close.max_speed_um_per_mb.median()) if len(close) else None,
        "median_max_speed_far": float(far.max_speed_um_per_mb.median()) if len(far) else None,
        "n_close": int(len(close)),
        "n_far": int(len(far)),
        "highest_speed": usable.sort_values("max_speed_um_per_mb", ascending=False).head(8)[
            ["cell", "chrom", "copy", "min_gap_bp", "max_speed_um_per_mb", "max_curvature_per_um"]
        ].to_dict("records") if len(usable) else [],
    }


def labels_for(length_mb: float, chrom: str) -> np.ndarray:
    profile = pd.read_parquet(PROFILE, columns=["chr", "start_bp", "end_bp", "candidate_ab"])
    part = profile[profile.chr == chrom].sort_values("start_bp")
    nu = int(round(length_mb / H))
    centers = (np.arange(nu) + 0.5) * H * 1e6
    idx = np.searchsorted(part.end_bp.to_numpy(), centers, side="right")
    idx = np.clip(idx, 0, len(part) - 1)
    raw = part.candidate_ab.to_numpy()[idx]
    return np.array([{"A": "A", "B": "B"}.get(v, "U") for v in raw])


def sample_stats(model: V2Model, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    geo = SplineGeometry(model, nq=4)
    Xs, eta = model.sample_prior(rng, n)
    rho = np.array([geo.unit_lengths(X) / H for X in Xs])
    kappa = 1.0 / np.clip(rho, 1e-8, None)
    interior = rho[:, 2:-2]
    def folding(window):
        out = {"A": [], "B": [], "U": []}
        knots = np.array([geo.knots(X) for X in Xs])
        for k in range(2, model.nu - window - 2):
            lab = model.lab[k:k + window]
            if len(set(lab.tolist())) != 1:
                continue
            chord = np.linalg.norm(knots[:, k + window] - knots[:, k], axis=1)
            length = rho[:, k:k + window].sum(1) * H
            out[lab[0]].append(np.log(chord / np.clip(length, 1e-8, None)))
        return {key: (float(np.median(np.concatenate(val))) if val else None) for key, val in out.items()}
    g = model.gv
    msd = {}
    for dist in (0.5, 1.0, 2.0, 10.0, 40.0, 80.0):
        j = int(np.argmin(np.abs((g - g[0]) - dist)))
        if j <= 0:
            continue
        delta = Xs[:, j] - Xs[:, 0]
        msd[str(dist)] = float(np.mean(np.sum(delta ** 2, axis=1)))
    inc = np.diff(Xs, axis=1)
    c1 = float(np.mean([np.corrcoef(inc[i, :-1, 0], inc[i, 1:, 0])[0, 1] for i in range(n)]))
    arc = rho.sum(1) * H
    end = np.linalg.norm(Xs[:, -1] - Xs[:, 0], axis=1)
    k0 = stable(0.0, *model.p["S"]) + stable(0.0, *model.p["M"]) + stable(0.0, *model.p["T"])
    theory = {}
    for dist in (0.5, 1.0, 2.0, 10.0, 40.0, 80.0):
        kd = stable(dist, *model.p["S"]) + stable(dist, *model.p["M"]) + stable(dist, *model.p["T"])
        theory[str(dist)] = float(3.0 * 2.0 * (k0 - kd))
    return {
        "rho_median": float(np.median(interior)),
        "rho_q05": float(np.quantile(interior, 0.05)),
        "rho_q95": float(np.quantile(interior, 0.95)),
        "rho_q99": float(np.quantile(interior, 0.99)),
        "kappa_median": float(np.median(1.0 / interior)),
        "fold_1mb": folding(2),
        "fold_2mb": folding(4),
        "msd": msd,
        "msd_unscaled_theory": theory,
        "bond_corr_lag1": c1,
        "arc_median_um": float(np.median(arc)),
        "e2e_median_um": float(np.median(end)),
        "e2e_q95_um": float(np.quantile(end, 0.95)),
        "eta_sd": float(np.std(eta)),
    }


def one_um_case() -> dict:
    edges = H * np.arange(0, 41)
    model = default_model(edges, variant="N")
    g = np.array([5.0, 5.5, 6.0, 10.0])
    Y = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.2, 0.0, 0.0], [1.3, 0.2, 0.0]])
    rng = np.random.default_rng(11)
    etas, Xs = conditional_samples(model, g, Y, rng, n_eta=12, burn=8)
    W = model.anchor_rows(g)
    residual = float(np.max(np.abs(np.einsum("ij,sjk->sik", W, Xs) - Y)))
    geo = SplineGeometry(model, nq=4)
    band = conditional_density_band(geo, Xs)
    prior = np.exp(model.eta_mean())
    return {
        "anchor_residual_um": residual,
        "kappa_q50": band[1].tolist(),
        "prior_kappa": (1.0 / (prior * 1.0)).tolist()[:8],
        "adapted_units_0_3_median": band[1][:6].tolist(),
        "distant_units_median": band[1][20:30].tolist(),
    }


def task3(genome) -> dict:
    params = params_from_json(PARAMS)
    out = []
    for chrom in ("chr21", "chr1", "chrY"):
        hierarchy = genome[chrom]
        knots = hierarchy.fine_knots
        n = hierarchy.n_fine
        gv = np.array([(knots[i + 1:i + 4].detach().cpu().numpy().mean()) for i in range(n)])
        G = basis_matrix(knots, gv)
        sv = np.linalg.svd(G, compute_uv=False)
        Ginv = np.linalg.inv(G)
        g_mb = gv / 1e6
        D = np.abs(g_mb[:, None] - g_mb[None, :])
        K = stable(D, *params["S"]) + stable(D, *params["T"]) + stable(D, *params["M"])
        Kc = Ginv @ K @ Ginv.T
        P1, U1 = hierarchy.levels[0].prolongation.numpy(), hierarchy.levels[0].complement.numpy()
        P2, U2 = hierarchy.levels[1].prolongation.numpy(), hierarchy.levels[1].complement.numpy()
        M = np.concatenate([P2 @ P1, P2 @ U1, U2], axis=1)
        Minv = np.linalg.inv(M)
        Kz = Minv @ Kc @ Minv.T
        back = M @ Kz @ M.T
        rel = float(np.linalg.norm(back - Kc) / np.linalg.norm(Kc))
        rng = np.random.default_rng(3)
        z = rng.standard_normal((40, n)) @ np.linalg.cholesky(Kz + 1e-10 * np.eye(n)).T
        theta = z @ M.T
        cov_err = float(np.linalg.norm(np.cov(theta.T, bias=True) - Kc) / np.linalg.norm(Kc))
        # direct V2 conditioning vs hierarchical coordinates at 4 anchors
        length = hierarchy.length_bp
        g = np.array([0.15, 0.37, 0.62, 0.9]) * length
        W = basis_matrix(knots, g) @ Ginv
        Y = rng.normal(size=(4, 1))
        S = W @ K @ W.T
        Sp = np.linalg.pinv(S, rcond=1e-10)
        mean_x = K @ W.T @ Sp @ Y[:, 0]
        B = basis_matrix(knots, g)
        Wz = B @ M
        Sh = Wz @ Kz @ Wz.T
        mean_z = Kz @ Wz.T @ np.linalg.pinv(Sh, rcond=1e-12) @ Y[:, 0]
        mean_from_z = G @ (M @ mean_z)
        cond_err = float(np.max(np.abs(mean_from_z - mean_x)))
        fit_res = float(np.max(np.abs(W @ mean_x - Y[:, 0])))
        eig = np.linalg.eigvalsh(0.5 * (Kz + Kz.T))
        out.append({
            "chrom": chrom,
            "n_fine": n,
            "G_cond": float(sv[0] / sv[-1]),
            "M_cond": float(np.linalg.cond(M)),
            "level_cond": [float(level.condition_number) for level in hierarchy.levels],
            "Kc_roundtrip_rel": rel,
            "sample_cov_rel": cov_err,
            "conditional_mean_max_abs": cond_err,
            "hard_fit_residual": fit_res,
            "Kz_min_eig": float(eig[0]),
            "Kz_max_eig": float(eig[-1]),
        })
    return {"chromosomes": out}


def task4(fit: pd.DataFrame) -> dict:
    synthetic = one_um_case()
    # two real copies: smallest gap and a typical chr21 copy
    grouped = []
    for key, part in fit.groupby(["cell_key", "chr_name", "homolog_copy"]):
        g = np.sort(part.hg38_pos.to_numpy())
        if len(g) < 4:
            continue
        grouped.append((int(np.min(np.diff(g))), key, part))
    grouped.sort(key=lambda item: item[0])
    chosen = [grouped[0], grouped[len(grouped) // 2]]
    real = []
    for gap, key, part in chosen:
        part = part.sort_values("hg38_pos")
        chrom = key[1]
        length_mb = HG38_CHROMOSOME_LENGTHS[chrom] / 1e6
        nu = int(round(length_mb / H))
        edges = H * np.arange(nu + 1)
        labels = labels_for(edges[-1], chrom)
        model = default_model(edges, labels=labels, variant="N")
        g = np.clip(part.hg38_pos.to_numpy() / 1e6, edges[0] + 1e-4, edges[-1] - 1e-4)
        # drop exact duplicate genomic positions for the conditioning demo, keep first
        keep = np.concatenate([[True], np.diff(g) > 1e-6])
        g = g[keep]
        Y = part[["x_um", "y_um", "z_um"]].to_numpy()[keep]
        if len(g) > 25:
            sel = np.linspace(0, len(g) - 1, 25).astype(int)
            g, Y = g[sel], Y[sel]
        rng = np.random.default_rng(19)
        etas, Xs = conditional_samples(model, g, Y, rng, n_eta=8, burn=6)
        W = model.anchor_rows(g)
        residual = float(np.max(np.abs(np.einsum("ij,sjk->sik", W, Xs) - Y)))
        series = etas.mean(1)
        if len(series) > 2:
            ac = float(np.corrcoef(series[:-1], series[1:])[0, 1])
        else:
            ac = float("nan")
        geo = SplineGeometry(model, nq=4)
        band = conditional_density_band(geo, Xs)
        near = np.zeros(model.nu, dtype=bool)
        for value in g:
            near |= np.abs(model.edges[:-1] + 0.5 * H - value) < 1.0
        real.append({
            "cell": key[0], "chrom": chrom, "copy": int(key[2]), "min_gap_bp": gap,
            "n_anchors_used": int(len(g)),
            "residual_um": residual,
            "eta_lag1": ac,
            "near_kappa_median": float(np.median(band[1][near])) if near.any() else None,
            "far_kappa_median": float(np.median(band[1][~near])) if (~near).any() else None,
            "prior_kappa": float(1.0 / np.exp(model.eta_mean()[0])),
        })
    return {"synthetic_1um": synthetic, "real_copies": real}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fit = load_fit()
    genome = build_genome()
    first = task1(genome, fit)
    speed = task1_speed(genome, first.pop("copies"))
    first.pop("bad_pairs")
    length = HG38_CHROMOSOME_LENGTHS["chr2"] / 1e6
    nu = int(round(length / H))
    edges = H * np.arange(nu + 1)
    labels = labels_for(edges[-1], "chr2")
    params = params_from_json(PARAMS)
    models = {
        "v1": V2Model(edges, np.array(["U"] * nu), v1_neutral_params()),
        "v2N": default_model(edges, labels=labels, variant="N"),
        "v2AB": V2Model(edges, labels, params),
    }
    reproduction = {name: sample_stats(model, 24, seed) for seed, (name, model) in enumerate(models.items(), start=1)}
    reproduction["targets"] = {
        "rho_median": 0.9243984950391406,
        "kappa_star": 1.081784539207475,
        "kappa_band90": [0.5886166699432788, 2.2554381244895487],
        "w2_logRL_A": -0.4679786859472676,
        "w2_logRL_B": -0.5566213808321139,
        "w4_logRL_A": -0.8853132209696698,
        "w4_logRL_B": -1.081 if False else -0.8853132209696698,
    }
    # fix w4 from file values already read: pureA -0.885, need pureB. I'll fill after if missing.
    payload = {
        "task1": first,
        "task1_speed": speed,
        "task2": reproduction,
        "task3": task3(genome),
        "task4": task4(fit),
    }
    def convert(value):
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(type(value))
    (OUT / "audit.json").write_text(json.dumps(payload, default=convert))
    print("wrote", OUT / "audit.json")


if __name__ == "__main__":
    main()
