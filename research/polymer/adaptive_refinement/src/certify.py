"""Replay the saved knot schedule and certify arc length with the polyhedral LP."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/data/projects/VirtualGenome/chromocon")
sys.path[:0] = [str(ROOT), str(ROOT / "research/polymer/adaptive_refinement/src")]

from model.bspline import control_count, eval_bspline, insert_knots  # noqa: E402
from model.genome import HG38_CHROMOSOME_LENGTHS  # noqa: E402
from model.hierarchical_spline import build_hierarchy  # noqa: E402
from refine import (  # noqa: E402
    FIT,
    LABELS,
    affected_region,
    anchor_arrays,
    certified_length,
    direction_alpha,
    insert_local,
    load_fit,
    lp_lower,
    matrices,
    panel_nodes,
    parent_spans,
    polyline_lower,
    propagation,
    window_metrics,
)

OUT = ROOT / "research/polymer/adaptive_refinement/evidence"


def replay_knots(base, pairs, n_insertions: int):
    region = affected_region(base, pairs)
    knots = base
    inserted = []
    for _ in range(n_insertions):
        knots, sites = insert_local(knots, region, pairs)
        inserted.extend(sites)
        if not sites:
            break
    return knots, inserted, region


def main():
    partial = json.loads((OUT / "refinement_partial.json").read_text())
    fit = load_fit()
    hierarchies = {}
    clean = []
    for item in partial["copies"]:
        chrom = item["chrom"]
        if chrom not in hierarchies:
            hierarchies[chrom] = build_hierarchy(chrom, int(HG38_CHROMOSOME_LENGTHS[chrom]))
        base = hierarchies[chrom].fine_knots
        anchors = fit[(fit.cell_key == item["cell"]) & (fit.chr_name == chrom) & (fit.homolog_copy == int(item["copy"]))]
        pairs = item["levels"][-1]["pairs"]
        pair_rows = [{"g0": p["g0"], "g1": p["g1"]} for p in pairs]
        knots, inserted, region = replay_knots(base, pair_rows, len(item["levels"]) - 1)
        g, y = anchor_arrays(anchors, knots)
        certificates = []
        for pair in pairs:
            spans = parent_spans(base, pair["g0"], pair["g1"])
            left, right = spans[0][0], spans[-1][1]
            sites, weights = panel_nodes(left, right, 2_000.0)
            basis_a, _ = matrices(knots, g)
            _b, deriv_w = matrices(knots, sites)
            bound = lp_lower(basis_a, y, deriv_w, weights)
            coeff = bound.pop("coeff")
            measured = None
            if coeff is not None:
                bounds = []
                measured = {
                    "parent": certified_length(knots, coeff, left, right, bounds),
                    "fit_residual_um": float(np.max(np.abs(basis_a @ coeff - y))),
                    "lower_polyline_um": polyline_lower(g, y, left, right),
                }
                measured["excess_upper_um"] = measured["parent"]["upper_um"] - measured["lower_polyline_um"]
                measured["excess_gauss_um"] = measured["parent"]["gauss_um"] - measured["lower_polyline_um"]
                mid = 0.5 * (pair["g0"] + pair["g1"])
                domain0, domain1 = float(knots[3]), float(knots[-4])
                measured["window_2Mb"] = window_metrics(
                    knots, coeff, g, y, max(mid - 1_000_000.0, domain0), min(mid + 1_000_000.0, domain1), bounds,
                )
                measured["propagation"] = propagation(knots, coeff, g, y, mid, 4_000_000.0)
            certificates.append({
                "g0": pair["g0"],
                "lp_lower_um": bound["lower_um"],
                "lp_success": bound["success"],
                "curve": measured,
            })
            print(item["cell"], chrom, pair["g0"], "lp", bound.get("lower_um"), "upper", None if measured is None else round(measured["excess_upper_um"], 4), flush=True)
        embed = None
        if inserted:
            rng = np.random.default_rng(0)
            old = torch.tensor(rng.normal(size=(control_count(base), 3)), dtype=torch.float64)
            refined_knots, refined_coeff = insert_knots(base, old, inserted)
            s0, s1 = float(base[3]), float(base[-4])
            grid = torch.linspace(s0, s1, 400, dtype=torch.float64)
            grid[0], grid[-1] = s0, s1
            before = eval_bspline(base, old, grid)
            after = eval_bspline(refined_knots, refined_coeff, grid)
            embed = float(torch.max(torch.abs(before - after)))
        item["lp_parent"] = certificates
        item["inserted_count"] = len(inserted)
        item["region_bp"] = [region[0], region[1]]
        item["embedding_roundtrip_um"] = embed
        item["new_dof"] = int(control_count(knots) - control_count(base))
        clean.append(item)
    payload = {
        "rule": {
            "span_eps_um": 0.05,
            "window_2mb_eps_um": 0.10,
            "region_floor_bp": 31250.0,
            "min_spacing_bp": 500_000.0 / 512.0,
            "direction_alpha": direction_alpha(),
            "polymer_density_used_as_target": False,
        },
        "copies": clean,
    }
    (OUT / "refinement.json").write_text(json.dumps(payload))
    print("wrote", len(clean))


if __name__ == "__main__":
    main()
