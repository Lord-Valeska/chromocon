"""Export five cells' chr19 method2 step0 splines and non-outlier anchors."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/data/projects/VirtualGenome/chromocon")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from model.bspline import eval_bspline
from model.genome import HG38_CHROMOSOME_LENGTHS
from model.hierarchical_spline import DEGREE, build_hierarchy

ROUND = ROOT / "reports/task1/r22_shared_qc_resplit_method2_2x2"
CHECKPOINTS = ROUND / "arms/B"
ANCHORS = ROUND / "data/clean_valid_xyz.parquet"
ASSIGNMENT = CHECKPOINTS / "assignment.parquet"
SEED = 20261120
SAMPLE_BP = 100_000


def greville(knots: torch.Tensor) -> np.ndarray:
    values = knots.detach().cpu().numpy()
    count = len(values) - DEGREE - 1
    return np.array([values[i + 1:i + 1 + DEGREE].mean() for i in range(count)], dtype=np.float64)


def choose_cells(anchors: pd.DataFrame) -> list[str]:
    cells = sorted(anchors.loc[anchors.chr_name == "chr19", "cell_key"].unique())
    draw = np.random.default_rng(SEED).choice(cells, size=5, replace=False)
    return sorted(draw.tolist())


def main() -> None:
    anchors = pd.read_parquet(ANCHORS)
    chosen = choose_cells(anchors)
    hierarchy = build_hierarchy("chr19", int(HG38_CHROMOSOME_LENGTHS["chr19"]))
    coarse_bp = greville(hierarchy.coarse_knots)
    fine_bp = greville(hierarchy.fine_knots)
    left = float(hierarchy.fine_knots[DEGREE])
    right = float(hierarchy.fine_knots[-DEGREE - 1])
    sample_pos = np.arange(left, right, SAMPLE_BP, dtype=np.float64)
    if sample_pos[-1] != right:
        sample_pos = np.append(sample_pos, right)
    sites = torch.tensor(sample_pos, dtype=torch.float64)
    assignment = pd.read_parquet(ASSIGNMENT)
    assignment = assignment[(assignment.chr_name == "chr19") & assignment.cell_key.isin(chosen)]
    spline_rows = []
    for cell in chosen:
        path = CHECKPOINTS / f"{cell.replace('/', '__')}_step0.pt"
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if blob.get("assignment_method") != "method2_no_outlier" or blob.get("stage") != "step0":
            raise SystemExit(f"{cell} is not a method2 step0 checkpoint")
        curves = [row for row in blob["curves"] if row["chromosome"] == "chr19"]
        if [row["copy"] for row in curves] != [0, 1]:
            raise SystemExit(f"{cell} chr19 copies are {[row['copy'] for row in curves]}")
        for row in curves:
            copy = int(row["copy"])
            theta0 = row["theta0"].detach().cpu().numpy()
            theta = row["theta"].detach().cpu().numpy()
            if theta0.shape[0] != len(coarse_bp) or theta.shape[0] != len(fine_bp):
                raise SystemExit(f"{cell} control count does not match the chr19 hierarchy")
            for index, (pos, xyz) in enumerate(zip(coarse_bp, theta0)):
                spline_rows.append({
                    "cell_key": cell, "chr_name": "chr19", "copy": copy,
                    "component": "theta0", "quantity": "control_um", "index": index,
                    "hg38_pos": pos, "x_um": xyz[0], "y_um": xyz[1], "z_um": xyz[2],
                })
            for level, xi in enumerate(row["xi"], start=1):
                coeff = xi.detach().cpu().numpy()
                sites_bp = hierarchy.levels[level - 1].sites_bp
                genomic = sites_bp if len(sites_bp) == len(coeff) else [None] * len(coeff)
                for index, (pos, xyz) in enumerate(zip(genomic, coeff)):
                    spline_rows.append({
                        "cell_key": cell, "chr_name": "chr19", "copy": copy,
                        "component": f"xi{level}", "quantity": "complement_coefficient", "index": index,
                        "hg38_pos": pos, "x_um": xyz[0], "y_um": xyz[1], "z_um": xyz[2],
                    })
            for index, (pos, xyz) in enumerate(zip(fine_bp, theta)):
                spline_rows.append({
                    "cell_key": cell, "chr_name": "chr19", "copy": copy,
                    "component": "fine", "quantity": "control_um", "index": index,
                    "hg38_pos": pos, "x_um": xyz[0], "y_um": xyz[1], "z_um": xyz[2],
                })
            curve = eval_bspline(hierarchy.fine_knots, row["theta"].double(), sites, DEGREE).detach().cpu().numpy()
            for pos, xyz in zip(sample_pos, curve):
                spline_rows.append({
                    "cell_key": cell, "chr_name": "chr19", "copy": copy,
                    "component": "curve", "quantity": "curve_um", "index": None,
                    "hg38_pos": pos, "x_um": xyz[0], "y_um": xyz[1], "z_um": xyz[2],
                })
    anchor_rows = anchors[(anchors.chr_name == "chr19") & anchors.cell_key.isin(chosen)].copy()
    anchor_rows = anchor_rows.merge(
        assignment[["row_id", "homolog_copy"]],
        on="row_id",
        how="left",
        validate="one_to_one",
    )
    anchor_rows.insert(0, "sample_seed", SEED)
    spline = pd.DataFrame(spline_rows)
    spline.insert(0, "sample_seed", SEED)
    spline_path = HERE / "chr19_method2_step0_five_cells_splines.csv"
    anchor_path = HERE / "chr19_method2_step0_five_cells_anchors.csv"
    spline.to_csv(spline_path, index=False)
    anchor_rows.to_csv(anchor_path, index=False)
    print("cells", chosen)
    print("splines", len(spline), spline_path)
    print("anchors", len(anchor_rows), anchor_rows.task1_role.value_counts().to_dict(), anchor_path)


if __name__ == "__main__":
    main()
