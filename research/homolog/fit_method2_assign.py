#!/usr/bin/env python3
"""FIT-only method2 assignment. Outliers are dropped. chrX and chrY stay one copy.

Does not read held-out coordinates or the all-valid method2 cache.
"""

from __future__ import annotations

import json
import os
from multiprocessing import get_context
from pathlib import Path

for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
import sys

sys.path.insert(0, str(HERE))
from homolog_method import best_scale

FIT = ROOT / "reports/task1/datasets/local_interpolation_v1/fit_xyz_task1.parquet"
CELLS = json.loads((HERE / "summary.json").read_text())["cells"]


def method2_one_chromosome(task):
    key, chrom, records = task
    points = []
    for cell, amp, pos, x, y, z in records:
        points.append({
            "cell": cell, "chr": chrom, "amp": int(amp),
            "pos": float(pos), "x": float(x), "y": float(y), "z": float(z),
        })
    points.sort(key=lambda item: (item["pos"], item["amp"]))
    if not points:
        return key, chrom, []
    _scale, result = best_scale(points)
    if chrom in {"chrX", "chrY"} and result["search"] != "single_copy":
        raise RuntimeError(f"{key} {chrom} search {result['search']}")
    if chrom in {"chrX", "chrY"} and any(label == 1 for label in result["lab"]):
        raise RuntimeError(f"{key} {chrom} received a second copy")
    kept = []
    for point, label in zip(points, result["lab"]):
        if label == 2:
            continue
        if chrom in {"chrX", "chrY"} and int(label) != 0:
            raise RuntimeError(f"{key} {chrom} copy {label}")
        kept.append((point["amp"], point["pos"], point["x"], point["y"], point["z"], int(label)))
    return key, chrom, kept


def main():
    fit = pd.read_parquet(FIT, columns=["cell_key", "chr_name", "amp_ind", "hg38_pos", "x_um", "y_um", "z_um", "role"])
    fit = fit[fit.cell_key.isin(CELLS) & (fit.role == "FIT")].copy()
    if len(fit) != 7107:
        raise SystemExit(f"FIT rows {len(fit)}")
    tasks = []
    for (key, chrom), block in fit.groupby(["cell_key", "chr_name"], sort=False):
        records = [
            (row.cell_key, int(row.amp_ind), float(row.hg38_pos), float(row.x_um), float(row.y_um), float(row.z_um))
            for row in block.itertuples(index=False)
        ]
        tasks.append((key, str(chrom), records))
    workers = min(64, os.cpu_count() or 1, len(tasks))
    print(f"groups {len(tasks)} workers {workers}", flush=True)
    with get_context("fork").Pool(workers) as pool:
        grouped = pool.map(method2_one_chromosome, tasks, chunksize=1)
    rows = []
    for key, chrom, kept in grouped:
        for amp, pos, x, y, z, label in kept:
            rows.append({
                "cell_key": key, "chr_name": chrom, "amp_ind": amp,
                "hg38_pos": pos, "x_um": x, "y_um": y, "z_um": z, "homolog_copy": label,
            })
    frame = pd.DataFrame(rows)
    sex = frame[frame.chr_name.isin(["chrX", "chrY"])]
    if (sex.homolog_copy != 0).any():
        raise SystemExit("sex copy is not 0")
    out = HERE / "fit_method2_labels.parquet"
    frame.to_parquet(out, index=False)
    print(json.dumps({
        "fit_rows": 7107,
        "fit_rows_used": int(len(frame)),
        "fit_outliers_excluded": int(7107 - len(frame)),
        "chrX_chrY_copies": sorted(map(int, sex.homolog_copy.unique())) if len(sex) else [],
        "heldout_opened": False,
    }), flush=True)


if __name__ == "__main__":
    main()
